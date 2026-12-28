"""Publish a batch shard and acknowledge its papers only after the commit.

The small pending journal lives for one shard. It bridges both crash windows:
a completed extraction still in the writer, and a published part whose ledger
verdicts have only partially been appended. Only the batch lock holder can
consume it. A dry run performs the same reconciliation entirely in memory.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from bibr.batch import PUBLISH_INTERVAL_S
from bibr.batch.ledger import OUTPUT_WRITE_FAILED, Ledger, bounded_text

if TYPE_CHECKING:
    from bibr.export.archive import ShardedArchiveReport, ShardedArchiveWriter
    from bibr.export.corpus import ShardedJsonlZstReport, ShardedJsonlZstWriter
    from bibr.export.tables import StreamingTablesWriter, TablesReport

logger = logging.getLogger(__name__)

SHARDS_DIRNAME = "shards"
TABLES_DIRNAME = "tables"
RUN_INFO_FILENAME = "run_info.json"
PENDING_FILENAME = ".batch-pending"


def check_layout(out: Path, output_format: str, *, tables: bool) -> None:
    """Check both the latest invocation and files from older or interrupted runs."""
    formats = set()
    info = out / RUN_INFO_FILENAME
    if info.is_file():
        metadata = json.loads(info.read_bytes())
        if not isinstance(metadata, dict):
            raise ValueError(f"{info} is not a batch run record")
        if recorded := metadata.get("output_format"):
            formats.add(str(recorded))

    tables_dir = out / TABLES_DIRNAME
    if tables_dir.is_dir():
        from bibr.export.tables import _table_layout

        layout = _table_layout(tables_dir)
        if layout == "flat":
            if output_format == "json" and not tables:
                raise ValueError(
                    f"--no-tables would leave stale tables in {tables_dir}. "
                    "Use --format json without --no-tables or choose another --out."
                )
            formats.add("json")
        elif layout == "partitioned":
            formats.add("parquet")
    if any((out / SHARDS_DIRNAME).glob("part-*.jsonl.zst")):
        formats.add("jsonl-zst")
    if any((out / SHARDS_DIRNAME).glob("part-*.bibr")):
        formats.add("bibr")
    if formats - {output_format}:
        raise ValueError(
            f"{out} already uses {', '.join(sorted(formats))} output. "
            f"Cannot append {output_format} output. Use the same format or another --out."
        )


def _jsonl_versions(directory: Path, expected: Mapping[str, dict[str, Any]]) -> dict[str, int]:
    """Reuse the recorded membership of unchanged shards. Read legacy/changed parts."""
    from bibr.export.corpus import _SHARD_RE, iter_jsonl_zst, jsonl_files

    if not directory.is_dir():
        return {}
    known: dict[int, list[str]] = defaultdict(list)
    legacy: set[str] = set()
    for pid, row in expected.items():
        if isinstance(index := row.get("shard_index"), int):
            known[index].append(pid)
        else:
            legacy.add(pid)
    latest: dict[str, int] = {}
    for path in jsonl_files(directory):
        if not (match := _SHARD_RE.fullmatch(path.name)):
            continue
        index = int(match[1])
        ids = known.get(index, [])
        if not legacy and not ids:
            continue
        stat = path.stat()
        if not legacy and all(
            expected[pid].get("shard_bytes") == stat.st_size
            and expected[pid].get("shard_mtime_ns") == stat.st_mtime_ns
            for pid in ids
        ):
            latest.update(dict.fromkeys(ids, index))
        else:
            for label, paper in iter_jsonl_zst(path):
                paper_id = paper.get("paper_id")
                if not isinstance(paper_id, str) or not paper_id:
                    raise ValueError(f"{label} is missing a valid paper_id")
                legacy.discard(paper_id)
                latest[paper_id] = index
    return latest


def _bibr_versions(directory: Path, expected: Mapping[str, dict[str, Any]]) -> dict[str, int]:
    """Reuse recorded shard membership when unchanged; read lightweight indexes otherwise."""
    from bibr.export.archive import _SHARD_RE, archive_files, inspect_archive

    if not directory.is_dir():
        return {}
    known: dict[int, list[str]] = defaultdict(list)
    legacy: set[str] = set()
    for pid, row in expected.items():
        if isinstance(index := row.get("shard_index"), int):
            known[index].append(pid)
        else:
            legacy.add(pid)
    latest: dict[str, int] = {}
    for path in archive_files(directory):
        if not (match := _SHARD_RE.fullmatch(path.name)):
            continue
        index = int(match[1])
        ids = known.get(index, [])
        if not legacy and not ids:
            continue
        stat = path.stat()
        if not legacy and all(
            expected[pid].get("shard_bytes") == stat.st_size
            and expected[pid].get("shard_mtime_ns") == stat.st_mtime_ns
            for pid in ids
        ):
            latest.update(dict.fromkeys(ids, index))
        else:
            info = inspect_archive(path)
            for entry in info.entries:
                legacy.discard(entry.paper_id)
                latest[entry.paper_id] = index
    return latest


def _failed(entry: dict[str, Any], error: str, *, shard: bool) -> dict[str, Any]:
    return {
        **entry,
        "status": "failed",
        "error_code": OUTPUT_WRITE_FAILED,
        "error": bounded_text(error),
        "failed_stage": "shard" if shard else "export",
    }


def reconcile(
    ledger: Ledger, entries: list[dict[str, Any]], output_format: str
) -> tuple[list[dict[str, Any]], set[str]]:
    """Return missing verdicts to append under lock and IDs whose output is missing."""
    if output_format == "json":
        return [], set()
    out = ledger.path.parent
    latest = ledger.latest(entries)
    pending = []
    journal = Ledger(out / PENDING_FILENAME)
    for row in journal.read():
        if row.get("status") != "pending" or not all(
            key in row for key in ("run_id", "attempt", "shard_index")
        ):
            raise ValueError(f"Incomplete pending verdict in {journal.path}")
        pid = row["paper_id"]
        last = latest.get(pid)
        if last and last.get("run_id") == row["run_id"] and last.get("attempt") == row["attempt"]:
            continue  # already acknowledged before the crash
        pending.append(row)
        latest[pid] = row
    expected = {pid: row for pid, row in latest.items() if row.get("status") in ("ok", "pending")}
    if not expected:
        return [], set()
    if output_format == "parquet":
        from bibr.export.tables import latest_paper_shards

        versions = latest_paper_shards(out / TABLES_DIRNAME, skip_incomplete=True)
    elif output_format == "bibr":
        versions = _bibr_versions(out / SHARDS_DIRNAME, expected)
    else:
        versions = _jsonl_versions(out / SHARDS_DIRNAME, expected)

    # Old ledgers did not identify a part. A single success can be checked by
    # ID. After multiple successes an earlier copy cannot prove replacement.
    legacy = Counter(
        row["paper_id"] for row in entries if row.get("status") == "ok" and "shard_index" not in row
    )
    missing = {
        pid
        for pid, row in expected.items()
        if pid not in versions
        or ("shard_index" in row and row["shard_index"] != versions[pid])
        or ("shard_index" not in row and legacy[pid] > 1)
    }
    recovered = [
        _failed(row, "Run stopped before shard publication", shard=True)
        if row["paper_id"] in missing
        else {**row, "status": "ok"}
        for row in pending
    ]
    return recovered, missing


def remove_staging(out: Path) -> None:
    """Remove the unpublished Parquet files of a killed run. Only the batch lock holder may."""
    for staging in (out / TABLES_DIRNAME).glob(".bibr-shard-*"):
        shutil.rmtree(staging, ignore_errors=True)


class ShardPublisher:
    """Couple one streaming writer to the ledger. Retain only verdict summaries."""

    def __init__(
        self,
        writer: StreamingTablesWriter | ShardedJsonlZstWriter | ShardedArchiveWriter,
        ledger: Ledger,
        on_verdict: Callable[[dict[str, Any]], None],
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.writer = writer
        self.ledger = ledger
        self.on_verdict = on_verdict
        self.pending_log = Ledger(ledger.path.parent / PENDING_FILENAME)
        self.pending: list[dict[str, Any]] = []
        self._clock = clock
        self._published_at = clock()

    def _is_file_shard_writer(self) -> bool:
        from bibr.export.archive import ShardedArchiveWriter
        from bibr.export.corpus import ShardedJsonlZstWriter

        return isinstance(self.writer, (ShardedJsonlZstWriter, ShardedArchiveWriter))

    def add(self, export: Mapping[str, Any], entry: dict[str, Any]) -> None:
        from bibr.export.corpus import PublishedFileSyncError

        index = self.writer.shard_index
        entry["shard_index"] = index
        try:
            self.pending_log.append({**entry, "status": "pending"})
        except OSError as exc:
            # Never publish a replacement we couldn't identify on restart.
            self._acknowledge(_failed(entry, f"{type(exc).__name__}: {exc}", shard=True))
            return
        try:
            if self._is_file_shard_writer():
                committed = self.writer.add(export) is not None
            else:
                committed = bool(
                    self.writer.add(export, label=entry["path"])  # type: ignore[call-arg]
                )
        except PublishedFileSyncError:
            # Stop and let resume verify the file that is already visible.
            self.pending.clear()
            raise
        except Exception as exc:  # noqa: BLE001 - distinguish rollback from a discarded shard
            logger.warning("writing %s failed", entry["paper_id"], exc_info=True)
            error = f"{type(exc).__name__}: {exc}"
            if self.writer.pending_count == len(self.pending) and self.writer.shard_index == index:
                # The writer rolled back just this paper's conversion.
                self._acknowledge(_failed(entry, error, shard=False))
                if not self.pending:
                    self.pending_log.path.unlink(missing_ok=True)
            else:
                self.pending.append(entry)
                self._settle(error)
            return
        except BaseException:
            # Leave reconciliation to the next lock holder. A finally-close
            # must not credit this shard if the writer discarded it.
            self.pending.clear()
            raise
        self.pending.append(entry)
        if committed:
            self._settle()

    def publish_if_due(self) -> None:
        """Publish the open shard once the last one is ``PUBLISH_INTERVAL_S`` old.

        For the runner to call when results have arrived, failures included:
        papers that only fail must not hold back the good ones before them.
        """
        from bibr.export.corpus import PublishedFileSyncError

        if not self.pending or self._clock() - self._published_at < PUBLISH_INTERVAL_S:
            return
        try:
            if self._is_file_shard_writer():
                self.writer.flush()  # type: ignore[union-attr]
            else:
                self.writer.commit_shard()  # type: ignore[union-attr]
        except PublishedFileSyncError:
            # As in add: resume verifies the file that is already visible.
            self.pending.clear()
            raise
        except Exception as exc:  # noqa: BLE001 - the writer discarded the shard
            logger.warning("publishing a shard failed", exc_info=True)
            self._settle(f"{type(exc).__name__}: {exc}")
        except BaseException:
            self.pending.clear()
            raise
        else:
            self._settle()

    def _acknowledge(self, entry: dict[str, Any]) -> None:
        try:
            self.ledger.append(entry)
        except BaseException:
            # Even a failed conversion can leave other papers buffered. If
            # close publishes them, keep the journal for recovery as well.
            self.pending.clear()
            raise
        self.on_verdict(entry)

    def _settle(self, error: str | None = None) -> None:
        pending, self.pending = self.pending, []
        if not pending:
            return
        self._published_at = self._clock()
        if error is None and self._is_file_shard_writer():
            stat = self.writer.last_shard.stat()  # type: ignore[union-attr]
            for row in pending:
                row.update(shard_bytes=stat.st_size, shard_mtime_ns=stat.st_mtime_ns)
        for row in pending:
            self._acknowledge(_failed(row, error, shard=True) if error else row)
        self.pending_log.path.unlink(missing_ok=True)

    def close(self) -> TablesReport | ShardedJsonlZstReport | ShardedArchiveReport | None:
        from bibr.export.corpus import PublishedFileSyncError

        try:
            report = self.writer.close()
        except PublishedFileSyncError:
            raise  # keep the journal until resume can verify the file
        except Exception as exc:  # noqa: BLE001 - final partial part failed
            logger.warning("publishing final shard failed", exc_info=True)
            if not self.pending:
                raise
            self._settle(f"{type(exc).__name__}: {exc}")
            return None
        self._settle()
        return report
