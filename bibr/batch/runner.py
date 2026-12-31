"""Orchestration for ``bibr batch``: plan → ``run_info.json`` → execute → ledger → report.

The runner is executor-agnostic. The **local** executor feeds chunks of
``--batch-size`` files to one warm :class:`bibr.api.Chewer` (stage-major
inside a chunk, models load once) and writes a ``started`` line per paper as
each chunk begins. The **remote** executor (:mod:`bibr.batch.remote`) submits
papers to a ``bibr serve`` job API with adaptive concurrency. Both acknowledge
successful papers in ``outcomes.jsonl`` after publication.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import errno
import hashlib
import itertools
import json
import logging
import random
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Collection, Coroutine, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from stat import S_ISREG
from typing import IO, Any, Literal

from bibr.batch import DEFAULT_SHARD_SIZE
from bibr.batch.ledger import (
    CHUNK_ERROR,
    INTERRUPTED,
    LEDGER_FILENAME,
    MAX_UNSETTLED_FAILURES,
    MODEL_OVERRIDE_FAILED,
    OUTPUT_WRITE_FAILED,
    UPSTREAM_UNAVAILABLE,
    Ledger,
    LedgerContext,
    Outcome,
    ResumePlan,
    fell_back_on_override,
    reruns_by_default,
    summarize_export,
    utc_now_iso,
)
from bibr.batch.manifest import (
    RESERVED_IDS,
    BatchItem,
    Discovery,
    assign_paper_ids,
    discover_inputs,
    sha256_if_readable,
)
from bibr.batch.publication import (
    PENDING_FILENAME,
    RUN_INFO_FILENAME,
    SHARDS_DIRNAME,
    TABLES_DIRNAME,
    ShardPublisher,
    check_layout,
    reconcile,
    remove_staging,
)
from bibr.batch.remote import RemoteAuthError, RemoteExecutor, RemoteOptions, configured_value
from bibr.batch.report import compute_report, name_papers, render_report
from bibr.utils.model_overrides import find_model_override_error
from bibr.utils.transient import is_service_outage

logger = logging.getLogger(__name__)

RUN_HISTORY_FILENAME = "runs.jsonl"
LOCK_FILENAME = ".lock"
EXIT_OK = 0
EXIT_FAILURES = 1
EXIT_USAGE = 2
EXIT_INTERRUPTED = 130

ChewMany = Callable[[list[Path], int], list[Any]]


@dataclass
class LocalOptions:
    """What the local executor needs: warm-pipeline kwargs and chunking."""

    chew_options: dict[str, Any] = field(default_factory=dict)
    batch_size: int = 0
    stages: list[str] | None = None
    # Steps whose name differs in this run (no OCR model reads a text layer).
    stage_labels: dict[str, str] | None = None
    summary: list[str] = field(default_factory=list)
    # The plan's lines on the models still to be downloaded; nothing is fetched.
    downloads: Callable[[Sequence[Path]], list[str]] | None = None
    # Runs after discovery, before any model loads; returns a blocking reason.
    preflight: Callable[[Sequence[Path]], str | None] | None = None


OutputFormat = Literal["parquet", "jsonl-zst", "json", "bibr"]


@dataclass
class BatchOptions:
    inputs: list[str]
    out: Path
    limit: int = 0
    shuffle: bool = False
    seed: int | None = None
    deadline: float | None = None  # epoch seconds; stop submitting after
    retry_failed: bool = False
    force: bool = False
    dry_run: bool = False
    local: LocalOptions | None = None
    remote: RemoteOptions | None = None
    cli_options: dict[str, Any] = field(default_factory=dict)
    report_json: bool = False
    output_format: OutputFormat | None = None
    shard_size: int = DEFAULT_SHARD_SIZE
    tables: bool = True  # when output_format == "json", also write <out>/tables/*.parquet
    pair_pdf: bool = True  # auto-pair sibling JATS .xml + .pdf for local fusion
    archive_profile: Literal["full", "core"] = "full"
    compression_level: int | None = None
    drop_table_html: bool = False

    def __post_init__(self) -> None:
        if self.output_format is None:
            self.output_format = "parquet" if self.tables else "json"
        elif self.output_format == "parquet" and not self.tables:
            raise ValueError("output_format='parquet' cannot be combined with tables=False")

    @property
    def executor(self) -> str:
        return "remote" if self.remote is not None else "local"


@dataclass
class BatchPlan:
    discovery: Discovery
    items: list[BatchItem]
    resume: ResumePlan
    to_run: list[BatchItem]
    seed: int | None
    recovered: list[dict[str, Any]] = field(default_factory=list)
    continuing_force_pass: dict[str, Any] | None = None

    @property
    def collisions(self) -> list[BatchItem]:
        return [item for item in self.items if item.disambiguated]


def parse_deadline(text: str) -> float:
    """``--deadline`` as epoch seconds: a number, or ISO-8601 (naive = local time)."""
    value = text.strip()
    try:
        return float(value)
    except ValueError:
        pass
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(
            f"--deadline must be ISO-8601 (2026-09-03T06:00:00Z) or epoch seconds, got {text!r}"
        ) from None
    if parsed.tzinfo is None:
        parsed = parsed.astimezone()
    return parsed.timestamp()


class OutDirBusy(RuntimeError):
    """Another ``bibr batch`` run holds ``<out>/.lock``."""


def _try_lock(handle: IO[bytes]) -> bool:
    """Lock *handle* exclusively without waiting; False when another process holds it."""
    if sys.platform == "win32":
        import msvcrt

        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            # A held region is EACCES (EDEADLK in the retrying modes); anything
            # else, e.g. EINVAL from a share without byte-range locks, means
            # "cannot lock" and runs unguarded, as on POSIX.
            if exc.errno in (errno.EACCES, errno.EDEADLK):
                return False
            raise
        return True
    import fcntl

    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


@contextlib.contextmanager
def out_dir_lock(out_dir: Path) -> Iterator[bool]:
    """Hold ``<out>/.lock`` for one run: two runs on one out dir would both
    process the same papers and race on the ledger, ``run_info.json`` and
    the tables.

    Raises :class:`OutDirBusy` at once when another run holds it. Yields False
    when the filesystem has no locks, so another run could be active. The lock
    is the OS's, so a killed run never leaves a stale one; the file stays.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / LOCK_FILENAME).open("a+b") as handle:
        locked: bool | None
        try:
            locked = _try_lock(handle)
        except OSError as exc:  # a filesystem without locks: run unguarded
            logger.warning(
                "cannot lock %s (%s); a concurrent run is not detected", handle.name, exc
            )
            locked = None
        if locked is False:
            raise OutDirBusy(
                f"another bibr batch run is using {out_dir} (it holds {out_dir / LOCK_FILENAME})"
            )
        try:
            yield bool(locked)
        finally:
            if locked and sys.platform == "win32":
                import msvcrt

                handle.seek(0)
                with contextlib.suppress(OSError):
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def is_out_dir_locked(out_dir: Path) -> bool:
    """Whether another ``bibr batch`` process currently holds ``<out>/.lock``."""
    lock_path = out_dir / LOCK_FILENAME
    if not lock_path.is_file():
        return False
    try:
        with lock_path.open("r+b") as handle:
            locked = _try_lock(handle)
            if locked and sys.platform == "win32":
                import msvcrt

                handle.seek(0)
                with contextlib.suppress(OSError):
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            return not locked
    except OSError:
        return False


def _read_run_info(out_dir: Path) -> dict[str, Any]:
    path = out_dir / RUN_INFO_FILENAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _force_pass_partition(
    paper_ids: Sequence[str],
    run_ids: Collection[str],
    entries: Sequence[Mapping[str, Any]],
) -> tuple[list[str], list[str]]:
    """Split *paper_ids* into ``(remaining_runnable, capped_killed_after_ok)`` for *run_ids*.

    Papers untouched in *run_ids* remain runnable so their pre-pass ``ok`` gets
    refreshed once. Papers already attempted in *run_ids* follow the same
    ``MAX_UNSETTLED_FAILURES`` convergence rules as :meth:`Ledger.plan` for
    unclosed ``started`` crashes, unsettled failures, and consecutive override
    fallbacks.
    """
    from bibr.batch.ledger import MAX_UNSETTLED_FAILURES, STARTED, is_unsettled_failure

    run_set = set(run_ids)
    touched: set[str] = set()
    latest_verdict: dict[str, Mapping[str, Any]] = {}
    unsettled: dict[str, int] = {}
    unfinished: set[str] = set()
    fallbacks: dict[str, int] = {}
    prior_ok: set[str] = set()
    for entry in entries:
        pid = str(entry.get("paper_id"))
        status = entry.get("status")
        in_pass = str(entry.get("run_id")) in run_set
        if not in_pass:
            if status == "ok":
                prior_ok.add(pid)
            continue
        touched.add(pid)
        if status == STARTED:
            if pid in unfinished:
                unsettled[pid] = unsettled.get(pid, 0) + 1
            unfinished.add(pid)
            continue
        unfinished.discard(pid)
        latest_verdict[pid] = entry
        if status == "ok":
            unsettled.pop(pid, None)
            fallbacks[pid] = fallbacks.get(pid, 0) + 1 if fell_back_on_override(entry) else 0
        elif is_unsettled_failure(entry):
            unsettled[pid] = unsettled.get(pid, 0) + 1
    for pid in unfinished:
        unsettled[pid] = unsettled.get(pid, 0) + 1

    remaining: list[str] = []
    capped_after_ok: list[str] = []
    for pid in paper_ids:
        if pid not in touched:
            remaining.append(pid)
            continue
        if pid in unfinished:
            if unsettled.get(pid, 0) < MAX_UNSETTLED_FAILURES:
                remaining.append(pid)
            elif pid in prior_ok:
                capped_after_ok.append(pid)
            continue
        last = latest_verdict.get(pid)
        if last is None:
            remaining.append(pid)
            continue
        if last.get("status") == "ok":
            if fell_back_on_override(last) and fallbacks.get(pid, 0) < MAX_UNSETTLED_FAILURES:
                remaining.append(pid)
            continue
        if reruns_by_default(last, unsettled=unsettled.get(pid, 1)):
            remaining.append(pid)
    return remaining, capped_after_ok


def _remaining_force_ids(
    paper_ids: Sequence[str],
    run_ids: Collection[str],
    entries: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Papers from *paper_ids* that still need a run in *run_ids* under convergence caps."""
    remaining, _capped = _force_pass_partition(paper_ids, run_ids, entries)
    return remaining


def _pending_force_pass(
    out_dir: Path, entries: Sequence[Mapping[str, Any]]
) -> tuple[dict[str, Any] | None, list[str]]:
    """Return ``(force_pass_dict, force_ids_for_plan)`` for an unfinished ``--force`` pass.

    A ``--force`` run writes its target ``paper_ids`` and ``run_ids`` into
    ``run_info.json`` before starting and marks ``completed=True`` once all
    planned papers settle (or reach the retry cap without a pre-pass ``ok``;
    capped refreshes after a prior ``ok`` keep the pass open for ``--retry-failed``). If it is interrupted, hits
    ``--deadline``, or is killed, a subsequent plain resume (without ``--force``)
    automatically finishes the remaining papers while respecting the 3-attempt cap
    on repeated crashes and model-override fallbacks.
    """
    info = _read_run_info(out_dir)
    fp = info.get("force_pass")
    if not isinstance(fp, dict) or fp.get("completed") is True:
        return None, []
    raw_ids = fp.get("paper_ids")
    raw_runs = fp.get("run_ids")
    if not isinstance(raw_ids, list) or not isinstance(raw_runs, list):
        return None, []
    paper_ids = [str(pid) for pid in raw_ids if isinstance(pid, str) and pid]
    run_ids = [str(rid) for rid in raw_runs if isinstance(rid, str) and rid]
    if not paper_ids or not run_ids:
        return None, []
    remaining, capped_after_ok = _force_pass_partition(paper_ids, run_ids, entries)
    if not remaining and not capped_after_ok:
        return None, []
    return {"run_ids": run_ids, "paper_ids": paper_ids}, [*remaining, *capped_after_ok]


def build_plan(
    options: BatchOptions, ledger: Ledger, *, discovery: Discovery | None = None
) -> BatchPlan:
    """Discover inputs (unless *discovery* is given), assign ids, apply resume
    rules, shuffle and limit."""
    from bibr.fusion.pairing import pair_companion_pdfs

    discovery = discover_inputs(options.inputs) if discovery is None else discovery
    assert options.output_format is not None
    check_layout(options.out, options.output_format, tables=options.tables)
    entries = ledger.read(started=True)
    recovered, missing = reconcile(ledger, entries, options.output_format)
    entries.extend(recovered)
    # Pair sibling JATS .xml + .pdf files for local multimodal fusion before
    # assigning paper_ids so a paired paper gets a single clean <stem>.json
    # instead of colliding and running OCR on the PDF. Remote serve uploads
    # single files per job, so pairing only applies locally.
    if options.pair_pdf and options.remote is None:
        primary_files, companion_map = pair_companion_pdfs(discovery.files, auto_pair=True)
    else:
        primary_files, companion_map = list(discovery.files), {}
    items = assign_paper_ids(primary_files, recorded=entries, reserved=RESERVED_IDS)
    if companion_map:
        items = [
            dataclasses.replace(item, companion_pdf=companion_map.get(item.path)) for item in items
        ]
    continuing_force_pass: dict[str, Any] | None = None
    pending_force_ids: list[str] = []
    if not options.force:
        continuing_force_pass, pending_force_ids = _pending_force_pass(options.out, entries)
    resume = ledger.plan(
        items,
        force=options.force,
        retry_failed=options.retry_failed,
        entries=entries,
        missing_outputs=missing,
        force_ids=pending_force_ids,
        force_run_ids=continuing_force_pass["run_ids"] if continuing_force_pass else None,
    )
    to_run = list(resume.to_run)
    seed = options.seed
    if options.shuffle:
        if seed is None:
            seed = random.randrange(2**31)  # noqa: S311 — recorded for reproducibility
        random.Random(seed).shuffle(to_run)  # noqa: S311 — order only
    if options.limit and options.limit > 0:
        to_run = to_run[: options.limit]
    return BatchPlan(
        discovery=discovery,
        items=items,
        resume=resume,
        to_run=to_run,
        seed=seed,
        recovered=recovered,
        continuing_force_pass=continuing_force_pass,
    )


def redacted_settings_snapshot() -> dict[str, str]:
    """Non-default settings as ``bibr config show`` renders them (secrets masked)."""
    from bibr.config_cli import format_value, resolve_provenance
    from bibr.config_introspect import iter_setting_docs

    snapshot: dict[str, str] = {}
    for doc in iter_setting_docs():
        provenance = resolve_provenance(doc)
        if provenance.tier == "default" or provenance.value is None:
            continue
        snapshot[doc.env_name] = format_value(doc, provenance.value)
    return dict(sorted(snapshot.items()))


def bibr_version() -> str:
    import bibr

    return getattr(bibr, "__version__", "unknown")


def local_build_sha() -> str | None:
    """``BIBR_BUILD_SHA`` when stamped (images), else the checkout's git head."""
    try:
        stamped = configured_value("BIBR_BUILD_SHA")
    except Exception:  # noqa: BLE001 — settings problems are reported by the CLI itself
        stamped = None
    if stamped:
        return stamped
    import bibr

    repo = Path(bibr.__file__).resolve().parent.parent
    if not (repo / ".git").exists():
        return None
    try:
        result = subprocess.run(  # noqa: S603 — fixed argv, no shell
            ["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = result.stdout.strip() if result.returncode == 0 else ""
    return sha or None


def write_run_info(out_dir: Path, info: dict[str, Any], *, append_history: bool) -> Path:
    from bibr.local.artifacts import atomic_write_json, escape_json_surrogates

    path = out_dir / RUN_INFO_FILENAME
    atomic_write_json(path, info, indent=2)
    if append_history:
        line = escape_json_surrogates(json.dumps(info, ensure_ascii=False, default=str)) + "\n"
        with (out_dir / RUN_HISTORY_FILENAME).open("a", encoding="utf-8") as handle:
            handle.write(line)
    return path


def export_path(out_dir: Path, item: BatchItem) -> Path:
    return out_dir / f"{item.paper_id}.json"


# What <out>/tables/ was last built from (JSON); neither a ``*.json`` file nor
# visible, so no reader of exports or tables takes it for one.
TABLES_SOURCE_FILENAME = ".batch-source"


def _read_tables_source(path: Path) -> dict[str, Any]:
    try:
        stamp = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return stamp if isinstance(stamp, dict) else {}


def write_batch_tables(
    out_dir: Path, ledger: Ledger, entries: list[dict[str, Any]], *, console: Any
) -> None:
    """Rebuild ``<out>/tables/`` from every paper whose latest attempt is ok.

    Best-effort: the JSON exports are the run's result, so a table failure is
    a warning, never a failed run. Exports of another schema major — left by
    an older bibr in a resumed out dir — are left out and counted, since one
    would otherwise fail the whole rebuild on every run. Skipped when the
    tables were built from these very exports (``tables/.batch-source``):
    a resumed run with no new result would re-read the whole corpus.
    """
    from bibr.export.schema_artifact import SCHEMA_MAJOR
    from bibr.export.tables import ExportFile, write_tables
    from bibr.local.artifacts import atomic_write_json
    from bibr.local.cli import ui
    from bibr.local.cli.tables import report_tables

    files: list[Path] = []
    source = hashlib.sha256(bibr_version().encode())
    latest_ok: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if entry.get("status") == "ok":
            latest_ok[str(entry["paper_id"])] = entry
    for paper_id, entry in sorted(ledger.latest(entries).items()):
        # An interrupted or override-stopped re-run never overwrote the JSON file
        # of a previously completed paper: keep that paper in tables/.
        effective = entry
        if (
            entry.get("status") != "ok"
            and entry.get("error_code") in (INTERRUPTED, MODEL_OVERRIDE_FAILED)
            and paper_id in latest_ok
        ):
            effective = latest_ok[paper_id]
        path = out_dir / f"{paper_id}.json"
        try:
            info = path.stat()
        except OSError:
            continue
        if effective.get("status") != "ok" or not S_ISREG(info.st_mode):
            continue
        files.append(path)
        identity = [paper_id, effective.get("run_id"), effective.get("attempt")]
        source.update(json.dumps([*identity, info.st_size, info.st_mtime_ns]).encode())
    if not files:
        return
    tables_dir = out_dir / TABLES_DIRNAME
    stamp_path = tables_dir / TABLES_SOURCE_FILENAME
    stamp = _read_tables_source(stamp_path)
    built = stamp.get("files")
    if (
        stamp.get("source") == source.hexdigest()
        and isinstance(built, list)
        and all(isinstance(name, str) and (tables_dir / name).is_file() for name in built)
    ):
        console.print(f"  [dim]{tables_dir}/ up to date[/dim]", soft_wrap=True)
        return
    other_major: list[tuple[str, str]] = []

    def current_major() -> Iterator[Any]:
        for path in files:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                payload = None
            version = payload.get("schema_version") if isinstance(payload, dict) else None
            if not isinstance(version, str):
                yield path  # not an export: write_tables reports it as skipped
            elif version.split(".")[0] != SCHEMA_MAJOR:
                other_major.append((path.name, version))
            else:
                yield ExportFile(path, payload)  # named by its file in any error

    exports = current_major()
    first = next(exports, None)
    report = None
    if first is not None:  # else keep whatever tables an older bibr wrote
        try:
            report = write_tables(itertools.chain([first], exports), tables_dir)
        except Exception as exc:  # noqa: BLE001 - tables are a derived convenience
            logger.warning("writing Parquet tables failed", exc_info=True)
            from rich.markup import escape

            ui.warn(console, f"Parquet tables not written: {escape(str(exc))}")
            return
        names = sorted(path.name for path in report.files.values())
        try:
            atomic_write_json(stamp_path, {"source": source.hexdigest(), "files": names})
        except OSError:  # the next run just builds them again
            logger.warning("writing %s failed", stamp_path, exc_info=True)
    if other_major:
        from rich.markup import escape

        name, version = other_major[0]
        ui.warn(
            console,
            f"{len(other_major)} export(s) of another schema major left out of the tables "
            f"({escape(str(name))}: {escape(str(version))}); re-run them with --force to include them",
        )
    if report is not None:
        report_tables(console, report)


# --- local executor -----------------------------------------------------------


class WarmChewMany:
    """Default local ``chew_many``: one :class:`bibr.api.Chewer` for the whole run."""

    def __init__(self, local: LocalOptions):
        from bibr.api import Chewer

        self._chewer = Chewer(**local.chew_options)
        # Failures are printed on the command line: keep the CLI's --ocr wording.
        self._chewer._library_wording = False
        self._stages = local.stages
        self._stage_labels = local.stage_labels
        self._companion_pdfs: dict[Path, Path] = {}
        self._started_pdfium_pool = False

    def _ensure_pdfium_pool(self, path_count: int, batch_size: int) -> None:
        """Start the multi-process PDFium pool lazily for multi-file batches.

        Only runs when processing more than one paper on a real Chewer (not
        single-file chunks or lightweight test doubles), avoiding process-pool
        startup overhead on tiny runs while removing the process-wide
        ``pdfium_lock`` bottleneck during multi-file batches.
        """
        if self._started_pdfium_pool or max(path_count, batch_size) <= 1:
            return
        if not callable(getattr(self._chewer, "close", None)):
            return
        from bibr.ocr.pdfium_pool import pdfium_pool_active, start_pdfium_pool

        if not pdfium_pool_active() and start_pdfium_pool() > 0:
            self._started_pdfium_pool = True

    def set_companion_pdfs(self, companion_pdfs: Mapping[Path, Path]) -> None:
        """Attach pre-paired JATS→PDF companions discovered during batch planning."""
        self._companion_pdfs = dict(companion_pdfs)

    @property
    def overlaps(self) -> bool:
        """Whether :meth:`run_overlapped` may start a chunk before the last one ends."""
        return bool(self._chewer._settings.pipeline.overlap_chunks)

    def _progress(self, paths: Sequence[Path]) -> Any:
        if not self._stages:
            return None
        from bibr.pipeline.progress import RichProgress, stages_for_files

        return RichProgress(
            stages=stages_for_files(self._stages, paths),
            labels=self._stage_labels,
            name_files=True,
        )

    @staticmethod
    def _accepts_pair_pdf(fn: Any) -> bool:
        import inspect

        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
        return "pair_pdf" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )

    def __call__(self, paths: list[Path], batch_size: int) -> list[Any]:
        self._ensure_pdfium_pool(len(paths), batch_size)
        if hasattr(self._chewer, "_achew_batch_with_companions"):
            paired = self._chewer._run_sync(
                lambda: self._chewer._achew_batch_with_companions(
                    list(paths),
                    batch_size=batch_size,
                    progress=self._progress(paths),
                    companion_pdfs=self._companion_pdfs,
                )
            )
            return list(paired)
        kwargs: dict[str, Any] = {"batch_size": batch_size, "progress": self._progress(paths)}
        if self._accepts_pair_pdf(self._chewer.chew):
            kwargs["pair_pdf"] = False
        result = self._chewer.chew(list(paths), **kwargs)
        return list(result) if isinstance(result, list) else [result]

    def run_overlapped(self, driver: ChunkDriver) -> str:
        """Run ``driver`` on the warm pipeline's loop, with a way to start chunks on it.

        ``driver`` gets ``start(paths, batch_size)``, which starts one chunk as a
        task and returns it with an event set once the chunk renders no more pages
        (:data:`bibr.pipeline.stages.render_ocr.FRONT_HALF_DONE`) or has ended.
        """
        from bibr.pipeline.stages.render_ocr import FRONT_HALF_DONE

        chewer = self._chewer
        companions = self._companion_pdfs

        async def chew(paths: list[Path], batch_size: int) -> list[Any]:
            if hasattr(chewer, "_achew_batch_with_companions"):
                paired = await chewer._achew_batch_with_companions(
                    list(paths),
                    batch_size=batch_size,
                    progress=self._progress(paths),
                    companion_pdfs=companions,
                )
                return list(paired)
            kwargs: dict[str, Any] = {"batch_size": batch_size, "progress": self._progress(paths)}
            if self._accepts_pair_pdf(chewer.achew):
                kwargs["pair_pdf"] = False
            result = await chewer.achew(list(paths), **kwargs)
            return list(result) if isinstance(result, list) else [result]

        def start(
            paths: list[Path], batch_size: int
        ) -> tuple[asyncio.Task[list[Any]], asyncio.Event]:
            self._ensure_pdfium_pool(len(paths), batch_size)
            front_done = asyncio.Event()
            context = contextvars.copy_context()
            context.run(FRONT_HALF_DONE.set, front_done)
            task = asyncio.create_task(chew(paths, batch_size), context=context)
            task.add_done_callback(lambda _: front_done.set())
            return task, front_done

        return chewer._run_sync(lambda: driver(start))

    def close(self) -> None:
        try:
            self._chewer.close()
        finally:
            if self._started_pdfium_pool:
                self._started_pdfium_pool = False
                from bibr.ocr.pdfium_pool import shutdown_pdfium_pool

                shutdown_pdfium_pool()


def open_chew_many(local: LocalOptions) -> WarmChewMany:
    """Factory for the local executor's ``chew_many`` (patched in tests)."""
    return WarmChewMany(local)


#: ``start(paths, batch_size)`` of :meth:`WarmChewMany.run_overlapped`.
StartChunk = Callable[[list[Path], int], "tuple[asyncio.Task[list[Any]], asyncio.Event]"]
ChunkDriver = Callable[[StartChunk], Coroutine[Any, Any, str]]


@dataclass
class _RunningChunk:
    """A chunk started by the overlapped loop of :class:`LocalExecutor`."""

    items: Sequence[BatchItem]
    alone: bool
    started_at: str
    t0: float
    task: asyncio.Task[list[Any]]
    front_done: asyncio.Event
    finished_at: str = ""
    t1: float = 0.0


class LocalExecutor:
    """Chunked, stage-major local processing with per-chunk ledger streaming.

    With a ``chew_many`` that can (:meth:`WarmChewMany.run_overlapped`, on unless
    ``PIPELINE_OVERLAP_CHUNKS=false``), a chunk starts once the one before it
    renders no more pages, so its pages are read while that chunk's last files
    are still parsed and exported. Each chunk still gets its own verdicts, in
    order, and at most two chunks are in flight. Only the streaming plan says
    when its pages are done; any other plan runs its chunks one after another.
    """

    def __init__(
        self,
        chew_many: ChewMany,
        *,
        batch_size: int,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ):
        self._chew_many = chew_many
        self.batch_size = max(1, batch_size)
        # Why the run stopped early, for a model override that does not load.
        self.fatal: str | None = None
        self._clock = clock
        self._wall = wall

    def run(
        self,
        items: Sequence[BatchItem],
        *,
        on_outcome: Callable[[BatchItem, Outcome], None],
        deadline: float | None = None,
        stop: threading.Event | None = None,
        on_chunk: Callable[[int, int, Sequence[BatchItem]], None] | None = None,
        on_chunk_done: Callable[[], None] | None = None,
        alone: Collection[str] = (),
    ) -> str:
        """Returns ``completed`` | ``deadline`` | ``stopped`` | ``interrupted``, or
        ``model_override_failed`` (with :attr:`fatal` set) when a model setting
        changed from its default names a model that does not exist.

        *on_chunk* is called as a chunk begins, *on_chunk_done* once each of its
        papers has an outcome, unless the run stops there.

        Papers whose ids are in *alone* (their last attempt killed the run)
        come last, each in a chunk of its own: one that kills the run again
        takes no chunk neighbours, and no other paper's turn, with it. Such a
        chunk never overlaps another.
        """
        rest = [item for item in items if item.paper_id not in alone]
        chunks = [rest[i : i + self.batch_size] for i in range(0, len(rest), self.batch_size)]
        n_together = len(chunks)
        chunks += [[item] for item in items if item.paper_id in alone]
        run_overlapped: Callable[[ChunkDriver], str] | None = getattr(
            self._chew_many, "run_overlapped", None
        )
        if (
            len(chunks) > 1
            and callable(run_overlapped)
            and getattr(self._chew_many, "overlaps", False)
        ):
            try:
                return run_overlapped(
                    lambda start: self._run_overlapped(
                        chunks,
                        n_together,
                        start,
                        on_outcome=on_outcome,
                        deadline=deadline,
                        stop=stop,
                        on_chunk=on_chunk,
                        on_chunk_done=on_chunk_done,
                    )
                )
            except KeyboardInterrupt:
                # Every chunk in flight was recorded as interrupted on the way out.
                return "interrupted"
        total_chunks = len(chunks)
        for index, chunk in enumerate(chunks, start=1):
            if (reason := self._stop_reason(stop, deadline)) is not None:
                return reason
            if on_chunk is not None:
                on_chunk(index, total_chunks, chunk)
            started_at = utc_now_iso()
            t0 = self._clock()
            try:
                results = self._chew_many([item.path for item in chunk], len(chunk))
            except KeyboardInterrupt:
                self._record_interrupted(chunk, started_at, t0, on_outcome)
                return "interrupted"
            except Exception as raised:  # noqa: BLE001 — sorted below
                reason = self._record_raised(
                    chunk, raised, index, total_chunks, started_at, t0, on_outcome
                )
                if reason is not None:
                    return reason
            else:
                self._record_results(chunk, results, started_at, utc_now_iso(), t0, on_outcome)
            if on_chunk_done is not None:
                on_chunk_done()
        return "completed"

    def _stop_reason(self, stop: threading.Event | None, deadline: float | None) -> str | None:
        if stop is not None and stop.is_set():
            return "stopped"
        if deadline is not None and self._wall() >= deadline:
            return "deadline"
        return None

    async def _run_overlapped(
        self,
        chunks: Sequence[Sequence[BatchItem]],
        n_together: int,
        start: StartChunk,
        *,
        on_outcome: Callable[[BatchItem, Outcome], None],
        deadline: float | None,
        stop: threading.Event | None,
        on_chunk: Callable[[int, int, Sequence[BatchItem]], None] | None,
        on_chunk_done: Callable[[], None] | None,
    ) -> str:
        """:meth:`run`'s loop with the next chunk started at the last one's FRONT_HALF_DONE."""
        total_chunks = len(chunks)
        running: list[tuple[int, _RunningChunk]] = []
        interrupted = False

        async def settle_oldest() -> str | None:
            index, chunk = running[0]
            await asyncio.wait({chunk.task})
            running.pop(0)
            stopped = self._settle(chunk, index, total_chunks, on_outcome)
            if stopped is None and on_chunk_done is not None:
                on_chunk_done()
            return stopped

        try:
            reason = "completed"
            for index, items in enumerate(chunks, start=1):
                alone = index > n_together
                if running:
                    last = running[-1][1]
                    if alone or last.alone:
                        await asyncio.wait({last.task})
                    else:
                        await last.front_done.wait()
                    if last.task.done() and (stopped := await settle_oldest()) is not None:
                        return stopped
                if (early := self._stop_reason(stop, deadline)) is not None:
                    reason = early
                    break
                if on_chunk is not None:
                    on_chunk(index, total_chunks, items)
                started_at, t0 = utc_now_iso(), self._clock()
                task, front_done = start([item.path for item in items], len(items))
                chunk = _RunningChunk(items, alone, started_at, t0, task, front_done)
                task.add_done_callback(partial(self._mark_done, chunk))
                running.append((index, chunk))
                if len(running) > 1 and (stopped := await settle_oldest()) is not None:
                    return stopped
            while running:
                if (stopped := await settle_oldest()) is not None:
                    return stopped
            return reason
        except asyncio.CancelledError:
            # Ctrl-C: asyncio.Runner cancels this task and raises KeyboardInterrupt.
            interrupted = True
            raise
        finally:
            # A chunk still running here was started but will get no verdict of its
            # own: the run is interrupted, or stops on a model override another
            # chunk hit. Anything else that escapes leaves it, like a crash would,
            # to the next run's resume.
            for _, chunk in running:
                chunk.task.cancel()
            if running:
                await asyncio.gather(*(c.task for _, c in running), return_exceptions=True)
            for _, chunk in running:
                if interrupted:
                    self._record_interrupted(chunk.items, chunk.started_at, chunk.t0, on_outcome)
                elif self.fatal is not None:
                    self._record_stopped_by_override(chunk, on_outcome)

    def _mark_done(self, chunk: _RunningChunk, _task: asyncio.Future[list[Any]]) -> None:
        chunk.finished_at = utc_now_iso()
        chunk.t1 = self._clock()

    def _settle(
        self,
        chunk: _RunningChunk,
        index: int,
        total_chunks: int,
        on_outcome: Callable[[BatchItem, Outcome], None],
    ) -> str | None:
        """Record a finished chunk; the reason the run stops, if it does."""
        if chunk.task.cancelled():
            self._record_interrupted(chunk.items, chunk.started_at, chunk.t0, on_outcome)
            return "interrupted"
        raised = chunk.task.exception()
        if raised is None:
            self._record_results(
                chunk.items,
                chunk.task.result(),
                chunk.started_at,
                chunk.finished_at,
                chunk.t0,
                on_outcome,
                t1=chunk.t1,
            )
            return None
        if not isinstance(raised, Exception):
            raise raised
        return self._record_raised(
            chunk.items,
            raised,
            index,
            total_chunks,
            chunk.started_at,
            chunk.t0,
            on_outcome,
            finished_at=chunk.finished_at,
            t1=chunk.t1,
        )

    def _record_interrupted(
        self,
        chunk: Sequence[BatchItem],
        started_at: str,
        t0: float,
        on_outcome: Callable[[BatchItem, Outcome], None],
    ) -> None:
        elapsed = self._clock() - t0
        finished_at = utc_now_iso()
        for item in chunk:
            on_outcome(
                item,
                Outcome(
                    "failed",
                    error_code=INTERRUPTED,
                    error="interrupted by user",
                    started_at=started_at,
                    finished_at=finished_at,
                    duration_s=elapsed,
                ),
            )

    def _record_stopped_by_override(
        self, chunk: _RunningChunk, on_outcome: Callable[[BatchItem, Outcome], None]
    ) -> None:
        # Started beside the chunk whose model override failed: the run stops,
        # and these papers, like that chunk's, are not finished through any
        # fault of their own; a resumed run runs them again.
        finished_at = utc_now_iso()
        for item in chunk.items:
            on_outcome(
                item,
                Outcome(
                    "failed",
                    error_code=MODEL_OVERRIDE_FAILED,
                    error=str(self.fatal),
                    started_at=chunk.started_at,
                    finished_at=finished_at,
                    duration_s=self._clock() - chunk.t0,
                ),
            )

    def _record_raised(
        self,
        chunk: Sequence[BatchItem],
        raised: Exception,
        index: int,
        total_chunks: int,
        started_at: str,
        t0: float,
        on_outcome: Callable[[BatchItem, Outcome], None],
        *,
        finished_at: str | None = None,
        t1: float | None = None,
    ) -> str | None:
        """Record a chunk whose ``chew_many`` raised; the reason the run stops, if it does."""
        elapsed = (t1 if t1 is not None else self._clock()) - t0
        finished_at = finished_at or utc_now_iso()
        exc = find_model_override_error(raised)
        if exc is None:
            logger.error("chunk %d/%d crashed", index, total_chunks, exc_info=raised)
            code = UPSTREAM_UNAVAILABLE if is_service_outage(raised) else CHUNK_ERROR
            for item in chunk:
                on_outcome(
                    item,
                    Outcome(
                        "failed",
                        error_code=code,
                        error=f"{type(raised).__name__}: {raised}",
                        started_at=started_at,
                        finished_at=finished_at,
                        duration_s=elapsed,
                    ),
                )
            return None
        # A model the settings name does not load, or keeps raising: every
        # later paper would fail the same way, so the run stops; the chunk
        # never got a verdict, and a resumed run runs it again.
        for item in chunk:
            on_outcome(
                item,
                Outcome(
                    "failed",
                    error_code=MODEL_OVERRIDE_FAILED,
                    error=str(exc),
                    started_at=started_at,
                    finished_at=finished_at,
                    duration_s=elapsed,
                ),
            )
        self.fatal = f"Model override problem: {exc}"
        return "model_override_failed"

    def _record_results(
        self,
        chunk: Sequence[BatchItem],
        results: Sequence[Any],
        started_at: str,
        finished_at: str,
        t0: float,
        on_outcome: Callable[[BatchItem, Outcome], None],
        *,
        t1: float | None = None,
    ) -> None:
        elapsed = (t1 if t1 is not None else self._clock()) - t0
        if len(results) != len(chunk):
            raise RuntimeError(f"chew_many returned {len(results)} results for {len(chunk)} paths")
        for item, result in zip(chunk, results, strict=True):
            on_outcome(item, _local_outcome(result, started_at, finished_at, elapsed))


def _local_outcome(result: Any, started_at: str, finished_at: str, elapsed: float) -> Outcome:
    if getattr(result, "ok", False):
        export = getattr(result, "data", None)
        if export is None and isinstance(result, dict):
            export = result
        pipeline_seconds = summarize_export(export).get("total_seconds")
        return Outcome(
            "ok",
            export=export,
            started_at=started_at,
            finished_at=finished_at,
            duration_s=pipeline_seconds if pipeline_seconds is not None else elapsed,
        )
    # A service outage says nothing about the paper: record it under the code
    # the remote executor uses for the same failure, which resume re-runs.
    code = UPSTREAM_UNAVAILABLE if getattr(result, "outage", False) is True else None
    return Outcome(
        "failed",
        error_code=code or getattr(result, "error_code", None) or "processing_error",
        failed_stage=getattr(result, "failed_stage", None),
        error=getattr(result, "error", None) or "processing failed",
        started_at=started_at,
        finished_at=finished_at,
        duration_s=elapsed,
    )


# --- the run ------------------------------------------------------------------


def _print_plan(options: BatchOptions, plan: BatchPlan, ledger: Ledger) -> None:
    """The ``--dry-run`` payload, on stdout like ``bibr chew --dry-run``."""
    from rich.console import Console

    from bibr.local.cli import ui

    console = Console(soft_wrap=True)

    def kv(label: str, value: str) -> str:
        return ui.kv(label, value, width=12)

    discovery = plan.discovery
    ui.brand_header(
        console, f"bibr batch {ui.SEP} dry run", subtitle="plan preview — nothing will be processed"
    )
    ui.section(console, f"Input ({len(discovery.files)} files)")
    for path in discovery.files[:5]:
        console.print(f"  {path}", soft_wrap=True)
    if len(discovery.files) > 5:
        console.print(f"  … and {len(discovery.files) - 5} more")
    console.print(
        kv(
            "sources",
            f"{len(discovery.manifests)} manifests {ui.SEP} "
            f"{len(discovery.directories)} directories {ui.SEP} "
            f"{len(discovery.missing)} missing {ui.SEP} "
            f"{len(discovery.unsupported)} unsupported {ui.SEP} "
            f"{len(discovery.unreadable)} unreadable",
        )
    )

    ui.section(console, "Resume")
    n_lines = len(ledger.read(started=True)) if ledger.path.is_file() else 0
    console.print(kv("ledger", f"{ledger.path} ({n_lines} lines)"), soft_wrap=True)
    console.print(kv("skip ok", str(len(plan.resume.skipped_ok))))
    hint = " (use --retry-failed)" if plan.resume.skipped_failed else ""
    console.print(kv("skip failed", f"{len(plan.resume.skipped_failed)}{hint}"))
    if plan.resume.override_fallbacks:
        console.print(
            kv(
                "rerun",
                f"{len(plan.resume.override_fallbacks)} ok but fell back from an overridden "
                "model (MODEL_OVERRIDE_INFERENCE_FAILED)",
            )
        )
    if plan.resume.override_capped:
        console.print(kv("skip fell back", override_capped_text(plan.resume.override_capped)))
    detail = []
    if options.limit:
        detail.append(f"limit {options.limit}")
    if options.shuffle:
        detail.append(f"shuffled, seed {plan.seed}")
    suffix = f" ({', '.join(detail)})" if detail else ""
    console.print(kv("to run", f"{len(plan.to_run)} of {len(plan.items)}{suffix}"))
    if plan.collisions:
        console.print(kv("ids", f"{len(plan.collisions)} stem collisions disambiguated:"))
        for item in plan.collisions[:5]:
            console.print(f"    {item.path} {ui.ARROW} {item.paper_id}", soft_wrap=True)
    if options.deadline is not None:
        stamp = datetime.fromtimestamp(options.deadline, tz=UTC).isoformat(timespec="seconds")
        console.print(kv("deadline", f"{stamp} (stop submitting after)"))

    ui.section(console, "Executor")
    if options.remote is not None:
        remote = options.remote
        console.print(kv("remote", remote.serve_url))
        console.print(
            kv(
                "in-flight",
                f"{remote.concurrency} (min {remote.min_concurrency}, "
                f"max {remote.max_concurrency})",
            )
        )
        console.print(
            kv(
                "retries",
                f"{remote.retries} {ui.SEP} poll timeout {remote.poll_timeout:.0f}s "
                f"{ui.SEP} poll every {remote.poll_interval:.0f}s",
            )
        )
        form = " ".join(f"{k}={v}" for k, v in remote.form.items()) or "(none)"
        console.print(kv("form", form))
        console.print(kv("token", "set" if remote.token else "none (auth disabled?)"))
    else:
        local = options.local or LocalOptions()
        console.print(kv("local", f"batch size {local.batch_size or 'auto'}"))
        lines = list(local.summary)
        if local.downloads is not None and plan.to_run:
            lines += local.downloads([item.path for item in plan.to_run])
        for line in lines:
            console.print(f"  {line}", soft_wrap=True)

    ui.section(console, "Output")
    console.print(kv("format", f"{options.output_format} (shard size {options.shard_size})"))
    if options.output_format == "parquet":
        console.print(f"  {options.out}/{TABLES_DIRNAME}/<table>/part-*.parquet", soft_wrap=True)
    elif options.output_format == "jsonl-zst":
        console.print(f"  {options.out}/{SHARDS_DIRNAME}/part-*.jsonl.zst", soft_wrap=True)
    elif options.output_format == "bibr":
        console.print(
            f"  {options.out}/{SHARDS_DIRNAME}/part-*.bibr (profile {options.archive_profile})",
            soft_wrap=True,
        )
    else:
        console.print(f"  {options.out}/<paper_id>.json", soft_wrap=True)
    console.print(f"  {options.out}/{LEDGER_FILENAME}", soft_wrap=True)
    console.print(f"  {options.out}/{RUN_INFO_FILENAME}", soft_wrap=True)
    if options.output_format == "json":
        for item in plan.to_run[:3]:
            console.print(
                f"  {item.path.name} {ui.ARROW} {export_path(options.out, item)}", soft_wrap=True
            )
    console.print("\n[dim]Dry run — nothing was processed.[/dim]")


def _run_remote(
    executor: RemoteExecutor,
    items: Sequence[BatchItem],
    *,
    on_outcome: Callable[[BatchItem, Outcome], None],
    on_ready: Callable[[dict[str, Any]], None],
    deadline: float | None,
    stop: asyncio.Event | None,
) -> str:
    async def main() -> str:
        loop = asyncio.get_running_loop()
        stop_event = stop or asyncio.Event()
        installed = False

        def on_sigint() -> None:
            # First Ctrl-C: stop submitting, drain in-flight. A second one
            # falls back to the default handler (KeyboardInterrupt).
            stop_event.set()
            try:
                loop.remove_signal_handler(signal.SIGINT)
            except (NotImplementedError, RuntimeError, ValueError):
                pass

        try:
            loop.add_signal_handler(signal.SIGINT, on_sigint)
            installed = True
        except (NotImplementedError, RuntimeError, ValueError):
            installed = False
        try:
            return await executor.run(
                items,
                on_outcome=on_outcome,
                stop=stop_event,
                deadline=deadline,
                on_ready=on_ready,
            )
        finally:
            if installed:
                try:
                    loop.remove_signal_handler(signal.SIGINT)
                except (NotImplementedError, RuntimeError, ValueError):
                    pass

    return asyncio.run(main())


def run_batch(
    options: BatchOptions,
    *,
    console: Any = None,
    transport: Any = None,
    stop: Any = None,
) -> int:
    """Execute one ``bibr batch`` run end to end; returns the process exit code."""
    from rich.markup import escape

    from bibr.local.cli import ui
    from bibr.utils.current_paper import several_papers

    several_papers()
    if console is None:
        from rich.console import Console

        console = Console(stderr=True)

    discovery = discover_inputs(options.inputs)
    for missing in discovery.missing:
        ui.warn(console, f"not found: {missing}")
    for unsupported in discovery.unsupported:
        ui.warn(console, f"unsupported file type, skipped: {unsupported}")
    for unreadable in discovery.unreadable:
        ui.warn(console, f"unreadable manifest, skipped: {unreadable}")
    for empty in discovery.empty_dirs:
        ui.warn(console, f"no supported files in: {empty}")
    if not discovery.files:
        ui.error(
            console,
            "No input files found.",
            hint="Pass a manifest (one path per line), a directory, or files.",
        )
        return EXIT_USAGE

    def preflight_fails(plan: BatchPlan) -> bool:
        if options.local is None or options.local.preflight is None or not plan.to_run:
            return False
        problem = options.local.preflight([item.path for item in plan.to_run])
        if problem:
            ui.error(console, problem)
        return bool(problem)

    ledger = Ledger(options.out / LEDGER_FILENAME)
    journal = options.out / PENDING_FILENAME

    def plan_state():
        return (
            _file_state(ledger.path),
            _file_state(options.out / RUN_INFO_FILENAME),
            _file_state(journal),
        )

    def try_plan() -> BatchPlan | None:
        try:
            return build_plan(options, ledger, discovery=discovery)
        except (OSError, ValueError) as exc:
            ui.error(console, escape(str(exc)))
            return None

    before = plan_state()
    plan = try_plan()
    if plan is None:
        return EXIT_USAGE
    if options.dry_run:
        _print_plan(options, plan, ledger)
    # The dry run's preflight too: without it the preview exits 0 for runs
    # that fail immediately, contradicting the plan check
    # ``docs/guides/batch.md`` promises. Before the lock, so a run that
    # cannot start leaves no out dir behind.
    if preflight_fails(plan):
        return EXIT_FAILURES
    if options.dry_run:
        return EXIT_OK

    with contextlib.ExitStack() as held:
        try:
            locked = held.enter_context(out_dir_lock(options.out))
        except OutDirBusy as exc:
            ui.error(console, f"{exc}.", hint="Wait for it to finish, or pass another --out.")
            return EXIT_USAGE
        except OSError as exc:
            reason = exc.strerror or type(exc).__name__
            ui.error(
                console,
                f"Cannot write to {escape(str(options.out))}: {escape(reason)}",
                hint="Pass a folder in which you may save files as --out.",
            )
            return EXIT_USAGE
        if before != plan_state() or journal.exists():
            # A previous holder could have published without appending a verdict.
            plan = try_plan()
            if plan is None:
                return EXIT_USAGE
            if preflight_fails(plan):
                return EXIT_FAILURES
        try:
            for row in plan.recovered:
                ledger.append(row)
            if options.output_format != "json":
                journal.unlink(missing_ok=True)
                if locked:
                    remove_staging(options.out)
            return _execute(options, plan, ledger, console=console, transport=transport, stop=stop)
        except OSError as exc:
            ui.error(console, f"Batch stopped after an I/O error: {escape(str(exc))}")
            return EXIT_FAILURES


def _file_state(path: Path) -> tuple[int, int] | None:
    try:
        info = path.stat()
    except OSError:
        return None
    return info.st_size, info.st_mtime_ns


def _execute(
    options: BatchOptions,
    plan: BatchPlan,
    ledger: Ledger,
    *,
    console: Any,
    transport: Any,
    stop: Any,
) -> int:
    """The run itself, under ``<out>/.lock``: execute, ledger, report."""
    from rich.markup import escape

    from bibr.local.artifacts import atomic_write_json
    from bibr.local.cli import ui

    run_id = uuid.uuid4().hex[:12]
    started_at = utc_now_iso()
    context_holder: dict[str, LedgerContext] = {
        "context": LedgerContext(
            run_id=run_id,
            executor=options.executor,
            bibr_version=bibr_version(),
            build_sha=local_build_sha() if options.remote is None else None,
        )
    }
    info: dict[str, Any] = {
        "run_id": run_id,
        "started_at": started_at,
        "bibr_version": context_holder["context"].bibr_version,
        "build_sha": context_holder["context"].build_sha,
        "executor": options.executor,
        "output_format": options.output_format,
        "tables": options.tables and options.output_format not in ("jsonl-zst", "bibr"),
        "shard_size": options.shard_size,
        "options": dict(options.cli_options),
        "inputs": list(options.inputs),
        "out": str(options.out),
        "ledger": str(ledger.path),
        "n_inputs": len(plan.items),
        "n_planned": len(plan.to_run),
        "n_skipped_ok": len(plan.resume.skipped_ok),
        "n_skipped_failed": len(plan.resume.skipped_failed),
        "n_skipped_override_capped": len(plan.resume.override_capped),
        "shuffle_seed": plan.seed if options.shuffle else None,
        "deadline": (
            datetime.fromtimestamp(options.deadline, tz=UTC).isoformat(timespec="seconds")
            if options.deadline is not None
            else None
        ),
        "collisions": {item.paper_id: str(item.path) for item in plan.collisions},
        "settings": redacted_settings_snapshot(),
    }
    force_pass_state: dict[str, Any] | None = None
    if options.force and plan.to_run:
        prior_fp, _ = _pending_force_pass(options.out, ledger.read(started=True))
        planned_ids = [item.paper_id for item in plan.to_run]
        if prior_fp is not None and options.limit and options.limit > 0:
            # A limited --force run carries over remaining papers from an unfinished pass.
            prior_remaining = _remaining_force_ids(
                prior_fp["paper_ids"], prior_fp["run_ids"], ledger.read(started=True)
            )
            merged_ids = list(dict.fromkeys([*planned_ids, *prior_remaining]))
            merged_runs = [*prior_fp["run_ids"], run_id]
            force_pass_state = {
                "run_ids": merged_runs,
                "paper_ids": merged_ids,
                "completed": False,
            }
        else:
            force_pass_state = {
                "run_ids": [run_id],
                "paper_ids": planned_ids,
                "completed": False,
            }
        info["force_pass"] = force_pass_state
    elif plan.continuing_force_pass is not None:
        force_pass_state = {
            "run_ids": [*plan.continuing_force_pass["run_ids"], run_id],
            "paper_ids": list(plan.continuing_force_pass["paper_ids"]),
            "completed": False,
        }
        info["force_pass"] = force_pass_state
    if options.remote is not None:
        info["serve"] = {
            "url": options.remote.serve_url,
            "concurrency": [
                options.remote.concurrency,
                options.remote.min_concurrency,
                options.remote.max_concurrency,
            ],
            "form": dict(options.remote.form),
            "ready": None,
        }
    if options.remote is None:
        from bibr.config import snapshot_settings
        from bibr.utils.model_overrides import begin_run

        begin_run(snapshot_settings())
    write_run_info(options.out, info, append_history=True)

    n_ok = 0
    n_failed = 0
    # Papers the run stopped on a model override before they finished: no verdict.
    n_not_finished = 0
    # Papers an interrupt stopped (Ctrl-C, SIGTERM): no verdict, a resume runs them.
    n_interrupted = 0
    done = 0
    total = len(plan.to_run)
    # Papers of this run whose export fell back from an overridden model.
    fell_back: list[str] = []

    def show_verdict(entry: dict[str, Any]) -> None:
        nonlocal n_ok, n_failed, n_not_finished, n_interrupted, done
        paper_id = entry["paper_id"]
        error_code = entry.get("error_code")
        done += 1
        if entry["status"] == "ok":
            n_ok += 1
            refs = entry.get("n_refs")
            duration = entry.get("duration_s")
            detail = f"{duration:.1f}s" if isinstance(duration, (int, float)) else ""
            if isinstance(refs, int):
                detail += f" {ui.SEP} {refs} refs"
            if fell_back_on_override(entry):
                fell_back.append(paper_id)
                detail += f" {ui.SEP} fell back from an overridden model"
            console.print(
                f"  [green]{ui.OK}[/green] [dim]\\[{done}/{total}][/dim] {escape(paper_id)}"
                f"  [dim]{escape(detail)}[/dim]",
                soft_wrap=True,
            )
        elif error_code == MODEL_OVERRIDE_FAILED:
            # Not the paper's failure: the run stops, and the reason is printed once.
            n_not_finished += 1
            console.print(
                f"  [yellow]-[/yellow] [dim]\\[{done}/{total}][/dim] {escape(paper_id)}: "
                "not finished, the run stopped on a model override",
                soft_wrap=True,
            )
        elif error_code == INTERRUPTED:
            n_interrupted += 1
            console.print(
                f"  [yellow]-[/yellow] [dim]\\[{done}/{total}][/dim] {escape(paper_id)}: interrupted",
                soft_wrap=True,
            )
        else:
            n_failed += 1
            console.print(
                f"  [red]{ui.FAIL}[/red] [dim]\\[{done}/{total}][/dim] {escape(paper_id)}: "
                f"{escape(str(error_code or ''))} — {escape(str(entry.get('error') or ''))}",
                soft_wrap=True,
            )

    publisher: ShardPublisher | None = None
    if options.output_format == "parquet":
        from bibr.export.tables import DEFAULT_COMPRESSION_LEVEL, StreamingTablesWriter

        pq_level = (
            options.compression_level
            if options.compression_level is not None
            else DEFAULT_COMPRESSION_LEVEL
        )
        publisher = ShardPublisher(
            StreamingTablesWriter(
                options.out / TABLES_DIRNAME,
                papers_per_shard=options.shard_size,
                allow_duplicate_ids=options.force or plan.continuing_force_pass is not None,
                compression_level=pq_level,
            ),
            ledger,
            show_verdict,
        )
    elif options.output_format == "jsonl-zst":
        from bibr.export.corpus import ShardedJsonlZstWriter

        zst_level = options.compression_level if options.compression_level is not None else 3
        publisher = ShardPublisher(
            ShardedJsonlZstWriter(
                options.out / SHARDS_DIRNAME,
                shard_size=options.shard_size,
                compression_level=zst_level,
            ),
            ledger,
            show_verdict,
        )
    elif options.output_format == "bibr":
        from bibr.export.archive import (
            DEFAULT_ARCHIVE_COMPRESSION_LEVEL,
            ShardedArchiveWriter,
        )

        arch_level = (
            options.compression_level
            if options.compression_level is not None
            else DEFAULT_ARCHIVE_COMPRESSION_LEVEL
        )
        publisher = ShardPublisher(
            ShardedArchiveWriter(
                options.out / SHARDS_DIRNAME,
                shard_size=options.shard_size,
                profile=options.archive_profile,
                compression_level=arch_level,
                drop_table_html=options.drop_table_html,
            ),
            ledger,
            show_verdict,
        )

    def record(item: BatchItem, outcome: Outcome) -> None:
        context = context_holder["context"]
        if outcome.ok and outcome.export is None:
            outcome = dataclasses.replace(
                outcome,
                status="failed",
                error_code=OUTPUT_WRITE_FAILED,
                error="Executor returned success without an export",
            )
        if outcome.ok and outcome.export is not None:
            # The batch ID disambiguates inputs with the same file stem.
            export = {**outcome.export, "paper_id": item.paper_id}
            if publisher is not None:
                publisher.add(export, ledger.prepare(item, outcome, context=context))
                return
            try:
                atomic_write_json(export_path(options.out, item), export)
            except Exception as exc:  # noqa: BLE001 - a per-file failure
                logger.warning("writing the export of %s failed", item.paper_id, exc_info=True)
                outcome = dataclasses.replace(
                    outcome,
                    status="failed",
                    error_code=OUTPUT_WRITE_FAILED,
                    error=f"{type(exc).__name__}: {exc}",
                    export=None,
                )
        show_verdict(ledger.record(item, outcome, context=context))

    def publish_if_due() -> None:
        if publisher is not None:
            publisher.publish_if_due()

    capped = plan.resume.override_capped
    console.print(
        f"  [dim]{total} to run {ui.SEP} {len(plan.resume.skipped_ok)} already ok "
        f"{ui.SEP} {len(plan.resume.skipped_failed)} skipped failed {ui.SEP} "
        + (f"{len(capped)} skipped, fell back on a model override {ui.SEP} " if capped else "")
        + f"{options.executor} {ui.SEP} run {run_id}[/dim]"
    )
    if options.remote is None and (note := _other_versions(plan, ledger, bibr_version())):
        ui.warn(console, note)
    for note in _same_file_lines(plan.to_run):
        ui.warn(console, escape(note))

    reason = "completed"
    interrupted = False
    fatal: str | None = None
    output_report = None
    try:
        if total == 0:
            console.print(f"  {_nothing_to_do(plan)}", soft_wrap=True)
        elif options.remote is not None:
            executor = RemoteExecutor(options.remote, transport=transport)

            def on_ready(body: dict[str, Any]) -> None:
                build_sha = body.get("build_sha")
                context_holder["context"] = LedgerContext(
                    run_id=run_id,
                    executor="remote",
                    bibr_version=context_holder["context"].bibr_version,
                    build_sha=str(build_sha) if build_sha else None,
                )
                info["build_sha"] = context_holder["context"].build_sha
                info["serve"]["ready"] = body
                write_run_info(options.out, info, append_history=False)
                console.print(
                    f"  [dim]serve ready {ui.SEP} build {build_sha or '?'} {ui.SEP} "
                    f"in-flight {executor.gate.size}[/dim]"
                )

            def record_and_publish(item: BatchItem, outcome: Outcome) -> None:
                record(item, outcome)
                publish_if_due()

            try:
                reason = _run_remote(
                    executor,
                    plan.to_run,
                    on_outcome=record_and_publish,
                    on_ready=on_ready,
                    deadline=options.deadline,
                    stop=stop,
                )
            except KeyboardInterrupt:
                interrupted = True
                reason = "interrupted"
            except (RemoteAuthError, TimeoutError) as exc:
                fatal = str(exc)
            if executor.fatal:
                fatal = executor.fatal
            if executor.stats["submit_429"] or executor.stats["transient_retries"]:
                console.print(
                    f"  [dim]429s {executor.stats['submit_429']} {ui.SEP} "
                    f"transient retries {executor.stats['transient_retries']} {ui.SEP} "
                    f"final in-flight {executor.gate.size}[/dim]"
                )
        else:
            local = options.local or LocalOptions()
            chew_many = open_chew_many(local)
            companion_pdfs = {
                item.path: item.companion_pdf
                for item in plan.to_run
                if item.companion_pdf is not None
            }
            set_companions = getattr(chew_many, "set_companion_pdfs", None)
            if companion_pdfs and callable(set_companions):
                set_companions(companion_pdfs)
            batch_size = local.batch_size
            if batch_size <= 0:
                from bibr.local.pipeline import _auto_batch_size

                memory_mode = local.chew_options.get("memory_mode") or "balanced"
                batch_size = _auto_batch_size(memory_mode)

            def on_chunk(index: int, total_chunks: int, chunk: Sequence[BatchItem]) -> None:
                if total_chunks > 1:
                    console.print(f"\n[bold]Chunk {index}/{total_chunks}[/bold]")
                for item in chunk:
                    console.print(f"  [dim]{escape(item.path.name)}[/dim]", soft_wrap=True)
                    # On the ledger before the chunk runs: a run killed outright
                    # (out of memory, a native crash) leaves no verdict to resume by.
                    ledger.start(item, context=context_holder["context"])

            local_executor = LocalExecutor(chew_many, batch_size=batch_size)
            try:
                reason = local_executor.run(
                    plan.to_run,
                    on_outcome=record,
                    deadline=options.deadline,
                    stop=stop,
                    on_chunk=on_chunk,
                    # Not after each paper: a chunk's results arrive together,
                    # and its first one would leave the others for the next shard.
                    on_chunk_done=publish_if_due,
                    alone=plan.resume.unfinished,
                )
            finally:
                close = getattr(chew_many, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:  # noqa: BLE001 — teardown must not mask the run's result
                        logger.warning("pipeline teardown failed", exc_info=True)
            interrupted = reason == "interrupted"
            fatal = local_executor.fatal
    finally:
        if publisher is not None:
            output_report = publisher.close()

    finished_at = utc_now_iso()
    info.update(
        {
            "finished_at": finished_at,
            "reason": reason,
            "n_ok": n_ok,
            "n_failed": n_failed,
            "n_interrupted": n_interrupted,
            "fatal": fatal,
        }
    )
    if reason == MODEL_OVERRIDE_FAILED:
        info["n_not_finished"] = n_not_finished
        info["n_not_attempted"] = total - done
    if fell_back:
        # Exports written with the fallback of an overridden model; a resume runs them again.
        info["override_fallbacks"] = list(fell_back)
    if options.remote is None:
        from bibr.utils.model_overrides import run_records

        # Each overridden model of this run: loaded (with the sha256 of the files
        # read) or not, and why. Absent for a run on the shipped models, and for
        # --serve, whose models load in the server.
        if overrides := run_records():
            info["model_overrides"] = overrides
    all_entries = ledger.read(started=True)
    entries = [e for e in all_entries if e.get("status") != "started"]
    if force_pass_state is not None:
        # Keep the force pass open while capped papers remain so a subsequent
        # --retry-failed run still finds and refreshes them instead of falling
        # back to their pre-pass ok verdict.
        still_remaining, still_capped = _force_pass_partition(
            force_pass_state["paper_ids"], force_pass_state["run_ids"], all_entries
        )
        force_pass_state["completed"] = (
            reason == "completed"
            and not interrupted
            and fatal is None
            and not still_remaining
            and not still_capped
        )
        info["force_pass"] = force_pass_state
    write_run_info(options.out, info, append_history=False)
    if options.output_format == "parquet":
        from bibr.export.tables import TablesReport

        if isinstance(output_report, TablesReport) and output_report.papers:
            from bibr.local.cli.tables import report_tables

            report_tables(console, output_report)
    elif options.output_format == "jsonl-zst":
        from bibr.export.corpus import ShardedJsonlZstReport

        if isinstance(output_report, ShardedJsonlZstReport) and output_report.papers:
            n_shards = len(output_report.shards)
            ui.ok(
                console,
                f"{output_report.papers} {_papers(output_report.papers)} {ui.ARROW} "
                f"{escape(str(output_report.out_dir))}/ "
                f"({n_shards} {'shard' if n_shards == 1 else 'shards'})",
            )
    elif options.output_format == "bibr":
        from bibr.export.archive import ShardedArchiveReport

        if isinstance(output_report, ShardedArchiveReport) and output_report.papers:
            n_shards = len(output_report.shards)
            ui.ok(
                console,
                f"{output_report.papers} {_papers(output_report.papers)} {ui.ARROW} "
                f"{escape(str(output_report.out_dir))}/ "
                f"({n_shards} .bibr {'shard' if n_shards == 1 else 'shards'})",
            )
    elif options.tables:
        write_batch_tables(options.out, ledger, entries, console=console)
    report = compute_report(all_entries, run_id=run_id)
    if options.report_json:
        print(json.dumps(report, indent=2))
    else:
        if total:
            # A run with nothing to do said so above; its own table would be all zeros.
            print(render_report(report, title=f"bibr batch {ui.SEP} run {run_id} ({reason})"))
        resume_hint = (
            "re-run without --force to finish the remaining papers "
            "(--force starts over from the beginning)"
            if options.force
            else "re-run the same command to continue"
        )
        if reason == "deadline":
            console.print(f"  [dim]deadline reached — {resume_hint}[/dim]")
        elif reason in ("stopped", "interrupted"):
            left = n_interrupted + (total - done)
            console.print(
                f"  [dim]{left} {_papers(left)} interrupted or not started — {resume_hint}[/dim]"
                if left
                else f"  [dim]stopped — {resume_hint}[/dim]"
            )
        elif reason == MODEL_OVERRIDE_FAILED:
            console.print(
                f"  the run stopped on a model override: {n_not_finished} "
                f"{'paper' if n_not_finished == 1 else 'papers'} not finished and "
                f"{total - done} not attempted, none of them through a fault of its PDF; "
                f"fix or unset the setting below and {resume_hint}",
                soft_wrap=True,
            )
        if fell_back:
            for line in _fell_back_lines(fell_back, ledger.fallbacks_in_a_row(entries)):
                console.print(f"  {line}", markup=False, soft_wrap=True)
        if capped:
            console.print(f"  {override_capped_text(capped)}", markup=False, soft_wrap=True)
        if total and plan.resume.skipped_failed:
            skipped_names = [item.paper_id for item in plan.resume.skipped_failed]
            n_skipped = len(skipped_names)
            console.print(
                f"  {n_skipped} failed {_papers(n_skipped)} skipped: {name_papers(skipped_names)} "
                "(--retry-failed runs them again)",
                markup=False,
                soft_wrap=True,
            )
        if older := _failed_before(plan, all_entries):
            others = "1 other paper" if len(older) == 1 else f"{len(older)} other papers"
            command = ui.command("bibr", "batch", "report", str(options.out))
            console.print(
                f"  {others} in this folder failed in an earlier run: {name_papers(older)}. "
                f"The reasons: {command}",
                markup=False,
                soft_wrap=True,
            )

    if fatal:
        ui.error(console, escape(fatal))
        return EXIT_USAGE
    if interrupted or reason == "stopped":
        return EXIT_INTERRUPTED
    if total == 0 and capped:
        # Nothing ran, and the papers left are waiting on a model that failed them.
        return EXIT_FAILURES
    return EXIT_FAILURES if n_failed else EXIT_OK


def _papers(n: int) -> str:
    return "paper" if n == 1 else "papers"


def _failed_before(plan: BatchPlan, entries: Sequence[Mapping[str, Any]]) -> list[str]:
    """The failed papers of the folder that are not among the inputs of this run."""
    asked = {item.paper_id for item in plan.items}
    failures = compute_report(entries)["failures"]["papers"]
    return [name for names in failures.values() for name in names if name not in asked]


def _other_versions(plan: BatchPlan, ledger: Ledger, current: str) -> str | None:
    """What a resumed run says when another version of bibr read the papers it skips."""
    latest = ledger.latest()
    by_version = Counter(
        str(version)
        for item in plan.resume.skipped_ok
        if (version := latest.get(item.paper_id, {}).get("bibr_version")) and version != current
    )
    if not by_version:
        return None
    n = sum(by_version.values())
    return (
        f"{n} of the finished papers {'was' if n == 1 else 'were'} read by bibr "
        f"{', '.join(sorted(by_version))}, and this is {current}. "
        "--force reads every paper again."
    )


def _same_file_lines(items: Sequence[BatchItem]) -> list[str]:
    """One line for each file that this run reads more than once, under several names."""
    by_size: dict[int, list[BatchItem]] = {}
    for item in items:
        with contextlib.suppress(OSError):
            by_size.setdefault(item.path.stat().st_size, []).append(item)
    by_content: dict[str, list[str]] = {}
    for same_size in by_size.values():
        # Only files of one length can be the same file, so few are read here.
        for item in same_size if len(same_size) > 1 else ():
            if sha := item.sha256 or sha256_if_readable(item.path):
                by_content.setdefault(sha, []).append(item.path.name)
    count = {2: "twice"}
    return [
        f"the same file under {len(names)} names, read "
        f"{count.get(len(names), f'{len(names)} times')}: {_names(names)}"
        for names in by_content.values()
        if len(names) > 1
    ]


def _nothing_to_do(plan: BatchPlan) -> str:
    """What a run with no paper to process prints in place of an empty table."""
    ok = len(plan.resume.skipped_ok)
    failed = len(plan.resume.skipped_failed)
    capped = len(plan.resume.override_capped)
    parts = [f"{ok} {_papers(ok)} already ok in the ledger"]
    if failed:
        names = name_papers([item.paper_id for item in plan.resume.skipped_failed])
        parts.append(
            f"{failed} failed {_papers(failed)} skipped ({names}; --retry-failed runs them again)"
        )
    if capped:
        parts.append(f"{capped} skipped after falling back on a model override")
    return "nothing to do: " + "; ".join(parts)


def _names(paper_ids: Sequence[str]) -> str:
    return ", ".join(paper_ids[:10]) + (" …" if len(paper_ids) > 10 else "")


def override_capped_text(items: Sequence[BatchItem]) -> str:
    """The line for papers a resume skips because they fell back on an override too often."""
    n = len(items)
    return (
        f"{n} {'paper' if n == 1 else 'papers'} fell back on a model override "
        f"{MAX_UNSETTLED_FAILURES} times in a row and {'is' if n == 1 else 'are'} skipped: "
        f"{_names([item.paper_id for item in items])}; rerun with --retry-failed after fixing "
        "the model"
    )


def _fell_back_lines(fell_back: Sequence[str], in_a_row: Mapping[str, int]) -> list[str]:
    """What happens next to this run's papers that fell back, grouped by the reruns left."""
    by_left: dict[int, list[str]] = {}
    for pid in fell_back:
        left = max(MAX_UNSETTLED_FAILURES - in_a_row.get(pid, 1), 0)
        by_left.setdefault(left, []).append(pid)
    lines = []
    for left in sorted(by_left, reverse=True):
        pids = by_left[left]
        n = len(pids)
        head = (
            f"{n} {'paper' if n == 1 else 'papers'} fell back from an overridden model "
            f"(MODEL_OVERRIDE_INFERENCE_FAILED): {_names(pids)}; "
            f"{'its export does' if n == 1 else 'their exports do'} not hold the candidate's "
            "answer"
        )
        if left:
            lines.append(
                f"{head}, and a re-run of the same command processes "
                f"{'it' if n == 1 else 'them'} again ({left} "
                f"{'re-run' if left == 1 else 're-runs'} left before "
                f"{'it waits' if n == 1 else 'they wait'} for --retry-failed)"
            )
        else:
            lines.append(
                f"{head}; {'it' if n == 1 else 'they'} fell back on a model override "
                f"{MAX_UNSETTLED_FAILURES} times in a row, so a re-run of the same command "
                "skips them: rerun with --retry-failed after fixing the model"
            )
    if lines:
        lines[-1] += " (run_info.json override_fallbacks lists them all)"
    return lines
