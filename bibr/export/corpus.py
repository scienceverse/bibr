"""High-throughput corpus archive formats: sharded JSONL+Zstd and nested Parquet.

These complement the relational multi-table Parquet layout in
:mod:`bibr.export.tables`:

- :class:`ShardedJsonlZstWriter` / :func:`iter_jsonl_zst`: lossless compact
  NDJSON compressed with Zstandard (level 3 by default) in ``part-NNNNN.jsonl.zst``
  shards (~10× smaller than pretty-printed JSON, one atomic fsync per shard,
  zero extra dependencies via ``pyarrow``).
- :func:`write_nested_parquet` / :func:`read_nested_parquet`: single-file
  Zstd-compressed nested Parquet where each row is one complete paper (typed
  Arrow structs/lists for all content tables plus lossless ``extraction_json``),
  ideal for ``bibr serve`` single-paper and bulk Parquet responses.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from bibr.utils.compression import is_zstd, zstd_compress, zstd_decompress
from bibr.utils.json_fast import dumps_bytes

__all__ = [
    "ShardedJsonlZstReport",
    "ShardedJsonlZstWriter",
    "iter_jsonl_zst",
    "jsonl_files",
    "read_nested_parquet",
    "write_nested_parquet",
]

_SHARD_RE = re.compile(r"^part-(\d+)\.jsonl\.zst$")
_JSONL_PART_RE = re.compile(r"^part-(\d+)\.jsonl(?:\.zst)?$")


@dataclass(frozen=True)
class ShardedJsonlZstReport:
    """Summary returned by :meth:`ShardedJsonlZstWriter.close`."""

    out_dir: Path
    shards: tuple[Path, ...]
    papers: int


def _next_shard_index(out_dir: Path) -> int:
    if not out_dir.is_dir():
        return 1
    highest = 0
    for entry in out_dir.iterdir():
        m = _SHARD_RE.match(entry.name)
        if m:
            highest = max(highest, int(m.group(1)))
    return highest + 1


class PublishedFileSyncError(OSError):
    """The rename succeeded but the directory sync did not."""


def _atomic_write_bytes(path: Path, data: bytes, *, fsync: bool = True) -> None:
    from bibr.local.artifacts import _fsync_directory

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".bibr-{uuid.uuid4().hex[:12]}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(tmp, flags, 0o666)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            if fsync:
                os.fsync(handle.fileno())
        os.replace(tmp, path)
        if fsync:
            try:
                _fsync_directory(path.parent)
            except OSError as exc:
                raise PublishedFileSyncError(
                    f"Published {path} but directory sync failed: {exc}"
                ) from exc
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


class ShardedJsonlZstWriter:
    """Stream paper export dicts into Zstandard-compressed ``part-NNNNN.jsonl.zst`` shards.

    Resuming into a directory that already holds shards automatically continues
    at the next shard number without overwriting earlier shards. Each shard is
    written atomically with a single fsync instead of two fsyncs per paper.
    """

    def __init__(
        self,
        out_dir: str | Path,
        *,
        shard_size: int = 1000,
        compression_level: int = 3,
        fsync: bool = True,
    ) -> None:
        if shard_size < 1:
            raise ValueError(f"shard_size must be >= 1, got {shard_size}")
        self.out_dir = Path(out_dir)
        self.shard_size = shard_size
        self.compression_level = compression_level
        self.fsync = fsync
        self._shard_index = _next_shard_index(self.out_dir)
        self._buffer: list[bytes] = []
        self._shards: list[Path] = []
        self._papers = 0
        self._closed = False

    def __enter__(self) -> ShardedJsonlZstWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def papers(self) -> int:
        return self._papers

    @property
    def shard_index(self) -> int:
        """Number of the part currently being assembled."""
        return self._shard_index

    @property
    def pending_count(self) -> int:
        return len(self._buffer)

    @property
    def shards(self) -> tuple[Path, ...]:
        return tuple(self._shards)

    @property
    def last_shard(self) -> Path:
        """Most recently published shard. Requires at least one successful flush."""
        return self._shards[-1]

    def add(self, payload: Mapping[str, Any]) -> Path | None:
        """Append one export dict (or pre-encoded compact JSON bytes); returns shard path if flushed."""
        if self._closed:
            raise RuntimeError("ShardedJsonlZstWriter is closed")
        line = (
            dumps_bytes(payload) if not isinstance(payload, (bytes, bytearray)) else bytes(payload)
        )
        self._buffer.append(line + b"\n")
        self._papers += 1
        if len(self._buffer) >= self.shard_size:
            return self.flush()
        return None

    def flush(self) -> Path | None:
        """Write buffered records as one atomic ``part-NNNNN.jsonl.zst`` shard."""
        if not self._buffer:
            return None
        count = len(self._buffer)
        shard_path = self.out_dir / f"part-{self._shard_index:05d}.jsonl.zst"
        self._shard_index += 1
        try:
            raw = b"".join(self._buffer)
            self._buffer.clear()
            compressed = zstd_compress(raw, level=self.compression_level)
            _atomic_write_bytes(shard_path, compressed, fsync=self.fsync)
        except BaseException:
            self._buffer.clear()
            self._papers -= count
            raise
        self._shards.append(shard_path)
        return shard_path

    def close(self) -> ShardedJsonlZstReport:
        """Flush any remaining buffered papers and return a summary report."""
        if not self._closed:
            self.flush()
            self._closed = True
        return ShardedJsonlZstReport(
            out_dir=self.out_dir,
            shards=tuple(self._shards),
            papers=self._papers,
        )


def _iter_jsonl_file(path: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    raw = path.read_bytes()
    if is_zstd(raw) or path.suffix == ".zst":
        raw = zstd_decompress(raw)
    for lineno, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        payload = json.loads(stripped)
        if not isinstance(payload, dict):
            raise ValueError(f"{path}:{lineno}: expected JSON object, got {type(payload).__name__}")
        yield f"{path}:{lineno}", payload


def jsonl_files(directory: Path) -> list[Path]:
    """Order numbered parts numerically even after the five-digit padding runs out."""

    def order(path: Path) -> tuple[str, int, str]:
        match = _JSONL_PART_RE.fullmatch(path.name)
        return ("part-", int(match[1]), path.name) if match else (path.name, 0, path.name)

    return sorted(
        (
            p
            for p in directory.iterdir()
            if p.name.endswith((".jsonl.zst", ".jsonl"))
            and not p.name.startswith(".")
            and p.is_file()
        ),
        key=order,
    )


_BATCH_LOG_JSONL = frozenset({"outcomes.jsonl", "runs.jsonl"})


def iter_jsonl_zst(path_or_dir: str | Path) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield ``(label, payload)`` from a ``.jsonl.zst`` / ``.jsonl`` file or shard directory."""
    target = Path(path_or_dir)
    if target.is_dir():
        for file_path in jsonl_files(target):
            if file_path.name in _BATCH_LOG_JSONL:
                continue
            yield from _iter_jsonl_file(file_path)
        return
    yield from _iter_jsonl_file(target)


def iter_latest_jsonl_zst(path_or_dir: str | Path) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield ``(label, payload)`` in numeric shard order, keeping the latest row per ``paper_id``.

    Non-export rows lacking a non-empty string ``paper_id`` are passed through
    so downstream readers can skip or diagnose them normally. Matches the
    latest-version-wins policy of :func:`iter_papers_from_tables` and
    ``bibr export-json``.
    """
    latest: dict[str, tuple[str, dict[str, Any]]] = {}
    passthrough: list[tuple[str, dict[str, Any]]] = []
    for label, payload in iter_jsonl_zst(path_or_dir):
        pid = payload.get("paper_id")
        if isinstance(pid, str) and pid:
            latest[pid] = (label, payload)
        else:
            passthrough.append((label, payload))
    yield from passthrough
    yield from latest.values()


# ── Single-file nested Parquet (one row per paper) ──────────────────────

_NESTED_TABLE_KEYS: tuple[str, ...] = (
    "author",
    "affiliation",
    "funding",
    "text",
    "section",
    "url",
    "bib",
    "bib_author",
    "xref",
    "figure",
    "table",
    "footnote",
    "supplement",
    "subject",
    "contributor",
    "review",
    "review_text",
    "equation",
    "stat",
    "metadata_match",
    "affiliation_match",
    "funding_match",
    "bib_match",
)


def _nested_paper_schema():
    """Arrow schema for a single-file nested Parquet paper table (v13.0)."""
    import pyarrow as pa

    from bibr.export import models as m
    from bibr.export.tables import _column

    fields: list[tuple[str, Any, Any]] = [
        ("paper_id", pa.string(), lambda v: str(v)),
        ("schema_version", pa.string(), lambda v: str(v)),
    ]
    src_type, src_conv = _column(m.SourceExport)
    meta_type, meta_conv = _column(m.MetadataExport)
    fields.append(("source", src_type, src_conv))
    fields.append(("metadata", meta_type, meta_conv))

    model_by_key = {
        "author": m.AuthorExport,
        "affiliation": m.AffiliationExport,
        "funding": m.FundingExport,
        "text": m.TextExport,
        "section": m.SectionExport,
        "url": m.UrlExport,
        "bib": m.BibExport,
        "bib_author": m.BibAuthorExport,
        "xref": m.XrefExport,
        "figure": m.FigureExport,
        "table": m.TableExport,
        "footnote": m.FootnoteExport,
        "supplement": m.SupplementExport,
        "subject": m.SubjectExport,
        "contributor": m.ContributorExport,
        "review": m.ReviewExport,
        "review_text": m.ReviewTextExport,
        "equation": m.EquationExport,
        "stat": m.StatExport,
        "metadata_match": m.MetadataMatchExport,
        "affiliation_match": m.AffiliationMatchExport,
        "funding_match": m.FundingMatchExport,
        "bib_match": m.BibMatchExport,
    }
    for key in _NESTED_TABLE_KEYS:
        list_type, list_conv = _column(list[model_by_key[key]])  # type: ignore[valid-type]
        fields.append((key, list_type, list_conv))

    fields.append(
        (
            "extraction_json",
            pa.string(),
            lambda v: None if v is None else dumps_bytes(v).decode("utf-8"),
        )
    )
    fields.append(
        (
            "extra_json",
            pa.string(),
            lambda v: None if v is None else dumps_bytes(v).decode("utf-8"),
        )
    )
    schema = pa.schema(
        [
            pa.field(name, dtype, nullable=name not in ("paper_id", "schema_version"))
            for name, dtype, _ in fields
        ]
    )
    return schema, [(name, conv) for name, _, conv in fields]


def write_nested_parquet(
    payloads: Iterable[Mapping[str, Any]],
    destination: str | Path | BinaryIO,
    *,
    compression_level: int = 3,
) -> int:
    """Write *payloads* to one Zstd-compressed nested Parquet file (one row per paper).

    Returns the number of papers written. *destination* may be a filesystem path
    or a writable binary file-like object (e.g. ``io.BytesIO`` for HTTP responses).
    Preserves forward-compatible 13.x unknown keys via ``extra_json``.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    from bibr.export.tables import _collect_paper_extras

    schema, converters = _nested_paper_schema()
    cols: dict[str, list[Any]] = {name: [] for name, _ in converters}
    count = 0
    for payload in payloads:
        count += 1
        for name, conv in converters:
            if name == "extraction_json":
                raw_val: Any = payload.get("extraction")
            elif name == "extra_json":
                raw_val = _collect_paper_extras(payload, include_extraction=False)
            else:
                raw_val = payload.get(name)
                if name in _NESTED_TABLE_KEYS and raw_val is None:
                    raw_val = []
            cols[name].append(conv(raw_val))

    table = pa.Table.from_pydict(cols, schema=schema)
    pq.write_table(
        table,
        destination,
        compression="zstd",
        compression_level=compression_level,
    )
    return count


def read_nested_parquet(source: str | Path | BinaryIO) -> list[dict[str, Any]]:
    """Read a nested Parquet file written by :func:`write_nested_parquet` back into v13 dicts."""
    import pyarrow.parquet as pq

    from bibr.export.tables import TABLES, _apply_paper_extras, _strip_omitted_row

    table = pq.read_table(source)
    out: list[dict[str, Any]] = []
    for row in table.to_pylist():
        extraction_raw = row.pop("extraction_json", None)
        extra_raw = row.pop("extra_json", None)
        row["extraction"] = json.loads(extraction_raw) if isinstance(extraction_raw, str) else None
        for key in _NESTED_TABLE_KEYS:
            items = row.get(key)
            if items is None:
                row[key] = []
            elif key in TABLES:
                _, model = TABLES[key]
                row[key] = [_strip_omitted_row(item, model) for item in items]
        if isinstance(extra_raw, str):
            _apply_paper_extras(row, json.loads(extra_raw))
        out.append(row)
    return out
