"""Unified ``.bibr`` v1 archival container for single papers and corpora (2+ papers).

A ``.bibr`` archive is a deterministic, uncompressed (``ZIP_STORED``) ZIP
container combining standard building blocks (ZIP + RFC-8878 Zstandard via
PyArrow + compact UTF-8 JSON + raw binary figure blobs) with zero extra runtime
dependencies::

    mimetype                  # uncompressed first member ("application/vnd.bibr.archive+zip")
    papers/00000.jsonl.zst    # Zstd-19 block of up to 64 papers / 4 MiB raw (1 paper per line)
    figures/<sha256>.<ext>    # content-addressed original binary figure bytes (stored raw)
    index.jsonl.zst           # Zstd-compressed paper index (O(1) lookup by paper_id)
    manifest.json             # format/codec versions, profile, block digests and statistics

Design properties
-----------------
- **Unified for 1 or N papers**: a single paper has ~600 bytes of container
  overhead (vs. ~80-115 KB for Parquet); multi-paper archives automatically
  share Zstd's 8 MiB compression window across up to 64 papers per block while
  preserving bounded O(1) random-access reads of individual papers.
- **100% lossless by default** (``profile="full"``): exact canonical JSON
  round-trip verified on encode and authenticated on decode via per-paper
  ``export_sha256`` and per-block SHA-256 digests, preserving all 13.x unknown
  extension fields.
- **Portable core profile** (``profile="core"``): projects ``extraction`` to
  the CC0 ``CoreExtractionExport`` contract while keeping all paper content and
  external matches lossless.
- **Bounded memory**: :class:`ArchiveWriter` streams blocks and deduplicated
  figure blobs directly into the archive file; readers enforce explicit byte
  caps on every ZIP member and Zstd frame.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import uuid
import zipfile
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from bibr.export.archive_codec import (
    _MAX_TABLE_CELLS,
    CODEC_VERSION,
    ArchiveProfile,
    canonical_json_bytes,
    compute_content_sha256,
    compute_export_sha256,
    decode_paper,
    encode_paper,
    project_paper,
)
from bibr.utils.compression import zstd_compress
from bibr.utils.json_fast import dumps_bytes

logger = logging.getLogger(__name__)

__all__ = [
    "ARCHIVE_EXTENSION",
    "ARCHIVE_FORMAT_VERSION",
    "ARCHIVE_MIMETYPE",
    "DEFAULT_ARCHIVE_COMPRESSION_LEVEL",
    "ArchiveError",
    "ArchiveIndexEntry",
    "ArchiveInspection",
    "ArchiveIntegrityError",
    "ArchiveReport",
    "ArchiveWriter",
    "ShardedArchiveReport",
    "ShardedArchiveWriter",
    "archive_files",
    "inspect_archive",
    "is_bibr_archive",
    "iter_archive",
    "list_paper_ids_from_archive",
    "read_archive",
    "write_archive",
    "write_archive_bytes",
]

ARCHIVE_EXTENSION = ".bibr"
ARCHIVE_MIMETYPE = "application/vnd.bibr.archive+zip"
ARCHIVE_FORMAT_VERSION = 1
DEFAULT_ARCHIVE_COMPRESSION_LEVEL = 19
DEFAULT_BLOCK_PAPERS = 64
DEFAULT_BLOCK_MAX_RAW_BYTES = (
    4 * 1024 * 1024
)  # 4 MiB raw -> comfortably inside Zstd-19 8 MiB window

# Fixed deterministic ZIP entry metadata (EPUB/ODF convention).
_FIXED_ZIP_DATE = (2026, 1, 1, 0, 0, 0)

# Hard decompression caps against hostile / corrupt archives.
_MAX_MANIFEST_BYTES = 16 * 1024 * 1024
_MAX_INDEX_RAW_BYTES = 256 * 1024 * 1024
_MAX_BLOCK_RAW_BYTES = 256 * 1024 * 1024
_MAX_FIGURE_BYTES = 128 * 1024 * 1024
_DECOMPRESS_CHUNK = 1 << 20  # 1 MiB

_SHARD_RE = re.compile(r"^part-(\d+)\.bibr$")
_ZIP_LOCAL_MAGIC = b"PK\x03\x04"
_SAFE_MEMBER_RE = re.compile(r"^[a-zA-Z0-9._/-]+$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _require_sha256_hex(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _SHA256_HEX_RE.fullmatch(value):
        raise ArchiveIntegrityError(
            f"Archive is missing or has malformed SHA-256 digest for {label}"
        )
    return value


class ArchiveError(ValueError):
    """Raised when a ``.bibr`` archive is malformed, unsupported or unreadable."""


class ArchiveIntegrityError(ArchiveError):
    """Raised when an archive fails a cryptographic digest or size check."""


@dataclass(frozen=True)
class ArchiveIndexEntry:
    """One paper entry in ``index.jsonl.zst``."""

    paper_id: str
    schema_version: str
    doi: str | None
    title: str | None
    source_sha256: str | None
    export_sha256: str
    content_sha256: str
    block: int
    line: int
    raw_json_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "schema_version": self.schema_version,
            "doi": self.doi,
            "title": self.title,
            "source_sha256": self.source_sha256,
            "export_sha256": self.export_sha256,
            "content_sha256": self.content_sha256,
            "block": self.block,
            "line": self.line,
            "raw_json_bytes": self.raw_json_bytes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArchiveIndexEntry:
        try:
            return cls(
                paper_id=str(data["paper_id"]),
                schema_version=str(data["schema_version"]),
                doi=data.get("doi"),
                title=data.get("title"),
                source_sha256=data.get("source_sha256"),
                export_sha256=str(data["export_sha256"]),
                content_sha256=str(data["content_sha256"]),
                block=int(data["block"]),
                line=int(data["line"]),
                raw_json_bytes=int(data.get("raw_json_bytes") or 0),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ArchiveError(f"Malformed archive index entry: {exc}") from exc


@dataclass(frozen=True)
class ArchiveReport:
    """Summary returned when writing a single ``.bibr`` archive file."""

    path: Path
    papers: int
    blocks: int
    figures: int
    raw_json_bytes: int
    archive_bytes: int
    profile: ArchiveProfile
    compression_level: int
    skipped: tuple[tuple[str, str], ...] = ()

    @property
    def compression_ratio(self) -> float:
        """Compact JSON bytes divided by archive bytes on disk (higher is better)."""
        return (self.raw_json_bytes / self.archive_bytes) if self.archive_bytes > 0 else 0.0


@dataclass(frozen=True)
class ShardedArchiveReport:
    """Summary returned by :meth:`ShardedArchiveWriter.close`."""

    out_dir: Path
    shards: tuple[Path, ...]
    papers: int


@dataclass(frozen=True)
class ArchiveInspection:
    """Fast manifest + index summary of a ``.bibr`` file (no paper blocks decompressed)."""

    path: Path
    format_version: int
    codec_version: int
    profile: str
    compression_level: int
    transforms: tuple[str, ...]
    writer_version: str
    papers: int
    blocks: int
    figures: int
    archive_bytes: int
    raw_json_bytes: int
    figure_bytes: int
    entries: tuple[ArchiveIndexEntry, ...]

    @property
    def compression_ratio(self) -> float:
        return (self.raw_json_bytes / self.archive_bytes) if self.archive_bytes > 0 else 0.0


def _bibr_version() -> str:
    try:
        from importlib.metadata import version

        return version("bibr")
    except Exception:
        return "0.0.0-dev"


def _make_zipinfo(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(filename=name, date_time=_FIXED_ZIP_DATE)
    info.compress_type = zipfile.ZIP_STORED
    info.create_system = 3  # Unix
    info.external_attr = 0o644 << 16
    return info


def _validate_member_name(name: str) -> None:
    if (
        not name
        or name.startswith("/")
        or ".." in name.split("/")
        or "\\" in name
        or not _SAFE_MEMBER_RE.fullmatch(name)
    ):
        raise ArchiveError(f"Unsafe archive member name: {name!r}")


def _read_stored_member(zf: zipfile.ZipFile, name: str, *, max_bytes: int) -> bytes:
    """Read a ``ZIP_STORED`` member with strict method and byte-cap enforcement."""
    _validate_member_name(name)
    try:
        info = zf.getinfo(name)
    except KeyError:
        raise ArchiveError(f"Archive is missing required member {name!r}") from None
    if info.compress_type != zipfile.ZIP_STORED:
        raise ArchiveError(
            f"Archive member {name!r} uses unsupported ZIP compression method {info.compress_type}"
        )
    if info.file_size > max_bytes:
        raise ArchiveError(f"Archive member {name!r} exceeds size cap ({max_bytes} bytes)")
    with zf.open(info, "r") as handle:
        data = handle.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ArchiveError(f"Archive member {name!r} exceeded {max_bytes} bytes while reading")
    return data


def _zstd_decompress_capped(
    data: bytes,
    *,
    max_bytes: int,
    expected_raw_bytes: int | None = None,
    expected_raw_sha256: str | None = None,
    label: str = "frame",
) -> bytes:
    """Incrementally decompress a Zstd frame with strict output-size and digest bounds."""
    import pyarrow as pa

    if expected_raw_bytes is not None and (
        type(expected_raw_bytes) is not int
        or expected_raw_bytes < 0
        or expected_raw_bytes > max_bytes
    ):
        raise ArchiveIntegrityError(
            f"Archive {label} declares invalid raw_bytes: {expected_raw_bytes!r}"
        )
    limit = max_bytes if expected_raw_bytes is None else min(max_bytes, expected_raw_bytes)
    chunks: list[bytes] = []
    total = 0
    try:
        with pa.CompressedInputStream(pa.BufferReader(data), "zstd") as stream:
            while True:
                chunk = stream.read(_DECOMPRESS_CHUNK)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise ArchiveIntegrityError(
                        f"Archive {label} exceeded decompressed size limit ({limit} bytes)"
                    )
                chunks.append(chunk)
    except ArchiveIntegrityError:
        raise
    except Exception as exc:
        raise ArchiveIntegrityError(f"Failed to decompress archive {label}: {exc}") from exc

    raw = b"".join(chunks)
    if expected_raw_bytes is not None and len(raw) != expected_raw_bytes:
        raise ArchiveIntegrityError(
            f"Archive {label} size mismatch: expected {expected_raw_bytes} B, got {len(raw)} B"
        )
    if expected_raw_sha256 is not None:
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected_raw_sha256:
            raise ArchiveIntegrityError(
                f"Archive {label} SHA-256 mismatch: expected {expected_raw_sha256}, got {actual}"
            )
    return raw


def is_bibr_archive(source: str | Path | bytes | bytearray | memoryview) -> bool:
    """Return True if *source* (file path or raw bytes) is a valid ``.bibr`` archive container."""
    try:
        if isinstance(source, (bytes, bytearray, memoryview)):
            raw = bytes(source)
            if len(raw) < 30 or raw[:4] != _ZIP_LOCAL_MAGIC:
                return False
            stream: Any = io.BytesIO(raw)
        else:
            path = Path(source)
            if not path.is_file():
                return False
            with path.open("rb") as fh:
                if fh.read(4) != _ZIP_LOCAL_MAGIC:
                    return False
            stream = path
        with zipfile.ZipFile(stream, "r") as zf:
            infos = zf.infolist()
            if not infos or infos[0].filename != "mimetype":
                return False
            if infos[0].compress_type != zipfile.ZIP_STORED or infos[0].file_size > 256:
                return False
            mime = zf.read(infos[0]).decode("ascii", errors="strict").strip()
            return mime == ARCHIVE_MIMETYPE
    except (OSError, zipfile.BadZipFile, UnicodeDecodeError):
        return False


def archive_files(directory: Path) -> list[Path]:
    """Order numbered ``part-NNNNN.bibr`` files numerically, then any other ``*.bibr`` files.

    The checkpoint that ``bibr chew -o x.bibr`` keeps beside its result is left out:
    ``x.core.bibr`` is the same paper before enrichment.
    """
    from bibr.local.artifacts import chew_export_of

    def order(path: Path) -> tuple[str, int, str]:
        match = _SHARD_RE.fullmatch(path.name)
        return ("part-", int(match[1]), path.name) if match else (path.name, 0, path.name)

    return sorted(
        (
            p
            for p in directory.iterdir()
            if p.suffix.lower() == ARCHIVE_EXTENSION
            and not p.name.startswith(".")
            and p.is_file()
            and chew_export_of(p) is None
        ),
        key=order,
    )


def _next_shard_index(out_dir: Path) -> int:
    if not out_dir.is_dir():
        return 1
    highest = 0
    for entry in out_dir.iterdir():
        match = _SHARD_RE.fullmatch(entry.name)
        if match:
            highest = max(highest, int(match.group(1)))
    return highest + 1


def _validate_archive_payload(payload: Any) -> str | None:
    """Minimum export check for archiving (accepts any schema major with paper_id)."""
    if not isinstance(payload, Mapping):
        return "not a JSON object"
    if not isinstance(payload.get("schema_version"), str) or not payload["schema_version"]:
        return "not a bibr export (no root schema_version)"
    if not isinstance(payload.get("paper_id"), str) or not payload["paper_id"]:
        return "not a bibr export (no paper_id)"
    return None


@dataclass(frozen=True)
class _EncodedPaper:
    """One paper ready to be written. The index entry gets its place in ``_append``."""

    line: bytes
    blobs: dict[str, bytes]
    entry: ArchiveIndexEntry


def _encode_export(
    payload: Mapping[str, Any], *, profile: ArchiveProfile, drop_table_html: bool
) -> _EncodedPaper:
    """Do everything that can fail for one paper alone, before anything of it is written."""
    projected = project_paper(payload, profile=profile, drop_table_html=drop_table_html)
    raw_json_bytes = len(dumps_bytes(projected))
    blobs: dict[str, bytes] = {}
    line = dumps_bytes(encode_paper(projected, blobs=blobs, verify_roundtrip=True)) + b"\n"
    if len(line) > _MAX_BLOCK_RAW_BYTES:
        raise ArchiveError(
            f"Encoded paper exceeds maximum block size ({_MAX_BLOCK_RAW_BYTES} bytes)"
        )
    for blob_name, raw_bytes in blobs.items():
        if len(raw_bytes) > _MAX_FIGURE_BYTES:
            raise ArchiveError(
                f"Figure blob {blob_name!r} exceeds maximum size ({_MAX_FIGURE_BYTES} bytes)"
            )

    raw_meta = projected.get("metadata")
    meta: Mapping[str, Any] = raw_meta if isinstance(raw_meta, Mapping) else {}
    raw_src = projected.get("source")
    src: Mapping[str, Any] = raw_src if isinstance(raw_src, Mapping) else {}
    entry = ArchiveIndexEntry(
        paper_id=str(projected["paper_id"]),
        schema_version=str(projected["schema_version"]),
        doi=meta.get("doi") if isinstance(meta.get("doi"), str) else None,
        title=meta.get("title") if isinstance(meta.get("title"), str) else None,
        source_sha256=src.get("sha256") if isinstance(src.get("sha256"), str) else None,
        export_sha256=compute_export_sha256(projected),
        content_sha256=compute_content_sha256(projected),
        block=0,
        line=0,
        raw_json_bytes=raw_json_bytes,
    )
    return _EncodedPaper(line=line, blobs=blobs, entry=entry)


class ArchiveWriter:
    """Stream 1 or N paper export dicts into a single atomic ``.bibr`` archive.

    Papers are grouped into Zstd-compressed blocks of up to ``block_papers``
    (default 64) or ``block_max_raw_bytes`` (default 4 MiB uncompressed),
    giving Zstd cross-paper compression while keeping random-access reads of
    single papers bounded. Binary figure images are content-addressed by
    SHA-256 and streamed directly into the container once per unique blob.
    """

    def __init__(
        self,
        out_path: str | Path | None,
        *,
        profile: ArchiveProfile = "full",
        compression_level: int = DEFAULT_ARCHIVE_COMPRESSION_LEVEL,
        drop_table_html: bool = False,
        block_papers: int = DEFAULT_BLOCK_PAPERS,
        block_max_raw_bytes: int = DEFAULT_BLOCK_MAX_RAW_BYTES,
        allow_duplicate_ids: bool = False,
        fsync: bool = True,
        _stream: io.BytesIO | None = None,
    ) -> None:
        if profile not in ("full", "core"):
            raise ValueError(f"Unsupported archive profile {profile!r}; choose 'full' or 'core'")
        if not 1 <= compression_level <= 22:
            raise ValueError(f"compression_level must be in 1..22, got {compression_level}")
        if block_papers < 1:
            raise ValueError(f"block_papers must be >= 1, got {block_papers}")
        if block_max_raw_bytes < 1024:
            raise ValueError(f"block_max_raw_bytes must be >= 1024, got {block_max_raw_bytes}")
        if _stream is None and out_path is None:
            raise ValueError("out_path is required when writing to disk")

        self._stream = _stream
        self.out_path = Path(out_path) if out_path is not None else Path("<memory>")
        if _stream is None and self.out_path.is_dir():
            raise IsADirectoryError(
                f"Output archive path is an existing directory: {self.out_path}"
            )
        self.profile: ArchiveProfile = profile
        self.compression_level = compression_level
        self.drop_table_html = drop_table_html
        self.block_papers = block_papers
        self.block_max_raw_bytes = block_max_raw_bytes
        self.allow_duplicate_ids = allow_duplicate_ids
        self.fsync = fsync

        self._closed = False
        self._tmp_path: Path | None = None
        self._fh: Any = None
        self._zf: zipfile.ZipFile | None = None

        self._seen_ids: set[str] = set()
        self._entries: list[ArchiveIndexEntry] = []
        self._blocks_meta: list[dict[str, Any]] = []
        self._written_blobs: dict[str, tuple[int, str]] = {}  # blob_name -> (size, sha256)

        self._block_lines: list[bytes] = []
        self._block_raw_bytes = 0
        self._total_raw_json_bytes = 0
        self._report: ArchiveReport | None = None

    def __enter__(self) -> ArchiveWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self.abort()
        else:
            self.close()

    @property
    def papers(self) -> int:
        return len(self._entries)

    def _ensure_open(self) -> None:
        if self._zf is not None:
            return
        if self._stream is not None:
            self._zf = zipfile.ZipFile(
                self._stream, "w", compression=zipfile.ZIP_STORED, allowZip64=True
            )
            # First member: uncompressed mimetype at fixed offset 30 (EPUB/ODF convention).
            self._zf.writestr(_make_zipinfo("mimetype"), ARCHIVE_MIMETYPE.encode("ascii"))
            return
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.out_path.parent / f".bibr-{uuid.uuid4().hex[:12]}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        flags |= (
            getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        )
        fd = os.open(tmp, flags, 0o666)
        self._tmp_path = tmp
        self._fh = os.fdopen(fd, "wb")
        self._zf = zipfile.ZipFile(self._fh, "w", compression=zipfile.ZIP_STORED, allowZip64=True)
        # First member: uncompressed mimetype at fixed offset 30 (EPUB/ODF convention).
        self._zf.writestr(_make_zipinfo("mimetype"), ARCHIVE_MIMETYPE.encode("ascii"))

    def _flush_block(self) -> None:
        if not self._block_lines:
            return
        assert self._zf is not None
        block_idx = len(self._blocks_meta)
        block_name = f"papers/{block_idx:05d}.jsonl.zst"
        raw = b"".join(self._block_lines)
        if len(raw) > _MAX_BLOCK_RAW_BYTES:
            raise ArchiveError(
                f"Archive block {block_name!r} exceeds maximum block size ({_MAX_BLOCK_RAW_BYTES} bytes)"
            )
        raw_sha256 = hashlib.sha256(raw).hexdigest()
        compressed = zstd_compress(raw, level=self.compression_level)
        zstd_sha256 = hashlib.sha256(compressed).hexdigest()
        self._zf.writestr(_make_zipinfo(block_name), compressed)
        self._blocks_meta.append(
            {
                "index": block_idx,
                "name": block_name,
                "papers": len(self._block_lines),
                "raw_bytes": len(raw),
                "compressed_bytes": len(compressed),
                "raw_sha256": raw_sha256,
                "zstd_sha256": zstd_sha256,
            }
        )
        self._block_lines.clear()
        self._block_raw_bytes = 0

    def add(self, payload: Mapping[str, Any]) -> ArchiveIndexEntry:
        """Encode and append one paper export dict to the archive."""
        if self._closed:
            raise RuntimeError("ArchiveWriter is closed")
        problem = _validate_archive_payload(payload)
        if problem is not None:
            raise ValueError(problem)

        paper_id = str(payload["paper_id"])
        if not self.allow_duplicate_ids and paper_id in self._seen_ids:
            raise ValueError(f"Duplicate paper_id {paper_id!r} in archive {self.out_path}")

        return self._append(
            _encode_export(payload, profile=self.profile, drop_table_html=self.drop_table_html)
        )

    def _append(self, paper: _EncodedPaper) -> ArchiveIndexEntry:
        line = paper.line
        # If this paper alone would push an already-nonempty block over the raw byte cap,
        # flush the previous block first so block sizes stay predictable.
        if self._block_lines and (
            len(self._block_lines) >= self.block_papers
            or self._block_raw_bytes + len(line) > self.block_max_raw_bytes
        ):
            self._flush_block()

        self._ensure_open()
        assert self._zf is not None

        # Stream any newly seen figure blobs directly to the ZIP archive (O(1) RAM).
        for blob_name, raw_bytes in sorted(paper.blobs.items()):
            if blob_name not in self._written_blobs:
                blob_sha = hashlib.sha256(raw_bytes).hexdigest()
                self._zf.writestr(_make_zipinfo(blob_name), raw_bytes)
                self._written_blobs[blob_name] = (len(raw_bytes), blob_sha)

        entry = replace(paper.entry, block=len(self._blocks_meta), line=len(self._block_lines))
        self._block_lines.append(line)
        self._block_raw_bytes += len(line)
        self._total_raw_json_bytes += entry.raw_json_bytes
        self._seen_ids.add(entry.paper_id)
        self._entries.append(entry)

        if (
            len(self._block_lines) >= self.block_papers
            or self._block_raw_bytes >= self.block_max_raw_bytes
        ):
            self._flush_block()
        return entry

    def abort(self) -> None:
        """Close and delete any staging temp file without publishing."""
        self._closed = True
        if self._zf is not None:
            try:
                self._zf.close()
            except Exception:  # noqa: BLE001
                logger.debug("closing staging zip failed during abort", exc_info=True)
            self._zf = None
        if self._fh is not None:
            try:
                self._fh.close()
            except Exception:  # noqa: BLE001
                logger.debug("closing staging file failed during abort", exc_info=True)
            self._fh = None
        if self._tmp_path is not None:
            self._tmp_path.unlink(missing_ok=True)
            self._tmp_path = None

    def _finalize_zip(self) -> None:
        """Flush pending papers, write index + manifest, and close the ZIP writer."""
        self._ensure_open()
        assert self._zf is not None

        self._flush_block()

        # Write Zstd-compressed index.jsonl.zst
        index_raw = b"".join(dumps_bytes(e.to_dict()) + b"\n" for e in self._entries)
        index_raw_sha256 = hashlib.sha256(index_raw).hexdigest()
        index_zstd = zstd_compress(index_raw, level=self.compression_level)
        index_zstd_sha256 = hashlib.sha256(index_zstd).hexdigest()
        self._zf.writestr(_make_zipinfo("index.jsonl.zst"), index_zstd)

        transforms: list[str] = []
        if self.drop_table_html:
            transforms.append("drop_table_html")

        manifest = {
            "format": "bibr-archive",
            "format_version": ARCHIVE_FORMAT_VERSION,
            "codec_version": CODEC_VERSION,
            "profile": self.profile,
            "transforms": transforms,
            "compression": "zstd",
            "compression_level": self.compression_level,
            "writer": {"name": "bibr", "version": _bibr_version()},
            "papers": len(self._entries),
            "raw_json_bytes": self._total_raw_json_bytes,
            "index": {
                "name": "index.jsonl.zst",
                "raw_bytes": len(index_raw),
                "compressed_bytes": len(index_zstd),
                "raw_sha256": index_raw_sha256,
                "zstd_sha256": index_zstd_sha256,
            },
            "blocks": self._blocks_meta,
            "figures": {
                name: {"bytes": size, "sha256": sha}
                for name, (size, sha) in sorted(self._written_blobs.items())
            },
        }
        self._zf.writestr(_make_zipinfo("manifest.json"), canonical_json_bytes(manifest))

        self._zf.close()
        self._zf = None

    def close(self) -> ArchiveReport:
        """Finalize blocks, write index + manifest, and atomically publish the archive."""
        if self._closed:
            if self._report is not None:
                return self._report
            raise RuntimeError("ArchiveWriter was aborted")

        from bibr.export.corpus import PublishedFileSyncError
        from bibr.local.artifacts import _fsync_directory

        try:
            self._finalize_zip()
            if self._stream is not None:
                archive_bytes = self._stream.tell()
                self._report = ArchiveReport(
                    path=self.out_path,
                    papers=len(self._entries),
                    blocks=len(self._blocks_meta),
                    figures=len(self._written_blobs),
                    raw_json_bytes=self._total_raw_json_bytes,
                    archive_bytes=archive_bytes,
                    profile=self.profile,
                    compression_level=self.compression_level,
                )
                self._closed = True
                return self._report

            assert self._fh is not None and self._tmp_path is not None
            self._fh.flush()
            if self.fsync:
                os.fsync(self._fh.fileno())
            self._fh.close()
            self._fh = None

            archive_bytes = self._tmp_path.stat().st_size
            os.replace(self._tmp_path, self.out_path)
            self._tmp_path = None
            if self.fsync:
                try:
                    _fsync_directory(self.out_path.parent)
                except OSError as exc:
                    raise PublishedFileSyncError(
                        f"Published {self.out_path} but directory sync failed: {exc}"
                    ) from exc

            self._report = ArchiveReport(
                path=self.out_path,
                papers=len(self._entries),
                blocks=len(self._blocks_meta),
                figures=len(self._written_blobs),
                raw_json_bytes=self._total_raw_json_bytes,
                archive_bytes=archive_bytes,
                profile=self.profile,
                compression_level=self.compression_level,
            )
            self._closed = True
            return self._report
        except BaseException:
            self.abort()
            raise


class ShardedArchiveWriter:
    """Stream paper exports into crash-safe ``part-NNNNN.bibr`` shards.

    Matches :class:`~bibr.export.corpus.ShardedJsonlZstWriter`'s publication
    contract so :class:`~bibr.batch.publication.ShardPublisher` can write
    sharded ``.bibr`` archives directly during ``bibr batch --format bibr``.
    """

    def __init__(
        self,
        out_dir: str | Path,
        *,
        shard_size: int = 1000,
        profile: ArchiveProfile = "full",
        compression_level: int = DEFAULT_ARCHIVE_COMPRESSION_LEVEL,
        drop_table_html: bool = False,
        fsync: bool = True,
    ) -> None:
        if shard_size < 1:
            raise ValueError(f"shard_size must be >= 1, got {shard_size}")
        self.out_dir = Path(out_dir)
        self.shard_size = shard_size
        self.profile: ArchiveProfile = profile
        self.compression_level = compression_level
        self.drop_table_html = drop_table_html
        self.fsync = fsync

        self._shard_index = _next_shard_index(self.out_dir)
        self._buffer: list[_EncodedPaper] = []
        self._shards: list[Path] = []
        self._papers = 0
        self._closed = False

    def __enter__(self) -> ShardedArchiveWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def papers(self) -> int:
        return self._papers

    @property
    def shard_index(self) -> int:
        return self._shard_index

    @property
    def pending_count(self) -> int:
        return len(self._buffer)

    @property
    def shards(self) -> tuple[Path, ...]:
        return tuple(self._shards)

    @property
    def last_shard(self) -> Path:
        return self._shards[-1]

    def add(self, payload: Mapping[str, Any]) -> Path | None:
        if self._closed:
            raise RuntimeError("ShardedArchiveWriter is closed")
        problem = _validate_archive_payload(payload)
        if problem is not None:
            raise ValueError(problem)
        # Encoded here and not in flush, where one bad paper would fail the whole shard.
        self._buffer.append(
            _encode_export(payload, profile=self.profile, drop_table_html=self.drop_table_html)
        )
        self._papers += 1
        if len(self._buffer) >= self.shard_size:
            return self.flush()
        return None

    def flush(self) -> Path | None:
        if not self._buffer:
            return None
        count = len(self._buffer)
        shard_path = self.out_dir / f"part-{self._shard_index:05d}.bibr"
        self._shard_index += 1
        buffered = self._buffer
        self._buffer = []
        try:
            with ArchiveWriter(
                shard_path,
                profile=self.profile,
                compression_level=self.compression_level,
                drop_table_html=self.drop_table_html,
                allow_duplicate_ids=True,
                fsync=self.fsync,
            ) as writer:
                for paper in buffered:
                    writer._append(paper)  # noqa: SLF001
        except BaseException:
            self._papers -= count
            raise
        self._shards.append(shard_path)
        return shard_path

    def close(self) -> ShardedArchiveReport:
        if not self._closed:
            self.flush()
            self._closed = True
        return ShardedArchiveReport(
            out_dir=self.out_dir,
            shards=tuple(self._shards),
            papers=self._papers,
        )


# ── Readers & Verification ──────────────────────────────────────────────


def _open_archive_manifest_and_index(
    zf: zipfile.ZipFile, *, verify: bool = True
) -> tuple[dict[str, Any], list[ArchiveIndexEntry]]:
    """Validate container magic, manifest and index of an open ``ZipFile``."""
    infos = zf.infolist()
    if not infos or infos[0].filename != "mimetype":
        raise ArchiveError("Not a valid .bibr archive (missing leading 'mimetype' member)")
    seen_names: set[str] = set()
    for info in infos:
        _validate_member_name(info.filename)
        if info.filename in seen_names:
            raise ArchiveError(f"Duplicate ZIP member in archive: {info.filename!r}")
        seen_names.add(info.filename)
    mime = (
        _read_stored_member(zf, "mimetype", max_bytes=256).decode("ascii", errors="strict").strip()
    )
    if mime != ARCHIVE_MIMETYPE:
        raise ArchiveError(f"Not a valid .bibr archive (unexpected mimetype {mime!r})")

    manifest_raw = _read_stored_member(zf, "manifest.json", max_bytes=_MAX_MANIFEST_BYTES)
    try:
        manifest = json.loads(manifest_raw)
    except ValueError as exc:
        raise ArchiveError(f"Malformed manifest.json: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ArchiveError("manifest.json must be a JSON object")
    if manifest.get("format") != "bibr-archive":
        raise ArchiveError(f"Unsupported archive format: {manifest.get('format')!r}")
    fmt_ver = manifest.get("format_version")
    if type(fmt_ver) is not int or fmt_ver != ARCHIVE_FORMAT_VERSION:
        raise ArchiveError(f"Unsupported archive format_version: {fmt_ver!r}")
    cdc_ver = manifest.get("codec_version")
    if type(cdc_ver) is not int or cdc_ver != CODEC_VERSION:
        raise ArchiveError(f"Unsupported archive codec_version: {cdc_ver!r}")

    idx_meta = manifest.get("index")
    if not isinstance(idx_meta, dict):
        raise ArchiveError("manifest.json is missing 'index' descriptor")
    idx_name = str(idx_meta.get("name", "index.jsonl.zst"))
    idx_zstd = _read_stored_member(zf, idx_name, max_bytes=_MAX_INDEX_RAW_BYTES)
    if verify:
        expected_z = _require_sha256_hex(idx_meta.get("zstd_sha256"), "index zstd")
        actual_z = hashlib.sha256(idx_zstd).hexdigest()
        if actual_z != expected_z:
            raise ArchiveIntegrityError("Archive index Zstd SHA-256 mismatch")

    expected_idx_raw_sha = (
        _require_sha256_hex(idx_meta.get("raw_sha256"), "index") if verify else None
    )
    idx_raw = _zstd_decompress_capped(
        idx_zstd,
        max_bytes=_MAX_INDEX_RAW_BYTES,
        expected_raw_bytes=idx_meta.get("raw_bytes"),
        expected_raw_sha256=expected_idx_raw_sha,
        label="index",
    )
    entries: list[ArchiveIndexEntry] = []
    for line in idx_raw.splitlines():
        if not line.strip():
            continue
        entry = ArchiveIndexEntry.from_dict(json.loads(line))
        if verify:
            _require_sha256_hex(entry.export_sha256, f"paper {entry.paper_id!r} export")
        entries.append(entry)
    declared_papers = manifest.get("papers")
    if declared_papers is not None and (
        type(declared_papers) is not int or declared_papers != len(entries)
    ):
        raise ArchiveIntegrityError(
            f"Manifest paper count mismatch: declared {declared_papers!r}, index has {len(entries)}"
        )
    return manifest, entries


def _read_block_lines(
    zf: zipfile.ZipFile,
    block_meta: Mapping[str, Any],
    *,
    verify: bool = True,
) -> list[bytes]:
    name = str(block_meta["name"])
    comp = _read_stored_member(zf, name, max_bytes=_MAX_BLOCK_RAW_BYTES)
    if verify:
        expected_z = _require_sha256_hex(block_meta.get("zstd_sha256"), f"block {name!r} zstd")
        actual_z = hashlib.sha256(comp).hexdigest()
        if actual_z != expected_z:
            raise ArchiveIntegrityError(f"Archive block {name!r} Zstd SHA-256 mismatch")
    expected_raw_sha = (
        _require_sha256_hex(block_meta.get("raw_sha256"), f"block {name!r}") if verify else None
    )
    raw = _zstd_decompress_capped(
        comp,
        max_bytes=_MAX_BLOCK_RAW_BYTES,
        expected_raw_bytes=block_meta.get("raw_bytes"),
        expected_raw_sha256=expected_raw_sha,
        label=name,
    )
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    expected_papers = block_meta.get("papers")
    if expected_papers is not None and len(lines) != expected_papers:
        raise ArchiveIntegrityError(
            f"Archive block {name!r} line count mismatch: expected {expected_papers}, got {len(lines)}"
        )
    return lines


def _load_referenced_blobs(
    zf: zipfile.ZipFile,
    record: Mapping[str, Any],
    figures_meta: Mapping[str, Any],
    cache: dict[str, bytes],
    *,
    verify: bool = True,
) -> dict[str, bytes]:
    blob_refs = record.get("$b")
    if not blob_refs:
        return {}
    if not isinstance(blob_refs, list):
        raise ArchiveError("Malformed $b blob reference list")
    needed: dict[str, bytes] = {}
    for ref in blob_refs:
        if not isinstance(ref, list) or len(ref) != 3 or not isinstance(ref[1], str):
            raise ArchiveError("Malformed $b blob reference")
        blob_name = ref[1]
        if blob_name in cache:
            needed[blob_name] = cache[blob_name]
            continue
        raw = _read_stored_member(zf, blob_name, max_bytes=_MAX_FIGURE_BYTES)
        if verify:
            expected_meta = figures_meta.get(blob_name)
            if not isinstance(expected_meta, Mapping):
                raise ArchiveIntegrityError(f"Figure blob {blob_name!r} missing from manifest.json")
            expected_sha = _require_sha256_hex(expected_meta.get("sha256"), f"figure {blob_name!r}")
            if hashlib.sha256(raw).hexdigest() != expected_sha:
                raise ArchiveIntegrityError(f"Figure blob {blob_name!r} SHA-256 mismatch")
        cache[blob_name] = raw
        needed[blob_name] = raw
    return needed


def _decode_and_verify(
    zf: zipfile.ZipFile,
    line: bytes,
    entry: ArchiveIndexEntry,
    figures_meta: Mapping[str, Any],
    blob_cache: dict[str, bytes],
    *,
    verify: bool = True,
) -> dict[str, Any]:
    record = json.loads(line)
    if not isinstance(record, dict):
        raise ArchiveError(f"Malformed encoded paper record for {entry.paper_id!r}")
    blobs = _load_referenced_blobs(zf, record, figures_meta, blob_cache, verify=verify)
    entry_max_cells = _MAX_TABLE_CELLS
    if entry.raw_json_bytes > 0:
        entry_max_cells = min(_MAX_TABLE_CELLS, max(10_000, entry.raw_json_bytes * 2))
    try:
        decoded = decode_paper(record, blobs=blobs, max_cells=entry_max_cells)
    except (ValueError, KeyError, TypeError) as exc:
        raise ArchiveError(f"Failed to decode paper {entry.paper_id!r}: {exc}") from exc
    if str(decoded.get("paper_id")) != entry.paper_id:
        raise ArchiveIntegrityError(
            f"Decoded paper_id {decoded.get('paper_id')!r} does not match index entry {entry.paper_id!r}"
        )
    if verify:
        actual_sha = compute_export_sha256(decoded)
        if actual_sha != entry.export_sha256:
            raise ArchiveIntegrityError(
                f"Export SHA-256 mismatch for paper {entry.paper_id!r}: "
                f"expected {entry.export_sha256}, got {actual_sha}"
            )
    return decoded


def inspect_archive(path: str | Path) -> ArchiveInspection:
    """Inspect a ``.bibr`` archive's manifest and index without decompressing paper blocks."""
    target = Path(path)
    archive_bytes = target.stat().st_size
    try:
        with zipfile.ZipFile(target, "r") as zf:
            manifest, entries = _open_archive_manifest_and_index(zf, verify=True)
    except zipfile.BadZipFile as exc:
        raise ArchiveError(f"{target} is not a valid .bibr archive: {exc}") from exc

    figures_meta = manifest.get("figures") or {}
    figure_bytes = sum(
        int(v.get("bytes") or 0) for v in figures_meta.values() if isinstance(v, Mapping)
    )
    raw_writer = manifest.get("writer")
    writer: Mapping[str, Any] = raw_writer if isinstance(raw_writer, Mapping) else {}
    return ArchiveInspection(
        path=target,
        format_version=int(manifest["format_version"]),
        codec_version=int(manifest["codec_version"]),
        profile=str(manifest.get("profile") or "full"),
        compression_level=int(
            manifest.get("compression_level") or DEFAULT_ARCHIVE_COMPRESSION_LEVEL
        ),
        transforms=tuple(str(t) for t in (manifest.get("transforms") or ())),
        writer_version=str(writer.get("version") or "?"),
        papers=len(entries),
        blocks=len(manifest.get("blocks") or ()),
        figures=len(figures_meta),
        archive_bytes=archive_bytes,
        raw_json_bytes=int(manifest.get("raw_json_bytes") or 0),
        figure_bytes=figure_bytes,
        entries=tuple(entries),
    )


def list_paper_ids_from_archive(path_or_dir: str | Path) -> list[str]:
    """Return distinct ``paper_id``s in first-appearance order without decompressing papers."""
    target = Path(path_or_dir)
    paths = archive_files(target) if target.is_dir() else [target]
    seen: dict[str, None] = {}
    for file_path in paths:
        info = inspect_archive(file_path)
        for entry in info.entries:
            seen.setdefault(entry.paper_id, None)
    return list(seen)


def _read_from_single_archive(
    path: Path,
    paper_id: str | None = None,
    *,
    verify: bool = True,
) -> dict[str, Any]:
    try:
        with zipfile.ZipFile(path, "r") as zf:
            manifest, entries = _open_archive_manifest_and_index(zf, verify=verify)
            if not entries:
                raise KeyError(f"Archive {path} contains no papers")

            selected: ArchiveIndexEntry | None = None
            if paper_id is None:
                if len(entries) != 1:
                    raise ValueError(
                        f"Archive {path} contains {len(entries)} papers; pass paper_id=..."
                    )
                selected = entries[0]
            else:
                # Latest entry wins if an archive contains multiple versions of the same ID.
                for entry in reversed(entries):
                    if entry.paper_id == paper_id:
                        selected = entry
                        break
                if selected is None:
                    raise KeyError(f"paper_id {paper_id!r} not found in {path}")

            blocks = manifest.get("blocks") or []
            if not (0 <= selected.block < len(blocks)):
                raise ArchiveError(
                    f"Index entry for {selected.paper_id!r} references missing block {selected.block}"
                )
            lines = _read_block_lines(zf, blocks[selected.block], verify=verify)
            if not (0 <= selected.line < len(lines)):
                raise ArchiveError(
                    f"Index entry for {selected.paper_id!r} references missing line {selected.line}"
                )
            figures_meta = manifest.get("figures") or {}
            return _decode_and_verify(
                zf, lines[selected.line], selected, figures_meta, {}, verify=verify
            )
    except zipfile.BadZipFile as exc:
        raise ArchiveError(f"{path} is not a valid .bibr archive: {exc}") from exc


def read_archive(
    path_or_dir: str | Path,
    paper_id: str | None = None,
    *,
    verify: bool = True,
) -> dict[str, Any]:
    """Read and reconstruct one paper export dict from a ``.bibr`` file or shard directory.

    For a single-paper archive, ``paper_id`` may be omitted. For a multi-paper
    archive or shard directory, ``paper_id`` selects the paper (newest shard
    wins when a paper was re-processed in a sharded batch).
    """
    target = Path(path_or_dir)
    if target.is_file():
        return _read_from_single_archive(target, paper_id=paper_id, verify=verify)
    if target.is_dir():
        shards = archive_files(target)
        if not shards:
            raise FileNotFoundError(f"No .bibr archive files found in {target}")
        if paper_id is None:
            ids = list_paper_ids_from_archive(target)
            if len(ids) != 1:
                raise ValueError(
                    f"Archive directory {target} contains {len(ids)} papers; pass paper_id=..."
                )
            paper_id = ids[0]
        # Search newest shard first so updated versions win in O(1) shard reads.
        for shard in reversed(shards):
            try:
                return _read_from_single_archive(shard, paper_id=paper_id, verify=verify)
            except KeyError:
                continue
        raise KeyError(f"paper_id {paper_id!r} not found in {target}")
    raise FileNotFoundError(f"Archive path not found: {target}")


def _iter_single_archive(path: Path, *, verify: bool = True) -> Iterator[dict[str, Any]]:
    try:
        with zipfile.ZipFile(path, "r") as zf:
            manifest, entries = _open_archive_manifest_and_index(zf, verify=verify)
            blocks = manifest.get("blocks") or []
            figures_meta = manifest.get("figures") or {}

            entries_by_block: dict[int, list[ArchiveIndexEntry]] = {}
            for entry in entries:
                entries_by_block.setdefault(entry.block, []).append(entry)

            # Bounded per-archive blob cache (cleared after each block if large).
            for block_idx, block_meta in enumerate(blocks):
                block_entries = entries_by_block.get(block_idx)
                if not block_entries:
                    continue
                lines = _read_block_lines(zf, block_meta, verify=verify)
                blob_cache: dict[str, bytes] = {}
                for entry in block_entries:
                    if not (0 <= entry.line < len(lines)):
                        raise ArchiveError(
                            f"Index entry for {entry.paper_id!r} references missing line {entry.line}"
                        )
                    yield _decode_and_verify(
                        zf, lines[entry.line], entry, figures_meta, blob_cache, verify=verify
                    )
    except zipfile.BadZipFile as exc:
        raise ArchiveError(f"{path} is not a valid .bibr archive: {exc}") from exc


def iter_archive(
    path_or_dir: str | Path,
    *,
    verify: bool = True,
    latest_only: bool = True,
) -> Iterator[dict[str, Any]]:
    """Stream reconstructed paper export dicts from a ``.bibr`` file or shard directory.

    When reading a directory of sharded ``part-*.bibr`` files with
    ``latest_only=True`` (default), only the latest committed version of each
    ``paper_id`` is yielded, in first-appearance order.
    """
    target = Path(path_or_dir)
    if target.is_file():
        if not latest_only:
            yield from _iter_single_archive(target, verify=verify)
            return
        # Check index first; if all IDs are unique (the common case), stream directly.
        info = inspect_archive(target)
        last_pos = {e.paper_id: i for i, e in enumerate(info.entries)}
        if len(last_pos) == len(info.entries):
            yield from _iter_single_archive(target, verify=verify)
            return
        for i, doc in enumerate(_iter_single_archive(target, verify=verify)):
            if last_pos.get(doc["paper_id"]) == i:
                yield doc
        return

    if not target.is_dir():
        raise FileNotFoundError(f"Archive path not found: {target}")

    shards = archive_files(target)
    if not latest_only:
        for shard in shards:
            yield from _iter_single_archive(shard, verify=verify)
        return
    yield from _iter_newest(shards, verify=verify)


def _iter_newest(shards: list[Path], *, verify: bool = True) -> Iterator[dict[str, Any]]:
    """The last version of each paper in *shards*, in first-appearance order."""
    # Pass 1: inspect lightweight indexes to find the winning (shard_idx, entry_idx) per paper_id.
    first_order: list[str] = []
    winner: dict[str, tuple[int, int]] = {}
    for shard_idx, shard in enumerate(shards):
        info = inspect_archive(shard)
        for entry_idx, entry in enumerate(info.entries):
            if entry.paper_id not in winner:
                first_order.append(entry.paper_id)
            winner[entry.paper_id] = (shard_idx, entry_idx)

    # Pass 2: stream winning versions per shard without holding all papers in RAM unless reordered.
    # If every winning version lives in its first-seen shard order (common), yield directly.
    winners_by_shard: dict[int, set[int]] = {}
    for pid in first_order:
        s_idx, e_idx = winner[pid]
        winners_by_shard.setdefault(s_idx, set()).add(e_idx)

    for shard_idx, shard in enumerate(shards):
        keep = winners_by_shard.get(shard_idx)
        if not keep:
            continue
        for entry_idx, doc in enumerate(_iter_single_archive(shard, verify=verify)):
            if entry_idx in keep:
                yield doc


# ── High-level corpus packer ────────────────────────────────────────────


def _iter_pack_sources(
    sources: Iterable[Any], *, out: Path | None = None
) -> Iterator[tuple[str, Mapping[str, Any] | None, str | None, bool]]:
    """Yield ``(label, payload, skip_reason, allow_overwrite)`` from any bibr export source.

    *out* is the archive being written, resolved. A folder can hold the one of an
    earlier run, which this run replaces and so doesn't read.

    Accepts dicts, :class:`bibr.Result`, :class:`ExportFile`, ``.json``,
    ``.jsonl``, ``.jsonl.zst``, ``.bibr`` files, Parquet tables directories,
    sharded directories, and ``bibr batch`` root directories.
    """
    from bibr.export.corpus import iter_jsonl_zst, jsonl_files
    from bibr.export.tables import (
        PAPER_TABLE,
        ExportFile,
        _one_or_many,
        _table_source_path,
        iter_papers_from_tables,
    )
    from bibr.local.artifacts import chew_export_of
    from bibr.local.cli.tables import _OWN_NON_EXPORT_JSONL, _OWN_NON_EXPORTS, _QUARANTINE_DIR

    for source in _one_or_many(sources):
        if isinstance(source, ExportFile):
            reason = _validate_archive_payload(source.data)
            yield str(source.path), None if reason else source.data, reason, False
            continue
        if isinstance(source, Mapping):
            reason = _validate_archive_payload(source)
            yield "<dict>", None if reason else source, reason, False
            continue
        if getattr(source, "ok", True) is False:
            yield str(getattr(source, "path", "<failure>")), None, "failed extraction", False
            continue
        data = getattr(source, "data", None)
        if isinstance(data, Mapping):
            reason = _validate_archive_payload(data)
            label = str(getattr(source, "paper_id", "<result>"))
            yield label, None if reason else data, reason, False
            continue

        path = Path(source)
        if path.is_dir():
            # 1. Batch / corpus root with tables/ or shards/
            tables_dir = (
                path
                if _table_source_path(path, PAPER_TABLE) is not None
                else (
                    path / "tables"
                    if (path / "tables").is_dir()
                    and _table_source_path(path / "tables", PAPER_TABLE) is not None
                    else None
                )
            )
            shards_dir = path / "shards" if (path / "shards").is_dir() else path
            bibr_shards = [p for p in archive_files(shards_dir) if p.resolve() != out]
            jsonl_shards = (
                [p for p in jsonl_files(shards_dir) if p.name not in _OWN_NON_EXPORT_JSONL]
                if shards_dir.is_dir()
                else []
            )

            # Check if this directory is a structured corpus/batch root (not mixed individual exports)
            if tables_dir is not None and not bibr_shards and not jsonl_shards:
                for doc in iter_papers_from_tables(tables_dir):
                    reason = _validate_archive_payload(doc)
                    yield (
                        f"{tables_dir}:{doc.get('paper_id', '?')}",
                        None if reason else doc,
                        reason,
                        True,
                    )
                continue
            if bibr_shards and (
                shards_dir != path or all(_SHARD_RE.fullmatch(p.name) for p in bibr_shards)
            ):
                for doc in _iter_newest(bibr_shards):
                    reason = _validate_archive_payload(doc)
                    yield (
                        f"{shards_dir}:{doc.get('paper_id', '?')}",
                        None if reason else doc,
                        reason,
                        True,
                    )
                continue
            if jsonl_shards and (
                shards_dir != path or all(p.name.startswith("part-") for p in jsonl_shards)
            ):
                # Latest version wins across batch JSONL shards.
                latest: dict[str, tuple[str, Mapping[str, Any]]] = {}
                for shard in jsonl_shards:
                    for lbl, jdoc in iter_jsonl_zst(shard):
                        reason = _validate_archive_payload(jdoc)
                        if reason is not None:
                            yield lbl, None, reason, False
                        else:
                            latest[str(jdoc["paper_id"])] = (lbl, jdoc)
                for lbl, mdoc in latest.values():
                    yield lbl, mdoc, None, True
                continue

            # 2. General directory walk for standalone exports (*.json, *.bibr, *.jsonl, *.jsonl.zst).
            found: list[Path] = []
            for pattern in ("*.json", "*.bibr", "*.jsonl.zst", "*.jsonl"):
                found.extend(
                    p
                    for p in path.rglob(pattern)
                    if not p.name.startswith(".")
                    and _QUARANTINE_DIR not in p.relative_to(path).parts[:-1]
                    and chew_export_of(p) is None
                    and p.name not in _OWN_NON_EXPORT_JSONL
                    and p.name not in _OWN_NON_EXPORTS
                    and p.resolve() != out
                )
            found = sorted(dict.fromkeys(found))
            found_set = set(found)
            filtered = [f for f in found if chew_export_of(f) not in found_set]
            yield from _iter_pack_sources(filtered, out=out)
            continue

        if path.suffix.lower() == ARCHIVE_EXTENSION or is_bibr_archive(path):
            try:
                for doc in iter_archive(path, latest_only=True):
                    reason = _validate_archive_payload(doc)
                    yield (
                        f"{path}:{doc.get('paper_id', '?')}",
                        None if reason else doc,
                        reason,
                        False,
                    )
            except (OSError, ValueError) as exc:
                yield str(path), None, f"not readable as .bibr archive: {exc}", False
            continue

        if path.name.endswith((".jsonl.zst", ".jsonl")):
            try:
                for lbl, doc in iter_jsonl_zst(path):
                    reason = _validate_archive_payload(doc)
                    yield lbl, None if reason else doc, reason, False
            except (OSError, ValueError) as exc:
                yield str(path), None, f"not readable as JSONL: {exc}", False
            continue

        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            yield str(path), None, f"not readable as JSON: {exc}", False
            continue
        reason = _validate_archive_payload(payload)
        yield str(path), None if reason else payload, reason, False


def write_archive(
    sources: Any,
    out_path: str | Path,
    *,
    profile: ArchiveProfile = "full",
    compression_level: int = DEFAULT_ARCHIVE_COMPRESSION_LEVEL,
    drop_table_html: bool = False,
    validate: bool = True,
    require_exports: bool | None = None,
    fsync: bool = True,
) -> ArchiveReport:
    """Pack one or more bibr exports into a single ``.bibr`` archive file.

    *sources* may be one export or many: export dicts, :class:`bibr.Result`
    objects, ``.json`` / ``.jsonl`` / ``.jsonl.zst`` / ``.bibr`` files, Parquet
    tables directories, or ``bibr batch`` output directories. By default
    (``require_exports=None``), empty inputs raise :class:`NoExportsError` when
    *out_path* already exists so existing archives are never overwritten with
    empty ones.

    When ``validate=True`` (default), every v13.x export is validated against
    :data:`~bibr.export.models.PaperExportReader` **without** mutating or
    re-dumping the dict, preserving all unknown 13.x extension fields verbatim.
    """
    from bibr.export.models import PaperExportReader
    from bibr.export.schema_artifact import SCHEMA_MAJOR
    from bibr.export.tables import NoExportsError

    if require_exports is None:
        require_exports = Path(out_path).exists()

    seen: dict[str, str] = {}
    skipped: list[tuple[str, str]] = []
    writer = ArchiveWriter(
        out_path,
        profile=profile,
        compression_level=compression_level,
        drop_table_html=drop_table_html,
        fsync=fsync,
    )
    try:
        for label, payload, reason, _allow_overwrite in _iter_pack_sources(
            sources, out=Path(out_path).resolve()
        ):
            if payload is None:
                skipped.append((label, reason or "skipped"))
                continue
            if validate and str(payload["schema_version"]).split(".")[0] == SCHEMA_MAJOR:
                PaperExportReader.model_validate(payload)
            paper_id = str(payload["paper_id"])
            if paper_id in seen:
                raise ValueError(
                    f"paper_id {paper_id!r} appears in both {seen[paper_id]} and {label}; "
                    "paper_id must be unique inside one .bibr archive"
                )
            seen[paper_id] = label
            writer.add(payload)
        if require_exports and writer.papers == 0:
            writer.abort()
            raise NoExportsError(tuple(skipped))
        report = writer.close()
    except BaseException:
        if not writer._closed:  # noqa: SLF001
            writer.abort()
        raise

    return ArchiveReport(
        path=report.path,
        papers=report.papers,
        blocks=report.blocks,
        figures=report.figures,
        raw_json_bytes=report.raw_json_bytes,
        archive_bytes=report.archive_bytes,
        profile=report.profile,
        compression_level=report.compression_level,
        skipped=tuple(skipped),
    )


def write_archive_bytes(
    payloads: Iterable[Mapping[str, Any]],
    *,
    profile: ArchiveProfile = "full",
    compression_level: int = DEFAULT_ARCHIVE_COMPRESSION_LEVEL,
    drop_table_html: bool = False,
    block_papers: int = DEFAULT_BLOCK_PAPERS,
    block_max_raw_bytes: int = DEFAULT_BLOCK_MAX_RAW_BYTES,
    allow_duplicate_ids: bool = False,
) -> bytes:
    """Encode one or more paper export dicts directly into ``.bibr`` archive bytes in memory."""
    buf = io.BytesIO()
    with ArchiveWriter(
        None,
        profile=profile,
        compression_level=compression_level,
        drop_table_html=drop_table_html,
        block_papers=block_papers,
        block_max_raw_bytes=block_max_raw_bytes,
        allow_duplicate_ids=allow_duplicate_ids,
        fsync=False,
        _stream=buf,
    ) as writer:
        for payload in payloads:
            writer.add(payload)
    return buf.getvalue()
