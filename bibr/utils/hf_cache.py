"""Hugging Face cache helpers for Windows first-run downloads and offline loads."""

from __future__ import annotations

import functools
import inspect
import json
import logging
import os
import re
import struct
import sys
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: A full commit hash names one immutable tree, so a file cached under it is current.
_COMMIT_HASH = re.compile(r"[0-9a-f]{40}")

#: Whether Hub downloads draw progress bars named after the model they fetch.
#: Off for a library caller (and for a piped run, which draws no bars at all);
#: ``bibr chew`` turns it on once it has announced what it is about to download.
_name_download_bars = False

_WINDOWS_SYMLINK_PRIVILEGE_ERROR = 1314

#: What to do when ``HF_HUB_OFFLINE`` is set and a model is not on this computer.
FETCH_MODELS_HINT = "Turn it off once and run: bibr models download"


def disable_hf_cache_symlinks_on_windows() -> None:
    """Force copy-based HF Hub cache entries on Windows.

    Some Windows installs lack the privilege required for cache symlinks. The
    Hub reads this value early, so patch both the environment and the already
    imported constants module before any first-run model download.
    """
    if sys.platform != "win32":
        return
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
    try:
        from huggingface_hub import constants as hf_constants
    except ImportError:
        return
    hf_constants.HF_HUB_DISABLE_SYMLINKS = True


def is_windows_symlink_privilege_error(error: OSError) -> bool:
    return sys.platform == "win32" and (
        getattr(error, "winerror", None) == _WINDOWS_SYMLINK_PRIVILEGE_ERROR
        or f"[WinError {_WINDOWS_SYMLINK_PRIVILEGE_ERROR}]" in str(error)
    )


def hf_hub_download_no_symlink(**kwargs: Any) -> str:
    """Run ``hf_hub_download`` after disabling Windows cache symlinks."""
    disable_hf_cache_symlinks_on_windows()
    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download(**kwargs)
    except OSError as exc:
        if not is_windows_symlink_privilege_error(exc):
            raise
        disable_hf_cache_symlinks_on_windows()
        path = hf_hub_download(**kwargs)
    if not isinstance(path, str):
        raise TypeError("Expected a downloaded file path from hf_hub_download")
    return path


class DropFilter(logging.Filter):
    """Drop every record whose message contains one of the markers."""

    def __init__(self, *markers: str) -> None:
        super().__init__()
        self._markers = markers

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return not any(marker in message for marker in self._markers)


#: How the Hub advises to set a token. The public models download without one.
TOKEN_ADVICE = "unauthenticated requests"  # noqa: S105


def hide_token_advice() -> None:
    """Keep the Hub's advice to set a token off the screen, and nothing else it says.

    The Hub prints through a handler of its own, so the filter sits on the logger
    that emits the advice.
    """
    hub_logger = logging.getLogger("huggingface_hub.utils._http")
    if not any(isinstance(installed, DropFilter) for installed in hub_logger.filters):
        hub_logger.addFilter(DropFilter(TOKEN_ADVICE))


def name_download_bars(enabled: bool = True) -> None:
    """Make Hub downloads from here on draw progress bars named after their model.

    Only on a terminal: a run with stderr piped has its bars switched off
    (``bibr.local.cli._suppress_progress_bars_if_not_tty``) and keeps them off.
    """
    global _name_download_bars
    _name_download_bars = enabled and sys.stderr.isatty()


@functools.cache
def _accepts_tqdm_class(func: Any) -> bool:
    try:
        return "tqdm_class" in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False


def named_bar_kwargs(func: Any, repo_id: str, filename: str | None = None) -> dict[str, Any]:
    """``tqdm_class`` kwargs that title *func*'s bar ``repo: file``, or ``{}``.

    Empty when naming is off or the installed ``huggingface_hub`` takes no
    ``tqdm_class`` (it arrived in 1.x; bibr supports older releases too), so
    every caller can splat the result into the download call.
    """
    if not _name_download_bars or not _accepts_tqdm_class(func):
        return {}
    try:
        from tqdm.auto import tqdm as base
    except ImportError:
        return {}
    title = repo_id if filename is None else f"{repo_id.rsplit('/', 1)[-1]}: {filename}"

    class _NamedBar(base):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["desc"] = title
            super().__init__(*args, **kwargs)

    return {"tqdm_class": _NamedBar}


def cached_at_pinned_revision(repo_id: str, filename: str, revision: str | None) -> str | None:
    """Path of ``filename`` when the cache holds it at the pinned commit *revision*, else ``None``.

    Never touches the network. Only a full commit hash qualifies: a branch or
    tag can move, so those still go to the Hub. Raises
    :class:`~huggingface_hub.errors.LocalEntryNotFoundError` when the cache
    records that the file does not exist at that commit (the Hub answered 404
    once, and a commit never changes), so a repo that ships no ``tokenizer.json``
    costs one request ever, not one per run.
    """
    if not revision or not _COMMIT_HASH.fullmatch(revision):
        return None
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    try:
        found = try_to_load_from_cache(repo_id=repo_id, filename=filename, revision=revision)
    except Exception as exc:  # noqa: BLE001 — a cache we cannot read is a cache miss
        logger.debug("HF cache lookup for %s/%s failed: %s", repo_id, filename, exc)
        return None
    if isinstance(found, str):
        return found
    if found is None:
        return None
    from huggingface_hub.errors import LocalEntryNotFoundError

    raise LocalEntryNotFoundError(
        f"{filename} does not exist in {repo_id} at {revision[:8]} (recorded by an earlier request)"
    )


def hf_download_or_cached(repo_id: str, filename: str, revision: str | None = None) -> str:
    """Return ``filename`` from ``repo_id``: the cache first at a pinned commit, else the Hub.

    A file already cached at a full commit hash is returned with no request, so
    a warm run starts with the network untouched; a file the cache records as
    absent at that commit raises ``LocalEntryNotFoundError`` the same way.
    Anything else is downloaded, and the Hub being unreachable (offline mode,
    DNS failure, 5xx, …) must not fail a load whose weights are already fully
    cached from a prior run. If nothing is cached, the original error surfaces.
    """
    cached = cached_at_pinned_revision(repo_id, filename, revision)
    if cached is not None:
        return cached
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download_no_symlink(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            **named_bar_kwargs(hf_hub_download, repo_id, filename),
        )
    except Exception:
        try:
            return hf_hub_download_no_symlink(
                repo_id=repo_id, filename=filename, revision=revision, local_files_only=True
            )
        except Exception as cache_exc:  # noqa: BLE001 — surface the original error below
            logger.debug("%s/%s not in the local HF cache: %s", repo_id, filename, cache_exc)
        raise


def hub_offline() -> bool:
    """Whether the Hub library is in offline mode (``HF_HUB_OFFLINE``): nothing can be downloaded."""
    try:
        from huggingface_hub import constants
    except ImportError:
        return False
    return bool(getattr(constants, "HF_HUB_OFFLINE", False))


def hub_answers() -> bool:
    """Whether the Hub can be reached, through the same proxy as a download.

    An error it sends counts as an answer (a mirror may refuse this request), unless
    it is a fault of its own.
    """
    try:
        from huggingface_hub import constants
        from huggingface_hub.utils import get_session

        return bool(get_session().head(constants.ENDPOINT, timeout=5.0).status_code < 500)
    except Exception as exc:  # noqa: BLE001 — whatever kept the answer away keeps files away too
        logger.debug("No answer from the Hub: %s", exc)
        return False


# ---------------------------------------------------------------------------
# Fast structural validation of cached model files (no network, no Hub hashes)
# ---------------------------------------------------------------------------

_WEIGHT_FILE_SUFFIXES = (".onnx", ".npz", ".safetensors", ".gguf", ".bin", ".pt", ".joblib")

# GGUF scalar value sizes in bytes (types 0..12; 8=STRING, 9=ARRAY handled separately).
_GGUF_SCALAR_SIZES = {
    0: 1,  # UINT8
    1: 1,  # INT8
    2: 2,  # UINT16
    3: 2,  # INT16
    4: 4,  # UINT32
    5: 4,  # INT32
    6: 4,  # FLOAT32
    7: 1,  # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


def _read_varint(handle: Any, pos: int, size: int) -> tuple[int, int] | None:
    shift = 0
    value = 0
    while True:
        chunk = handle.read(1)
        if not chunk:
            return None
        pos += 1
        byte = chunk[0]
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value, pos
        shift += 7
        if shift > 63 or pos > size:
            return None


def _validate_onnx_file(path: Path, size: int) -> str | None:
    """Validate ONNX ModelProto top-level protobuf framing without loading weights."""
    has_graph = False
    try:
        with path.open("rb") as handle:
            pos = 0
            while pos < size:
                parsed = _read_varint(handle, pos, size)
                if parsed is None:
                    return "truncated protobuf tag"
                tag, pos = parsed
                field_num = tag >> 3
                wire_type = tag & 0x7
                if field_num == 0:
                    return "invalid protobuf field 0"
                if field_num == 7 and wire_type == 2:
                    has_graph = True
                if wire_type == 0:
                    val = _read_varint(handle, pos, size)
                    if val is None:
                        return "truncated protobuf varint"
                    _, pos = val
                elif wire_type == 1:
                    if pos + 8 > size:
                        return "truncated 64-bit protobuf field"
                    pos += 8
                    handle.seek(pos)
                elif wire_type == 2:
                    length_parsed = _read_varint(handle, pos, size)
                    if length_parsed is None:
                        return "truncated protobuf length"
                    length, pos = length_parsed
                    if pos + length > size:
                        return f"truncated ONNX file (expected >= {pos + length} bytes, got {size})"
                    pos += length
                    handle.seek(pos)
                elif wire_type == 5:
                    if pos + 4 > size:
                        return "truncated 32-bit protobuf field"
                    pos += 4
                    handle.seek(pos)
                else:
                    return f"invalid protobuf wire type {wire_type}"
    except OSError as exc:
        return f"unreadable ({exc.strerror or type(exc).__name__})"
    return None if has_graph else "missing ONNX graph"


def _validate_safetensors_file(path: Path, size: int) -> str | None:
    if size < 10:
        return "truncated safetensors header"
    try:
        with path.open("rb") as handle:
            header_len = struct.unpack("<Q", handle.read(8))[0]
            if header_len == 0 or 8 + header_len > size or header_len > 100_000_000:
                return "invalid safetensors header length"
            header = json.loads(handle.read(header_len).decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, struct.error) as exc:
        return f"corrupt safetensors header ({type(exc).__name__})"
    if not isinstance(header, dict):
        return "invalid safetensors header"
    max_end = 0
    for key, value in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(value, dict) or "data_offsets" not in value:
            return f"malformed tensor entry {key!r}"
        offsets = value["data_offsets"]
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(x, int) for x in offsets)
            or offsets[0] < 0
            or offsets[1] < offsets[0]
        ):
            return f"invalid tensor offsets for {key!r}"
        if offsets[1] > max_end:
            max_end = offsets[1]
    expected = 8 + header_len + max_end
    if expected > size:
        return f"truncated safetensors (expected {expected} bytes, got {size})"
    return None


def _validate_npz_file(path: Path) -> str | None:
    try:
        with zipfile.ZipFile(path) as zf:
            if not zf.namelist():
                return "empty npz archive"
            bad = zf.testzip()
            if bad is not None:
                return f"corrupt archive entry {bad!r}"
    except (OSError, zipfile.BadZipFile, ValueError) as exc:
        return f"corrupt npz archive ({type(exc).__name__})"
    return None


def _skip_gguf_value(handle: Any, vtype: int, size: int) -> bool:
    if vtype in _GGUF_SCALAR_SIZES:
        n = _GGUF_SCALAR_SIZES[vtype]
        if handle.tell() + n > size:
            return False
        handle.seek(n, os.SEEK_CUR)
        return True
    if vtype == 8:  # STRING
        raw = handle.read(8)
        if len(raw) < 8:
            return False
        slen = struct.unpack("<Q", raw)[0]
        if handle.tell() + slen > size:
            return False
        handle.seek(slen, os.SEEK_CUR)
        return True
    if vtype == 9:  # ARRAY
        raw = handle.read(12)
        if len(raw) < 12:
            return False
        elem_type, count = struct.unpack("<IQ", raw)
        if elem_type in _GGUF_SCALAR_SIZES:
            total = _GGUF_SCALAR_SIZES[elem_type] * count
            if handle.tell() + total > size:
                return False
            handle.seek(total, os.SEEK_CUR)
            return True
        return all(_skip_gguf_value(handle, elem_type, size) for _ in range(count))
    return False


def _validate_gguf_file(path: Path, size: int) -> str | None:
    if size < 24:
        return "truncated GGUF header"
    try:
        with path.open("rb") as handle:
            magic = handle.read(4)
            if magic != b"GGUF":
                return "invalid GGUF magic"
            version, tensor_count, kv_count = struct.unpack("<IQQ", handle.read(20))
            if version not in (1, 2, 3):
                return f"unsupported GGUF version {version}"
            alignment = 32
            for _ in range(kv_count):
                raw_klen = handle.read(8)
                if len(raw_klen) < 8:
                    return "truncated GGUF metadata"
                klen = struct.unpack("<Q", raw_klen)[0]
                if handle.tell() + klen + 4 > size:
                    return "truncated GGUF metadata"
                key_bytes = handle.read(klen)
                vtype = struct.unpack("<I", handle.read(4))[0]
                if key_bytes == b"general.alignment" and vtype == 4:
                    val_raw = handle.read(4)
                    if len(val_raw) < 4:
                        return "truncated GGUF alignment"
                    parsed_align = struct.unpack("<I", val_raw)[0]
                    if parsed_align > 0:
                        alignment = parsed_align
                elif not _skip_gguf_value(handle, vtype, size):
                    return "truncated GGUF metadata value"
            max_offset = 0
            for _ in range(tensor_count):
                raw_nlen = handle.read(8)
                if len(raw_nlen) < 8:
                    return "truncated GGUF tensor table"
                nlen = struct.unpack("<Q", raw_nlen)[0]
                if handle.tell() + nlen + 4 > size:
                    return "truncated GGUF tensor table"
                handle.seek(nlen, os.SEEK_CUR)
                n_dims = struct.unpack("<I", handle.read(4))[0]
                skip_bytes = n_dims * 8 + 4  # dims (u64 each) + ggml_type (u32)
                if handle.tell() + skip_bytes + 8 > size:
                    return "truncated GGUF tensor table"
                handle.seek(skip_bytes, os.SEEK_CUR)
                offset = struct.unpack("<Q", handle.read(8))[0]
                if offset > max_offset:
                    max_offset = offset
            header_end = handle.tell()
            data_start = ((header_end + alignment - 1) // alignment) * alignment
            if tensor_count > 0 and data_start + max_offset >= size:
                return f"truncated GGUF weights (tensor starts at {data_start + max_offset}, size {size})"
    except (OSError, struct.error, ValueError) as exc:
        return f"corrupt GGUF ({type(exc).__name__})"
    return None


def validate_cached_file(path: Path) -> str | None:
    """Return a short problem string if cached file *path* is missing or damaged, else ``None``.

    Performs fast structural validation (no network calls, no full-weight hashing,
    compatible with Xet-named HF cache blobs): checks non-empty size, valid JSON,
    ONNX protobuf framing, safetensors header & tensor bounds, NPZ zip CRCs, and
    GGUF header & tensor table bounds.
    """
    try:
        if not path.exists():
            return "broken link" if path.is_symlink() else "missing file"
        if not path.is_file():
            return "not a regular file"
        size = path.stat().st_size
    except OSError as exc:
        return f"unreadable ({exc.strerror or type(exc).__name__})"
    if size == 0:
        return "empty file (0 bytes)"
    suffix = path.suffix.lower()
    if suffix == ".json":
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            return f"corrupt JSON ({type(exc).__name__})"
        return None
    if suffix == ".onnx":
        return _validate_onnx_file(path, size)
    if suffix == ".safetensors":
        return _validate_safetensors_file(path, size)
    if suffix == ".npz":
        return _validate_npz_file(path)
    if suffix == ".gguf":
        return _validate_gguf_file(path, size)
    return None


def validate_cached_snapshot(
    snapshot: Path,
    *,
    required_files: Sequence[str] = (),
) -> tuple[str | None, list[Path]]:
    """Validate all weight/JSON files in *snapshot*.

    Returns ``(problem, damaged_paths)`` where ``problem`` is ``None`` if the
    snapshot holds at least one valid weight file and zero damaged files.
    """
    if not snapshot.is_dir():
        return "snapshot directory missing", []
    damaged: list[Path] = []
    first_problem: str | None = None

    def _check(file_path: Path) -> None:
        nonlocal first_problem
        err = validate_cached_file(file_path)
        if err is not None:
            damaged.append(file_path)
            if first_problem is None:
                first_problem = f"{file_path.name}: {err}"

    for rel in required_files:
        _check(snapshot / rel)

    index_path = snapshot / "model.safetensors.index.json"
    if index_path.exists() or index_path.is_symlink():
        _check(index_path)
        if index_path not in damaged:
            try:
                index_data = json.loads(index_path.read_text(encoding="utf-8"))
                shards = set((index_data.get("weight_map") or {}).values())
                for shard in sorted(shards):
                    _check(snapshot / shard)
            except (OSError, ValueError, AttributeError, TypeError) as exc:
                if first_problem is None:
                    first_problem = f"{index_path.name}: invalid index ({type(exc).__name__})"
                damaged.append(index_path)

    weight_count = 0
    seen = set(damaged)
    try:
        entries = sorted(snapshot.rglob("*"))
    except OSError as exc:
        return f"cannot read snapshot ({exc.strerror or type(exc).__name__})", damaged
    for entry in entries:
        if entry.is_dir() and not entry.is_symlink():
            continue
        suffix = entry.suffix.lower()
        if suffix in _WEIGHT_FILE_SUFFIXES:
            weight_count += 1
        if (suffix in _WEIGHT_FILE_SUFFIXES or suffix == ".json") and entry not in seen:
            seen.add(entry)
            _check(entry)

    if first_problem is not None:
        return first_problem, damaged
    if weight_count == 0 and not required_files:
        return "no model weight files in snapshot", []
    return None, []
