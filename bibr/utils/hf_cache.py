"""Hugging Face cache helpers for Windows first-run downloads and offline loads."""

from __future__ import annotations

import functools
import inspect
import json
import logging
import math
import os
import re
import struct
import sys
import zipfile
import zlib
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

# Standard GGML tensor types: ggml_type -> (block_elements, bytes_per_block).
_GGML_TYPE_INFO: dict[int, tuple[int, int]] = {
    0: (1, 4),  # F32
    1: (1, 2),  # F16
    2: (32, 18),  # Q4_0
    3: (32, 20),  # Q4_1
    6: (32, 22),  # Q5_0
    7: (32, 24),  # Q5_1
    8: (32, 34),  # Q8_0
    9: (32, 36),  # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),  # IQ4_NL
    21: (256, 110),  # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136),  # IQ4_XS
    24: (1, 1),  # I8
    25: (1, 2),  # I16
    26: (1, 4),  # I32
    27: (1, 8),  # I64
    28: (1, 8),  # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),  # BF16
    31: (32, 18),  # Q4_0_4_4
    32: (32, 18),  # Q4_0_4_8
    33: (32, 18),  # Q4_0_8_8
    34: (256, 54),  # TQ1_0
    35: (256, 66),  # TQ2_0
    36: (32, 18),  # IQ4_NL_4_4
    37: (32, 18),  # IQ4_NL_4_8
    38: (32, 18),  # IQ4_NL_8_8
    39: (32, 17),  # MXFP4
}

# Standard safetensors element sizes in bits (supports packed sub-byte types like F4/F6).
_SAFETENSORS_DTYPE_BITS: dict[str, int] = {
    "F4": 4,
    "F6_E2M3": 6,
    "F6_E3M2": 6,
    "BOOL": 8,
    "U8": 8,
    "I8": 8,
    "F8_E5M2": 8,
    "F8_E4M3": 8,
    "F8_E4M3FNUZ": 8,
    "F8_E5M2FNUZ": 8,
    "F8_E8M0": 8,
    "I16": 16,
    "U16": 16,
    "F16": 16,
    "BF16": 16,
    "I32": 32,
    "U32": 32,
    "F32": 32,
    "I64": 64,
    "U64": 64,
    "F64": 64,
    "C64": 64,
}

# JSON files larger than this (e.g. 34 MB tokenizer.json) use fast head+tail framing
# instead of full json.loads on every startup to avoid multi-second CLI latency.
_LARGE_JSON_BYTES = 2_000_000

# In-process memo: (resolved_path_str, suffix, size, mtime_ns) -> validation result.
_VALIDATION_CACHE: dict[tuple[str, str, int, int], str | None] = {}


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


def _validate_onnx_graph(handle: Any, start: int, end: int) -> str | None:
    """Validate nested ONNX GraphProto framing and require at least one tensor/node/input."""
    if end <= start:
        return "empty ONNX graph"
    has_content = False
    pos = start
    handle.seek(start)
    while pos < end:
        parsed = _read_varint(handle, pos, end)
        if parsed is None:
            return "truncated ONNX graph tag"
        tag, pos = parsed
        field_num = tag >> 3
        wire_type = tag & 0x7
        if field_num == 0:
            return "invalid ONNX graph field 0"
        if wire_type == 0:
            val = _read_varint(handle, pos, end)
            if val is None:
                return "truncated ONNX graph varint"
            _, pos = val
        elif wire_type == 1:
            if pos + 8 > end:
                return "truncated ONNX graph 64-bit field"
            pos += 8
            handle.seek(pos)
        elif wire_type == 2:
            length_parsed = _read_varint(handle, pos, end)
            if length_parsed is None:
                return "truncated ONNX graph length"
            length, pos = length_parsed
            if pos + length > end:
                return "truncated ONNX graph field"
            # node (1), initializer (5), input (11), or sparse_initializer (15)
            if field_num in (1, 5, 11, 15) and length > 0:
                has_content = True
            pos += length
            handle.seek(pos)
        elif wire_type == 5:
            if pos + 4 > end:
                return "truncated ONNX graph 32-bit field"
            pos += 4
            handle.seek(pos)
        else:
            return f"invalid ONNX graph wire type {wire_type}"
    return None if has_content else "empty ONNX graph"


def _validate_onnx_file(path: Path, size: int) -> str | None:
    """Validate ONNX ModelProto and GraphProto protobuf framing without loading weights."""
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
                    if field_num == 7:
                        graph_err = _validate_onnx_graph(handle, pos, pos + length)
                        if graph_err is not None:
                            return graph_err
                        has_graph = True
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
    tensor_count = 0
    intervals: list[tuple[int, int, str]] = []
    for key, value in header.items():
        if key == "__metadata__":
            continue
        tensor_count += 1
        if not isinstance(value, dict) or "data_offsets" not in value:
            return f"malformed tensor entry {key!r}"
        offsets = value["data_offsets"]
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(x, int) and not isinstance(x, bool) for x in offsets)
            or offsets[0] < 0
            or offsets[1] < offsets[0]
        ):
            return f"invalid tensor offsets for {key!r}"
        dtype = value.get("dtype")
        if not isinstance(dtype, str) or dtype not in _SAFETENSORS_DTYPE_BITS:
            return f"unsupported or missing tensor dtype {dtype!r} for {key!r}"
        shape = value.get("shape")
        if not isinstance(shape, list) or not all(
            isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape
        ):
            return f"missing or invalid tensor shape for {key!r}"
        total_bits = math.prod(shape) * _SAFETENSORS_DTYPE_BITS[dtype]
        if total_bits % 8 != 0 or offsets[1] - offsets[0] != total_bits // 8:
            return (
                f"tensor {key!r} byte length {offsets[1] - offsets[0]} "
                f"does not match {dtype}{shape} ({total_bits / 8:g} bytes)"
            )
        intervals.append((offsets[0], offsets[1], key))
    if tensor_count == 0:
        return "empty safetensors (no tensors)"
    intervals.sort(key=lambda item: (item[0], item[1]))
    cursor = 0
    for start, end, key in intervals:
        if start < cursor:
            return f"overlapping tensor offsets for {key!r}"
        if start > cursor:
            return f"gap in safetensors data before {key!r}"
        cursor = end
    expected = 8 + header_len + cursor
    if expected > size:
        return f"truncated safetensors (expected {expected} bytes, got {size})"
    if expected < size:
        return f"trailing uncovered safetensors data (expected {expected} bytes, got {size})"
    return None


def _validate_npz_file(path: Path) -> str | None:
    try:
        with zipfile.ZipFile(path) as zf:
            if not zf.namelist():
                return "empty npz archive"
            bad = zf.testzip()
            if bad is not None:
                return f"corrupt archive entry {bad!r}"
    except (OSError, zipfile.BadZipFile, zlib.error, RuntimeError, ValueError) as exc:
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


def _gguf_tensor_bytes(dims: Sequence[int], ggml_type: int) -> int | None:
    if any(d == 0 for d in dims):
        return None
    n_elements = math.prod(dims) if dims else 0
    if n_elements <= 0:
        return 0
    info = _GGML_TYPE_INFO.get(ggml_type)
    if info is None:
        # Newer llama.cpp releases add GGML enum values (e.g. 40-43, 143).
        # Reject clearly corrupt IDs (> 255), while requiring at least 1 byte
        # at the tensor offset for newer plausible GGML types.
        return 1 if ggml_type <= 255 else None
    block_elems, block_bytes = info
    return ((n_elements + block_elems - 1) // block_elems) * block_bytes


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
            if tensor_count == 0:
                return "empty GGUF (0 tensors)"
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
            max_end = 0
            for _ in range(tensor_count):
                raw_nlen = handle.read(8)
                if len(raw_nlen) < 8:
                    return "truncated GGUF tensor table"
                nlen = struct.unpack("<Q", raw_nlen)[0]
                if handle.tell() + nlen + 4 > size:
                    return "truncated GGUF tensor table"
                handle.seek(nlen, os.SEEK_CUR)
                n_dims = struct.unpack("<I", handle.read(4))[0]
                if n_dims > 16 or handle.tell() + n_dims * 8 + 12 > size:
                    return "truncated GGUF tensor table"
                dims = struct.unpack(f"<{n_dims}Q", handle.read(n_dims * 8)) if n_dims else ()
                ggml_type, offset = struct.unpack("<IQ", handle.read(12))
                if any(d == 0 for d in dims):
                    return "invalid GGUF tensor dimension 0"
                tensor_bytes = _gguf_tensor_bytes(dims, ggml_type)
                if tensor_bytes is None:
                    return f"unsupported GGUF tensor type {ggml_type}"
                tensor_end = offset + tensor_bytes
                if tensor_end > max_end:
                    max_end = tensor_end
            header_end = handle.tell()
            data_start = ((header_end + alignment - 1) // alignment) * alignment
            if data_start + max_end > size:
                return (
                    f"truncated GGUF weights (expected >= {data_start + max_end} bytes, got {size})"
                )
    except (OSError, struct.error, ValueError) as exc:
        return f"corrupt GGUF ({type(exc).__name__})"
    return None


def _validate_json_file(path: Path, size: int) -> str | None:
    if size <= _LARGE_JSON_BYTES:
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            return f"corrupt JSON ({type(exc).__name__})"
        return None
    # Large JSON (e.g. 34 MB tokenizer.json): verify UTF-8 framing & matching root brackets
    # at start and end so truncated downloads fail immediately without multi-second parses.
    try:
        with path.open("rb") as handle:
            head = handle.read(4096)
            handle.seek(max(size - 4096, 0))
            tail = handle.read(4096)
        if b"\x00" in head or b"\x00" in tail:
            return "corrupt JSON (NUL bytes)"
        head_text = head.decode("utf-8", errors="ignore").lstrip("\ufeff \t\r\n")
        tail_text = tail.decode("utf-8", errors="ignore").rstrip(" \t\r\n")
        if not head_text or not tail_text:
            return "corrupt JSON (empty)"
        if (head_text[0], tail_text[-1]) not in (("{", "}"), ("[", "]")):
            return "truncated JSON (unclosed root)"
    except OSError as exc:
        return f"unreadable ({exc.strerror or type(exc).__name__})"
    return None


def validate_cached_file(path: Path) -> str | None:
    """Return a short problem string if cached file *path* is missing or damaged, else ``None``.

    Performs fast structural validation (no network calls, no full-weight hashing,
    compatible with Xet-named HF cache blobs): checks non-empty size, valid JSON,
    ONNX protobuf & graph framing, safetensors header & tensor bounds, NPZ zip CRCs,
    and GGUF header & final tensor extents.
    """
    try:
        if not path.exists():
            return "broken link" if path.is_symlink() else "missing file"
        if not path.is_file():
            return "not a regular file"
        st = path.stat()
        size = st.st_size
        suffix = path.suffix.lower()
        cache_key = (str(path.resolve()), suffix, size, st.st_mtime_ns)
    except OSError as exc:
        return f"unreadable ({exc.strerror or type(exc).__name__})"
    if size == 0:
        return "empty file (0 bytes)"
    if cache_key in _VALIDATION_CACHE:
        return _VALIDATION_CACHE[cache_key]
    result: str | None = None
    if suffix == ".json":
        result = _validate_json_file(path, size)
    elif suffix == ".onnx":
        result = _validate_onnx_file(path, size)
    elif suffix == ".safetensors":
        result = _validate_safetensors_file(path, size)
    elif suffix == ".npz":
        result = _validate_npz_file(path)
    elif suffix == ".gguf":
        result = _validate_gguf_file(path, size)
    if len(_VALIDATION_CACHE) > 2048:
        _VALIDATION_CACHE.clear()
    _VALIDATION_CACHE[cache_key] = result
    return result


def safe_snapshot_child(snapshot: Path, rel: str | Path) -> Path | None:
    """Return ``snapshot / rel`` only if strictly contained within *snapshot*.

    Rejects absolute paths, ``..`` traversal, and symlinked parent directories
    that escape *snapshot*. A file that is itself a leaf symlink is allowed
    wherever its blob lives (for example ``hub/blobs`` linked to another disk
    or a shared cache); its content is still validated, and repair never
    unlinks files on disk.
    """
    try:
        rel_path = Path(rel)
    except TypeError:
        return None
    if not str(rel) or rel_path.is_absolute() or ".." in rel_path.parts:
        return None
    try:
        snap_root = snapshot.resolve()
        candidate = snapshot / rel_path
        if not candidate.parent.resolve().is_relative_to(snap_root):
            return None
    except OSError:
        return None
    return candidate


def validate_cached_snapshot(
    snapshot: Path,
    *,
    required_files: Sequence[str] = (),
) -> tuple[str | None, list[Path]]:
    """Validate all weight/JSON files strictly contained in *snapshot*.

    Returns ``(problem, damaged_paths)`` where ``problem`` is ``None`` if the
    snapshot holds at least one valid weight file and zero damaged files. Every
    returned path in ``damaged_paths`` is guaranteed to have its resolved parent
    inside *snapshot*.
    """
    if not snapshot.is_dir():
        return "snapshot directory missing", []
    damaged: list[Path] = []
    first_problem: str | None = None

    def _record_problem(msg: str, path: Path | None = None) -> None:
        nonlocal first_problem
        if first_problem is None:
            first_problem = msg
        if path is not None and path not in damaged:
            damaged.append(path)

    def _check(file_path: Path) -> None:
        err = validate_cached_file(file_path)
        if err is not None:
            _record_problem(f"{file_path.name}: {err}", file_path)

    for rel in required_files:
        safe = safe_snapshot_child(snapshot, rel)
        if safe is None:
            _record_problem(f"uncontained required file {rel!r}")
        else:
            _check(safe)

    index_path = safe_snapshot_child(snapshot, "model.safetensors.index.json")
    if index_path is not None and (index_path.exists() or index_path.is_symlink()):
        _check(index_path)
        if index_path not in damaged:
            try:
                index_data = json.loads(index_path.read_text(encoding="utf-8"))
                weight_map = index_data.get("weight_map")
                if not isinstance(weight_map, dict) or not weight_map:
                    _record_problem(f"{index_path.name}: empty weight_map", index_path)
                else:
                    shards = set(weight_map.values())
                    for shard in sorted(shards, key=str):
                        if not isinstance(shard, str):
                            _record_problem(
                                f"{index_path.name}: invalid shard entry {shard!r}", index_path
                            )
                            continue
                        safe_shard = safe_snapshot_child(snapshot, shard)
                        if safe_shard is None:
                            _record_problem(
                                f"{index_path.name}: uncontained shard path {shard!r}", index_path
                            )
                            continue
                        _check(safe_shard)
            except (OSError, ValueError, AttributeError, TypeError) as exc:
                _record_problem(
                    f"{index_path.name}: invalid index ({type(exc).__name__})", index_path
                )

    weight_count = 0
    seen = set(damaged)
    try:
        entries = sorted(snapshot.rglob("*"))
    except OSError as exc:
        return f"cannot read snapshot ({exc.strerror or type(exc).__name__})", damaged
    for entry in entries:
        if entry.is_dir() and not entry.is_symlink():
            continue
        try:
            rel_entry = entry.relative_to(snapshot)
        except ValueError:
            continue
        safe_entry = safe_snapshot_child(snapshot, rel_entry)
        if safe_entry is None:
            _record_problem(f"{entry.name}: uncontained snapshot path")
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
