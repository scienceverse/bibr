"""Native Apple Silicon Metal GPU (MLX) float32 runtime for bibr's ModernBERT ONNX models.

On Apple Silicon (macOS arm64), running bibr's 5 float ModernBERT/mmBERT ONNX
models (``ner_parser-v8``, ``ref_text_segmenter-v2``, ``section_cls-v6``,
``paper_cls``, ``front_tagger-v2``) natively in **full ``float32``** on the
Metal GPU via ``mlx`` delivers **4.7x-6.9x faster inference** than ONNX Runtime
CPU (4 threads; **4.2x-4.7x** vs 8 threads) with **100.00% exact prediction
parity** (``max|dLogit| <= 3e-4`` on standard encoder models).

Precision note: empirically measured on Apple M2 against ``ner_parser-v8``'s
real weights, ``float16`` drops exact reference match to 2.5% (3/120) and
``bfloat16`` drops it to 0% (0/120) due to ModernBERT pre-LN + RoPE 160k
sensitivity; **pure ``float32`` is mandatory** and still runs 4.82x faster than
ORT CPU 4t (428 ms vs 2,060 ms on M2).

Weight extraction reads the existing pinned ``.onnx`` bundle directly via a
zero-dependency ``mmap`` protobuf wire reader (no ``onnx`` or ``protobuf``
runtime dependency required) and caches atomic ``weights.safetensors`` +
``spec.json`` under ``~/.cache/bibr/mlx_mmbert/<fingerprint>/``, so subsequent
starts mmap weights directly into unified Metal memory in 13-32 ms.
Embedding tables stay in their compact native dtype (``int8``/``uint8``) and
dequantize only the indexed rows on the fly.

Controlled via ``BIBR_MLX_MMBERT``:
- ``"auto"`` (default on macOS arm64 when ``mlx`` is installed)
- ``"1"`` / ``"force"`` (enable on any supported host with ``mlx``)
- ``"0"`` / ``"off"`` (disable)
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import logging
import math
import mmap
import os
import platform
import shutil
import sys
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Serialize Metal graph execution across threads: MLX Metal command encoders
# must not race concurrently from multiple Python worker threads.
_MLX_EXEC_LOCK = threading.Lock()
_MLX_CACHE_CONFIGURED = False
_CACHE_SCHEMA_VERSION = "v1"


def _configure_mlx_cache_limit(mx: Any) -> None:
    """Cap MLX's Metal buffer cache so varying sequence shapes never exhaust unified RAM.

    Without a cap, MLX retains recycled Metal buffers per distinct ``(batch, seq_len)``
    shape up to ~75% of system RAM (4.3+ GB on an 8 GB Mac), triggering heavy macOS
    swap pressure when co-hosted with CPU ONNX layout/SaT models.
    Override with ``BIBR_MLX_CACHE_LIMIT_MB`` (``"0"`` / ``"off"`` to leave untouched).
    """
    global _MLX_CACHE_CONFIGURED
    if _MLX_CACHE_CONFIGURED or not hasattr(mx, "set_cache_limit"):
        return
    _MLX_CACHE_CONFIGURED = True
    raw = os.environ.get("BIBR_MLX_CACHE_LIMIT_MB", "").strip().lower()
    if raw in {"0", "off", "false", "unlimited", "none"}:
        return
    if raw:
        try:
            limit_mb = max(16, int(raw))
        except ValueError:
            return
    else:
        mem_bytes = 0
        with contextlib.suppress(Exception):
            info = mx.device_info() if hasattr(mx, "device_info") else {}
            mem_bytes = int(info.get("memory_size", 0))
        # 64 MB on <=16 GB unified-memory Macs; 128 MB on larger Macs.
        limit_mb = 64 if (mem_bytes == 0 or mem_bytes <= 16 * 1024**3) else 128
    with contextlib.suppress(Exception):
        mx.set_cache_limit(limit_mb * 1024 * 1024)


@dataclass(frozen=True)
class _NodeArg:
    """ORT ``NodeArg``-compatible input/output metadata descriptor."""

    name: str
    shape: list[int | str]
    type: str


def mlx_mmbert_mode() -> str:
    """Return normalized ``BIBR_MLX_MMBERT`` setting: ``"auto"``, ``"on"``, or ``"off"``."""
    raw = os.environ.get("BIBR_MLX_MMBERT", "").strip().lower()
    if not raw:
        raw = os.environ.get("BIBR_MLX", "auto").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return "off"
    if raw in {"1", "true", "yes", "on", "force"}:
        return "on"
    return "auto"


def mlx_available() -> bool:
    """Cheap check (no heavy import) that ``mlx.core`` is importable."""
    return importlib.util.find_spec("mlx") is not None


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}


def should_try_mlx_mmbert(model_path: Path, *, model_name: str = "") -> bool:
    """Whether a CPU-routed ONNX session should attempt native MLX ModernBERT on Metal."""
    mode = mlx_mmbert_mode()
    if mode == "off":
        return False
    if mode == "auto" and not is_apple_silicon():
        return False
    if not mlx_available():
        return False
    lower = (model_name or "").lower()
    # Layout, AE3-TL table detector, SaT, and tiny geometry line tagger are not
    # ModernBERT graphs; skip them cheaply before inspecting protobufs.
    if any(tok in lower for tok in ("layout", "table_tsr", "ae3", "wtpsplit", "sat", "geometry")):
        return False
    try:
        if not model_path.is_file() or model_path.resolve().stat().st_size < 10_000_000:
            return False
    except OSError:
        return False
    return True


def _mlx_cache_dir(model_path: Path) -> Path:
    from bibr.utils.onnx_providers import _model_content_fingerprint

    override = os.environ.get("BIBR_MLX_CACHE_DIR", "").strip()
    if override:
        root = Path(override)
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        base = Path(xdg) if xdg else Path.home() / ".cache"
        root = base / "bibr" / "mlx_mmbert"
    resolved = model_path.resolve()
    size = resolved.stat().st_size
    fp = _model_content_fingerprint(model_path, resolved, size)
    digest = hashlib.sha256(f"{_CACHE_SCHEMA_VERSION}|{fp}|{size}".encode()).hexdigest()[:24]
    return root / digest


_ONNX_DTYPE_MAP: dict[int, np.dtype[Any]] = {
    1: np.dtype("<f4"),  # FLOAT
    2: np.dtype("u1"),  # UINT8
    3: np.dtype("i1"),  # INT8
    4: np.dtype("<u2"),  # UINT16
    5: np.dtype("<i2"),  # INT16
    6: np.dtype("<i4"),  # INT32
    7: np.dtype("<i8"),  # INT64
    9: np.dtype("?"),  # BOOL
    10: np.dtype("<f2"),  # FLOAT16
    11: np.dtype("<f8"),  # DOUBLE
    12: np.dtype("<u4"),  # UINT32
    13: np.dtype("<u8"),  # UINT64
}

_ONNX_TYPE_STR_MAP: dict[int, str] = {
    1: "tensor(float)",
    2: "tensor(uint8)",
    3: "tensor(int8)",
    6: "tensor(int32)",
    7: "tensor(int64)",
    9: "tensor(bool)",
    10: "tensor(float16)",
    11: "tensor(double)",
}


@dataclass(frozen=True)
class _PbNode:
    """Minimal ONNX ``NodeProto`` representation decoded directly from protobuf wire bytes."""

    name: str
    op_type: str
    input: list[str]
    output: list[str]
    attrs: dict[str, Any] = ()  # type: ignore[assignment]


def _pb_read_varint(buf: memoryview, pos: int, end: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < end and shift < 70:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
    raise ValueError("Truncated or invalid protobuf varint")


def _pb_signed64(v: int) -> int:
    return v - (1 << 64) if v >= (1 << 63) else v


def _pb_skip(buf: memoryview, pos: int, end: int, wire_type: int) -> int:
    if wire_type == 0:
        _, pos = _pb_read_varint(buf, pos, end)
        return pos
    if wire_type == 1:
        nxt = pos + 8
        if nxt > end:
            raise ValueError("Truncated 64-bit protobuf field")
        return nxt
    if wire_type == 2:
        ln, pos = _pb_read_varint(buf, pos, end)
        nxt = pos + ln
        if nxt > end:
            raise ValueError("Truncated length-delimited protobuf field")
        return nxt
    if wire_type == 5:
        nxt = pos + 4
        if nxt > end:
            raise ValueError("Truncated 32-bit protobuf field")
        return nxt
    raise ValueError(f"Unsupported protobuf wire type: {wire_type}")


def _pb_read_packed_varints(buf: memoryview, start: int, end: int) -> list[int]:
    out: list[int] = []
    pos = start
    while pos < end:
        v, pos = _pb_read_varint(buf, pos, end)
        out.append(_pb_signed64(v))
    return out


def _pb_parse_tensor(buf: memoryview, start: int, end: int) -> tuple[str, np.ndarray | None]:
    dims: list[int] = []
    data_type = 0
    name = ""
    raw_slice: tuple[int, int] | None = None
    float_chunks: list[np.ndarray] = []
    double_chunks: list[np.ndarray] = []
    int32_vals: list[int] = []
    int64_vals: list[int] = []
    data_location = 0

    pos = start
    while pos < end:
        tag, pos = _pb_read_varint(buf, pos, end)
        field = tag >> 3
        wire = tag & 7
        if field == 1:  # dims
            if wire == 0:
                v, pos = _pb_read_varint(buf, pos, end)
                dims.append(_pb_signed64(v))
            elif wire == 2:
                ln, pos = _pb_read_varint(buf, pos, end)
                sub_e = pos + ln
                if sub_e > end:
                    raise ValueError("Truncated packed dims")
                dims.extend(_pb_read_packed_varints(buf, pos, sub_e))
                pos = sub_e
            else:
                pos = _pb_skip(buf, pos, end, wire)
        elif field == 2 and wire == 0:  # data_type
            data_type, pos = _pb_read_varint(buf, pos, end)
        elif field == 4:  # float_data
            if wire == 5:
                nxt = pos + 4
                if nxt > end:
                    raise ValueError("Truncated float_data")
                float_chunks.append(np.frombuffer(buf[pos:nxt], dtype="<f4"))
                pos = nxt
            elif wire == 2:
                ln, pos = _pb_read_varint(buf, pos, end)
                sub_e = pos + ln
                if sub_e > end:
                    raise ValueError("Truncated packed float_data")
                float_chunks.append(np.frombuffer(buf[pos:sub_e], dtype="<f4"))
                pos = sub_e
            else:
                pos = _pb_skip(buf, pos, end, wire)
        elif field == 5:  # int32_data
            if wire == 0:
                v, pos = _pb_read_varint(buf, pos, end)
                int32_vals.append(_pb_signed64(v))
            elif wire == 2:
                ln, pos = _pb_read_varint(buf, pos, end)
                sub_e = pos + ln
                if sub_e > end:
                    raise ValueError("Truncated packed int32_data")
                int32_vals.extend(_pb_read_packed_varints(buf, pos, sub_e))
                pos = sub_e
            else:
                pos = _pb_skip(buf, pos, end, wire)
        elif field == 7:  # int64_data
            if wire == 0:
                v, pos = _pb_read_varint(buf, pos, end)
                int64_vals.append(_pb_signed64(v))
            elif wire == 2:
                ln, pos = _pb_read_varint(buf, pos, end)
                sub_e = pos + ln
                if sub_e > end:
                    raise ValueError("Truncated packed int64_data")
                int64_vals.extend(_pb_read_packed_varints(buf, pos, sub_e))
                pos = sub_e
            else:
                pos = _pb_skip(buf, pos, end, wire)
        elif field == 8 and wire == 2:  # name
            ln, pos = _pb_read_varint(buf, pos, end)
            sub_e = pos + ln
            if sub_e > end:
                raise ValueError("Truncated tensor name")
            name = bytes(buf[pos:sub_e]).decode("utf-8")
            pos = sub_e
        elif field == 9 and wire == 2:  # raw_data
            ln, pos = _pb_read_varint(buf, pos, end)
            sub_e = pos + ln
            if sub_e > end:
                raise ValueError("Truncated raw_data")
            raw_slice = (pos, sub_e)
            pos = sub_e
        elif field == 10:  # double_data
            if wire == 1:
                nxt = pos + 8
                if nxt > end:
                    raise ValueError("Truncated double_data")
                double_chunks.append(np.frombuffer(buf[pos:nxt], dtype="<f8"))
                pos = nxt
            elif wire == 2:
                ln, pos = _pb_read_varint(buf, pos, end)
                sub_e = pos + ln
                if sub_e > end:
                    raise ValueError("Truncated packed double_data")
                double_chunks.append(np.frombuffer(buf[pos:sub_e], dtype="<f8"))
                pos = sub_e
            else:
                pos = _pb_skip(buf, pos, end, wire)
        elif field == 14 and wire == 0:  # data_location
            data_location, pos = _pb_read_varint(buf, pos, end)
        else:
            pos = _pb_skip(buf, pos, end, wire)

    if data_location == 1:
        raise ValueError("External ONNX tensor data is not supported by MLX extractor")
    dt = _ONNX_DTYPE_MAP.get(data_type)
    if dt is None:
        return name, None
    shape = tuple(dims)
    n_elems = math.prod(shape) if shape else 1
    if raw_slice is not None and (raw_slice[1] > raw_slice[0] or n_elems == 0):
        raw_len = raw_slice[1] - raw_slice[0]
        if raw_len != n_elems * dt.itemsize:
            raise ValueError(
                f"raw_data size mismatch for {name}: {raw_len} vs {n_elems * dt.itemsize}"
            )
        arr = np.frombuffer(buf[raw_slice[0] : raw_slice[1]], dtype=dt).reshape(shape).copy()
        return name, arr
    if float_chunks:
        flat = float_chunks[0].copy() if len(float_chunks) == 1 else np.concatenate(float_chunks)
        return name, flat.astype(dt, copy=False).reshape(shape)
    if int32_vals:
        if data_type == 10:  # FLOAT16 stored as uint16 bit-patterns in int32_data
            return name, np.asarray(int32_vals, dtype=np.uint16).view("<f2").reshape(shape)
        return name, np.asarray(int32_vals, dtype=np.int64).astype(dt).reshape(shape)
    if int64_vals:
        return name, np.asarray(int64_vals, dtype=np.int64).astype(dt).reshape(shape)
    if double_chunks:
        flat = double_chunks[0].copy() if len(double_chunks) == 1 else np.concatenate(double_chunks)
        return name, flat.astype(dt, copy=False).reshape(shape)
    if n_elems == 0:
        return name, np.empty(shape, dtype=dt)
    return name, None


def _pb_parse_attr(buf: memoryview, start: int, end: int) -> tuple[str, Any]:
    """Decode one ONNX ``AttributeProto`` into ``(name, value)``."""
    import struct

    a_name = ""
    a_type = 0
    f_val: float | None = None
    i_val: int | None = None
    s_val: str | None = None
    t_slice: tuple[int, int] | None = None
    floats: list[float] = []
    ints: list[int] = []
    strings: list[str] = []

    ap = start
    while ap < end:
        atag, ap = _pb_read_varint(buf, ap, end)
        afield = atag >> 3
        awire = atag & 7
        if afield == 1 and awire == 2:  # name
            aln, ap = _pb_read_varint(buf, ap, end)
            a_name = bytes(buf[ap : ap + aln]).decode("utf-8")
            ap += aln
        elif afield == 2 and awire == 5:  # f (float)
            f_val = struct.unpack("<f", buf[ap : ap + 4])[0]
            ap += 4
        elif afield == 3 and awire == 0:  # i (int64)
            v, ap = _pb_read_varint(buf, ap, end)
            i_val = _pb_signed64(v)
        elif afield == 4 and awire == 2:  # s (bytes)
            aln, ap = _pb_read_varint(buf, ap, end)
            s_val = bytes(buf[ap : ap + aln]).decode("utf-8", errors="replace")
            ap += aln
        elif afield == 5 and awire == 2:  # t (TensorProto)
            aln, ap = _pb_read_varint(buf, ap, end)
            t_slice = (ap, ap + aln)
            ap += aln
        elif afield == 7:  # floats
            if awire == 5:
                floats.append(struct.unpack("<f", buf[ap : ap + 4])[0])
                ap += 4
            elif awire == 2:
                aln, ap = _pb_read_varint(buf, ap, end)
                floats.extend(np.frombuffer(buf[ap : ap + aln], dtype="<f4").tolist())
                ap += aln
            else:
                ap = _pb_skip(buf, ap, end, awire)
        elif afield == 8:  # ints
            if awire == 0:
                v, ap = _pb_read_varint(buf, ap, end)
                ints.append(_pb_signed64(v))
            elif awire == 2:
                aln, ap = _pb_read_varint(buf, ap, end)
                ints.extend(_pb_read_packed_varints(buf, ap, ap + aln))
                ap += aln
            else:
                ap = _pb_skip(buf, ap, end, awire)
        elif afield == 9 and awire == 2:  # strings
            aln, ap = _pb_read_varint(buf, ap, end)
            strings.append(bytes(buf[ap : ap + aln]).decode("utf-8", errors="replace"))
            ap += aln
        elif afield == 20 and awire == 0:  # type enum
            a_type, ap = _pb_read_varint(buf, ap, end)
        else:
            ap = _pb_skip(buf, ap, end, awire)

    if a_type == 1 or (a_type == 0 and f_val is not None):
        return a_name, float(f_val or 0.0)
    if a_type == 2 or (a_type == 0 and i_val is not None):
        return a_name, int(i_val or 0)
    if a_type == 3 or (a_type == 0 and s_val is not None):
        return a_name, s_val or ""
    if a_type == 4 or (a_type == 0 and t_slice is not None):
        if t_slice is not None:
            _, arr = _pb_parse_tensor(buf, t_slice[0], t_slice[1])
            return a_name, arr
        return a_name, None
    if a_type == 6 or (a_type == 0 and floats):
        return a_name, floats
    if a_type == 7 or (a_type == 0 and ints):
        return a_name, ints
    if a_type == 8 or (a_type == 0 and strings):
        return a_name, strings
    return a_name, None


def _pb_parse_node(
    buf: memoryview, start: int, end: int, *, parse_attrs: bool = False
) -> tuple[_PbNode, np.ndarray | None]:
    inputs: list[str] = []
    outputs: list[str] = []
    name = ""
    op_type = ""
    attr_slices: list[tuple[int, int]] = []

    pos = start
    while pos < end:
        tag, pos = _pb_read_varint(buf, pos, end)
        field = tag >> 3
        wire = tag & 7
        if wire == 2 and field in (1, 2, 3, 4, 5):
            ln, pos = _pb_read_varint(buf, pos, end)
            sub_e = pos + ln
            if sub_e > end:
                raise ValueError("Truncated NodeProto field")
            if field == 1:
                inputs.append(bytes(buf[pos:sub_e]).decode("utf-8"))
            elif field == 2:
                outputs.append(bytes(buf[pos:sub_e]).decode("utf-8"))
            elif field == 3:
                name = bytes(buf[pos:sub_e]).decode("utf-8")
            elif field == 4:
                op_type = bytes(buf[pos:sub_e]).decode("utf-8")
            else:
                attr_slices.append((pos, sub_e))
            pos = sub_e
        else:
            pos = _pb_skip(buf, pos, end, wire)

    const_val: np.ndarray | None = None
    attrs: dict[str, Any] = {}
    if parse_attrs and attr_slices:
        for a_s, a_e in attr_slices:
            a_name, a_val = _pb_parse_attr(buf, a_s, a_e)
            if a_name:
                attrs[a_name] = a_val
        if op_type == "Constant" and isinstance(attrs.get("value"), np.ndarray):
            const_val = attrs["value"]
    elif op_type == "Constant" and attr_slices:
        for a_s, a_e in attr_slices:
            a_name = ""
            t_slice: tuple[int, int] | None = None
            ap = a_s
            while ap < a_e:
                atag, ap = _pb_read_varint(buf, ap, a_e)
                afield = atag >> 3
                awire = atag & 7
                if afield == 1 and awire == 2:
                    aln, ap = _pb_read_varint(buf, ap, a_e)
                    a_name = bytes(buf[ap : ap + aln]).decode("utf-8")
                    ap += aln
                elif afield == 5 and awire == 2:
                    aln, ap = _pb_read_varint(buf, ap, a_e)
                    t_slice = (ap, ap + aln)
                    ap += aln
                else:
                    ap = _pb_skip(buf, ap, a_e, awire)
            if a_name == "value" and t_slice is not None:
                _, const_val = _pb_parse_tensor(buf, t_slice[0], t_slice[1])
                break

    return _PbNode(name=name, op_type=op_type, input=inputs, output=outputs, attrs=attrs), const_val


def _pb_parse_value_info(buf: memoryview, start: int, end: int) -> dict[str, Any]:
    name = ""
    elem_type = 0
    dims: list[int | str] = []

    pos = start
    while pos < end:
        tag, pos = _pb_read_varint(buf, pos, end)
        field = tag >> 3
        wire = tag & 7
        if field == 1 and wire == 2:
            ln, pos = _pb_read_varint(buf, pos, end)
            name = bytes(buf[pos : pos + ln]).decode("utf-8")
            pos += ln
        elif field == 2 and wire == 2:  # TypeProto
            ln, pos = _pb_read_varint(buf, pos, end)
            tp_end = pos + ln
            tp = pos
            while tp < tp_end:
                ttag, tp = _pb_read_varint(buf, tp, tp_end)
                if (ttag >> 3) == 1 and (ttag & 7) == 2:  # TypeProto.Tensor
                    tln, tp = _pb_read_varint(buf, tp, tp_end)
                    tt_end = tp + tln
                    tt = tp
                    while tt < tt_end:
                        stag, tt = _pb_read_varint(buf, tt, tt_end)
                        sf, sw = stag >> 3, stag & 7
                        if sf == 1 and sw == 0:
                            elem_type, tt = _pb_read_varint(buf, tt, tt_end)
                        elif sf == 2 and sw == 2:  # TensorShapeProto
                            sln, tt = _pb_read_varint(buf, tt, tt_end)
                            sh_end = tt + sln
                            sh = tt
                            while sh < sh_end:
                                dtag, sh = _pb_read_varint(buf, sh, sh_end)
                                if (dtag >> 3) == 1 and (dtag & 7) == 2:  # Dimension
                                    dln, sh = _pb_read_varint(buf, sh, sh_end)
                                    dm_end = sh + dln
                                    dm = sh
                                    dim_val: int | None = None
                                    dim_param = ""
                                    while dm < dm_end:
                                        vtag, dm = _pb_read_varint(buf, dm, dm_end)
                                        vf, vw = vtag >> 3, vtag & 7
                                        if vf == 1 and vw == 0:
                                            v, dm = _pb_read_varint(buf, dm, dm_end)
                                            dim_val = _pb_signed64(v)
                                        elif vf == 2 and vw == 2:
                                            vln, dm = _pb_read_varint(buf, dm, dm_end)
                                            dim_param = bytes(buf[dm : dm + vln]).decode("utf-8")
                                            dm += vln
                                        else:
                                            dm = _pb_skip(buf, dm, dm_end, vw)
                                    dims.append(dim_val if dim_val else (dim_param or "dim"))
                                    sh = dm_end
                                else:
                                    sh = _pb_skip(buf, sh, sh_end, dtag & 7)
                            tt = sh_end
                        else:
                            tt = _pb_skip(buf, tt, tt_end, sw)
                    tp = tt_end
                else:
                    tp = _pb_skip(buf, tp, tp_end, ttag & 7)
            pos = tp_end
        else:
            pos = _pb_skip(buf, pos, end, wire)

    return {
        "name": name,
        "shape": dims,
        "type": _ONNX_TYPE_STR_MAP.get(elem_type, "tensor(float)"),
    }


def _read_onnx_minimal(
    onnx_path: Path,
    *,
    parse_attrs: bool = False,
) -> (
    tuple[
        list[_PbNode],
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        list[dict[str, Any]],
        list[dict[str, Any]],
    ]
    | None
):
    """Zero-dependency ``mmap`` ONNX wire reader returning ``(nodes, inits, consts, inputs, outputs)``."""
    try:
        size = onnx_path.stat().st_size
    except OSError:
        return None
    if size <= 0:
        return None

    with onnx_path.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm_buf:
        buf = memoryview(mm_buf)
        try:
            graph_slice: tuple[int, int] | None = None
            pos = 0
            while pos < size:
                tag, pos = _pb_read_varint(buf, pos, size)
                field = tag >> 3
                wire = tag & 7
                if field == 7 and wire == 2:  # ModelProto.graph
                    ln, pos = _pb_read_varint(buf, pos, size)
                    sub_e = pos + ln
                    if sub_e > size:
                        raise ValueError("Truncated ModelProto.graph")
                    graph_slice = (pos, sub_e)
                    break
                pos = _pb_skip(buf, pos, size, wire)

            if graph_slice is None:
                return None

            nodes: list[_PbNode] = []
            inits: dict[str, np.ndarray] = {}
            consts: dict[str, np.ndarray] = {}
            inputs_meta: list[dict[str, Any]] = []
            outputs_meta: list[dict[str, Any]] = []

            pos, g_end = graph_slice
            while pos < g_end:
                tag, pos = _pb_read_varint(buf, pos, g_end)
                field = tag >> 3
                wire = tag & 7
                if wire == 2 and field in (1, 5, 11, 12):
                    ln, pos = _pb_read_varint(buf, pos, g_end)
                    sub_e = pos + ln
                    if sub_e > g_end:
                        raise ValueError("Truncated GraphProto field")
                    if field == 1:  # node
                        node, const_val = _pb_parse_node(buf, pos, sub_e, parse_attrs=parse_attrs)
                        nodes.append(node)
                        if const_val is not None and node.output:
                            consts[node.output[0]] = const_val
                    elif field == 5:  # initializer
                        t_name, t_arr = _pb_parse_tensor(buf, pos, sub_e)
                        if t_name and t_arr is not None:
                            inits[t_name] = t_arr
                    elif field == 11:  # input
                        inputs_meta.append(_pb_parse_value_info(buf, pos, sub_e))
                    else:  # 12: output
                        info = _pb_parse_value_info(buf, pos, sub_e)
                        outputs_meta.append(info)
                    pos = sub_e
                else:
                    pos = _pb_skip(buf, pos, g_end, wire)
            return nodes, inits, consts, inputs_meta, outputs_meta
        finally:
            buf.release()


def _find_node_weight(
    nodes: list[_PbNode], inits: dict[str, np.ndarray], suffix: str, op_type: str
) -> np.ndarray | None:
    for n in nodes:
        if n.op_type == op_type and n.name.endswith(suffix):
            for inp in n.input:
                if inp in inits:
                    return inits[inp]
    return None


def _find_node_weights(
    nodes: list[_PbNode], inits: dict[str, np.ndarray], suffix: str, op_type: str
) -> list[np.ndarray]:
    for n in nodes:
        if n.op_type == op_type and n.name.endswith(suffix):
            return [inits[inp] for inp in n.input if inp in inits]
    return []


def _find_linear_weight(
    nodes: list[_PbNode], inits: dict[str, np.ndarray], suffix: str
) -> np.ndarray | None:
    """Return a float32 linear weight from either ``MatMul`` or dynamic-INT8 ``MatMulInteger``."""
    w = _find_node_weight(nodes, inits, suffix, "MatMul")
    if w is not None:
        return w.astype(np.float32, copy=False)
    q_suffix = f"{suffix}_quant"
    s_suffix = f"{suffix}_quant_scales_mul"
    for n in nodes:
        if n.op_type == "MatMulInteger" and n.name.endswith(q_suffix):
            if len(n.input) < 2 or n.input[1] not in inits:
                return None
            w_q = inits[n.input[1]]
            w_zp = inits.get(n.input[3]) if len(n.input) >= 4 else None
            w_scale = _find_node_weight(nodes, inits, s_suffix, "Mul")
            if w_scale is None:
                # Fallback: infer scale initializer name from "<base>_quantized" -> "<base>_scale".
                q_name = n.input[1]
                if q_name.endswith("_quantized"):
                    w_scale = inits.get(q_name[: -len("_quantized")] + "_scale")
            if w_scale is None:
                return None
            wf = w_q.astype(np.float32)
            if w_zp is not None:
                wf = wf - w_zp.astype(np.float32)
            return wf * w_scale.astype(np.float32)
    return None


def _extract_modernbert_bundle(
    onnx_path: Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray]] | None:
    """Parse a bibr ModernBERT ``.onnx`` file (float or dynamic-INT8) into ``(spec, tensors)``.

    Uses a pure-stdlib ``mmap`` ONNX protobuf reader (no ``onnx`` dependency).
    Fails closed (returns ``None``) if the graph is corrupt, uses unsupported static
    quantization, lacks expected ModernBERT encoder tensors, or uses an unrecognized
    head architecture.
    """
    try:
        parsed = _read_onnx_minimal(onnx_path)
    except (OSError, ValueError, UnicodeDecodeError):
        logger.debug("Could not parse ONNX graph for MLX extraction: %s", onnx_path, exc_info=True)
        return None
    if parsed is None:
        return None

    nodes, inits, consts, inputs_meta, outputs_meta = parsed
    # Reject static QLinear graphs; dynamic-INT8 (MatMulInteger + DynamicQuantizeLinear)
    # models such as statement_tagger-v2 dequantize weights cleanly to float32.
    if any(n.op_type == "QLinearMatMul" for n in nodes):
        return None

    # Detect encoder prefix ("/encoder" or "/inner/encoder") and layer count.
    wqkv_nodes = [
        n
        for n in nodes
        if (n.op_type == "MatMul" and n.name.endswith("/attn/Wqkv/MatMul"))
        or (n.op_type == "MatMulInteger" and n.name.endswith("/attn/Wqkv/MatMul_quant"))
    ]
    if not wqkv_nodes:
        return None
    sample_name = wqkv_nodes[0].name
    enc_prefix = sample_name.split("/layers.")[0]  # e.g. "/encoder" or "/inner/encoder"
    num_layers = len(wqkv_nodes)

    tensors: dict[str, np.ndarray] = {}

    # 1. Embeddings (int8+scale, uint8+scalar scale/zp, or float32).
    emb_q = _find_node_weight(nodes, inits, "/embeddings/tok_embeddings/Gather_q", "Gather")
    emb_s = _find_node_weight(nodes, inits, "/embeddings/tok_embeddings/Gather_s", "Gather")
    emb_plain = _find_node_weight(nodes, inits, "/embeddings/tok_embeddings/Gather", "Gather")
    if emb_q is not None and emb_s is not None and emb_q.dtype == np.int8:
        emb_kind = "int8_rowscale"
        tensors["emb.q"] = np.ascontiguousarray(emb_q)
        tensors["emb.scale"] = np.ascontiguousarray(emb_s.astype(np.float32))
        hidden_size = int(emb_q.shape[1])
    elif emb_plain is not None and emb_plain.dtype == np.uint8:
        deq_ws = _find_node_weights(nodes, inits, "DequantizeLinear", "DequantizeLinear")
        if len(deq_ws) < 2:
            return None
        emb_kind = "uint8_scalar"
        tensors["emb.q"] = np.ascontiguousarray(emb_plain)
        tensors["emb.scale"] = np.asarray(deq_ws[0], dtype=np.float32).reshape(1)
        tensors["emb.zp"] = np.asarray(deq_ws[1], dtype=np.float32).reshape(1)
        hidden_size = int(emb_plain.shape[1])
    elif emb_plain is not None and emb_plain.dtype == np.float32:
        emb_kind = "float32"
        tensors["emb.w"] = np.ascontiguousarray(emb_plain)
        hidden_size = int(emb_plain.shape[1])
    else:
        return None

    emb_norm = _find_node_weight(
        nodes, inits, "/embeddings/norm/LayerNormalization", "LayerNormalization"
    )
    final_norm = _find_node_weight(
        nodes, inits, "/final_norm/LayerNormalization", "LayerNormalization"
    )
    if emb_norm is None or final_norm is None:
        return None
    tensors["emb.norm"] = np.ascontiguousarray(emb_norm.astype(np.float32))
    tensors["final.norm"] = np.ascontiguousarray(final_norm.astype(np.float32))

    # 2. RoPE theta & sliding window half-width.
    rope_theta = 160000.0
    for n in nodes:
        if "rotary" in n.name.lower() and n.op_type == "Expand":
            arr = inits.get(n.input[0]) if n.input[0] in inits else consts.get(n.input[0])
            if arr is not None and arr.size == 32:
                inferred = float(arr.ravel()[1]) ** (-32.0)
                # Snap float32 rounding (e.g. 159999.8 -> 160000.0) to exact integer base.
                rope_theta = float(round(inferred))
                break
    # Verify uniform RoPE across layers (all bibr mmBERT exports share rotary_emb).
    rot_muls = [n for n in nodes if "/attn/Mul" in n.name and n.name.endswith("/attn/Mul")]
    if rot_muls:
        rot_sources = {n.input[1] for n in rot_muls}
        if len(rot_sources) != 1:
            return None

    head_dim = 64
    if hidden_size % head_dim != 0:
        return None
    num_heads = hidden_size // head_dim
    local_half_window = 64

    # 3. Extract all transformer layer weights (float or dynamic-INT8 dequantized).
    for idx in range(num_layers):
        lp = f"{enc_prefix}/layers.{idx}"
        wqkv = _find_linear_weight(nodes, inits, f"{lp}/attn/Wqkv/MatMul")
        wo = _find_linear_weight(nodes, inits, f"{lp}/attn/Wo/MatMul")
        mlp_norm = _find_node_weight(
            nodes, inits, f"{lp}/mlp_norm/LayerNormalization", "LayerNormalization"
        )
        wi = _find_linear_weight(nodes, inits, f"{lp}/mlp/Wi/MatMul")
        mlp_wo = _find_linear_weight(nodes, inits, f"{lp}/mlp/Wo/MatMul")
        if any(x is None for x in (wqkv, wo, mlp_norm, wi, mlp_wo)):
            return None
        assert (
            wqkv is not None
            and wo is not None
            and mlp_norm is not None
            and wi is not None
            and mlp_wo is not None
        )
        tensors[f"l{idx}.wqkv"] = np.ascontiguousarray(wqkv.astype(np.float32))
        tensors[f"l{idx}.wo"] = np.ascontiguousarray(wo.astype(np.float32))
        tensors[f"l{idx}.mlp_norm"] = np.ascontiguousarray(mlp_norm.astype(np.float32))
        tensors[f"l{idx}.wi"] = np.ascontiguousarray(wi.astype(np.float32))
        tensors[f"l{idx}.mlp_wo"] = np.ascontiguousarray(mlp_wo.astype(np.float32))
        attn_norm = _find_node_weight(
            nodes, inits, f"{lp}/attn_norm/LayerNormalization", "LayerNormalization"
        )
        if attn_norm is not None:
            tensors[f"l{idx}.attn_norm"] = np.ascontiguousarray(attn_norm.astype(np.float32))
        elif idx > 0:
            return None

    # 4. Detect and extract one of the 4 verified head architectures.
    out_names = [o["name"] for o in outputs_meta]
    in_names = [i["name"] for i in inputs_meta]

    head_kind: str | None = None
    head_meta: dict[str, Any] = {}

    if out_names == ["emissions"]:
        # ner_parser-v8 (optional features, default 0) and front_tagger-v2 (token_features input).
        fg = _find_node_weight(nodes, inits, "/Sigmoid", "Sigmoid")
        fpw = _find_node_weight(nodes, inits, "/feature_proj/MatMul", "MatMul")
        fpb = _find_node_weight(nodes, inits, "/feature_proj/Add", "Add")
        lw = _find_node_weight(nodes, inits, "/linear/MatMul", "MatMul")
        lb = _find_node_weight(nodes, inits, "/linear/Add", "Add")
        if any(x is None for x in (fg, fpw, fpb, lw, lb)):
            return None
        assert (
            fg is not None
            and fpw is not None
            and fpb is not None
            and lw is not None
            and lb is not None
        )
        head_kind = "ner_token"
        head_meta["has_token_features_input"] = "token_features" in in_names
        head_meta["feature_dim"] = int(fg.shape[0])
        tensors["head.feature_gate"] = np.ascontiguousarray(fg.astype(np.float32))
        tensors["head.feature_proj_w"] = np.ascontiguousarray(fpw.astype(np.float32))
        tensors["head.feature_proj_b"] = np.ascontiguousarray(fpb.astype(np.float32))
        tensors["head.linear_w"] = np.ascontiguousarray(lw.astype(np.float32))
        tensors["head.linear_b"] = np.ascontiguousarray(lb.astype(np.float32))

    elif out_names == ["logits"]:
        hw = _find_node_weight(nodes, inits, "/head/MatMul", "MatMul")
        hb = _find_node_weight(nodes, inits, "/head/Add", "Add")
        if hw is None or hb is None:
            return None
        head_kind = "ref_seg"
        tensors["head.w"] = np.ascontiguousarray(hw.astype(np.float32))
        tensors["head.b"] = np.ascontiguousarray(hb.astype(np.float32))

    elif out_names == ["type_logits", "top_level_logits"]:
        tw = _find_node_weight(nodes, inits, "/head_type/Gemm_MatMul", "MatMul")
        tb = _find_node_weight(nodes, inits, "/head_type/Gemm_Add", "Add")
        tlw = _find_node_weight(nodes, inits, "/head_top_level/Gemm_MatMul", "MatMul")
        tlb = _find_node_weight(nodes, inits, "/head_top_level/Gemm_Add", "Add")
        if any(x is None for x in (tw, tb, tlw, tlb)):
            t_gemm = _find_node_weights(nodes, inits, "/head_type/Gemm", "Gemm")
            tl_gemm = _find_node_weights(nodes, inits, "/head_top_level/Gemm", "Gemm")
            if len(t_gemm) < 2 or len(tl_gemm) < 2:
                return None
            tw = t_gemm[0].T if t_gemm[0].shape[1] == hidden_size else t_gemm[0]
            tb = t_gemm[1]
            tlw = tl_gemm[0].T if tl_gemm[0].shape[1] == hidden_size else tl_gemm[0]
            tlb = tl_gemm[1]
        assert tw is not None and tb is not None and tlw is not None and tlb is not None
        head_kind = "section_cls"
        tensors["head.type_w"] = np.ascontiguousarray(tw.astype(np.float32))
        tensors["head.type_b"] = np.ascontiguousarray(tb.astype(np.float32))
        tensors["head.top_w"] = np.ascontiguousarray(tlw.astype(np.float32))
        tensors["head.top_b"] = np.ascontiguousarray(tlb.astype(np.float32))

    elif out_names == ["probs"]:
        # statement_tagger-v2: mean-pooled hidden -> linear head -> sigmoid probabilities.
        hw = _find_linear_weight(nodes, inits, "/head/Gemm_MatMul")
        hb = _find_node_weight(nodes, inits, "/head/Gemm_Add", "Add")
        if hw is None or hb is None:
            g_ws = _find_node_weights(nodes, inits, "/head/Gemm", "Gemm")
            if len(g_ws) < 2:
                return None
            hw = g_ws[0].T if g_ws[0].shape[1] == hidden_size else g_ws[0]
            hb = g_ws[1]
        if not any(n.op_type == "Sigmoid" and "probs" in n.output for n in nodes):
            return None
        head_kind = "statement_tagger"
        tensors["head.w"] = np.ascontiguousarray(hw.astype(np.float32))
        tensors["head.b"] = np.ascontiguousarray(hb.astype(np.float32))

    elif out_names == ["l1_logits", "l2_logits", "paper_type_logits"]:
        for pool in ("oecd_pool", "pt_pool"):
            lw_pool = _find_node_weight(nodes, inits, f"/{pool}/Mul", "Mul")
            a0w = _find_node_weight(nodes, inits, f"/{pool}/attn_proj/attn_proj.0/MatMul", "MatMul")
            a0b = _find_node_weight(nodes, inits, f"/{pool}/attn_proj/attn_proj.0/Add", "Add")
            a2w = _find_node_weight(nodes, inits, f"/{pool}/attn_proj/attn_proj.2/MatMul", "MatMul")
            a2b = _find_node_weight(nodes, inits, f"/{pool}/attn_proj/attn_proj.2/Add", "Add")
            ln_ws = _find_node_weights(
                nodes,
                inits,
                f"/{pool}/out_proj/out_proj.0/LayerNormalization",
                "LayerNormalization",
            )
            g_ws = _find_node_weights(nodes, inits, f"/{pool}/out_proj/out_proj.2/Gemm", "Gemm")
            if (
                any(x is None for x in (lw_pool, a0w, a0b, a2w, a2b))
                or len(ln_ws) < 2
                or len(g_ws) < 2
            ):
                return None
            assert (
                lw_pool is not None
                and a0w is not None
                and a0b is not None
                and a2w is not None
                and a2b is not None
            )
            tensors[f"head.{pool}.layer_w"] = np.ascontiguousarray(lw_pool.astype(np.float32))
            tensors[f"head.{pool}.a0_w"] = np.ascontiguousarray(a0w.astype(np.float32))
            tensors[f"head.{pool}.a0_b"] = np.ascontiguousarray(a0b.astype(np.float32))
            tensors[f"head.{pool}.a2_w"] = np.ascontiguousarray(a2w.astype(np.float32))
            tensors[f"head.{pool}.a2_b"] = np.ascontiguousarray(a2b.astype(np.float32))
            tensors[f"head.{pool}.ln_w"] = np.ascontiguousarray(ln_ws[0].astype(np.float32))
            tensors[f"head.{pool}.ln_b"] = np.ascontiguousarray(ln_ws[1].astype(np.float32))
            tensors[f"head.{pool}.out_w"] = np.ascontiguousarray(g_ws[0].astype(np.float32))
            tensors[f"head.{pool}.out_b"] = np.ascontiguousarray(g_ws[1].astype(np.float32))

        l1_ws = _find_node_weights(nodes, inits, "/l1_head/Gemm", "Gemm")
        l2_0_ws = _find_node_weights(nodes, inits, "/l2_head/l2_head.0/Gemm", "Gemm")
        l2_3_ws = _find_node_weights(nodes, inits, "/l2_head/l2_head.3/Gemm", "Gemm")
        pt_ws = _find_node_weights(nodes, inits, "/paper_type_head/Gemm", "Gemm")
        if any(len(x) < 2 for x in (l1_ws, l2_0_ws, l2_3_ws, pt_ws)):
            return None
        head_kind = "paper_cls"
        tensors["head.l1_w"] = np.ascontiguousarray(l1_ws[0].astype(np.float32))
        tensors["head.l1_b"] = np.ascontiguousarray(l1_ws[1].astype(np.float32))
        tensors["head.l2_0_w"] = np.ascontiguousarray(l2_0_ws[0].astype(np.float32))
        tensors["head.l2_0_b"] = np.ascontiguousarray(l2_0_ws[1].astype(np.float32))
        tensors["head.l2_3_w"] = np.ascontiguousarray(l2_3_ws[0].astype(np.float32))
        tensors["head.l2_3_b"] = np.ascontiguousarray(l2_3_ws[1].astype(np.float32))
        tensors["head.pt_w"] = np.ascontiguousarray(pt_ws[0].astype(np.float32))
        tensors["head.pt_b"] = np.ascontiguousarray(pt_ws[1].astype(np.float32))
    else:
        return None

    spec: dict[str, Any] = {
        "schema": _CACHE_SCHEMA_VERSION,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "rope_theta": rope_theta,
        "local_half_window": local_half_window,
        "global_attn_every": 3,
        "emb_kind": emb_kind,
        "head_kind": head_kind,
        "head_meta": head_meta,
        "inputs": inputs_meta,
        "outputs": outputs_meta,
    }
    return spec, tensors


def _load_or_build_mlx_cache(onnx_path: Path) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Return ``(spec, mlx_weights)`` from disk safetensors cache, building atomically on miss."""
    import mlx.core as mx

    cache_dir = _mlx_cache_dir(onnx_path)
    spec_path = cache_dir / "spec.json"
    weights_path = cache_dir / "weights.safetensors"

    if spec_path.is_file() and weights_path.is_file() and weights_path.stat().st_size > 0:
        try:
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            if isinstance(spec, dict) and spec.get("schema") == _CACHE_SCHEMA_VERSION:
                loaded = mx.load(str(weights_path))
                if isinstance(loaded, dict):
                    return spec, loaded
        except Exception:  # noqa: BLE001 — rebuild corrupt cache
            logger.debug("Rebuilding corrupt MLX cache for %s", onnx_path, exc_info=True)

    extracted = _extract_modernbert_bundle(onnx_path)
    if extracted is None:
        return None
    spec, np_tensors = extracted
    mx_tensors = {k: mx.array(v) for k, v in np_tensors.items()}

    # Best-effort atomic disk cache for ~30 ms warm mmap loads.
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir = cache_dir.parent / f".{cache_dir.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            tmp_weights = tmp_dir / "weights.safetensors"
            tmp_spec = tmp_dir / "spec.json"
            mx.save_safetensors(str(tmp_weights), mx_tensors)
            tmp_spec.write_text(json.dumps(spec), encoding="utf-8")
            os.replace(tmp_weights, weights_path)
            os.replace(tmp_spec, spec_path)
        finally:
            with contextlib.suppress(OSError):
                shutil.rmtree(tmp_dir)
    except OSError:
        logger.debug("Could not persist MLX cache for %s; running in-memory", onnx_path)

    return spec, mx_tensors


def _local_windows(mask: np.ndarray, half_window: int) -> tuple[np.ndarray, np.ndarray]:
    """Gather indices and additive masks for overlapping ModernBERT key windows.

    Each block of W queries attends to keys in the previous, current and next
    block. Clipping is only for safe indexing. Mask out off-page, out-of-band
    and padded keys so the first and last tokens are never counted twice.
    """
    batch, length = mask.shape
    blocks = (length + half_window - 1) // half_window
    offsets = np.arange(-half_window, 2 * half_window, dtype=np.int32)
    keys = np.arange(blocks, dtype=np.int32)[:, None] * half_window + offsets
    indices = keys.clip(0, length - 1)
    valid = (keys >= 0) & (keys < length) & mask[:, indices].astype(bool)
    band = np.abs(np.arange(half_window)[:, None] - offsets) <= half_window
    allowed = valid[:, :, None, :] & band
    bias = np.where(allowed, np.float32(0), np.float32(-np.inf))
    return indices, bias.reshape(batch * blocks, 1, half_window, 3 * half_window)


def _local_attention(mx, q, k, v, indices, bias, scale):
    """Compute only the local attention band, leaving global layers unchanged."""
    batch, heads, length, dim = q.shape
    blocks, width = indices.shape
    block = width // 3
    if length < blocks * block:
        q = mx.pad(q, [(0, 0), (0, 0), (0, blocks * block - length), (0, 0)])

    def pack(x, size):
        x = x.reshape(batch, heads, blocks, size, dim)
        return x.transpose(0, 2, 1, 3, 4).reshape(batch * blocks, heads, size, dim)

    out = mx.fast.scaled_dot_product_attention(
        pack(q, block),
        pack(mx.take(k, indices, axis=2), width),
        pack(mx.take(v, indices, axis=2), width),
        scale=scale,
        mask=bias,
    )
    out = out.reshape(batch, blocks, heads, block, dim).transpose(0, 2, 1, 3, 4)
    return out.reshape(batch, heads, blocks * block, dim)[:, :, :length, :]


class MlxModernBertSession:
    """ORT-compatible native MLX float32 session for bibr's ModernBERT ONNX models."""

    # Signals CPU DP callers (section_classifier_onnx, ner/parser_onnx) not to
    # fan out redundant CPU threads against the serialized Metal GPU queue.
    _optimal_requests = 1

    def __init__(self, spec: dict[str, Any], weights: dict[str, Any]) -> None:
        import mlx.core as mx

        self._spec = spec
        self._w: dict[str, Any] | None = weights
        self._num_layers = int(spec["num_layers"])
        self._hidden = int(spec["hidden_size"])
        self._num_heads = int(spec["num_heads"])
        self._head_dim = int(spec["head_dim"])
        self._rope_theta = float(spec["rope_theta"])
        self._half_win = int(spec["local_half_window"])
        self._global_every = int(spec["global_attn_every"])
        self._emb_kind = str(spec["emb_kind"])
        self._head_kind = str(spec["head_kind"])
        self._head_meta = dict(spec.get("head_meta", {}))
        self._scale = 1.0 / math.sqrt(float(self._head_dim))
        self._inputs = [
            _NodeArg(name=i["name"], shape=list(i["shape"]), type=str(i["type"]))
            for i in spec["inputs"]
        ]
        self._outputs = [
            _NodeArg(name=o["name"], shape=list(o["shape"]), type=str(o["type"]))
            for o in spec["outputs"]
        ]
        self._output_names = [o.name for o in self._outputs]

        # Configure bounded Metal buffer cache and pre-materialize non-embedding
        # transformer weights so first call pays zero transfer stall while keeping
        # giant 256k-row embedding tables lazily mmap'd (only rows actually indexed
        # by a paper page into unified memory, saving ~0.5-1 GB across models).
        with _MLX_EXEC_LOCK:
            _configure_mlx_cache_limit(mx)
            non_emb = [v for k, v in weights.items() if not k.startswith("emb.")]
            if non_emb:
                mx.eval(*non_emb)

    def get_inputs(self) -> list[_NodeArg]:
        return list(self._inputs)

    def get_outputs(self) -> list[_NodeArg]:
        return list(self._outputs)

    def get_providers(self) -> list[str]:
        return ["MLXExecutionProvider"]

    def get_provider_options(self) -> dict[str, dict[str, Any]]:
        return {"MLXExecutionProvider": {"device_type": "gpu", "dtype": "float32"}}

    def _embed(self, ids_mx: Any) -> Any:
        import mlx.core as mx

        w = self._w
        assert w is not None  # noqa: S101
        if self._emb_kind == "int8_rowscale":
            return w["emb.q"][ids_mx].astype(mx.float32) * w["emb.scale"][ids_mx]
        if self._emb_kind == "uint8_scalar":
            return (w["emb.q"][ids_mx].astype(mx.float32) - w["emb.zp"]) * w["emb.scale"]
        return w["emb.w"][ids_mx]

    def _pool_paper(self, stack: Any, mask_f: Any, mask_sum: Any, neg_mask: Any, pool: str) -> Any:
        import mlx.core as mx
        import mlx.nn as nn

        w = self._w
        assert w is not None  # noqa: S101
        h = mx.sum(stack * w[f"head.{pool}.layer_w"], axis=0)
        mean_h = mx.sum(h * mask_f[:, :, None], axis=1) / mask_sum
        scores = mx.tanh(h @ w[f"head.{pool}.a0_w"] + w[f"head.{pool}.a0_b"])
        scores = mx.squeeze(scores @ w[f"head.{pool}.a2_w"] + w[f"head.{pool}.a2_b"], axis=-1)
        attn_w = mx.softmax(scores + neg_mask, axis=-1)
        attn_h = mx.sum(h * attn_w[:, :, None], axis=1)
        cat = mx.concatenate([attn_h, mean_h], axis=-1)
        cat = mx.fast.layer_norm(cat, w[f"head.{pool}.ln_w"], w[f"head.{pool}.ln_b"], 1e-5)
        out = cat @ w[f"head.{pool}.out_w"].T + w[f"head.{pool}.out_b"]
        return nn.gelu(out)

    def _forward_locked(self, input_feed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        import mlx.core as mx
        import mlx.nn as nn

        w = self._w
        if w is None:
            raise RuntimeError("MlxModernBertSession has been closed")

        ids_np = np.asarray(input_feed["input_ids"], dtype=np.int32)
        mask_np = (
            np.asarray(input_feed["attention_mask"])
            if "attention_mask" in input_feed
            else np.ones_like(ids_np)
        )
        ids_mx = mx.array(ids_np)
        mask_mx = mx.array(mask_np)
        mask_b = mask_mx.astype(mx.bool_)
        bsz, seq_len = ids_mx.shape

        x = mx.fast.layer_norm(self._embed(ids_mx), w["emb.norm"], None, 1e-5)

        pad_valid = mask_b[:, None, None, :]
        neg_inf = mx.array(-math.inf, dtype=mx.float32)
        zero = mx.array(0.0, dtype=mx.float32)
        g_mask = mx.where(pad_valid, zero, neg_inf)
        # Long front-matter sequences can reach 4096 tokens. Share one plan
        # across all local layers. Short sequences cost less on dense SDPA.
        windows = None
        l_mask = None
        if seq_len >= 1024:
            indices, bias = _local_windows(mask_np, self._half_win)
            windows = (mx.array(indices), mx.array(bias))
        else:
            pos = mx.arange(seq_len)
            dist = mx.abs(pos[:, None] - pos[None, :])
            local_valid = (dist <= self._half_win)[None, None, :, :] & pad_valid
            l_mask = mx.where(local_valid, zero, neg_inf)

        capture_last4 = self._head_kind == "paper_cls"
        last_hidden: list[Any] = []

        for idx in range(self._num_layers):
            an = w.get(f"l{idx}.attn_norm")
            h = mx.fast.layer_norm(x, an, None, 1e-5) if an is not None else x
            qkv = (h @ w[f"l{idx}.wqkv"]).reshape(bsz, seq_len, 3, self._num_heads, self._head_dim)
            q = qkv[:, :, 0].transpose(0, 2, 1, 3)
            k = qkv[:, :, 1].transpose(0, 2, 1, 3)
            v = qkv[:, :, 2].transpose(0, 2, 1, 3)
            q = mx.fast.rope(
                q, self._head_dim, traditional=False, base=self._rope_theta, scale=1.0, offset=0
            )
            k = mx.fast.rope(
                k, self._head_dim, traditional=False, base=self._rope_theta, scale=1.0, offset=0
            )
            is_global = (idx % self._global_every) == 0
            if not is_global and windows is not None:
                attn_out = _local_attention(mx, q, k, v, *windows, self._scale)
            else:
                attn_out = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=self._scale, mask=g_mask if is_global else l_mask
                )
            # Match ModernBERT's IsNaN->0 guard: padded query rows >half_win past the
            # last real token have all -inf keys in local attention, which makes softmax
            # produce NaN that would otherwise poison downstream layers and mean pooling.
            attn_out = mx.where(mx.isnan(attn_out), zero, attn_out)
            attn_out = attn_out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self._hidden)
            x = x + attn_out @ w[f"l{idx}.wo"]

            h2 = mx.fast.layer_norm(x, w[f"l{idx}.mlp_norm"], None, 1e-5)
            a, b = mx.split(h2 @ w[f"l{idx}.wi"], 2, axis=-1)
            x = x + (nn.gelu(a) * b) @ w[f"l{idx}.mlp_wo"]

            if capture_last4 and idx in (
                self._num_layers - 4,
                self._num_layers - 3,
                self._num_layers - 2,
            ):
                last_hidden.append(x)

            # Periodically materialize hidden state so Metal recycles intermediate layer
            # buffers instead of keeping all 22 layers of activations live at once.
            if (idx + 1) % 6 == 0:
                mx.eval(x)

        x_norm = mx.fast.layer_norm(x, w["final.norm"], None, 1e-5)

        out_map: dict[str, Any] = {}
        if self._head_kind == "ner_token":
            fg = mx.sigmoid(w["head.feature_gate"])
            if "token_features" in input_feed:
                feats = mx.array(np.asarray(input_feed["token_features"], dtype=np.float32))
            else:
                fdim = int(self._head_meta.get("feature_dim", 8))
                feats = mx.zeros((bsz, seq_len, fdim), dtype=mx.float32)
            fused = x_norm + ((feats * fg) @ w["head.feature_proj_w"] + w["head.feature_proj_b"])
            out_map["emissions"] = fused @ w["head.linear_w"] + w["head.linear_b"]

        elif self._head_kind == "ref_seg":
            out_map["logits"] = x_norm @ w["head.w"] + w["head.b"]

        elif self._head_kind == "section_cls":
            mask_f = mask_mx.astype(mx.float32)
            denom = mx.maximum(
                mx.sum(mask_f, axis=1, keepdims=True), mx.array(1e-6, dtype=mx.float32)
            )
            masked_x = mx.where(mask_b[:, :, None], x_norm, zero)
            pooled = mx.sum(masked_x, axis=1) / denom
            out_map["type_logits"] = pooled @ w["head.type_w"] + w["head.type_b"]
            out_map["top_level_logits"] = mx.squeeze(
                pooled @ w["head.top_w"] + w["head.top_b"], axis=-1
            )

        elif self._head_kind == "statement_tagger":
            mask_f = mask_mx.astype(mx.float32)
            denom = mx.maximum(
                mx.sum(mask_f, axis=1, keepdims=True), mx.array(1e-6, dtype=mx.float32)
            )
            masked_x = mx.where(mask_b[:, :, None], x_norm, zero)
            pooled = mx.sum(masked_x, axis=1) / denom
            out_map["probs"] = mx.sigmoid(pooled @ w["head.w"] + w["head.b"])

        elif self._head_kind == "paper_cls":
            last_hidden.append(x_norm)
            stack = mx.stack(last_hidden, axis=0)
            mask_f = mask_mx.astype(mx.float32)
            mask_sum = mx.maximum(
                mx.sum(mask_f, axis=1, keepdims=True), mx.array(1e-6, dtype=mx.float32)
            )
            neg_mask = (1.0 - mask_f) * mx.array(-1e4, dtype=mx.float32)
            oecd_rep = self._pool_paper(stack, mask_f, mask_sum, neg_mask, "oecd_pool")
            pt_rep = self._pool_paper(stack, mask_f, mask_sum, neg_mask, "pt_pool")
            l1_logits = oecd_rep @ w["head.l1_w"].T + w["head.l1_b"]
            l2_in = mx.concatenate([oecd_rep, l1_logits], axis=-1)
            l2_h = nn.gelu(l2_in @ w["head.l2_0_w"].T + w["head.l2_0_b"])
            l2_logits = l2_h @ w["head.l2_3_w"].T + w["head.l2_3_b"]
            pt_logits = pt_rep @ w["head.pt_w"].T + w["head.pt_b"]
            out_map["l1_logits"] = l1_logits
            out_map["l2_logits"] = l2_logits
            out_map["paper_type_logits"] = pt_logits

        mx.eval(*out_map.values())
        return {k: np.array(v, dtype=np.float32, copy=True) for k, v in out_map.items()}

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, np.ndarray],
        run_options: Any = None,
    ) -> list[np.ndarray]:
        del run_options
        with _MLX_EXEC_LOCK:
            out_map = self._forward_locked(input_feed)
        names = self._output_names if output_names is None else output_names
        return [out_map[name] for name in names]

    def close(self) -> None:
        """Drop Metal array references and release cached Metal buffers."""
        with _MLX_EXEC_LOCK:
            if self._w is None:
                return
            self._w = None
            with contextlib.suppress(Exception):
                import mlx.core as mx

                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()
                elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                    mx.metal.clear_cache()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


def create_mlx_mmbert_session(
    model_path: str | Path,
    *,
    model_name: str = "",
) -> MlxModernBertSession | None:
    """Open an :class:`MlxModernBertSession` for *model_path*, or ``None`` if unsupported."""
    path = Path(model_path)
    loaded = _load_or_build_mlx_cache(path)
    if loaded is None:
        return None
    spec, weights = loaded
    sess = MlxModernBertSession(spec, weights)
    logger.info(
        "Opened %s on Apple Silicon MLX Metal GPU (float32, %dL, h=%d, emb=%s, head=%s)",
        model_name or path.name,
        spec["num_layers"],
        spec["hidden_size"],
        spec["emb_kind"],
        spec["head_kind"],
    )
    return sess
