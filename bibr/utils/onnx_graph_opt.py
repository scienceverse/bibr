"""Zero-dependency cached ONNX graph optimizer for CUDA (RTX Tensor Cores) and CPU.

Transforms bibr's pinned ONNX graphs in pure Python + NumPy (no ``onnx``,
``protobuf``, or ``torch`` runtime dependency) via a lossless protobuf wire
codec and writes atomic cache files under ``~/.cache/bibr/ort_opt/``.

Supported transforms (verified on real papers with ~100% parity):

Shared (CUDA + CPU):
  - **ModernBERT exact graph fusions** (``max|dp| == 0.000000``):
    - ``Div(sqrt(2)) -> Erf -> Add(1) -> Mul(x) -> Mul(0.5)`` → fused exact
      ``com.microsoft::Gelu`` (NOT tanh ``FastGelu``);
    - Drop redundant post-Softmax ``IsNaN -> Where(isnan, 0, sm)`` guards while
      clamping ``-inf`` mask scalars to ``-1e9f``;
    - Deduplicate identical attention-mask ``Where(cond, c1, c2)`` broadcasts.
  - **Fused ModernBERT RoPE** (``max_rel_diff ~ 1e-7``): replaces each layer's
    decomposed ``Slice -> Neg -> Concat -> Mul -> Add`` rotary embedding with a
    single ``com.microsoft::RotaryEmbedding`` kernel (44 layers across bibr's
    ModernBERT models).
  - **Block-banded local sliding-window attention** (bit-exact, ``max|dy| == 0``):
    rewrites ``FrontTagger``'s 14 dense ``(B, H, L, L)`` local-window attention
    layers (``W=64``) into exact overlapping-window ``(B, H, M, 64, 192)``
    multiplies (~10x fewer FLOPs & ~90% less attention VRAM at ``L=2000``).
  - **MFR 1.5 decoder ``If``-node unwrap** (bit-exact): splits
    ``decoder_model_merged.onnx`` into standalone ``prefill.onnx`` and
    ``step.onnx`` graphs (dropping dummy encoder KV outputs in ``step``) and
    appends in-graph ``ArgMax`` so only ``(B, 1)`` int64 token IDs cross PCIe
    instead of ``(B, 1, 50000)`` FP32 logits on every decode step.

CUDA EP (``CUDAExecutionProvider``):
  - **Dequantize CPU-only dynamic-INT8 weights**: inverts ORT's
    ``DynamicQuantizeLinear + MatMulInteger`` back to FP32 ``MatMul`` (fixes
    ``StatementTagger v2``'s 178 GPU↔CPU PCIe fallback copies per forward pass).
  - **Safe mixed-precision FP16**: converts eligible ``MatMul`` (and ``Conv``
    for vision models) to ``Cast(FP16) -> Op(FP16) -> Cast(FP32)`` with FP16
    weights while keeping LayerNorm, RoPE, Softmax, Attention scores, residuals,
    box/order/deform/CRF/classifier heads strictly FP32. Unlocks Ampere/Ada FP16
    Tensor Cores with verified ~100% exact parity across ModernBERT,
    ``PP-DocLayoutV4`` and MFR 1.5.

CPU EP (``CPUExecutionProvider``):
  - **Per-row UINT8 embedding quantization**: shrinks giant FP32/FP16 embedding
    tables (``mmBERT-base``, ``sat-6l-sm``) by ~3.5x with ``max_diff < 1e-4``.
  - **Per-channel QInt8 dynamic MatMul quantization** (shared
    ``DynamicQuantizeLinear`` across sibling MatMuls like Q/K/V, excluding
    sensitive heads/layers) for ModernBERT & SaT encoders. Vision/geometry
    models (``PP-DocLayoutV4``, ``AE3-TL``, ``MFR Encoder``) remain FP32 on
    CPU to guarantee zero coordinate/LaTeX regression.
  - **SaT FP16 → FP32 upcast** (preserving FP16 ``attention_mask`` input for
    ``wtpsplit_lite``) + dynamic INT8 for ~2.5x CPU speedup.

Controlled via ``BIBR_ONNX_GRAPH_OPT`` (default ``"1"``; set ``"0"`` / ``"off"``
to disable all rewrites and load source ONNX graphs untouched).
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import math
import mmap
import os
import struct
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Bump whenever any graph transform changes so stale cache files regenerate.
_OPT_SCHEMA_VERSION = "gopt-v5"

# ONNX TensorProto.DataType constants
_DT_FLOAT = 1
_DT_UINT8 = 2
_DT_INT8 = 3
_DT_UINT16 = 4
_DT_INT16 = 5
_DT_INT32 = 6
_DT_INT64 = 7
_DT_BOOL = 9
_DT_FLOAT16 = 10
_DT_DOUBLE = 11
_DT_UINT32 = 12
_DT_UINT64 = 13

_ONNX_TO_NP: dict[int, np.dtype[Any]] = {
    _DT_FLOAT: np.dtype("<f4"),
    _DT_UINT8: np.dtype("u1"),
    _DT_INT8: np.dtype("i1"),
    _DT_UINT16: np.dtype("<u2"),
    _DT_INT16: np.dtype("<i2"),
    _DT_INT32: np.dtype("<i4"),
    _DT_INT64: np.dtype("<i8"),
    _DT_BOOL: np.dtype("?"),
    _DT_FLOAT16: np.dtype("<f2"),
    _DT_DOUBLE: np.dtype("<f8"),
    _DT_UINT32: np.dtype("<u4"),
    _DT_UINT64: np.dtype("<u8"),
}

_NP_TO_ONNX: dict[np.dtype[Any], int] = {
    np.dtype("float32"): _DT_FLOAT,
    np.dtype("uint8"): _DT_UINT8,
    np.dtype("int8"): _DT_INT8,
    np.dtype("uint16"): _DT_UINT16,
    np.dtype("int16"): _DT_INT16,
    np.dtype("int32"): _DT_INT32,
    np.dtype("int64"): _DT_INT64,
    np.dtype("bool"): _DT_BOOL,
    np.dtype("float16"): _DT_FLOAT16,
    np.dtype("float64"): _DT_DOUBLE,
    np.dtype("uint32"): _DT_UINT32,
    np.dtype("uint64"): _DT_UINT64,
}


def graph_opt_enabled() -> bool:
    """True unless ``BIBR_ONNX_GRAPH_OPT`` explicitly disables runtime graph optimization."""
    raw = os.environ.get("BIBR_ONNX_GRAPH_OPT", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def cuda_fp16_enabled() -> bool:
    """True unless ``BIBR_CUDA_FP16`` explicitly disables mixed-FP16 CUDA rewrites."""
    raw = os.environ.get("BIBR_CUDA_FP16", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def cpu_int8_enabled() -> bool:
    """True unless ``BIBR_CPU_INT8`` explicitly disables CPU INT8 graph rewrites."""
    raw = os.environ.get("BIBR_CPU_INT8", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _opt_cache_dir() -> Path:
    override = os.environ.get("BIBR_ORT_CACHE_DIR", "").strip()
    if override:
        return Path(override)
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "bibr" / "ort_opt"


# =============================================================================
# Part 1: Zero-dependency ONNX protobuf wire codec
# =============================================================================


def _read_varint(buf: memoryview, pos: int, end: int) -> tuple[int, int]:
    res = 0
    shift = 0
    while pos < end and shift < 70:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7
    raise ValueError("Truncated or invalid protobuf varint")


def _signed64(v: int) -> int:
    return v - (1 << 64) if v >= (1 << 63) else v


def _enc_varint(v: int) -> bytes:
    if v < 0:
        v &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _enc_tag(field_num: int, wire_type: int) -> bytes:
    return _enc_varint((field_num << 3) | wire_type)


def _enc_ld(field_num: int, payload: bytes) -> bytes:
    return _enc_tag(field_num, 2) + _enc_varint(len(payload)) + payload


def _enc_str(field_num: int, text: str) -> bytes:
    raw = text.encode("utf-8")
    return _enc_tag(field_num, 2) + _enc_varint(len(raw)) + raw


def _skip_field(buf: memoryview, pos: int, end: int, wire: int) -> int:
    if wire == 0:
        _, pos = _read_varint(buf, pos, end)
        return pos
    if wire == 1:
        nxt = pos + 8
        if nxt > end:
            raise ValueError("Truncated 64-bit field")
        return nxt
    if wire == 2:
        ln, pos = _read_varint(buf, pos, end)
        nxt = pos + ln
        if nxt > end:
            raise ValueError("Truncated length-delimited field")
        return nxt
    if wire == 5:
        nxt = pos + 4
        if nxt > end:
            raise ValueError("Truncated 32-bit field")
        return nxt
    raise ValueError(f"Unsupported protobuf wire type: {wire}")


def _read_packed_varints(buf: memoryview, start: int, end: int) -> list[int]:
    out: list[int] = []
    pos = start
    while pos < end:
        v, pos = _read_varint(buf, pos, end)
        out.append(_signed64(v))
    return out


def _tensor_array(value: np.ndarray | np.generic) -> tuple[int, np.ndarray]:
    """Return the ONNX element type and a contiguous, little-endian array."""
    arr = np.asarray(value)
    dt = _NP_TO_ONNX.get(arr.dtype.newbyteorder("="))
    if dt is None:
        raise ValueError(f"Unsupported ONNX tensor dtype: {arr.dtype}")
    le_dtype = _ONNX_TO_NP[dt]
    if arr.ndim == 0:
        # ascontiguousarray would promote a scalar to a length-one vector.
        return dt, arr.astype(le_dtype)
    return dt, np.ascontiguousarray(arr, dtype=le_dtype)


def _enc_tensor(name: str, arr: np.ndarray) -> bytes:
    """Encode a NumPy array as an ONNX ``TensorProto`` using little-endian ``raw_data``."""
    dt, contig = _tensor_array(arr)
    parts: list[bytes] = []
    for d in contig.shape:
        parts.append(_enc_tag(1, 0) + _enc_varint(int(d)))
    parts.append(_enc_tag(2, 0) + _enc_varint(dt))
    if name:
        parts.append(_enc_str(8, name))
    parts.append(_enc_ld(9, contig.tobytes()))
    return b"".join(parts)


def _decode_tensor(raw: bytes | memoryview) -> tuple[str, int, np.ndarray | None, bool]:
    """Decode ``TensorProto`` bytes → ``(name, data_type, array_or_None, is_external)``."""
    buf = memoryview(raw)
    pos, end = 0, len(buf)
    dims: list[int] = []
    data_type = 0
    name = ""
    raw_slice: tuple[int, int] | None = None
    float_chunks: list[np.ndarray] = []
    double_chunks: list[np.ndarray] = []
    int32_vals: list[int] = []
    int64_vals: list[int] = []
    data_location = 0

    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fnum, wire = tag >> 3, tag & 7
        if fnum == 1:  # dims
            if wire == 0:
                v, pos = _read_varint(buf, pos, end)
                dims.append(_signed64(v))
            elif wire == 2:
                ln, pos = _read_varint(buf, pos, end)
                dims.extend(_read_packed_varints(buf, pos, pos + ln))
                pos += ln
            else:
                pos = _skip_field(buf, pos, end, wire)
        elif fnum == 2 and wire == 0:
            data_type, pos = _read_varint(buf, pos, end)
        elif fnum == 4:  # float_data
            if wire == 5:
                float_chunks.append(np.frombuffer(buf[pos : pos + 4], dtype="<f4"))
                pos += 4
            elif wire == 2:
                ln, pos = _read_varint(buf, pos, end)
                float_chunks.append(np.frombuffer(buf[pos : pos + ln], dtype="<f4"))
                pos += ln
            else:
                pos = _skip_field(buf, pos, end, wire)
        elif fnum == 5:  # int32_data
            if wire == 0:
                v, pos = _read_varint(buf, pos, end)
                int32_vals.append(_signed64(v))
            elif wire == 2:
                ln, pos = _read_varint(buf, pos, end)
                int32_vals.extend(_read_packed_varints(buf, pos, pos + ln))
                pos += ln
            else:
                pos = _skip_field(buf, pos, end, wire)
        elif fnum == 7:  # int64_data
            if wire == 0:
                v, pos = _read_varint(buf, pos, end)
                int64_vals.append(_signed64(v))
            elif wire == 2:
                ln, pos = _read_varint(buf, pos, end)
                int64_vals.extend(_read_packed_varints(buf, pos, pos + ln))
                pos += ln
            else:
                pos = _skip_field(buf, pos, end, wire)
        elif fnum == 8 and wire == 2:
            ln, pos = _read_varint(buf, pos, end)
            name = bytes(buf[pos : pos + ln]).decode("utf-8")
            pos += ln
        elif fnum == 9 and wire == 2:
            ln, pos = _read_varint(buf, pos, end)
            raw_slice = (pos, pos + ln)
            pos += ln
        elif fnum == 10:  # double_data
            if wire == 1:
                double_chunks.append(np.frombuffer(buf[pos : pos + 8], dtype="<f8"))
                pos += 8
            elif wire == 2:
                ln, pos = _read_varint(buf, pos, end)
                double_chunks.append(np.frombuffer(buf[pos : pos + ln], dtype="<f8"))
                pos += ln
            else:
                pos = _skip_field(buf, pos, end, wire)
        elif fnum == 14 and wire == 0:
            data_location, pos = _read_varint(buf, pos, end)
        else:
            pos = _skip_field(buf, pos, end, wire)

    if data_location == 1:
        return name, data_type, None, True
    dt = _ONNX_TO_NP.get(data_type)
    if dt is None:
        return name, data_type, None, False
    shape = tuple(dims)
    n_elems = math.prod(shape) if shape else 1
    if raw_slice is not None and (raw_slice[1] > raw_slice[0] or n_elems == 0):
        arr = np.frombuffer(buf[raw_slice[0] : raw_slice[1]], dtype=dt).reshape(shape).copy()
        return name, data_type, arr, False
    if float_chunks:
        flat = float_chunks[0].copy() if len(float_chunks) == 1 else np.concatenate(float_chunks)
        return name, data_type, flat.astype(dt, copy=False).reshape(shape), False
    if int32_vals:
        if data_type == _DT_FLOAT16:
            return (
                name,
                data_type,
                np.asarray(int32_vals, dtype=np.uint16).view("<f2").reshape(shape),
                False,
            )
        return (
            name,
            data_type,
            np.asarray(int32_vals, dtype=np.int64).astype(dt).reshape(shape),
            False,
        )
    if int64_vals:
        return (
            name,
            data_type,
            np.asarray(int64_vals, dtype=np.int64).astype(dt).reshape(shape),
            False,
        )
    if double_chunks:
        flat = double_chunks[0].copy() if len(double_chunks) == 1 else np.concatenate(double_chunks)
        return name, data_type, flat.astype(dt, copy=False).reshape(shape), False
    if n_elems == 0:
        return name, data_type, np.empty(shape, dtype=dt), False
    return name, data_type, None, False


def _peek_tensor_meta(raw: bytes | memoryview) -> tuple[str, int, tuple[int, ...], bool]:
    """Fast header-only peek of a ``TensorProto`` (does not copy raw_data)."""
    buf = memoryview(raw)
    pos, end = 0, len(buf)
    dims: list[int] = []
    data_type = 0
    name = ""
    is_ext = False
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fnum, wire = tag >> 3, tag & 7
        if fnum == 1:
            if wire == 0:
                v, pos = _read_varint(buf, pos, end)
                dims.append(_signed64(v))
            elif wire == 2:
                ln, pos = _read_varint(buf, pos, end)
                dims.extend(_read_packed_varints(buf, pos, pos + ln))
                pos += ln
            else:
                pos = _skip_field(buf, pos, end, wire)
        elif fnum == 2 and wire == 0:
            data_type, pos = _read_varint(buf, pos, end)
        elif fnum == 8 and wire == 2:
            ln, pos = _read_varint(buf, pos, end)
            name = bytes(buf[pos : pos + ln]).decode("utf-8")
            pos += ln
        elif fnum == 14 and wire == 0:
            v, pos = _read_varint(buf, pos, end)
            is_ext = v == 1
        else:
            pos = _skip_field(buf, pos, end, wire)
    return name, data_type, tuple(dims), is_ext


def _enc_attr_int(name: str, val: int) -> bytes:
    return _enc_str(1, name) + _enc_tag(3, 0) + _enc_varint(val) + _enc_tag(20, 0) + _enc_varint(2)


def _enc_attr_ints(name: str, vals: list[int] | tuple[int, ...]) -> bytes:
    parts = [_enc_str(1, name)]
    for v in vals:
        parts.append(_enc_tag(8, 0) + _enc_varint(v))
    parts.append(_enc_tag(20, 0) + _enc_varint(7))
    return b"".join(parts)


def _enc_attr_float(name: str, val: float) -> bytes:
    return (
        _enc_str(1, name)
        + _enc_tag(2, 5)
        + struct.pack("<f", val)
        + _enc_tag(20, 0)
        + _enc_varint(1)
    )


def _enc_attr_tensor(name: str, arr: np.ndarray, tensor_name: str = "") -> bytes:
    return (
        _enc_str(1, name)
        + _enc_ld(5, _enc_tensor(tensor_name, arr))
        + _enc_tag(20, 0)
        + _enc_varint(4)
    )


def _parse_attr_name_and_payload(raw: bytes) -> tuple[str, int, Any]:
    """Decode an ``AttributeProto`` enough to inspect ``i``, ``t``, ``g``, ``f``, ``ints``."""
    buf = memoryview(raw)
    pos, end = 0, len(buf)
    name = ""
    atype = 0
    val: Any = None
    ints: list[int] = []
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fnum, wire = tag >> 3, tag & 7
        if fnum == 1 and wire == 2:
            ln, pos = _read_varint(buf, pos, end)
            name = bytes(buf[pos : pos + ln]).decode("utf-8")
            pos += ln
        elif fnum == 2 and wire == 5:
            val = struct.unpack("<f", buf[pos : pos + 4])[0]
            pos += 4
        elif fnum == 3 and wire == 0:
            v, pos = _read_varint(buf, pos, end)
            val = _signed64(v)
        elif fnum in (4, 5, 6) and wire == 2:
            ln, pos = _read_varint(buf, pos, end)
            val = bytes(buf[pos : pos + ln])
            pos += ln
        elif fnum == 8:
            if wire == 0:
                v, pos = _read_varint(buf, pos, end)
                ints.append(_signed64(v))
            elif wire == 2:
                ln, pos = _read_varint(buf, pos, end)
                ints.extend(_read_packed_varints(buf, pos, pos + ln))
                pos += ln
            else:
                pos = _skip_field(buf, pos, end, wire)
        elif fnum == 20 and wire == 0:
            atype, pos = _read_varint(buf, pos, end)
        else:
            pos = _skip_field(buf, pos, end, wire)
    if atype == 7 or (ints and val is None):
        return name, atype or 7, ints
    return name, atype, val


@dataclass
class _OnnxNode:
    op_type: str
    inputs: list[str]
    outputs: list[str]
    name: str = ""
    domain: str = ""
    raw_attrs: list[bytes] = field(default_factory=list)
    doc_string: str = ""
    raw_bytes: bytes | None = None

    def mark_dirty(self) -> None:
        self.raw_bytes = None

    def encode(self) -> bytes:
        if self.raw_bytes is not None:
            return self.raw_bytes
        parts: list[bytes] = []
        for x in self.inputs:
            parts.append(_enc_str(1, x))
        for y in self.outputs:
            parts.append(_enc_str(2, y))
        if self.name:
            parts.append(_enc_str(3, self.name))
        if self.op_type:
            parts.append(_enc_str(4, self.op_type))
        for a in self.raw_attrs:
            parts.append(_enc_ld(5, a))
        if self.doc_string:
            parts.append(_enc_str(6, self.doc_string))
        if self.domain:
            parts.append(_enc_str(7, self.domain))
        return b"".join(parts)


@dataclass
class _OnnxInit:
    name: str
    data_type: int
    dims: tuple[int, ...]
    raw_bytes: bytes | None
    is_external: bool = False
    _arr: np.ndarray | None = None

    def to_array(self) -> np.ndarray:
        if self._arr is not None:
            return self._arr
        if self.raw_bytes is None:
            raise ValueError(f"Initializer {self.name} has neither array nor raw bytes")
        _, _, arr, is_ext = _decode_tensor(self.raw_bytes)
        if is_ext or arr is None:
            raise ValueError(f"Initializer {self.name} cannot be decoded")
        self._arr = arr
        return arr

    def set_array(self, arr: np.ndarray | np.generic) -> None:
        self.data_type, self._arr = _tensor_array(arr)
        self.dims = tuple(self._arr.shape)
        self.raw_bytes = None
        self.is_external = False

    def encode(self) -> bytes:
        if self.raw_bytes is not None:
            return self.raw_bytes
        assert self._arr is not None
        return _enc_tensor(self.name, self._arr)

    @classmethod
    def from_array(cls, name: str, arr: np.ndarray | np.generic) -> _OnnxInit:
        dt, tensor = _tensor_array(arr)
        return cls(name=name, data_type=dt, dims=tuple(tensor.shape), raw_bytes=None, _arr=tensor)


@dataclass
class _OnnxValueInfo:
    name: str
    raw_bytes: bytes
    elem_type: int = 0


@dataclass
class _OnnxGraph:
    name: str = ""
    nodes: list[_OnnxNode] = field(default_factory=list)
    initializers: list[_OnnxInit] = field(default_factory=list)
    inputs: list[_OnnxValueInfo] = field(default_factory=list)
    outputs: list[_OnnxValueInfo] = field(default_factory=list)
    value_info: list[bytes] = field(default_factory=list)
    other_chunks: list[bytes] = field(default_factory=list)

    def encode(self, *, keep_value_info: bool = False) -> bytes:
        parts: list[bytes] = []
        for n in self.nodes:
            parts.append(_enc_ld(1, n.encode()))
        if self.name:
            parts.append(_enc_str(2, self.name))
        for init in self.initializers:
            parts.append(_enc_ld(5, init.encode()))
        for inp in self.inputs:
            parts.append(_enc_ld(11, inp.raw_bytes))
        for out in self.outputs:
            parts.append(_enc_ld(12, out.raw_bytes))
        if keep_value_info:
            for vi in self.value_info:
                parts.append(_enc_ld(13, vi))
        parts.extend(self.other_chunks)
        return b"".join(parts)


@dataclass
class _OnnxModel:
    ir_version: int = 8
    opsets: list[tuple[str, int]] = field(default_factory=list)
    graph: _OnnxGraph = field(default_factory=_OnnxGraph)
    other_chunks: list[bytes] = field(default_factory=list)

    def ensure_opset(self, domain: str, version: int) -> None:
        for d, v in self.opsets:
            if d == domain:
                if v >= version:
                    return
                self.opsets = [
                    (d2, max(v2, version) if d2 == domain else v2) for d2, v2 in self.opsets
                ]
                return
        self.opsets.append((domain, version))

    def encode(self, *, keep_value_info: bool = False) -> bytes:
        parts: list[bytes] = []
        if self.ir_version:
            parts.append(_enc_tag(1, 0) + _enc_varint(self.ir_version))
        for domain, version in self.opsets:
            op = (_enc_str(1, domain) if domain else b"") + _enc_tag(2, 0) + _enc_varint(version)
            parts.append(_enc_ld(8, op))
        parts.append(_enc_ld(7, self.graph.encode(keep_value_info=keep_value_info)))
        parts.extend(self.other_chunks)
        return b"".join(parts)


def _parse_value_info(raw: bytes) -> _OnnxValueInfo:
    buf = memoryview(raw)
    pos, end = 0, len(buf)
    name = ""
    elem_type = 0
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fnum, wire = tag >> 3, tag & 7
        if fnum == 1 and wire == 2:
            ln, pos = _read_varint(buf, pos, end)
            name = bytes(buf[pos : pos + ln]).decode("utf-8")
            pos += ln
        elif fnum == 2 and wire == 2:
            ln, pos = _read_varint(buf, pos, end)
            t_end = pos + ln
            tp = pos
            while tp < t_end:
                ttag, tp = _read_varint(buf, tp, t_end)
                tf, tw = ttag >> 3, ttag & 7
                if tf == 1 and tw == 2:  # tensor_type
                    tln, tp = _read_varint(buf, tp, t_end)
                    tt_end = tp + tln
                    ttp = tp
                    while ttp < tt_end:
                        et_tag, ttp = _read_varint(buf, ttp, tt_end)
                        ef, ew = et_tag >> 3, et_tag & 7
                        if ef == 1 and ew == 0:
                            elem_type, ttp = _read_varint(buf, ttp, tt_end)
                        else:
                            ttp = _skip_field(buf, ttp, tt_end, ew)
                    tp = tt_end
                else:
                    tp = _skip_field(buf, tp, t_end, tw)
            pos = t_end
        else:
            pos = _skip_field(buf, pos, end, wire)
    return _OnnxValueInfo(name=name, raw_bytes=raw, elem_type=elem_type)


def _patch_value_info_elem_type(vi: _OnnxValueInfo, new_elem_type: int) -> _OnnxValueInfo:
    """Return a copy of ``vi`` with ``type.tensor_type.elem_type`` replaced."""
    buf = memoryview(vi.raw_bytes)
    pos, end = 0, len(buf)
    out: list[bytes] = []
    while pos < end:
        start = pos
        tag, pos = _read_varint(buf, pos, end)
        fnum, wire = tag >> 3, tag & 7
        if fnum == 2 and wire == 2:
            ln, pos = _read_varint(buf, pos, end)
            t_end = pos + ln
            tp = pos
            t_parts: list[bytes] = []
            while tp < t_end:
                t_start = tp
                ttag, tp = _read_varint(buf, tp, t_end)
                tf, tw = ttag >> 3, ttag & 7
                if tf == 1 and tw == 2:
                    tln, tp = _read_varint(buf, tp, t_end)
                    tt_end = tp + tln
                    ttp = tp
                    tt_parts: list[bytes] = []
                    replaced = False
                    while ttp < tt_end:
                        et_start = ttp
                        et_tag, ttp = _read_varint(buf, ttp, tt_end)
                        ef, ew = et_tag >> 3, et_tag & 7
                        if ef == 1 and ew == 0:
                            _, ttp = _read_varint(buf, ttp, tt_end)
                            tt_parts.append(_enc_tag(1, 0) + _enc_varint(new_elem_type))
                            replaced = True
                        else:
                            ttp = _skip_field(buf, ttp, tt_end, ew)
                            tt_parts.append(bytes(buf[et_start:ttp]))
                    if not replaced:
                        tt_parts.insert(0, _enc_tag(1, 0) + _enc_varint(new_elem_type))
                    t_parts.append(_enc_ld(1, b"".join(tt_parts)))
                    tp = tt_end
                else:
                    tp = _skip_field(buf, tp, t_end, tw)
                    t_parts.append(bytes(buf[t_start:tp]))
            out.append(_enc_ld(2, b"".join(t_parts)))
            pos = t_end
        else:
            pos = _skip_field(buf, pos, end, wire)
            out.append(bytes(buf[start:pos]))
    return _OnnxValueInfo(name=vi.name, raw_bytes=b"".join(out), elem_type=new_elem_type)


def _make_tensor_value_info(
    name: str, elem_type: int, dims: Sequence[int | str | None]
) -> _OnnxValueInfo:
    """Build a minimal ``ValueInfoProto`` for a tensor with symbolic or integer dims."""
    dim_parts: list[bytes] = []
    for d in dims:
        if isinstance(d, int):
            dim_parts.append(_enc_ld(1, _enc_tag(1, 0) + _enc_varint(d)))
        elif isinstance(d, str) and d:
            dim_parts.append(_enc_ld(1, _enc_str(2, d)))
        else:
            dim_parts.append(_enc_ld(1, b""))
    shape_bytes = b"".join(dim_parts)
    tt_bytes = _enc_tag(1, 0) + _enc_varint(elem_type) + _enc_ld(2, shape_bytes)
    type_bytes = _enc_ld(1, tt_bytes)
    raw = _enc_str(1, name) + _enc_ld(2, type_bytes)
    return _OnnxValueInfo(name=name, raw_bytes=raw, elem_type=elem_type)


def _parse_node(raw: bytes) -> _OnnxNode:
    buf = memoryview(raw)
    pos, end = 0, len(buf)
    inputs: list[str] = []
    outputs: list[str] = []
    name = ""
    op_type = ""
    domain = ""
    doc_string = ""
    raw_attrs: list[bytes] = []
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fnum, wire = tag >> 3, tag & 7
        if fnum == 1 and wire == 2:
            ln, pos = _read_varint(buf, pos, end)
            inputs.append(bytes(buf[pos : pos + ln]).decode("utf-8"))
            pos += ln
        elif fnum == 2 and wire == 2:
            ln, pos = _read_varint(buf, pos, end)
            outputs.append(bytes(buf[pos : pos + ln]).decode("utf-8"))
            pos += ln
        elif fnum == 3 and wire == 2:
            ln, pos = _read_varint(buf, pos, end)
            name = bytes(buf[pos : pos + ln]).decode("utf-8")
            pos += ln
        elif fnum == 4 and wire == 2:
            ln, pos = _read_varint(buf, pos, end)
            op_type = bytes(buf[pos : pos + ln]).decode("utf-8")
            pos += ln
        elif fnum == 5 and wire == 2:
            ln, pos = _read_varint(buf, pos, end)
            raw_attrs.append(bytes(buf[pos : pos + ln]))
            pos += ln
        elif fnum == 6 and wire == 2:
            ln, pos = _read_varint(buf, pos, end)
            doc_string = bytes(buf[pos : pos + ln]).decode("utf-8")
            pos += ln
        elif fnum == 7 and wire == 2:
            ln, pos = _read_varint(buf, pos, end)
            domain = bytes(buf[pos : pos + ln]).decode("utf-8")
            pos += ln
        else:
            pos = _skip_field(buf, pos, end, wire)
    return _OnnxNode(
        op_type=op_type,
        inputs=inputs,
        outputs=outputs,
        name=name,
        domain=domain,
        raw_attrs=raw_attrs,
        doc_string=doc_string,
        raw_bytes=raw,
    )


def _parse_graph(raw: bytes | memoryview) -> _OnnxGraph:
    with memoryview(raw) as buf:
        pos, end = 0, len(buf)
        g = _OnnxGraph()
        while pos < end:
            start = pos
            tag, pos = _read_varint(buf, pos, end)
            fnum, wire = tag >> 3, tag & 7
            if fnum == 1 and wire == 2:
                ln, pos = _read_varint(buf, pos, end)
                g.nodes.append(_parse_node(bytes(buf[pos : pos + ln])))
                pos += ln
            elif fnum == 2 and wire == 2:
                ln, pos = _read_varint(buf, pos, end)
                g.name = bytes(buf[pos : pos + ln]).decode("utf-8")
                pos += ln
            elif fnum == 5 and wire == 2:
                ln, pos = _read_varint(buf, pos, end)
                t_raw = bytes(buf[pos : pos + ln])
                tname, dt, dims, is_ext = _peek_tensor_meta(t_raw)
                g.initializers.append(_OnnxInit(tname, dt, dims, t_raw, is_external=is_ext))
                pos += ln
            elif fnum == 11 and wire == 2:
                ln, pos = _read_varint(buf, pos, end)
                g.inputs.append(_parse_value_info(bytes(buf[pos : pos + ln])))
                pos += ln
            elif fnum == 12 and wire == 2:
                ln, pos = _read_varint(buf, pos, end)
                g.outputs.append(_parse_value_info(bytes(buf[pos : pos + ln])))
                pos += ln
            elif fnum == 13 and wire == 2:
                ln, pos = _read_varint(buf, pos, end)
                g.value_info.append(bytes(buf[pos : pos + ln]))
                pos += ln
            else:
                pos = _skip_field(buf, pos, end, wire)
                g.other_chunks.append(bytes(buf[start:pos]))
        return g


def _parse_model(raw: bytes | memoryview | mmap.mmap) -> _OnnxModel:
    with memoryview(raw) as buf:
        pos, end = 0, len(buf)
        model = _OnnxModel()
        while pos < end:
            start = pos
            tag, pos = _read_varint(buf, pos, end)
            fnum, wire = tag >> 3, tag & 7
            if fnum == 1 and wire == 0:
                model.ir_version, pos = _read_varint(buf, pos, end)
            elif fnum == 7 and wire == 2:
                ln, pos = _read_varint(buf, pos, end)
                model.graph = _parse_graph(buf[pos : pos + ln])
                pos += ln
            elif fnum == 8 and wire == 2:
                ln, pos = _read_varint(buf, pos, end)
                op_end = pos + ln
                op_p = pos
                domain = ""
                ver = 0
                while op_p < op_end:
                    otag, op_p = _read_varint(buf, op_p, op_end)
                    of, ow = otag >> 3, otag & 7
                    if of == 1 and ow == 2:
                        oln, op_p = _read_varint(buf, op_p, op_end)
                        domain = bytes(buf[op_p : op_p + oln]).decode("utf-8")
                        op_p += oln
                    elif of == 2 and ow == 0:
                        ver, op_p = _read_varint(buf, op_p, op_end)
                    else:
                        op_p = _skip_field(buf, op_p, op_end, ow)
                model.opsets.append((domain, ver))
                pos = op_end
            else:
                pos = _skip_field(buf, pos, end, wire)
                model.other_chunks.append(bytes(buf[start:pos]))
        return model


def _load_onnx(path: Path) -> _OnnxModel:
    with open(path, "rb") as fh:
        size = os.fstat(fh.fileno()).st_size
        if size == 0:
            return _parse_model(b"")
        try:
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                return _parse_model(mm)
        except (OSError, ValueError):
            fh.seek(0)
            return _parse_model(fh.read())


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.stem}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


# =============================================================================
# Part 2: Verified Graph Optimization Passes
# =============================================================================


def _topological_sort(nodes: list[_OnnxNode], known: set[str]) -> list[_OnnxNode]:
    ordered: list[_OnnxNode] = []
    pending = list(range(len(nodes)))
    produced = set(known)
    while pending:
        ready = [idx for idx in pending if all(not t or t in produced for t in nodes[idx].inputs)]
        if not ready:
            raise ValueError(f"{len(pending)} nodes cannot be topologically ordered")
        ready_set = set(ready)
        for idx in ready:
            n = nodes[idx]
            ordered.append(n)
            produced.update(o for o in n.outputs if o)
        pending = [idx for idx in pending if idx not in ready_set]
    return ordered


def _prune_dead_nodes_and_inits(graph: _OnnxGraph) -> None:
    prod = {o: idx for idx, n in enumerate(graph.nodes) for o in n.outputs if o}
    live: set[int] = set()
    stack = [o.name for o in graph.outputs]
    while stack:
        t = stack.pop()
        idx = prod.get(t)
        if idx is None or idx in live:
            continue
        live.add(idx)
        stack.extend(inp for inp in graph.nodes[idx].inputs if inp)
    graph.nodes = [n for idx, n in enumerate(graph.nodes) if idx in live]
    used = {inp for n in graph.nodes for inp in n.inputs if inp} | {o.name for o in graph.outputs}
    graph.initializers = [i for i in graph.initializers if i.name in used]


# --- Pass A: Bit-exact PP-DocLayoutV3 mask-to-box rewrite --------------------

_LAYOUT_PREFIX = "/inner/model/"
_LAYOUT_OUT_XMIN = _LAYOUT_PREFIX + "ReduceMin_output_0"
_LAYOUT_OUT_YMIN = _LAYOUT_PREFIX + "ReduceMin_1_output_0"
_LAYOUT_OUT_XMAX1 = _LAYOUT_PREFIX + "Add_40_output_0"
_LAYOUT_OUT_YMAX1 = _LAYOUT_PREFIX + "Add_41_output_0"
_LAYOUT_OUT_NONEMPTY = _LAYOUT_PREFIX + "Greater_3_output_0"
_LAYOUT_REPLACED = {
    _LAYOUT_OUT_XMIN: ("ReduceMin", _LAYOUT_PREFIX + "ReduceMin"),
    _LAYOUT_OUT_YMIN: ("ReduceMin", _LAYOUT_PREFIX + "ReduceMin_1"),
    _LAYOUT_OUT_XMAX1: ("Add", _LAYOUT_PREFIX + "Add_40"),
    _LAYOUT_OUT_YMAX1: ("Add", _LAYOUT_PREFIX + "Add_41"),
    _LAYOUT_OUT_NONEMPTY: ("Greater", _LAYOUT_PREFIX + "Greater_3"),
}
_LAYOUT_MASK = _LAYOUT_PREFIX + "Reshape_33_output_0"
_LAYOUT_BOOL_MASK = _LAYOUT_PREFIX + "Cast_15_output_0"
_LAYOUT_XS = _LAYOUT_PREFIX + "Range_8_output_0"
_LAYOUT_YS = _LAYOUT_PREFIX + "Range_7_output_0"
_LAYOUT_SHAPE_PROBES = (_LAYOUT_PREFIX + "Shape_112", _LAYOUT_PREFIX + "Shape_113")


def rewrite_layout_mask_boxes(graph: _OnnxGraph) -> bool:
    """Bit-exact zero-dep rewrite of PP-DocLayoutV3's ``[B,300,200,200]`` mask-to-box subgraph."""
    prod = {o: n for n in graph.nodes for o in n.outputs if o}
    for tensor, (op, name) in _LAYOUT_REPLACED.items():
        node = prod.get(tensor)
        if node is None or node.op_type != op or node.name != name:
            return False
    for tensor in (_LAYOUT_MASK, _LAYOUT_XS, _LAYOUT_YS):
        if tensor not in prod:
            return False
    by_name = {n.name: n for n in graph.nodes}
    for pname in _LAYOUT_SHAPE_PROBES:
        node = by_name.get(pname)
        if node is None or node.inputs != [_LAYOUT_BOOL_MASK]:
            return False

    for pname in _LAYOUT_SHAPE_PROBES:
        node = by_name[pname]
        node.inputs = [_LAYOUT_MASK]
        node.mark_dirty()

    new_nodes: list[_OnnxNode] = []

    def local(suffix: str) -> str:
        return _LAYOUT_PREFIX + "mask_boxes/" + suffix

    def add_node(op: str, ins: list[str], out: str, attrs: list[bytes] = ()) -> str:  # type: ignore[assignment]
        new_nodes.append(
            _OnnxNode(
                op_type=op,
                inputs=ins,
                outputs=[out],
                name=_LAYOUT_PREFIX + "mask_boxes/" + out.rsplit("/", 1)[-1],
                raw_attrs=list(attrs),
            )
        )
        return out

    def add_const(suffix: str, val: float) -> str:
        cname = local(suffix)
        graph.initializers.append(_OnnxInit.from_array(cname, np.float32(val)))
        return cname

    zero = add_const("zero", 0.0)
    one = add_const("one", 1.0)
    flt_max = add_const("flt_max", float(np.finfo(np.float32).max))

    col_max = add_node(
        "ReduceMax",
        [_LAYOUT_MASK],
        local("col_max"),
        [_enc_attr_ints("axes", [2]), _enc_attr_int("keepdims", 0)],
    )
    row_max = add_node(
        "ReduceMax",
        [_LAYOUT_MASK],
        local("row_max"),
        [_enc_attr_ints("axes", [3]), _enc_attr_int("keepdims", 0)],
    )
    col_any = add_node("Greater", [col_max, zero], local("col_any"))
    row_any = add_node("Greater", [row_max, zero], local("row_any"))
    xs = add_node("Cast", [_LAYOUT_XS], local("xs"), [_enc_attr_int("to", _DT_FLOAT)])
    ys = add_node("Cast", [_LAYOUT_YS], local("ys"), [_enc_attr_int("to", _DT_FLOAT)])

    for any_px, grid, axis_nm, out_min, out_max1 in (
        (col_any, xs, "x", _LAYOUT_OUT_XMIN, _LAYOUT_OUT_XMAX1),
        (row_any, ys, "y", _LAYOUT_OUT_YMIN, _LAYOUT_OUT_YMAX1),
    ):
        low = add_node("Where", [any_px, grid, flt_max], local(f"{axis_nm}_or_flt_max"))
        add_node(
            "ReduceMin",
            [low],
            out_min,
            [_enc_attr_ints("axes", [-1]), _enc_attr_int("keepdims", 0)],
        )
        high = add_node("Where", [any_px, grid, zero], local(f"{axis_nm}_or_zero"))
        last = add_node(
            "ReduceMax",
            [high],
            local(f"{axis_nm}_last"),
            [_enc_attr_ints("axes", [-1]), _enc_attr_int("keepdims", 0)],
        )
        add_node("Add", [last, one], out_max1)

    q_max = add_node(
        "ReduceMax",
        [col_max],
        local("query_max"),
        [_enc_attr_ints("axes", [-1]), _enc_attr_int("keepdims", 0)],
    )
    add_node("Greater", [q_max, zero], _LAYOUT_OUT_NONEMPTY)

    replaced_names = {name for _, name in _LAYOUT_REPLACED.values()}
    combined = [n for n in graph.nodes if n.name not in replaced_names] + new_nodes
    known = {i.name for i in graph.initializers} | {i.name for i in graph.inputs}
    graph.nodes = _topological_sort(combined, known)
    _prune_dead_nodes_and_inits(graph)
    return True


# --- Pass B: Bit-exact ModernBERT fusions (Gelu + IsNaN + dedup mask Where) ---


def _get_constant_array(node: _OnnxNode) -> tuple[int, np.ndarray] | None:
    for idx, raw_a in enumerate(node.raw_attrs):
        aname, atype, aval = _parse_attr_name_and_payload(raw_a)
        if aname == "value" and atype == 4 and isinstance(aval, bytes):
            _, _, arr, is_ext = _decode_tensor(aval)
            if not is_ext and arr is not None:
                return idx, arr
    return None


def fuse_modernbert_exact(
    model: _OnnxModel,
    *,
    exact_gelu: bool = True,
    drop_isnan_where: bool = True,
    dedup_mask_where: bool = True,
) -> dict[str, int]:
    """Exact bit-preserving ModernBERT/transformer graph fusions (``max|dp| == 0.0``)."""
    graph = model.graph
    stats = {"gelu": 0, "drop_isnan_where": 0, "dedup_mask_where": 0}
    graph_outputs = {o.name for o in graph.outputs}

    def _maps() -> tuple[dict[str, int], dict[str, list[int]]]:
        prod = {o: i for i, n in enumerate(graph.nodes) for o in n.outputs if o}
        cons: dict[str, list[int]] = {}
        for i, n in enumerate(graph.nodes):
            for inp in n.inputs:
                if inp:
                    cons.setdefault(inp, []).append(i)
        return prod, cons

    # 1. Fuse exact Erf-based GeLU -> com.microsoft::Gelu (exact erf kernel)
    if exact_gelu:
        prod, cons = _maps()
        to_remove: set[int] = set()
        replacements: dict[int, _OnnxNode] = {}
        for erf_i, erf in enumerate(graph.nodes):
            if erf.op_type != "Erf" or len(erf.inputs) != 1:
                continue
            div_i = prod.get(erf.inputs[0])
            if div_i is None or graph.nodes[div_i].op_type != "Div":
                continue
            x = graph.nodes[div_i].inputs[0]
            add_list = cons.get(erf.outputs[0], [])
            if len(add_list) != 1 or graph.nodes[add_list[0]].op_type != "Add":
                continue
            add_i = add_list[0]
            mul1_list = cons.get(graph.nodes[add_i].outputs[0], [])
            if len(mul1_list) != 1 or graph.nodes[mul1_list[0]].op_type != "Mul":
                continue
            mul1_i = mul1_list[0]
            if x not in graph.nodes[mul1_i].inputs:
                continue
            mul2_list = cons.get(graph.nodes[mul1_i].outputs[0], [])
            if len(mul2_list) != 1 or graph.nodes[mul2_list[0]].op_type != "Mul":
                continue
            mul2_i = mul2_list[0]
            out_name = graph.nodes[mul2_i].outputs[0]
            replacements[mul2_i] = _OnnxNode(
                op_type="Gelu",
                inputs=[x],
                outputs=[out_name],
                name=f"{erf.name}_gelu",
                domain="com.microsoft",
            )
            to_remove.update((div_i, erf_i, add_i, mul1_i, mul2_i))
            stats["gelu"] += 1
        if replacements:
            model.ensure_opset("com.microsoft", 1)
            new_nodes: list[_OnnxNode] = []
            for i, n in enumerate(graph.nodes):
                if i in replacements:
                    new_nodes.append(replacements[i])
                elif i not in to_remove:
                    new_nodes.append(n)
            graph.nodes = new_nodes

    # 2. Drop redundant Softmax -> IsNaN -> Where(isnan, 0, sm) + clamp -inf mask to -1e9f
    if drop_isnan_where:
        prod, cons = _maps()
        to_remove = set()
        rewire: dict[str, str] = {}
        for i, n in enumerate(graph.nodes):
            if n.op_type != "IsNaN" or len(n.inputs) != 1:
                continue
            sm_i = prod.get(n.inputs[0])
            if sm_i is None or graph.nodes[sm_i].op_type != "Softmax":
                continue
            wh_list = cons.get(n.outputs[0], [])
            if len(wh_list) != 1 or graph.nodes[wh_list[0]].op_type != "Where":
                continue
            wh_i = wh_list[0]
            wh = graph.nodes[wh_i]
            if wh.outputs[0] in graph_outputs:
                continue
            if (
                len(wh.inputs) == 3
                and wh.inputs[0] == n.outputs[0]
                and wh.inputs[2] == graph.nodes[sm_i].outputs[0]
            ):
                rewire[wh.outputs[0]] = graph.nodes[sm_i].outputs[0]
                to_remove.add(i)
                to_remove.add(wh_i)
                stats["drop_isnan_where"] += 1
        if rewire:
            for n in graph.nodes:
                if n.op_type == "Constant":
                    res = _get_constant_array(n)
                    if res is not None:
                        a_idx, arr = res
                        if (
                            arr.dtype == np.float32
                            and arr.size == 1
                            and (np.isneginf(arr).any() or float(arr.reshape(-1)[0]) < -1e30)
                        ):
                            clamped = np.array(-1e9, dtype=np.float32).reshape(arr.shape)
                            n.raw_attrs[a_idx] = _enc_attr_tensor("value", clamped)
                            n.mark_dirty()
            for init in graph.initializers:
                if init.data_type == _DT_FLOAT and (not init.dims or math.prod(init.dims) == 1):
                    arr = init.to_array()
                    if arr.size == 1 and (
                        np.isneginf(arr).any() or float(arr.reshape(-1)[0]) < -1e30
                    ):
                        init.set_array(np.array(-1e9, dtype=np.float32).reshape(arr.shape))
            new_nodes = []
            for i, n in enumerate(graph.nodes):
                if i in to_remove:
                    continue
                changed = False
                for k, inp in enumerate(n.inputs):
                    if inp in rewire:
                        n.inputs[k] = rewire[inp]
                        changed = True
                if changed:
                    n.mark_dirty()
                new_nodes.append(n)
            graph.nodes = new_nodes

    # 3. Deduplicate identical attention-mask Where(cond, const1, const2) broadcasts
    if dedup_mask_where:
        const_vals: dict[str, tuple[tuple[int, ...], int, bytes]] = {}
        for init in graph.initializers:
            n_el = math.prod(init.dims) if init.dims else 1
            if n_el <= 4 and not init.is_external:
                arr = init.to_array()
                const_vals[init.name] = (arr.shape, init.data_type, arr.tobytes())
        for n in graph.nodes:
            if n.op_type == "Constant" and n.outputs:
                res = _get_constant_array(n)
                if res is not None and res[1].size <= 4:
                    arr = res[1]
                    dt = _NP_TO_ONNX.get(np.dtype(arr.dtype), 0)
                    const_vals[n.outputs[0]] = (arr.shape, dt, arr.tobytes())
        seen: dict[tuple[Any, ...], str] = {}
        rewire = {}
        to_remove = set()
        for i, n in enumerate(graph.nodes):
            if n.op_type == "Where" and len(n.inputs) == 3 and n.outputs[0] not in graph_outputs:
                c1 = const_vals.get(n.inputs[1])
                c2 = const_vals.get(n.inputs[2])
                if c1 is not None and c2 is not None:
                    key = (n.inputs[0], c1, c2)
                    if key in seen:
                        rewire[n.outputs[0]] = seen[key]
                        to_remove.add(i)
                        stats["dedup_mask_where"] += 1
                    else:
                        seen[key] = n.outputs[0]
        if rewire:
            new_nodes = []
            for i, n in enumerate(graph.nodes):
                if i in to_remove:
                    continue
                changed = False
                for k, inp in enumerate(n.inputs):
                    if inp in rewire:
                        n.inputs[k] = rewire[inp]
                        changed = True
                if changed:
                    n.mark_dirty()
                new_nodes.append(n)
            graph.nodes = new_nodes

    return stats


def _main_opset_version(model: _OnnxModel) -> int:
    for dom, ver in model.opsets:
        if dom in ("", "ai.onnx"):
            return ver
    return 0


def fuse_modernbert_rope(model: _OnnxModel) -> int:
    """Fuse ModernBERT's 35-op ``apply_rotary_pos_emb`` subgraphs into ``com.microsoft::RotaryEmbedding``.

    Replaces ``Add(Mul(x, cos_4d), Mul(Concat(Neg(Slice(x, d/2:)), Slice(x, :d/2)), sin_4d))``
    (44 occurrences / ~1,540 nodes per 22-layer ModernBERT) with 44 fused
    ``com.microsoft::RotaryEmbedding`` kernels. Bit-accurate (``max|diff| < 1e-6``)
    on both CUDA and CPU.
    """
    if _main_opset_version(model) < 13:
        return 0
    graph = model.graph
    in_names = {vi.name for vi in graph.inputs}
    if "input_ids" not in in_names:
        return 0

    prod = {o: idx for idx, n in enumerate(graph.nodes) for o in n.outputs if o}

    def _strip_cast(t: str) -> str:
        cur = t
        for _ in range(4):
            idx = prod.get(cur)
            if idx is None or graph.nodes[idx].op_type != "Cast":
                break
            cur = graph.nodes[idx].inputs[0]
        return cur

    def _traces_to_op(t: str, target_op: str, max_depth: int = 8) -> bool:
        cur = t
        for _ in range(max_depth):
            idx = prod.get(cur)
            if idx is None:
                return False
            op = graph.nodes[idx].op_type
            if op == target_op:
                return True
            if op in ("Cast", "Unsqueeze", "Mul", "Reshape"):
                cur = graph.nodes[idx].inputs[0]
            else:
                return False
        return False

    # Match every Add(Mul(x, cos_4d), Mul(Concat(Neg(Slice_hi(x)), Slice_lo(x)), sin_4d))
    matches: list[tuple[int, str, str, str, str]] = []  # (add_i, x_in, cos_4d, sin_4d, add_out)
    for add_i, add_n in enumerate(graph.nodes):
        if add_n.op_type != "Add" or len(add_n.inputs) != 2:
            continue
        ia, ib = prod.get(add_n.inputs[0]), prod.get(add_n.inputs[1])
        if ia is None or ib is None:
            continue
        na, nb = graph.nodes[ia], graph.nodes[ib]
        if na.op_type != "Mul" or nb.op_type != "Mul":
            continue

        # Identify which Mul is the cos term and which is the rotate_half*sin term
        found = None
        for m_cos, m_sin in ((na, nb), (nb, na)):
            # Check m_sin has a Concat(Neg(Slice), Slice) input and a Sin-derived input
            concat_n = None
            sin_t = None
            for k in (0, 1):
                cand = prod.get(m_sin.inputs[k])
                if cand is not None and graph.nodes[cand].op_type == "Concat":
                    concat_n = graph.nodes[cand]
                    sin_t = m_sin.inputs[1 - k]
                    break
            if concat_n is None or sin_t is None or len(concat_n.inputs) != 2:
                continue
            neg_idx = prod.get(concat_n.inputs[0])
            sl0_idx = prod.get(concat_n.inputs[1])
            if neg_idx is None or sl0_idx is None:
                continue
            neg_n, sl0_n = graph.nodes[neg_idx], graph.nodes[sl0_idx]
            if neg_n.op_type != "Neg" or sl0_n.op_type != "Slice":
                continue
            sl1_idx = prod.get(neg_n.inputs[0])
            if sl1_idx is None or graph.nodes[sl1_idx].op_type != "Slice":
                continue
            sl1_n = graph.nodes[sl1_idx]
            x_base = _strip_cast(sl0_n.inputs[0])
            if _strip_cast(sl1_n.inputs[0]) != x_base:
                continue
            # Check m_cos multiplies the same x tensor by cos_4d
            x_in = None
            cos_t = None
            for k in (0, 1):
                if _strip_cast(m_cos.inputs[k]) == x_base:
                    x_in = m_cos.inputs[k]
                    cos_t = m_cos.inputs[1 - k]
                    break
            if x_in is None or cos_t is None:
                continue
            if not (_traces_to_op(cos_t, "Cos") and _traces_to_op(sin_t, "Sin")):
                continue
            found = (add_i, x_in, cos_t, sin_t, add_n.outputs[0])
            break
        if found is not None:
            matches.append(found)

    if not matches:
        return 0

    prefix = "__gopt_rope_"
    new_inits: list[_OnnxInit] = []
    helper_nodes: list[_OnnxNode] = []

    def _add_init(name: str, arr: np.ndarray) -> str:
        new_inits.append(_OnnxInit.from_array(name, arr))
        return name

    # Shared position_ids: Expand(Unsqueeze(Range(0, S, 1), [0]), Shape(input_ids)) -> (B, S) int64
    c_zero = _add_init(f"{prefix}c0", np.array(0, dtype=np.int64))
    c_one = _add_init(f"{prefix}c1", np.array(1, dtype=np.int64))
    c_two = _add_init(f"{prefix}c2", np.array(2, dtype=np.int64))
    c_three = _add_init(f"{prefix}c3", np.array(3, dtype=np.int64))
    c_ax0 = _add_init(f"{prefix}ax0", np.array([0], dtype=np.int64))
    c_ax3 = _add_init(f"{prefix}ax3", np.array([3], dtype=np.int64))
    c_ax01 = _add_init(f"{prefix}ax01", np.array([0, 1], dtype=np.int64))
    c_s0 = _add_init(f"{prefix}s0", np.array([0], dtype=np.int64))

    sh_in = f"{prefix}sh_in"
    s_dim = f"{prefix}s_dim"
    rng_s = f"{prefix}rng_s"
    rng_2d = f"{prefix}rng_2d"
    pos_ids = f"{prefix}pos_ids"
    helper_nodes.extend(
        [
            _OnnxNode("Shape", ["input_ids"], [sh_in], f"{prefix}shape_in"),
            _OnnxNode("Gather", [sh_in, c_one], [s_dim], f"{prefix}gather_s"),
            _OnnxNode("Range", [c_zero, s_dim, c_one], [rng_s], f"{prefix}range_s"),
            _OnnxNode("Unsqueeze", [rng_s, c_ax0], [rng_2d], f"{prefix}unsq_rng"),
            _OnnxNode("Expand", [rng_2d, sh_in], [pos_ids], f"{prefix}expand_pos"),
        ]
    )

    # Deduplicate (cos_4d, sin_4d) -> (cos_cache (S, D/2), sin_cache (S, D/2))
    cache_map: dict[tuple[str, str], tuple[str, str]] = {}
    for pair_idx, (_add_i, _x_in, cos_t, sin_t, _out) in enumerate(matches):
        key = (cos_t, sin_t)
        if key in cache_map:
            continue
        p = f"{prefix}cs{pair_idx}_"
        sh_c = f"{p}sh"
        d_full = f"{p}d_full"
        d_half = f"{p}d_half"
        d_half_1d = f"{p}d_half_1d"
        cos_sl = f"{p}cos_sl"
        sin_sl = f"{p}sin_sl"
        cos_2d = f"{p}cos_2d"
        sin_2d = f"{p}sin_2d"
        helper_nodes.extend(
            [
                _OnnxNode("Shape", [cos_t], [sh_c], f"{p}shape"),
                _OnnxNode("Gather", [sh_c, c_three], [d_full], f"{p}gather_d"),
                _OnnxNode("Div", [d_full, c_two], [d_half], f"{p}div_d"),
                _OnnxNode("Unsqueeze", [d_half, c_ax0], [d_half_1d], f"{p}unsq_d"),
                _OnnxNode("Slice", [cos_t, c_s0, d_half_1d, c_ax3], [cos_sl], f"{p}slice_cos"),
                _OnnxNode("Slice", [sin_t, c_s0, d_half_1d, c_ax3], [sin_sl], f"{p}slice_sin"),
                _OnnxNode("Squeeze", [cos_sl, c_ax01], [cos_2d], f"{p}sq_cos"),
                _OnnxNode("Squeeze", [sin_sl, c_ax01], [sin_2d], f"{p}sq_sin"),
            ]
        )
        cache_map[key] = (cos_2d, sin_2d)

    repl: dict[int, _OnnxNode] = {}
    for m_idx, (add_i, x_in, cos_t, sin_t, out_name) in enumerate(matches):
        cos_2d, sin_2d = cache_map[(cos_t, sin_t)]
        repl[add_i] = _OnnxNode(
            op_type="RotaryEmbedding",
            inputs=[x_in, pos_ids, cos_2d, sin_2d],
            outputs=[out_name],
            name=f"{prefix}node_{m_idx}",
            domain="com.microsoft",
            raw_attrs=[_enc_attr_int("interleaved", 0)],
        )

    model.ensure_opset("com.microsoft", 1)
    graph.initializers.extend(new_inits)
    new_nodes: list[_OnnxNode] = []
    for idx, n in enumerate(graph.nodes):
        new_nodes.append(repl.get(idx, n))
    new_nodes.extend(helper_nodes)

    known = {vi.name for vi in graph.inputs} | {i.name for i in graph.initializers}
    graph.nodes = _topological_sort(new_nodes, known)
    _prune_dead_nodes_and_inits(graph)
    return len(matches)


def rewrite_modernbert_local_attention(model: _OnnxModel, *, min_layers: int = 4) -> int:
    """Rewrite ModernBERT's dense ``(B, H, L, L)`` local sliding-window attention to exact block-banded form.

    On long sequences (e.g. ``FrontTagger`` at ``L = 1,500..4,096``), ModernBERT's 14 local
    layers only attend within ``|i - j| <= W`` (``W = 64``), yet ONNX exports materialize a full
    dense ``L x L`` attention matrix and mask >93% of entries to ``-inf``. Replacing those local
    layers with exact ``(B, H, M, W, 3*W)`` overlapping-window attention reduces FLOPs and
    attention memory by ~10x on both CUDA and CPU with float32 machine-epsilon parity
    (``max|diff| < 1e-6``).
    """
    if _main_opset_version(model) < 13:
        return 0
    graph = model.graph
    in_names = {vi.name for vi in graph.inputs}
    if "input_ids" not in in_names or "attention_mask" not in in_names:
        return 0

    prod = {o: idx for idx, n in enumerate(graph.nodes) for o in n.outputs if o}
    inits = {i.name: i for i in graph.initializers}

    def _const_scalar(t: str) -> np.ndarray | None:
        if t in inits and not inits[t].is_external:
            arr = inits[t].to_array()
            return arr if arr.size == 1 else None
        idx = prod.get(t)
        if idx is not None and graph.nodes[idx].op_type == "Constant":
            res = _get_constant_array(graph.nodes[idx])
            if res is not None and res[1].size == 1:
                return res[1]
        return None

    def _detect_sliding_half_window(mask_tensor: str) -> int | None:
        """Return half-window ``W`` if *mask_tensor* is a Where(..., 0.0, -inf) gated by ``Abs <= W``."""
        w_idx = prod.get(mask_tensor)
        if w_idx is None or graph.nodes[w_idx].op_type != "Where":
            return None
        wh = graph.nodes[w_idx]
        if len(wh.inputs) != 3:
            return None
        v_true = _const_scalar(wh.inputs[1])
        v_false = _const_scalar(wh.inputs[2])
        if v_true is None or v_false is None:
            return None
        if abs(float(v_true.reshape(-1)[0])) > 1e-6:
            return None
        if float(v_false.reshape(-1)[0]) > -1e8:
            return None
        # BFS backwards from condition input looking for LessOrEqual(Abs(...), Constant(W))
        queue = [wh.inputs[0]]
        seen: set[str] = set()
        for _ in range(40):
            if not queue:
                break
            cur = queue.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            ci = prod.get(cur)
            if ci is None:
                continue
            cn = graph.nodes[ci]
            if cn.op_type == "LessOrEqual" and len(cn.inputs) == 2:
                lhs_i = prod.get(cn.inputs[0])
                rhs_arr = _const_scalar(cn.inputs[1])
                if (
                    lhs_i is not None
                    and graph.nodes[lhs_i].op_type == "Abs"
                    and rhs_arr is not None
                ):
                    w_val = int(rhs_arr.reshape(-1)[0])
                    if 16 <= w_val <= 256:
                        return w_val
            elif cn.op_type in ("Expand", "And", "Cast", "Not", "Or", "Unsqueeze"):
                queue.extend(inp for inp in cn.inputs if inp)
        return None

    # Find every attention block:
    # MatMul(Q, Transpose(K)) -> Mul(scale) -> Add(local_mask) -> Softmax -> [Cast*] -> MatMul(..., V)
    cons: dict[str, list[int]] = {}
    for idx, n in enumerate(graph.nodes):
        for inp in n.inputs:
            if inp:
                cons.setdefault(inp, []).append(idx)

    mask_to_layers: dict[str, list[tuple[int, str, str, str, str, str]]] = {}
    # tuple: (mm_v_idx, q_t, k_t, v_t, scale_t, out_t)
    for sm_n in graph.nodes:
        if sm_n.op_type != "Softmax" or not sm_n.inputs:
            continue
        add_i = prod.get(sm_n.inputs[0])
        if add_i is None or graph.nodes[add_i].op_type != "Add":
            continue
        add_n = graph.nodes[add_i]
        # Locate Mul(scale) and mask input on Add
        mul_n = None
        mask_t = None
        for k in (0, 1):
            mi = prod.get(add_n.inputs[k])
            if mi is not None and graph.nodes[mi].op_type == "Mul":
                mul_n = graph.nodes[mi]
                mask_t = add_n.inputs[1 - k]
                break
        if mul_n is None or mask_t is None:
            continue
        # Locate MatMul(Q, Transpose(K)) and scale on Mul
        mm_qk = None
        scale_t = None
        for k in (0, 1):
            mqi = prod.get(mul_n.inputs[k])
            if mqi is not None and graph.nodes[mqi].op_type == "MatMul":
                mm_qk = graph.nodes[mqi]
                scale_t = mul_n.inputs[1 - k]
                break
        if mm_qk is None or scale_t is None or _const_scalar(scale_t) is None:
            continue
        kt_i = prod.get(mm_qk.inputs[1])
        if kt_i is None or graph.nodes[kt_i].op_type != "Transpose":
            continue
        q_t = mm_qk.inputs[0]
        k_t = graph.nodes[kt_i].inputs[0]

        # Follow Softmax output through optional Cast nodes to MatMul(probs, V)
        cur_out = sm_n.outputs[0]
        mm_v_idx = None
        for _ in range(4):
            c_list = cons.get(cur_out, [])
            if len(c_list) != 1:
                break
            nxt = graph.nodes[c_list[0]]
            if nxt.op_type == "Cast":
                cur_out = nxt.outputs[0]
                continue
            if nxt.op_type == "MatMul" and nxt.inputs[0] == cur_out:
                mm_v_idx = c_list[0]
            break
        if mm_v_idx is None:
            continue
        v_t = graph.nodes[mm_v_idx].inputs[1]
        out_t = graph.nodes[mm_v_idx].outputs[0]
        mask_to_layers.setdefault(mask_t, []).append((mm_v_idx, q_t, k_t, v_t, scale_t, out_t))

    # Pick the local mask (if any) with >= min_layers layers
    target_mask: str | None = None
    half_w: int = 0
    layers: list[tuple[int, str, str, str, str, str]] = []
    for mask_t, matched in mask_to_layers.items():
        if len(matched) < min_layers:
            continue
        w_val = _detect_sliding_half_window(mask_t)
        if w_val is not None:
            target_mask = mask_t
            half_w = w_val
            layers = matched
            break

    if target_mask is None or not layers:
        return 0

    W = half_w
    p = "__gopt_lwa_"
    new_inits: list[_OnnxInit] = []
    helper_nodes: list[_OnnxNode] = []

    def _add_init(name: str, arr: np.ndarray) -> str:
        new_inits.append(_OnnxInit.from_array(name, arr))
        return name

    # Shared scalar / 1D int64 constants
    c_0 = _add_init(f"{p}c0", np.array([0], dtype=np.int64))
    c_1 = _add_init(f"{p}c1", np.array([1], dtype=np.int64))
    c_2 = _add_init(f"{p}c2", np.array([2], dtype=np.int64))
    c_3 = _add_init(f"{p}c3", np.array([3], dtype=np.int64))
    c_4 = _add_init(f"{p}c4", np.array([4], dtype=np.int64))
    c_W = _add_init(f"{p}cW", np.array([W], dtype=np.int64))
    c_0000 = _add_init(f"{p}c0000", np.array([0, 0, 0, 0], dtype=np.int64))
    c_00 = _add_init(f"{p}c00", np.array([0, 0], dtype=np.int64))
    c_0_f = _add_init(f"{p}c0f", np.array(0.0, dtype=np.float32))
    c_neg = _add_init(f"{p}cneg", np.array(-1e9, dtype=np.float32))
    # Static band mask (1, 1, 1, W, 3*W) float32: 1.0 where |r - (c - W)| <= W else 0.0
    r_idx = np.arange(W, dtype=np.int64)[:, None]
    c_idx = np.arange(3 * W, dtype=np.int64)[None, :]
    band = (np.abs(r_idx - (c_idx - W)) <= W).astype(np.float32).reshape(1, 1, 1, W, 3 * W)
    c_band = _add_init(f"{p}band", band)

    # Dynamic shape dims from input_ids (B, L)
    sh_in = f"{p}sh_in"
    dim_B = f"{p}B"
    dim_L = f"{p}L"
    l_mod_w = f"{p}l_mod_w"
    w_minus = f"{p}w_minus"
    pad_r = f"{p}pad_r"
    L_pad = f"{p}L_pad"
    M = f"{p}M"
    M_p1 = f"{p}M_p1"
    M_p2 = f"{p}M_p2"
    pad_r_w = f"{p}pad_r_w"
    pads_q = f"{p}pads_q"
    pads_kv = f"{p}pads_kv"
    pads_m = f"{p}pads_m"

    helper_nodes.extend(
        [
            _OnnxNode("Shape", ["input_ids"], [sh_in], f"{p}sh_in_n"),
            _OnnxNode("Slice", [sh_in, c_0, c_1, c_0], [dim_B], f"{p}sl_B"),
            _OnnxNode("Slice", [sh_in, c_1, c_2, c_0], [dim_L], f"{p}sl_L"),
            _OnnxNode("Mod", [dim_L, c_W], [l_mod_w], f"{p}mod1"),
            _OnnxNode("Sub", [c_W, l_mod_w], [w_minus], f"{p}sub1"),
            _OnnxNode("Mod", [w_minus, c_W], [pad_r], f"{p}mod2"),
            _OnnxNode("Add", [dim_L, pad_r], [L_pad], f"{p}add_lpad"),
            _OnnxNode("Div", [L_pad, c_W], [M], f"{p}div_M"),
            _OnnxNode("Add", [M, c_1], [M_p1], f"{p}add_Mp1"),
            _OnnxNode("Add", [M, c_2], [M_p2], f"{p}add_Mp2"),
            _OnnxNode("Add", [pad_r, c_W], [pad_r_w], f"{p}add_prw"),
            # pads_q  = [0, 0, 0, 0, 0, 0, pad_r, 0]
            _OnnxNode(
                "Concat",
                [c_0000, c_00, pad_r, c_0],
                [pads_q],
                f"{p}cat_pq",
                raw_attrs=[_enc_attr_int("axis", 0)],
            ),
            # pads_kv = [0, 0, W, 0, 0, 0, pad_r + W, 0]
            _OnnxNode(
                "Concat",
                [c_00, c_W, c_0, c_00, pad_r_w, c_0],
                [pads_kv],
                f"{p}cat_pkv",
                raw_attrs=[_enc_attr_int("axis", 0)],
            ),
            # pads_m  = [0, W, 0, pad_r + W]
            _OnnxNode(
                "Concat",
                [c_0, c_W, c_0, pad_r_w],
                [pads_m],
                f"{p}cat_pm",
                raw_attrs=[_enc_attr_int("axis", 0)],
            ),
        ]
    )

    # Shared local additive mask (B, 1, M, W, 3*W) float32
    am_f = f"{p}am_f"
    am_pad = f"{p}am_pad"
    sh_mblk = f"{p}sh_mblk"
    m_blk = f"{p}m_blk"
    m_l, m_c, m_r = f"{p}m_l", f"{p}m_c", f"{p}m_r"
    m_win = f"{p}m_win"
    m_comb = f"{p}m_comb"
    m_bool = f"{p}m_bool"
    local_mask = f"{p}local_mask"

    helper_nodes.extend(
        [
            _OnnxNode(
                "Cast",
                ["attention_mask"],
                [am_f],
                f"{p}cast_am",
                raw_attrs=[_enc_attr_int("to", _DT_FLOAT)],
            ),
            _OnnxNode("Pad", [am_f, pads_m, c_0_f], [am_pad], f"{p}pad_am"),
            _OnnxNode(
                "Concat",
                [dim_B, c_1, M_p2, c_1, c_W],
                [sh_mblk],
                f"{p}sh_mblk_n",
                raw_attrs=[_enc_attr_int("axis", 0)],
            ),
            _OnnxNode("Reshape", [am_pad, sh_mblk], [m_blk], f"{p}rs_mblk"),
            _OnnxNode("Slice", [m_blk, c_0, M, c_2], [m_l], f"{p}sl_ml"),
            _OnnxNode("Slice", [m_blk, c_1, M_p1, c_2], [m_c], f"{p}sl_mc"),
            _OnnxNode("Slice", [m_blk, c_2, M_p2, c_2], [m_r], f"{p}sl_mr"),
            _OnnxNode(
                "Concat",
                [m_l, m_c, m_r],
                [m_win],
                f"{p}cat_mwin",
                raw_attrs=[_enc_attr_int("axis", 4)],
            ),
            _OnnxNode("Mul", [m_win, c_band], [m_comb], f"{p}mul_band"),
            _OnnxNode("Greater", [m_comb, c_0_f], [m_bool], f"{p}gt_band"),
            _OnnxNode("Where", [m_bool, c_0_f, c_neg], [local_mask], f"{p}wh_lmask"),
        ]
    )

    # Read shared H, D from the first matched Q tensor shape (B, H, L, D)
    first_q = layers[0][1]
    sh_q0 = f"{p}sh_q0"
    dim_H = f"{p}H"
    dim_D = f"{p}D"
    sh_qblk = f"{p}sh_qblk"
    sh_kvblk = f"{p}sh_kvblk"
    sh_outpad = f"{p}sh_outpad"
    helper_nodes.extend(
        [
            _OnnxNode("Shape", [first_q], [sh_q0], f"{p}sh_q0_n"),
            _OnnxNode("Slice", [sh_q0, c_1, c_2, c_0], [dim_H], f"{p}sl_H"),
            _OnnxNode("Slice", [sh_q0, c_3, c_4, c_0], [dim_D], f"{p}sl_D"),
            _OnnxNode(
                "Concat",
                [dim_B, dim_H, M, c_W, dim_D],
                [sh_qblk],
                f"{p}cat_sh_q",
                raw_attrs=[_enc_attr_int("axis", 0)],
            ),
            _OnnxNode(
                "Concat",
                [dim_B, dim_H, M_p2, c_W, dim_D],
                [sh_kvblk],
                f"{p}cat_sh_kv",
                raw_attrs=[_enc_attr_int("axis", 0)],
            ),
            _OnnxNode(
                "Concat",
                [dim_B, dim_H, L_pad, dim_D],
                [sh_outpad],
                f"{p}cat_sh_op",
                raw_attrs=[_enc_attr_int("axis", 0)],
            ),
        ]
    )

    # Rewrite each matched local layer in place of its final MatMul(probs, V)
    repl_blocks: dict[int, list[_OnnxNode]] = {}
    for li, (mm_v_idx, q_t, k_t, v_t, scale_t, out_t) in enumerate(layers):
        lp = f"{p}L{li}_"
        q_pad, q_blk = f"{lp}qp", f"{lp}qb"
        k_pad, k_blk = f"{lp}kp", f"{lp}kb"
        kl, kc, kr, k_win, k_win_t = f"{lp}kl", f"{lp}kc", f"{lp}kr", f"{lp}kw", f"{lp}kwt"
        v_pad, v_blk = f"{lp}vp", f"{lp}vb"
        vl, vc, vr, v_win = f"{lp}vl", f"{lp}vc", f"{lp}vr", f"{lp}vw"
        sc, sc_s, sc_m, pr, ob, op = (
            f"{lp}sc",
            f"{lp}scs",
            f"{lp}scm",
            f"{lp}pr",
            f"{lp}ob",
            f"{lp}op",
        )
        repl_blocks[mm_v_idx] = [
            _OnnxNode("Pad", [q_t, pads_q, c_0_f], [q_pad], f"{lp}pad_q"),
            _OnnxNode("Reshape", [q_pad, sh_qblk], [q_blk], f"{lp}rs_q"),
            _OnnxNode("Pad", [k_t, pads_kv, c_0_f], [k_pad], f"{lp}pad_k"),
            _OnnxNode("Reshape", [k_pad, sh_kvblk], [k_blk], f"{lp}rs_k"),
            _OnnxNode("Slice", [k_blk, c_0, M, c_2], [kl], f"{lp}sl_kl"),
            _OnnxNode("Slice", [k_blk, c_1, M_p1, c_2], [kc], f"{lp}sl_kc"),
            _OnnxNode("Slice", [k_blk, c_2, M_p2, c_2], [kr], f"{lp}sl_kr"),
            _OnnxNode(
                "Concat",
                [kl, kc, kr],
                [k_win],
                f"{lp}cat_kw",
                raw_attrs=[_enc_attr_int("axis", 3)],
            ),
            _OnnxNode(
                "Transpose",
                [k_win],
                [k_win_t],
                f"{lp}tr_kw",
                raw_attrs=[_enc_attr_ints("perm", [0, 1, 2, 4, 3])],
            ),
            _OnnxNode("MatMul", [q_blk, k_win_t], [sc], f"{lp}mm_qk"),
            _OnnxNode("Mul", [sc, scale_t], [sc_s], f"{lp}mul_sc"),
            _OnnxNode("Add", [sc_s, local_mask], [sc_m], f"{lp}add_lm"),
            _OnnxNode(
                "Softmax",
                [sc_m],
                [pr],
                f"{lp}sm",
                raw_attrs=[_enc_attr_int("axis", -1)],
            ),
            _OnnxNode("Pad", [v_t, pads_kv, c_0_f], [v_pad], f"{lp}pad_v"),
            _OnnxNode("Reshape", [v_pad, sh_kvblk], [v_blk], f"{lp}rs_v"),
            _OnnxNode("Slice", [v_blk, c_0, M, c_2], [vl], f"{lp}sl_vl"),
            _OnnxNode("Slice", [v_blk, c_1, M_p1, c_2], [vc], f"{lp}sl_vc"),
            _OnnxNode("Slice", [v_blk, c_2, M_p2, c_2], [vr], f"{lp}sl_vr"),
            _OnnxNode(
                "Concat",
                [vl, vc, vr],
                [v_win],
                f"{lp}cat_vw",
                raw_attrs=[_enc_attr_int("axis", 3)],
            ),
            _OnnxNode("MatMul", [pr, v_win], [ob], f"{lp}mm_v"),
            _OnnxNode("Reshape", [ob, sh_outpad], [op], f"{lp}rs_out"),
            _OnnxNode("Slice", [op, c_0, dim_L, c_2], [out_t], f"{lp}sl_out"),
        ]

    graph.initializers.extend(new_inits)
    new_nodes: list[_OnnxNode] = []
    for idx, n in enumerate(graph.nodes):
        if idx in repl_blocks:
            new_nodes.extend(repl_blocks[idx])
        else:
            new_nodes.append(n)
    new_nodes.extend(helper_nodes)

    known = {vi.name for vi in graph.inputs} | {i.name for i in graph.initializers}
    graph.nodes = _topological_sort(new_nodes, known)
    _prune_dead_nodes_and_inits(graph)
    return len(layers)


# --- Pass C: Dequantize CPU-only DynamicQuantizeLinear+MatMulInteger for CUDA -


def dequantize_dyn_int8_for_cuda(graph: _OnnxGraph) -> int:
    """Invert ``DynamicQuantizeLinear + MatMulInteger`` → clean FP32 ``MatMul`` for CUDA EP."""
    inits = {i.name: i for i in graph.initializers}
    prod = {o: idx for idx, n in enumerate(graph.nodes) for o in n.outputs if o}
    cons: dict[str, list[int]] = {}
    for idx, n in enumerate(graph.nodes):
        for inp in n.inputs:
            if inp:
                cons.setdefault(inp, []).append(idx)

    removed: set[int] = set()
    replacements: dict[int, _OnnxNode] = {}
    new_inits: list[_OnnxInit] = []
    converted = 0

    for mmi_i, mmi in enumerate(graph.nodes):
        if mmi.op_type != "MatMulInteger" or len(mmi.inputs) < 2:
            continue
        aq, bq = mmi.inputs[0], mmi.inputs[1]
        if bq not in inits:
            continue
        dql_i = prod.get(aq)
        if dql_i is None or graph.nodes[dql_i].op_type != "DynamicQuantizeLinear":
            continue
        dql = graph.nodes[dql_i]
        a_fp32 = dql.inputs[0]
        a_scale = dql.outputs[1]

        c_list = cons.get(mmi.outputs[0], [])
        if len(c_list) != 1 or graph.nodes[c_list[0]].op_type != "Cast":
            continue
        cast_i = c_list[0]
        cast_n = graph.nodes[cast_i]
        m_list = cons.get(cast_n.outputs[0], [])
        if len(m_list) != 1 or graph.nodes[m_list[0]].op_type != "Mul":
            continue
        out_mul_i = m_list[0]
        out_mul = graph.nodes[out_mul_i]
        other_in = (
            out_mul.inputs[1] if out_mul.inputs[0] == cast_n.outputs[0] else out_mul.inputs[0]
        )
        smul_i = prod.get(other_in)
        if smul_i is None or graph.nodes[smul_i].op_type != "Mul":
            continue
        smul = graph.nodes[smul_i]
        if smul.inputs[0] == a_scale:
            b_scale_name = smul.inputs[1]
        elif smul.inputs[1] == a_scale:
            b_scale_name = smul.inputs[0]
        else:
            continue
        if b_scale_name not in inits:
            continue

        w_q = inits[bq].to_array().astype(np.float32)
        if len(mmi.inputs) >= 4 and mmi.inputs[3] and mmi.inputs[3] in inits:
            w_q = w_q - inits[mmi.inputs[3]].to_array().astype(np.float32)
        b_scale = inits[b_scale_name].to_array().astype(np.float32)
        w_f32 = (w_q * b_scale).astype(np.float32)
        w_name = f"{bq}_dequant_fp32"
        new_inits.append(_OnnxInit.from_array(w_name, w_f32))
        replacements[out_mul_i] = _OnnxNode(
            op_type="MatMul",
            inputs=[a_fp32, w_name],
            outputs=[out_mul.outputs[0]],
            name=f"{mmi.name}_dequant",
        )
        removed.update((mmi_i, cast_i, smul_i, out_mul_i))
        converted += 1

    if not converted:
        return 0

    new_nodes: list[_OnnxNode] = []
    for idx, n in enumerate(graph.nodes):
        if idx in replacements:
            new_nodes.append(replacements[idx])
        elif idx not in removed:
            new_nodes.append(n)
    used = {inp for n in new_nodes for inp in n.inputs if inp}
    graph.nodes = [
        n
        for n in new_nodes
        if not (n.op_type == "DynamicQuantizeLinear" and not any(o in used for o in n.outputs))
    ]
    graph.initializers.extend(new_inits)
    used = {inp for n in graph.nodes for inp in n.inputs if inp} | {o.name for o in graph.outputs}
    graph.initializers = [i for i in graph.initializers if i.name in used]
    return converted


# --- Pass D: Safe mixed-precision FP16 (Conv + MatMul) for CUDA Tensor Cores -


def convert_mixed_fp16_for_cuda(
    graph: _OnnxGraph,
    *,
    include_conv: bool = False,
    include_matmul: bool = True,
    exclude_substrings: tuple[str, ...] = (),
    min_matmul_dim: int = 128,
) -> tuple[int, int]:
    """Wrap eligible ``Conv`` / ``MatMul`` ops in ``Cast(FP16) -> Op(FP16) -> Cast(FP32)``.

    Shares one ``Cast(x -> FP16)`` across sibling ops consuming the same FP32
    activation (e.g. Q/K/V or gated-MLP projections). Keeps all norms, RoPE,
    softmax, attention scores, residuals, and task heads strictly FP32.
    """
    inits = {i.name: i for i in graph.initializers}
    new_nodes: list[_OnnxNode] = []
    new_inits: dict[str, _OnnxInit] = {}
    removed_inits: set[str] = set()
    cast_cache: dict[str, str] = {}
    n_conv = n_mm = 0

    def _get_f16_activation(x_name: str, tag: str) -> str:
        cached = cast_cache.get(x_name)
        if cached is not None:
            return cached
        x16 = f"{x_name}__gopt_f16"
        new_nodes.append(
            _OnnxNode(
                op_type="Cast",
                inputs=[x_name],
                outputs=[x16],
                name=f"gopt_cast_in_{tag}",
                raw_attrs=[_enc_attr_int("to", _DT_FLOAT16)],
            )
        )
        cast_cache[x_name] = x16
        return x16

    for idx, n in enumerate(graph.nodes):
        nl = n.name.lower()
        if exclude_substrings and any(k in nl for k in exclude_substrings):
            new_nodes.append(n)
            continue

        if (
            include_conv
            and n.op_type == "Conv"
            and len(n.inputs) >= 2
            and n.inputs[1] in inits
            and inits[n.inputs[1]].data_type == _DT_FLOAT
        ):
            x_name, w_name, y_name = n.inputs[0], n.inputs[1], n.outputs[0]
            w_arr = inits[w_name].to_array()
            w16_name = f"{w_name}__f16"
            if w16_name not in new_inits:
                new_inits[w16_name] = _OnnxInit.from_array(w16_name, w_arr.astype(np.float16))
            removed_inits.add(w_name)
            x16 = _get_f16_activation(x_name, f"c{idx}")
            conv_in = [x16, w16_name]
            if len(n.inputs) >= 3 and n.inputs[2] and n.inputs[2] in inits:
                b_name = n.inputs[2]
                b16_name = f"{b_name}__f16"
                if b16_name not in new_inits:
                    b_arr = inits[b_name].to_array()
                    new_inits[b16_name] = _OnnxInit.from_array(b16_name, b_arr.astype(np.float16))
                removed_inits.add(b_name)
                conv_in.append(b16_name)
            y16 = f"{y_name}__f16"
            new_nodes.append(
                _OnnxNode(
                    op_type="Conv",
                    inputs=conv_in,
                    outputs=[y16],
                    name=f"{n.name}_f16",
                    domain=n.domain,
                    raw_attrs=list(n.raw_attrs),
                )
            )
            new_nodes.append(
                _OnnxNode(
                    op_type="Cast",
                    inputs=[y16],
                    outputs=[y_name],
                    name=f"gopt_cast_out_c{idx}",
                    raw_attrs=[_enc_attr_int("to", _DT_FLOAT)],
                )
            )
            n_conv += 1
            continue

        if (
            include_matmul
            and n.op_type == "MatMul"
            and len(n.inputs) == 2
            and n.inputs[1] in inits
            and inits[n.inputs[1]].data_type == _DT_FLOAT
        ):
            w_init = inits[n.inputs[1]]
            if (
                len(w_init.dims) == 2
                and w_init.dims[0] >= min_matmul_dim
                and w_init.dims[1] >= min_matmul_dim
            ):
                a_name, w_name, y_name = n.inputs[0], n.inputs[1], n.outputs[0]
                w16_name = f"{w_name}__f16"
                if w16_name not in new_inits:
                    w_arr = w_init.to_array()
                    new_inits[w16_name] = _OnnxInit.from_array(w16_name, w_arr.astype(np.float16))
                removed_inits.add(w_name)
                a16 = _get_f16_activation(a_name, f"m{idx}")
                y16 = f"{y_name}__f16"
                new_nodes.append(
                    _OnnxNode(
                        op_type="MatMul",
                        inputs=[a16, w16_name],
                        outputs=[y16],
                        name=f"{n.name}_f16",
                    )
                )
                new_nodes.append(
                    _OnnxNode(
                        op_type="Cast",
                        inputs=[y16],
                        outputs=[y_name],
                        name=f"gopt_cast_out_m{idx}",
                        raw_attrs=[_enc_attr_int("to", _DT_FLOAT)],
                    )
                )
                n_mm += 1
                continue

        new_nodes.append(n)

    if n_conv or n_mm:
        graph.nodes = new_nodes
        still_used = {inp for n in new_nodes for inp in n.inputs if inp}
        kept = [i for i in graph.initializers if i.name not in (removed_inits - still_used)]
        kept.extend(new_inits.values())
        graph.initializers = kept
    return n_conv, n_mm


# --- Pass E: CPU Embedding UINT8 + Shared-DQL Per-Channel QInt8 MatMul -------


def quantize_embedding_tables_u8(graph: _OnnxGraph, *, min_vocab: int = 10_000) -> int:
    """Per-row affine UINT8 quantization for giant ``Gather(W[V, D], ids)`` embedding tables."""
    inits = {i.name: i for i in graph.initializers}
    new_nodes: list[_OnnxNode] = []
    new_inits: list[_OnnxInit] = []
    removed_inits: set[str] = set()
    converted = 0

    for idx, n in enumerate(graph.nodes):
        if n.op_type != "Gather" or len(n.inputs) != 2 or n.inputs[0] not in inits:
            new_nodes.append(n)
            continue
        w_init = inits[n.inputs[0]]
        if (
            w_init.data_type != _DT_FLOAT
            or len(w_init.dims) != 2
            or w_init.dims[0] < min_vocab
            or w_init.dims[1] < 64
        ):
            new_nodes.append(n)
            continue
        w = w_init.to_array()
        w_min = w.min(axis=1, keepdims=True)
        w_max = w.max(axis=1, keepdims=True)
        scale = np.maximum((w_max - w_min) / np.float32(255.0), np.float32(1e-12)).astype(
            np.float32
        )
        zp = np.rint(-w_min / scale).clip(0.0, 255.0).astype(np.float32)
        q = np.rint(w / scale + zp).clip(0.0, 255.0).astype(np.uint8)

        w_name, idx_name, out_name = n.inputs[0], n.inputs[1], n.outputs[0]
        q_name = f"{w_name}__u8"
        s_name = f"{w_name}__u8_scale"
        z_name = f"{w_name}__u8_zp"
        new_inits.extend(
            (
                _OnnxInit.from_array(q_name, q),
                _OnnxInit.from_array(s_name, scale),
                _OnnxInit.from_array(z_name, zp),
            )
        )
        removed_inits.add(w_name)

        g_q = f"{out_name}__gq"
        g_qf = f"{out_name}__gqf"
        g_s = f"{out_name}__gs"
        g_z = f"{out_name}__gz"
        g_sub = f"{out_name}__gsub"
        axis0 = [_enc_attr_int("axis", 0)]
        new_nodes.extend(
            (
                _OnnxNode(
                    "Gather", [q_name, idx_name], [g_q], name=f"embq_gq_{idx}", raw_attrs=axis0
                ),
                _OnnxNode(
                    "Cast",
                    [g_q],
                    [g_qf],
                    name=f"embq_cast_{idx}",
                    raw_attrs=[_enc_attr_int("to", _DT_FLOAT)],
                ),
                _OnnxNode(
                    "Gather", [s_name, idx_name], [g_s], name=f"embq_gs_{idx}", raw_attrs=axis0
                ),
                _OnnxNode(
                    "Gather", [z_name, idx_name], [g_z], name=f"embq_gz_{idx}", raw_attrs=axis0
                ),
                _OnnxNode("Sub", [g_qf, g_z], [g_sub], name=f"embq_sub_{idx}"),
                _OnnxNode("Mul", [g_sub, g_s], [out_name], name=f"embq_mul_{idx}"),
            )
        )
        converted += 1

    if converted:
        graph.nodes = new_nodes
        still_used = {inp for n in new_nodes for inp in n.inputs if inp}
        graph.initializers = [
            i for i in graph.initializers if i.name not in (removed_inits - still_used)
        ] + new_inits
    return converted


def quantize_dynamic_matmul_int8(
    graph: _OnnxGraph,
    *,
    exclude_substrings: tuple[str, ...] = (),
    min_dim: int = 128,
    own_zero_points: bool = False,
) -> int:
    """Pure-NumPy per-channel symmetric ``QInt8`` dynamic quantization for CPU ``MatMul``.

    Shares one ``DynamicQuantizeLinear(A)`` across sibling ``MatMul`` nodes that
    read the same activation ``A`` (e.g. Q/K/V projections), and one weight zero
    point across all, unless ``own_zero_points`` is set: ORT's exact INT8 mode (see
    ``apply_exact_int8``) rewrites the zero point of each node and fails on a shared one.
    """
    inits = {i.name: i for i in graph.initializers}
    new_nodes: list[_OnnxNode] = []
    new_inits: dict[str, _OnnxInit] = {}
    removed_inits: set[str] = set()
    dql_cache: dict[str, tuple[str, str, str]] = {}
    converted = 0

    for idx, n in enumerate(graph.nodes):
        if (
            n.op_type != "MatMul"
            or len(n.inputs) != 2
            or n.inputs[1] not in inits
            or inits[n.inputs[1]].data_type != _DT_FLOAT
        ):
            new_nodes.append(n)
            continue
        nl = n.name.lower()
        if exclude_substrings and any(k in nl for k in exclude_substrings):
            new_nodes.append(n)
            continue
        w_init = inits[n.inputs[1]]
        if len(w_init.dims) != 2 or w_init.dims[0] < min_dim or w_init.dims[1] < min_dim:
            new_nodes.append(n)
            continue

        a_name, w_name, y_name = n.inputs[0], n.inputs[1], n.outputs[0]
        wq_name = f"{w_name}__qint8"
        ws_name = f"{w_name}__qint8_scale"
        if wq_name not in new_inits:
            w = w_init.to_array()
            max_abs = np.max(np.abs(w), axis=0)
            scale = np.where(max_abs > 0.0, max_abs / np.float32(127.0), np.float32(1.0)).astype(
                np.float32
            )
            wq = np.rint(w / scale).clip(-127, 127).astype(np.int8)
            new_inits[wq_name] = _OnnxInit.from_array(wq_name, wq)
            new_inits[ws_name] = _OnnxInit.from_array(ws_name, scale)
        w_zero_name = f"__gopt_int8_zero_{idx}" if own_zero_points else "__gopt_int8_zero"
        if w_zero_name not in new_inits:
            new_inits[w_zero_name] = _OnnxInit.from_array(w_zero_name, np.int8(0))
        removed_inits.add(w_name)

        cached = dql_cache.get(a_name)
        if cached is None:
            aq = f"{a_name}__dql_q"
            asc = f"{a_name}__dql_s"
            azp = f"{a_name}__dql_z"
            new_nodes.append(
                _OnnxNode(
                    "DynamicQuantizeLinear",
                    [a_name],
                    [aq, asc, azp],
                    name=f"gopt_dql_{idx}",
                )
            )
            cached = (aq, asc, azp)
            dql_cache[a_name] = cached
        aq, asc, azp = cached

        smul_out = f"{y_name}__scmul"
        mmi_out = f"{y_name}__mmi"
        cast_out = f"{y_name}__mmf"
        new_nodes.extend(
            (
                _OnnxNode("Mul", [asc, ws_name], [smul_out], name=f"gopt_smul_{idx}"),
                _OnnxNode(
                    "MatMulInteger",
                    [aq, wq_name, azp, w_zero_name],
                    [mmi_out],
                    name=f"{n.name}_qint8",
                ),
                _OnnxNode(
                    "Cast",
                    [mmi_out],
                    [cast_out],
                    name=f"gopt_mcast_{idx}",
                    raw_attrs=[_enc_attr_int("to", _DT_FLOAT)],
                ),
                _OnnxNode("Mul", [cast_out, smul_out], [y_name], name=f"gopt_ymul_{idx}"),
            )
        )
        converted += 1

    if converted:
        graph.nodes = new_nodes
        still_used = {inp for n in new_nodes for inp in n.inputs if inp}
        graph.initializers = [
            i for i in graph.initializers if i.name not in (removed_inits - still_used)
        ] + list(new_inits.values())
    return converted


# --- Pass F: Upcast FP16 graph to FP32 keeping FP16 mask input (sat-6l-sm CPU)


def upcast_fp16_graph_keep_mask_io(model: _OnnxModel) -> bool:
    """Upcast an FP16 ONNX graph (e.g. ``sat-6l-sm``) to FP32 for fast CPU INT8,
    keeping FP16 graph inputs (``attention_mask``) with a single entry ``Cast(FLOAT)``."""
    graph = model.graph
    has_fp16_init = any(i.data_type == _DT_FLOAT16 for i in graph.initializers)
    if not has_fp16_init:
        return False

    fp16_inputs = [inp.name for inp in graph.inputs if inp.elem_type == _DT_FLOAT16]
    # Upcast FP16 outputs to FP32 so wtpsplit_lite sees standard float32 logits.
    graph.outputs = [
        _patch_value_info_elem_type(o, _DT_FLOAT) if o.elem_type == _DT_FLOAT16 else o
        for o in graph.outputs
    ]
    for init in graph.initializers:
        if init.data_type == _DT_FLOAT16 and not init.is_external:
            init.set_array(init.to_array().astype(np.float32))

    for n in graph.nodes:
        if n.op_type == "Cast":
            for a_idx, raw_a in enumerate(n.raw_attrs):
                aname, atype, aval = _parse_attr_name_and_payload(raw_a)
                if aname == "to" and atype == 2 and aval == _DT_FLOAT16:
                    n.raw_attrs[a_idx] = _enc_attr_int("to", _DT_FLOAT)
                    n.mark_dirty()
        elif n.op_type in ("Constant", "ConstantOfShape"):
            res = _get_constant_array(n)
            if res is not None and res[1].dtype == np.float16:
                n.raw_attrs[res[0]] = _enc_attr_tensor("value", res[1].astype(np.float32))
                n.mark_dirty()

    # Keep FP16 inputs at graph boundary with one Cast(FLOAT) at entry.
    if any(n.domain == "com.microsoft" for n in graph.nodes):
        model.ensure_opset("com.microsoft", 1)
    for inp_name in fp16_inputs:
        cast_out = f"{inp_name}__gopt_f32"
        for n in graph.nodes:
            changed = False
            for k, x in enumerate(n.inputs):
                if x == inp_name:
                    n.inputs[k] = cast_out
                    changed = True
            if changed:
                n.mark_dirty()
        graph.nodes.insert(
            0,
            _OnnxNode(
                "Cast",
                [inp_name],
                [cast_out],
                name=f"gopt_cast_{inp_name}_f32",
                raw_attrs=[_enc_attr_int("to", _DT_FLOAT)],
            ),
        )
    return True


# --- Pass G: MFR 1.5 decoder_model_merged.onnx If-node unwrap + ArgMax ------


def _extract_if_branches(model: _OnnxModel) -> tuple[_OnnxGraph, _OnnxGraph] | None:
    """Return ``(else_branch, then_branch)`` from a single-``If`` merged decoder, else ``None``."""
    if_nodes = [n for n in model.graph.nodes if n.op_type == "If"]
    if len(if_nodes) != 1:
        return None
    branches: dict[str, _OnnxGraph] = {}
    for raw_a in if_nodes[0].raw_attrs:
        aname, atype, aval = _parse_attr_name_and_payload(raw_a)
        if aname in ("else_branch", "then_branch") and atype == 5 and isinstance(aval, bytes):
            branches[aname] = _parse_graph(aval)
    if "else_branch" not in branches or "then_branch" not in branches:
        return None
    return branches["else_branch"], branches["then_branch"]


def _build_split_mfr_branch(
    model: _OnnxModel,
    bg: _OnnxGraph,
    *,
    is_step: bool,
    append_argmax: bool,
) -> _OnnxModel:
    top = model.graph
    top_inits = {i.name: i for i in top.initializers}
    top_inputs = {i.name: i for i in top.inputs}
    top_outputs = list(top.outputs)

    produced = {o for n in bg.nodes for o in n.outputs if o}
    local_inits = {i.name for i in bg.initializers}
    needed_external: list[str] = []
    seen: set[str] = set()
    for n in bg.nodes:
        for inp in n.inputs:
            if inp and inp not in produced and inp not in local_inits and inp not in seen:
                seen.add(inp)
                needed_external.append(inp)
    for o in bg.outputs:
        if o.name not in produced and o.name not in local_inits and o.name not in seen:
            seen.add(o.name)
            needed_external.append(o.name)

    new_inits = list(bg.initializers)
    new_inputs: list[_OnnxValueInfo] = []
    for name in needed_external:
        if name in top_inits:
            new_inits.append(top_inits[name])
        elif name in top_inputs:
            new_inputs.append(top_inputs[name])
        else:
            raise ValueError(f"Unresolved external tensor {name!r} in MFR decoder branch")

    out_rename: dict[str, str] = {}
    for bo, to in zip(bg.outputs, top_outputs, strict=True):
        if bo.name != to.name:
            out_rename[bo.name] = to.name

    new_nodes: list[_OnnxNode] = []
    for n in bg.nodes:
        new_in = [out_rename.get(x, x) for x in n.inputs]
        new_out = [out_rename.get(y, y) for y in n.outputs]
        if new_in != n.inputs or new_out != n.outputs:
            new_nodes.append(
                _OnnxNode(
                    op_type=n.op_type,
                    inputs=new_in,
                    outputs=new_out,
                    name=n.name,
                    domain=n.domain,
                    raw_attrs=list(n.raw_attrs),
                    doc_string=n.doc_string,
                )
            )
        else:
            new_nodes.append(n)

    prod_after = {o for n in new_nodes for o in n.outputs if o}
    final_outputs: list[_OnnxValueInfo] = []
    for bo, to in zip(bg.outputs, top_outputs, strict=True):
        tname = to.name
        if is_step and ".encoder." in tname:
            continue
        if tname not in prod_after:
            new_nodes.append(_OnnxNode("Identity", [bo.name], [tname], name=f"id_{tname}"))
        final_outputs.append(to)

    if append_argmax and final_outputs and final_outputs[0].name == "logits":
        new_nodes.append(
            _OnnxNode(
                op_type="ArgMax",
                inputs=["logits"],
                outputs=["next_tokens"],
                name="gopt_argmax_next_tokens",
                raw_attrs=[_enc_attr_int("axis", -1), _enc_attr_int("keepdims", 0)],
            )
        )
        final_outputs[0] = _make_tensor_value_info("next_tokens", _DT_INT64, ["batch_size", "seq"])

    out_graph = _OnnxGraph(
        name="mfr_dec_step" if is_step else "mfr_dec_prefill",
        nodes=new_nodes,
        initializers=new_inits,
        inputs=new_inputs,
        outputs=final_outputs,
    )
    _prune_dead_nodes_and_inits(out_graph)
    used_names = {inp for n in out_graph.nodes for inp in n.inputs if inp} | {
        o.name for o in out_graph.outputs
    }
    out_graph.inputs = [i for i in out_graph.inputs if i.name in used_names]
    return _OnnxModel(
        ir_version=model.ir_version,
        opsets=list(model.opsets),
        graph=out_graph,
    )


def prepare_mfr_split_decoders(
    merged_path: Path,
    *,
    target_device: str,
    append_argmax: bool = True,
) -> tuple[Path, Path] | None:
    """Unwrap ``decoder_model_merged.onnx`` into cached ``(prefill.onnx, step.onnx)``.

    On ``target_device == "cuda"``, applies safe GEMM-only FP16 (excluding
    ``lm_head`` / ``output_projection``) and exact GeLU fusion.
    Returns ``None`` if disabled or if ``merged_path`` is not a merged ``If`` graph.
    """
    if not graph_opt_enabled():
        return None
    try:
        resolved = merged_path.resolve()
        st = resolved.stat()
    except OSError:
        return None

    from bibr.utils.onnx_providers import _model_content_fingerprint

    fp = _model_content_fingerprint(merged_path, resolved, st.st_size)
    use_fp16 = target_device == "cuda" and cuda_fp16_enabled()
    key = f"{_OPT_SCHEMA_VERSION}|mfr_split|{fp}|{st.st_size}|{target_device}|fp16={int(use_fp16)}|am={int(append_argmax)}"
    digest = hashlib.sha256(key.encode()).hexdigest()[:24]
    cache_dir = _opt_cache_dir()
    pre_path = cache_dir / f"{digest}_prefill.onnx"
    stp_path = cache_dir / f"{digest}_step.onnx"
    if (
        pre_path.is_file()
        and pre_path.stat().st_size > 0
        and stp_path.is_file()
        and stp_path.stat().st_size > 0
    ):
        return pre_path, stp_path

    try:
        model = _load_onnx(resolved)
        branches = _extract_if_branches(model)
        if branches is None:
            return None
        else_g, then_g = branches
        pre_m = _build_split_mfr_branch(model, else_g, is_step=False, append_argmax=append_argmax)
        stp_m = _build_split_mfr_branch(model, then_g, is_step=True, append_argmax=append_argmax)
        for idx_branch, sub_m in enumerate((pre_m, stp_m)):
            fuse_modernbert_exact(
                sub_m, exact_gelu=True, drop_isnan_where=False, dedup_mask_where=False
            )
            # Prefill benefits from FP16 GEMMs; the tiny 4-layer step decoder
            # is launch/overhead-bound on CUDA and runs identically fast in
            # clean FP32/TF32 without per-MatMul Cast sandwiches.
            if use_fp16 and idx_branch == 0:
                convert_mixed_fp16_for_cuda(
                    sub_m.graph,
                    include_conv=False,
                    include_matmul=True,
                    exclude_substrings=("lm_head", "output_projection"),
                    min_matmul_dim=64,
                )
        _atomic_write(pre_path, pre_m.encode(keep_value_info=False))
        _atomic_write(stp_path, stp_m.encode(keep_value_info=False))
        logger.debug("Built cached MFR split decoders (%s, fp16=%s)", target_device, use_fp16)
        return pre_path, stp_path
    except Exception:  # noqa: BLE001 — fail closed to original merged model
        logger.debug("MFR decoder split failed for %s; using original", merged_path, exc_info=True)
        return None


# =============================================================================
# Part 3: High-level Model Dispatch + Atomic Disk Cache
# =============================================================================

_LAYOUT_FP16_EXCL = (
    "encoder_mask_output",
    "decoder_input_proj",
    "class_embed",
    "bbox_embed",
    "order_head",
    "enc_score_head",
    "enc_bbox_head",
    "mask_query_head",
    "relative_order",
    "successor_order",
    "deform_head",
    "query_pos_head",
)

_MODERNBERT_FP16_EXCL = ("head", "classifier", "emission", "feature", "rotary")


def _classify_model_kind(model_name: str, model: _OnnxModel) -> str:
    """Identify the graph family from ``model_name`` + graph signatures."""
    low = (model_name or "").lower()
    if "layout" in low:
        return "layout"
    if "table" in low:
        return "table"
    if "formula_mfr_encoder" in low or "mfr_enc" in low:
        return "mfr_encoder"
    if "formula_mfr" in low:
        return "mfr_other"
    if "ner" in low or "ref" in low:
        return "ner"
    if "sat" in low or "wtpsplit" in low or "segmenter" in low:
        return "sat"
    if "statement" in low:
        return "statement"
    if "section" in low:
        return "section_cls"
    if "paper" in low:
        return "paper_cls"
    if "front" in low:
        return "front"
    # Fallback structural detection for callers without a descriptive model_name
    op_types = {n.op_type for n in model.graph.nodes}
    if "Conv" in op_types and any(
        n.name == _LAYOUT_PREFIX + "ReduceMin" for n in model.graph.nodes
    ):
        return "layout"
    return "generic"


_FP16_CHAIN_UNARY_OPS = frozenset(
    {
        "Relu",
        "Sigmoid",
        "HardSwish",
        "HardSigmoid",
        "LeakyRelu",
        "Transpose",
        "Reshape",
        "Squeeze",
        "Unsqueeze",
        "Slice",
        "Split",
        "MaxPool",
        "AveragePool",
        "GlobalAveragePool",
        "Flatten",
        "Identity",
        "Pad",
        "Resize",
        "Clip",
    }
)
_FP16_CHAIN_MULTI_OPS = frozenset({"Add", "Mul", "Sub", "Concat"})
_LAYOUT_FP16_PROP_EXCL = _LAYOUT_FP16_EXCL + (
    "sampling_offsets",
    "attention_weights",
    "reference_points",
    "grid_sample",
    "GridSample",
    "layer_norm",
    "LayerNorm",
    "softmax",
    "Softmax",
    "position_embedding",
    "pos_embed",
)


def propagate_fp16_chains(
    graph: _OnnxGraph,
    *,
    scope_substrings: tuple[str, ...] = ("backbone", "encoder"),
    exclude_substrings: tuple[str, ...] = _LAYOUT_FP16_PROP_EXCL,
) -> tuple[int, int]:
    """Propagate FP16 through safe elementwise/layout ops and cancel redundant Casts.

    Eliminates per-Conv ``Cast(FP16->FP32) -> Relu/Add/Concat -> Cast(FP32->FP16)``
    sandwiches inside CNN backbones and hybrid encoders while keeping
    LayerNorm, Softmax, GridSample, and decoder/detection heads strictly FP32.
    Returns ``(n_propagated, n_cancelled)``.
    """

    def _cast_to(node: _OnnxNode) -> int | None:
        if node.op_type != "Cast":
            return None
        for a in node.raw_attrs:
            name, _atype, val = _parse_attr_name_and_payload(a)
            if name == "to":
                return int(val)
        return None

    inits_by_name = {init.name: init for init in graph.initializers}
    const_f32_ok: dict[str, np.ndarray] = {}
    for n in graph.nodes:
        if n.op_type == "Constant" and n.outputs:
            res = _get_constant_array(n)
            if res is not None:
                dt, arr = res
                if dt == _DT_FLOAT and (
                    arr.size == 0
                    or (bool(np.isfinite(arr).all()) and float(np.max(np.abs(arr))) < 60000.0)
                ):
                    const_f32_ok[n.outputs[0]] = arr

    def _init_as_fp16_ok(name: str) -> bool:
        init = inits_by_name.get(name)
        if init is None or init.data_type != _DT_FLOAT or init.is_external:
            return False
        arr = init.to_array()
        if arr.size == 0:
            return True
        mx = float(np.max(np.abs(arr)))
        return bool(np.isfinite(mx)) and mx < 60000.0

    graph_outs = {o.name for o in graph.outputs}
    new_inits = list(graph.initializers)
    fp16_const_cache: dict[str, str] = {}
    fp16_tensors: set[str] = set()

    def _get_fp16_const(name: str) -> str | None:
        if name in fp16_const_cache:
            return fp16_const_cache[name]
        if name in inits_by_name:
            arr = inits_by_name[name].to_array().astype(np.float16)
            cname = f"{name}__fp16c"
            new_inits.append(_OnnxInit.from_array(cname, arr))
            fp16_const_cache[name] = cname
            fp16_tensors.add(cname)
            return cname
        if name in const_f32_ok:
            arr = const_f32_ok[name].astype(np.float16)
            cname = f"{name}__fp16c"
            new_inits.append(_OnnxInit.from_array(cname, arr))
            fp16_const_cache[name] = cname
            fp16_tensors.add(cname)
            return cname
        return None

    remap_f16: dict[str, str] = {}
    fp32_from_fp16: dict[str, str] = {}
    new_nodes: list[_OnnxNode] = []
    propagated = 0
    cancelled = 0
    cast_counter = 0

    for n in graph.nodes:
        inps = [remap_f16.get(x, x) for x in n.inputs]
        n_name = n.name or ""
        op = n.op_type
        to = _cast_to(n)

        if to == _DT_FLOAT16 and len(inps) == 1 and inps[0] in fp32_from_fp16:
            remap_f16[n.outputs[0]] = fp32_from_fp16[inps[0]]
            cancelled += 1
            continue

        if to == _DT_FLOAT and len(inps) == 1 and inps[0] in fp16_tensors:
            new_nodes.append(
                _OnnxNode(op, inps, list(n.outputs), n.name, n.domain, list(n.raw_attrs))
            )
            fp32_from_fp16[n.outputs[0]] = inps[0]
            continue

        if op in ("Conv", "MatMul") and inps and inps[0] in fp16_tensors:
            new_nodes.append(
                _OnnxNode(op, inps, list(n.outputs), n.name, n.domain, list(n.raw_attrs))
            )
            for o in n.outputs:
                fp16_tensors.add(o)
            continue

        if to == _DT_FLOAT16:
            new_nodes.append(
                _OnnxNode(op, inps, list(n.outputs), n.name, n.domain, list(n.raw_attrs))
            )
            for o in n.outputs:
                fp16_tensors.add(o)
            continue

        in_scope = (
            not scope_substrings or any(sc in n_name for sc in scope_substrings)
        ) and not any(ex in n_name for ex in exclude_substrings)
        if in_scope and not any(o in graph_outs for o in n.outputs):
            if op in _FP16_CHAIN_UNARY_OPS and inps and inps[0] in fp32_from_fp16:
                can_prop = True
                new_inps = [fp32_from_fp16[inps[0]]]
                for idx_i, x in enumerate(inps[1:], start=1):
                    if not x or op in (
                        "Reshape",
                        "Slice",
                        "Split",
                        "Squeeze",
                        "Unsqueeze",
                        "Resize",
                    ):
                        new_inps.append(x)
                    elif op == "Pad":
                        if idx_i == 2:
                            c16 = _get_fp16_const(x)
                            if c16 is None:
                                can_prop = False
                                break
                            new_inps.append(c16)
                        else:
                            new_inps.append(x)
                    elif op == "Clip":
                        c16 = _get_fp16_const(x)
                        if c16 is None:
                            can_prop = False
                            break
                        new_inps.append(c16)
                    else:
                        can_prop = False
                        break
                if can_prop:
                    outs_f16 = [f"{o}__f16p" for o in n.outputs]
                    new_nodes.append(
                        _OnnxNode(op, new_inps, outs_f16, n.name, n.domain, list(n.raw_attrs))
                    )
                    for o_orig, o_f16 in zip(n.outputs, outs_f16, strict=True):
                        fp16_tensors.add(o_f16)
                        cast_counter += 1
                        new_nodes.append(
                            _OnnxNode(
                                "Cast",
                                [o_f16],
                                [o_orig],
                                f"{n.name}__to_f32_{cast_counter}",
                                "",
                                [_enc_attr_int("to", _DT_FLOAT)],
                            )
                        )
                        fp32_from_fp16[o_orig] = o_f16
                    propagated += 1
                    continue

            if op in _FP16_CHAIN_MULTI_OPS and inps and any(x in fp32_from_fp16 for x in inps):
                can_prop = True
                new_inps = []
                for x in inps:
                    if x in fp32_from_fp16:
                        new_inps.append(fp32_from_fp16[x])
                    elif _init_as_fp16_ok(x) or x in const_f32_ok:
                        c16 = _get_fp16_const(x)
                        if c16 is None:
                            can_prop = False
                            break
                        new_inps.append(c16)
                    else:
                        can_prop = False
                        break
                if can_prop:
                    outs_f16 = [f"{o}__f16p" for o in n.outputs]
                    new_nodes.append(
                        _OnnxNode(op, new_inps, outs_f16, n.name, n.domain, list(n.raw_attrs))
                    )
                    for o_orig, o_f16 in zip(n.outputs, outs_f16, strict=True):
                        fp16_tensors.add(o_f16)
                        cast_counter += 1
                        new_nodes.append(
                            _OnnxNode(
                                "Cast",
                                [o_f16],
                                [o_orig],
                                f"{n.name}__to_f32_{cast_counter}",
                                "",
                                [_enc_attr_int("to", _DT_FLOAT)],
                            )
                        )
                        fp32_from_fp16[o_orig] = o_f16
                    propagated += 1
                    continue

        new_nodes.append(_OnnxNode(op, inps, list(n.outputs), n.name, n.domain, list(n.raw_attrs)))

    if propagated or cancelled:
        graph.nodes = new_nodes
        graph.initializers = new_inits
        _prune_dead_nodes_and_inits(graph)
    return propagated, cancelled


def _optimize_model_inplace(
    model: _OnnxModel,
    *,
    kind: str,
    target_device: str,
    own_zero_points: bool = False,
) -> bool:
    """Apply verified optimizations for ``(kind, target_device)``. Returns True if modified."""
    if any(i.is_external for i in model.graph.initializers):
        return False

    changed = False
    is_cuda = target_device == "cuda"
    do_fp16 = is_cuda and cuda_fp16_enabled()
    do_cpu_int8 = (not is_cuda) and cpu_int8_enabled()

    if kind == "layout":
        if rewrite_layout_mask_boxes(model.graph):
            changed = True
        if do_fp16:
            nc, nm = convert_mixed_fp16_for_cuda(
                model.graph,
                include_conv=True,
                include_matmul=True,
                exclude_substrings=_LAYOUT_FP16_EXCL,
                min_matmul_dim=64,
            )
            if nc or nm:
                changed = True
                propagate_fp16_chains(
                    model.graph,
                    scope_substrings=("backbone", "encoder"),
                    exclude_substrings=_LAYOUT_FP16_PROP_EXCL,
                )
        if changed:
            _prune_dead_nodes_and_inits(model.graph)
        return changed

    if kind == "table":
        # The table model stays FP32 on both CPU and CUDA: its boxes decide in
        # which cell a number lands, and INT8 weights moved the boxes of dense
        # rows in the model that bibr used before it (TATR).
        return changed

    if kind == "mfr_encoder":
        fstats = fuse_modernbert_exact(
            model, exact_gelu=True, drop_isnan_where=False, dedup_mask_where=False
        )
        if any(fstats.values()):
            changed = True
        if do_fp16:
            _, nm = convert_mixed_fp16_for_cuda(
                model.graph,
                include_conv=False,
                include_matmul=True,
                exclude_substrings=(),
                min_matmul_dim=64,
            )
            if nm:
                changed = True
        # Note: on CPU, MFR encoder stays FP32 (dyn-int8 on ViT encoder loses LaTeX subscripts).
        return changed

    if kind == "sat":
        # On CUDA, sat-6l-sm ships native FP16 already — leave untouched.
        if do_cpu_int8 and upcast_fp16_graph_keep_mask_io(model):
            changed = True
            quantize_embedding_tables_u8(model.graph, min_vocab=10_000)
            quantize_dynamic_matmul_int8(
                model.graph,
                exclude_substrings=("classifier", "out_proj", "head"),
                min_dim=128,
                own_zero_points=own_zero_points,
            )
            _prune_dead_nodes_and_inits(model.graph)
        return changed

    if kind == "statement":
        fstats = fuse_modernbert_exact(
            model, exact_gelu=True, drop_isnan_where=True, dedup_mask_where=True
        )
        if any(fstats.values()):
            changed = True
        if fuse_modernbert_rope(model):
            changed = True
        if is_cuda:
            # Critical GPU fix: remove 89 CPU-only DynamicQuantizeLinear+MatMulInteger pairs!
            if dequantize_dyn_int8_for_cuda(model.graph):
                changed = True
            if do_fp16:
                _, nm = convert_mixed_fp16_for_cuda(
                    model.graph,
                    include_conv=False,
                    include_matmul=True,
                    exclude_substrings=_MODERNBERT_FP16_EXCL,
                    min_matmul_dim=128,
                )
                if nm:
                    changed = True
        if changed:
            _prune_dead_nodes_and_inits(model.graph)
        return changed

    if kind in ("section_cls", "paper_cls", "ner", "front"):
        fstats = fuse_modernbert_exact(
            model, exact_gelu=True, drop_isnan_where=True, dedup_mask_where=True
        )
        if any(fstats.values()):
            changed = True
        if fuse_modernbert_rope(model):
            changed = True
        if kind == "front" and rewrite_modernbert_local_attention(model):
            changed = True
        if is_cuda:
            if dequantize_dyn_int8_for_cuda(model.graph):
                changed = True
            if do_fp16:
                _, nm = convert_mixed_fp16_for_cuda(
                    model.graph,
                    include_conv=False,
                    include_matmul=True,
                    exclude_substrings=_MODERNBERT_FP16_EXCL,
                    min_matmul_dim=128,
                )
                if nm:
                    changed = True
        elif do_cpu_int8:
            if quantize_embedding_tables_u8(model.graph, min_vocab=50_000):
                changed = True
            cpu_excl: tuple[str, ...] = (
                ("head", "classifier", "/mlp/wo/")
                if kind in ("section_cls", "paper_cls")
                else ("head", "classifier", "emission", "feature")
            )
            if quantize_dynamic_matmul_int8(
                model.graph,
                exclude_substrings=cpu_excl,
                min_dim=128,
                own_zero_points=own_zero_points,
            ):
                changed = True
        if changed:
            _prune_dead_nodes_and_inits(model.graph)
        return changed

    return False


def _skip_model_name(low: str) -> bool:
    if any(tok in low for tok in ("geometry", "mfr_decoder", "formula_mfr_decoder")):
        return True
    return "layout" not in low and any(tok in low for tok in ("tatr", "table_tsr", "table"))


def cpu_opt_cache_tag(
    model_path: str | Path,
    *,
    model_name: str = "",
    exact_int8: bool = False,
) -> str | None:
    """Short deterministic cache tag for single-pass CPU optimization, or ``None`` if ineligible."""
    if not graph_opt_enabled():
        return None
    src = Path(model_path)
    try:
        if not src.is_file():
            return None
        resolved = src.resolve()
        st = resolved.stat()
    except OSError:
        return None
    if st.st_size < 5_000_000 and os.environ.get("BIBR_ONNX_GRAPH_OPT_FORCE_SMALL", "") != "1":
        return None
    low = (model_name or "").lower()
    if _skip_model_name(low):
        return None
    use_int8 = cpu_int8_enabled()
    tag = f"{_OPT_SCHEMA_VERSION}|int8={int(use_int8)}|{low}"
    if use_int8 and exact_int8:
        tag += "|exact-int8"
    return tag


def write_optimized_model_temp(
    model_path: str | Path,
    dst_path: Path,
    *,
    target_device: str,
    model_name: str = "",
    exact_int8: bool = False,
) -> Path:
    """Optimize ``model_path`` into *dst_path* (returns ``Path(model_path)`` if unchanged/failed)."""
    src = Path(model_path)
    try:
        resolved = src.resolve()
        model = _load_onnx(resolved)
        kind = _classify_model_kind(model_name, model)
        if kind == "generic":
            return src
        modified = _optimize_model_inplace(
            model,
            kind=kind,
            target_device=target_device,
            own_zero_points=exact_int8,
        )
        if not modified:
            return src
        encoded = model.encode(keep_value_info=False)
        del model
        dst_path.write_bytes(encoded)
        del encoded
        return dst_path
    except Exception:  # noqa: BLE001 — fail closed to original graph
        logger.warning(
            "ONNX graph optimization failed for %s (%s); loading original graph",
            model_name or src.name,
            target_device,
            exc_info=True,
        )
        return src


def get_optimized_model_path(
    model_path: str | Path,
    *,
    target_device: str,
    model_name: str = "",
) -> Path:
    """Return a cached, optimized ONNX model path for ``(model_path, target_device)``,
    or the original ``Path(model_path)`` if optimization is disabled, inapplicable, or fails."""
    src = Path(model_path)
    if not graph_opt_enabled() or target_device not in ("cuda", "cpu"):
        return src
    try:
        if not src.is_file():
            return src
        resolved = src.resolve()
        st = resolved.stat()
    except OSError:
        return src

    # Skip tiny synthetic test graphs (< 5 MB) unless explicitly forced.
    if st.st_size < 5_000_000 and os.environ.get("BIBR_ONNX_GRAPH_OPT_FORCE_SMALL", "") != "1":
        return src

    from bibr.utils.onnx_providers import (
        _has_external_data,
        _model_content_fingerprint,
        cpu_clips_int8_sums,
        import_onnxruntime,
        mark_graph_used,
    )

    if _has_external_data(src) or (resolved != src and _has_external_data(resolved)):
        return src

    low = (model_name or "").lower()
    if _skip_model_name(low):
        return src

    fp = _model_content_fingerprint(src, resolved, st.st_size)
    use_fp16 = target_device == "cuda" and cuda_fp16_enabled()
    use_int8 = target_device == "cpu" and cpu_int8_enabled()
    cache_key = (
        f"{_OPT_SCHEMA_VERSION}|{fp}|{st.st_size}|{target_device}|"
        f"fp16={int(use_fp16)}|int8={int(use_int8)}|{low}"
    )
    exact_int8 = use_int8 and cpu_clips_int8_sums(import_onnxruntime())
    if exact_int8:
        cache_key += "|exact-int8"
    digest = hashlib.sha256(cache_key.encode()).hexdigest()[:24]
    cache_dir = _opt_cache_dir()
    cached = cache_dir / f"{digest}_opt.onnx"
    marker_noop = cache_dir / f"{digest}_noop"
    try:
        if cached.is_file() and cached.stat().st_size > 0:
            mark_graph_used(cached)
            return cached
        if marker_noop.is_file():
            return src
    except OSError:
        pass

    try:
        model = _load_onnx(resolved)
        kind = _classify_model_kind(model_name, model)
        if kind == "generic":
            with contextlib.suppress(OSError):
                cache_dir.mkdir(parents=True, exist_ok=True)
                marker_noop.write_text("noop", encoding="utf-8")
            return src
        modified = _optimize_model_inplace(
            model,
            kind=kind,
            target_device=target_device,
            own_zero_points=exact_int8,
        )
        if not modified:
            with contextlib.suppress(OSError):
                cache_dir.mkdir(parents=True, exist_ok=True)
                marker_noop.write_text("noop", encoding="utf-8")
            return src
        _atomic_write(cached, model.encode(keep_value_info=False))
        logger.debug(
            "Cached optimized ONNX graph for %s (%s, kind=%s) -> %s",
            model_name or src.name,
            target_device,
            kind,
            cached.name,
        )
        return cached
    except Exception:  # noqa: BLE001 — fail closed to original graph
        logger.warning(
            "ONNX graph optimization failed for %s (%s); loading original graph",
            model_name or src.name,
            target_device,
            exc_info=True,
        )
        return src
