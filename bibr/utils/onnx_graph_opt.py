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
    sensitive heads/layers) for ModernBERT & SaT encoders. Table/formula
    models (``AE3-TL``, ``MFR Encoder``) remain FP32 on CPU to guarantee zero
    coordinate/LaTeX regression.
  - **PP-DocLayoutV4 lossless graph rewrites**: prunes unused ``warp_params``,
    hoists ``enc_bbox_head`` after ``TopK(300)``, fuses parallel
    ``RepVggBlock`` Conv branches, and folds embedder zero-pads and affine BN
    scales. The weights stay FP32. ``BIBR_LAYOUT_CPU_INT8=1`` opts in to
    selective QDQ INT8 for the pinned V4 fingerprint: 62 standard backbone/neck
    Convs, while ``embedder``, ``stages.3``, depthwise Convs, ``pan_blocks.0``,
    ``aifi``, ``decoder``, and all heads stay FP32. It is faster, but moves
    some regions.
  - **SaT FP16 → FP32 upcast** (preserving FP16 ``attention_mask`` input for
    ``wtpsplit_lite``) + dynamic INT8 for ~2.5x CPU speedup.

Controlled via ``BIBR_ONNX_GRAPH_OPT`` (default ``"1"``; set ``"0"`` / ``"off"``
to disable all rewrites and load source ONNX graphs untouched).
"""

from __future__ import annotations

import contextlib
import hashlib
import heapq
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
_OPT_SCHEMA_VERSION = "gopt-v8"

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


def layout_cpu_int8_enabled() -> bool:
    """True only when ``BIBR_LAYOUT_CPU_INT8`` opts in to INT8 for pinned PP-DocLayoutV4.

    Off by default: INT8 moves regions on some pages, and by another amount on
    processors with AVX-512 than on those without.
    """
    if not cpu_int8_enabled():
        return False
    raw = os.environ.get("BIBR_LAYOUT_CPU_INT8", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _layout_int8_tag(enabled: bool) -> str:
    """Cache-key part for the layout precision.

    ``qdq2`` retires graphs cached as INT8 while the pinned HuggingFace blob was not
    recognised: those hold FP32 weights.
    """
    return "|lint8=1|qdq2" if enabled else "|lint8=0"


_MATMUL_NBITS_U8_SUPPORT: dict[str, bool] = {}


def _ort_supports_matmul_nbits_u8(ort: Any | None = None) -> bool:
    """Return True when the installed CPU ORT reliably executes 8-bit ``MatMulNBits``.

    Gated on ``onnxruntime >= 1.22`` plus a one-time tiny 1-node numerical probe
    (cached per ORT version) so older ``onnxruntime`` builds (1.19-1.21) never
    hit unsupported ``bits=8`` failures on section/paper classifiers.
    """
    if ort is None:
        try:
            from bibr.utils.onnx_providers import import_onnxruntime

            ort = import_onnxruntime()
        except Exception:  # noqa: BLE001
            return False
    ver_str = str(getattr(ort, "__version__", "") or "")
    cached = _MATMUL_NBITS_U8_SUPPORT.get(ver_str)
    if cached is not None:
        return cached
    from bibr.utils.onnx_providers import _ort_version_tuple

    if _ort_version_tuple(ort) < (1, 22):
        _MATMUL_NBITS_U8_SUPPORT[ver_str] = False
        return False
    ok = False
    try:
        rng = np.random.default_rng(0)
        w = rng.standard_normal((64, 16)).astype(np.float32) * 0.2
        x = rng.standard_normal((1, 64)).astype(np.float32)
        ref = x @ w
        for acc_lvl in (4, 1):
            g = _OnnxGraph(
                name="nb8_probe",
                nodes=[_OnnxNode("MatMul", ["x", "w"], ["y"], name="/mlp/Wo/MatMul")],
                initializers=[_OnnxInit.from_array("w", w)],
                inputs=[_make_tensor_value_info("x", _DT_FLOAT, [1, 64])],
                outputs=[_make_tensor_value_info("y", _DT_FLOAT, [1, 16])],
            )
            m = _OnnxModel(ir_version=9, opsets=[("", 17)], graph=g)
            if (
                quantize_matmul_nbits(
                    m,
                    bits=8,
                    block_size=64,
                    accuracy_level=acc_lvl,
                    include_substrings=("/mlp/wo/",),
                    min_dim=16,
                )
                != 1
            ):
                raise RuntimeError("MatMulNBits probe did not convert")
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            so.log_severity_level = 3
            sess = ort.InferenceSession(
                m.encode(keep_value_info=False),
                sess_options=so,
                providers=["CPUExecutionProvider"],
            )
            (got,) = sess.run(["y"], {"x": x})
            if not (np.isfinite(got).all() and float(np.max(np.abs(np.asarray(got) - ref))) < 0.25):
                raise RuntimeError("MatMulNBits probe output mismatch")
        ok = True
    except Exception:  # noqa: BLE001 — fail closed to FP32 /mlp/Wo
        ok = False
    _MATMUL_NBITS_U8_SUPPORT[ver_str] = ok
    return ok


def wo_matmul_nbits_enabled(ort: Any | None = None) -> bool:
    """True when 8-bit ``MatMulNBits`` is enabled and supported for ``/mlp/Wo``."""
    if not cpu_int8_enabled():
        return False
    raw = os.environ.get("BIBR_CPU_WO_NBITS", "1").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    return _ort_supports_matmul_nbits_u8(ort)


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


def _enc_tensor_prefix(name: str, dt: int, shape: tuple[int, ...], raw_nbytes: int) -> bytes:
    """Encode ``TensorProto`` header + ``raw_data`` field tag/length without copying data."""
    parts: list[bytes] = []
    for d in shape:
        parts.append(_enc_tag(1, 0) + _enc_varint(int(d)))
    parts.append(_enc_tag(2, 0) + _enc_varint(dt))
    if name:
        parts.append(_enc_str(8, name))
    parts.append(_enc_tag(9, 2) + _enc_varint(raw_nbytes))
    return b"".join(parts)


def _enc_tensor(name: str, arr: np.ndarray) -> bytes:
    """Encode a NumPy array as an ONNX ``TensorProto`` using little-endian ``raw_data``."""
    dt, contig = _tensor_array(arr)
    raw = contig.tobytes()
    return _enc_tensor_prefix(name, dt, contig.shape, len(raw)) + raw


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
        # Drop duplicate protobuf bytes once decoded so quantization does not
        # hold both raw_bytes and the NumPy buffer simultaneously.
        self.raw_bytes = None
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

    def _prepare_stream(self) -> tuple[bytes, np.ndarray | None]:
        """Return ``(prefix_or_full_bytes, array_payload_or_None)`` for zero-copy streaming."""
        if self.raw_bytes is not None:
            return self.raw_bytes, None
        assert self._arr is not None
        dt, contig = _tensor_array(self._arr)
        self.data_type = dt
        self._arr = contig
        prefix = _enc_tensor_prefix(self.name, dt, contig.shape, contig.nbytes)
        return prefix, contig

    def encoded_size(self) -> int:
        prefix, contig = self._prepare_stream()
        return len(prefix) + (contig.nbytes if contig is not None else 0)

    def write_to_stream(self, fh: Any, *, release: bool = False) -> None:
        prefix, contig = self._prepare_stream()
        fh.write(prefix)
        if contig is not None and contig.nbytes:
            if contig.ndim == 0:
                fh.write(contig.tobytes())
            else:
                # Zero-copy uint8 view works across Python 3.11+ for all dtypes
                # including float16 (where memoryview.cast('B') fails on 3.11).
                fh.write(contig.reshape(-1).view(np.uint8))
        if release:
            self.raw_bytes = None
            self._arr = None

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

    def write_field_to_stream(
        self,
        fh: Any,
        *,
        field_num: int = 7,
        keep_value_info: bool = False,
        release: bool = False,
    ) -> None:
        """Stream ``_enc_ld(field_num, graph_bytes)`` without materializing a full bytes copy."""
        t_node = _enc_tag(1, 2)
        t_init = _enc_tag(5, 2)
        t_in = _enc_tag(11, 2)
        t_out = _enc_tag(12, 2)
        t_vi = _enc_tag(13, 2)

        node_bytes = [n.encode() for n in self.nodes]
        name_chunk = _enc_str(2, self.name) if self.name else b""
        init_sizes = [init.encoded_size() for init in self.initializers]

        graph_size = len(name_chunk)
        for nb in node_bytes:
            ln = len(nb)
            graph_size += len(t_node) + len(_enc_varint(ln)) + ln
        for isz in init_sizes:
            graph_size += len(t_init) + len(_enc_varint(isz)) + isz
        for inp in self.inputs:
            ln = len(inp.raw_bytes)
            graph_size += len(t_in) + len(_enc_varint(ln)) + ln
        for out in self.outputs:
            ln = len(out.raw_bytes)
            graph_size += len(t_out) + len(_enc_varint(ln)) + ln
        if keep_value_info:
            for vi in self.value_info:
                ln = len(vi)
                graph_size += len(t_vi) + len(_enc_varint(ln)) + ln
        for chunk in self.other_chunks:
            graph_size += len(chunk)

        fh.write(_enc_tag(field_num, 2))
        fh.write(_enc_varint(graph_size))
        for nb in node_bytes:
            fh.write(t_node)
            fh.write(_enc_varint(len(nb)))
            fh.write(nb)
        node_bytes.clear()
        if name_chunk:
            fh.write(name_chunk)
        for init, isz in zip(self.initializers, init_sizes, strict=True):
            fh.write(t_init)
            fh.write(_enc_varint(isz))
            init.write_to_stream(fh, release=release)
        for inp in self.inputs:
            fh.write(t_in)
            fh.write(_enc_varint(len(inp.raw_bytes)))
            fh.write(inp.raw_bytes)
        for out in self.outputs:
            fh.write(t_out)
            fh.write(_enc_varint(len(out.raw_bytes)))
            fh.write(out.raw_bytes)
        if keep_value_info:
            for vi in self.value_info:
                fh.write(t_vi)
                fh.write(_enc_varint(len(vi)))
                fh.write(vi)
        for chunk in self.other_chunks:
            fh.write(chunk)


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

    def encode_to_stream(
        self, fh: Any, *, keep_value_info: bool = False, release: bool = False
    ) -> None:
        """Stream protobuf bytes directly to *fh*, matching :meth:`encode` byte-for-byte."""
        if self.ir_version:
            fh.write(_enc_tag(1, 0) + _enc_varint(self.ir_version))
        for domain, version in self.opsets:
            op = (_enc_str(1, domain) if domain else b"") + _enc_tag(2, 0) + _enc_varint(version)
            fh.write(_enc_ld(8, op))
        self.graph.write_field_to_stream(
            fh, field_num=7, keep_value_info=keep_value_info, release=release
        )
        for chunk in self.other_chunks:
            fh.write(chunk)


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


def _atomic_write_model(
    path: Path, model: _OnnxModel, *, keep_value_info: bool = False, release: bool = True
) -> None:
    """Atomically stream *model* to *path* without building an in-memory bytes copy."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.stem}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp, "wb") as fh:
            model.encode_to_stream(fh, keep_value_info=keep_value_info, release=release)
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
    """Stable O(V + E log V) Kahn topological sort preserving original node order."""
    n_nodes = len(nodes)
    produced = set(known)
    consumers: dict[str, list[int]] = {}
    in_deg = [0] * n_nodes
    for idx, node in enumerate(nodes):
        seen_unmet: set[str] = set()
        for t in node.inputs:
            if t and t not in produced and t not in seen_unmet:
                seen_unmet.add(t)
                consumers.setdefault(t, []).append(idx)
                in_deg[idx] += 1
    ready: list[int] = [idx for idx in range(n_nodes) if in_deg[idx] == 0]
    heapq.heapify(ready)
    ordered: list[_OnnxNode] = []
    while ready:
        idx = heapq.heappop(ready)
        node = nodes[idx]
        ordered.append(node)
        for o in node.outputs:
            if not o or o in produced:
                continue
            produced.add(o)
            for c_idx in consumers.get(o, ()):
                in_deg[c_idx] -= 1
                if in_deg[c_idx] == 0:
                    heapq.heappush(ready, c_idx)
    if len(ordered) != n_nodes:
        raise ValueError(f"{n_nodes - len(ordered)} nodes cannot be topologically ordered")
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
        if rewire:
            clamped_any = False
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
                            clamped_any = True
            for init in graph.initializers:
                if init.data_type == _DT_FLOAT and (not init.dims or math.prod(init.dims) == 1):
                    arr = init.to_array()
                    if arr.size == 1 and (
                        np.isneginf(arr).any() or float(arr.reshape(-1)[0]) < -1e30
                    ):
                        init.set_array(np.array(-1e9, dtype=np.float32).reshape(arr.shape))
                        clamped_any = True
            # Fail closed: only drop Softmax -> IsNaN -> Where guards when we
            # actually clamped an explicit -inf / -FLT_MAX mask constant.
            if clamped_any:
                stats["drop_isnan_where"] += len(rewire)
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


def _scalar_const_value(
    graph: _OnnxGraph,
    inits: dict[str, _OnnxInit],
    prod: dict[str, int],
    t: str,
) -> float | None:
    if t in inits and not inits[t].is_external:
        arr = inits[t].to_array()
        if arr.size == 1:
            return float(arr.reshape(-1)[0])
    idx = prod.get(t)
    if idx is not None and graph.nodes[idx].op_type == "Constant":
        res = _get_constant_array(graph.nodes[idx])
        if res is not None and res[1].size == 1:
            return float(res[1].reshape(-1)[0])
    return None


def _match_attention_qk_scale(
    graph: _OnnxGraph,
    inits: dict[str, _OnnxInit],
    prod: dict[str, int],
    add_n: _OnnxNode,
) -> tuple[str, str, str, float, str] | None:
    """Match scaled attention ``Add(..., mask)`` in either Form A or Form B.

    - Form A: ``Add(Mul(MatMul(Q, Transpose(K, [0,1,3,2])), scale), mask)``
    - Form B: ``Add(MatMul(Mul(Q, s1), Mul(Transpose(K, [0,1,3,2]), s2)), mask)``

    Returns ``(q_t, k_t, scale_t_or_empty, scale_val, mask_t)`` or ``None``.
    """

    def _is_kt_transpose(node: _OnnxNode) -> bool:
        if node.op_type != "Transpose" or len(node.inputs) != 1:
            return False
        perm = _node_attrs_dict(node).get("perm")
        return perm is not None and list(perm) == [0, 1, 3, 2]

    # Form A: Mul(MatMul(Q, Transpose(K)), scale) + mask
    for k in (0, 1):
        mi = prod.get(add_n.inputs[k])
        if mi is not None and graph.nodes[mi].op_type == "Mul" and len(graph.nodes[mi].inputs) == 2:
            mul_n = graph.nodes[mi]
            mask_t = add_n.inputs[1 - k]
            for j in (0, 1):
                mqi = prod.get(mul_n.inputs[j])
                if mqi is not None and graph.nodes[mqi].op_type == "MatMul":
                    mm_qk = graph.nodes[mqi]
                    scale_t = mul_n.inputs[1 - j]
                    sc = _scalar_const_value(graph, inits, prod, scale_t)
                    if sc is None or not math.isfinite(sc) or sc <= 0.0:
                        continue
                    kt_i = prod.get(mm_qk.inputs[1])
                    if kt_i is None or not _is_kt_transpose(graph.nodes[kt_i]):
                        continue
                    return mm_qk.inputs[0], graph.nodes[kt_i].inputs[0], scale_t, sc, mask_t

    # Form B: MatMul(Mul(Q, s1), Mul(Transpose(K), s2)) + mask
    for k in (0, 1):
        mqi = prod.get(add_n.inputs[k])
        if mqi is not None and graph.nodes[mqi].op_type == "MatMul":
            mm_qk = graph.nodes[mqi]
            mask_t = add_n.inputs[1 - k]
            mq_i = prod.get(mm_qk.inputs[0])
            mk_i = prod.get(mm_qk.inputs[1])
            if mq_i is None or mk_i is None:
                continue
            mq_n, mk_n = graph.nodes[mq_i], graph.nodes[mk_i]
            if (
                mq_n.op_type != "Mul"
                or mk_n.op_type != "Mul"
                or len(mq_n.inputs) != 2
                or len(mk_n.inputs) != 2
            ):
                continue
            q_raw: str | None = None
            s1: float | None = None
            for j in (0, 1):
                sc = _scalar_const_value(graph, inits, prod, mq_n.inputs[j])
                if sc is not None:
                    s1 = sc
                    q_raw = mq_n.inputs[1 - j]
                    break
            k_tr: str | None = None
            s2: float | None = None
            for j in (0, 1):
                sc = _scalar_const_value(graph, inits, prod, mk_n.inputs[j])
                if sc is not None:
                    s2 = sc
                    k_tr = mk_n.inputs[1 - j]
                    break
            if q_raw is None or s1 is None or k_tr is None or s2 is None:
                continue
            comb = float(s1 * s2)
            if not math.isfinite(comb) or comb <= 0.0:
                continue
            kt_i = prod.get(k_tr)
            if kt_i is None or not _is_kt_transpose(graph.nodes[kt_i]):
                continue
            return q_raw, graph.nodes[kt_i].inputs[0], "", comb, mask_t

    return None


def _is_global_padding_mask(
    graph: _OnnxGraph,
    inits: dict[str, _OnnxInit],
    prod: dict[str, int],
    mask_tensor: str,
) -> bool:
    """Fail-closed positive verifier that *mask_tensor* is a pure global key-padding mask.

    Accepts ``Where(cond, 0.0, < -1e8)`` whose condition DAG traces to
    ``attention_mask`` strictly through shape/index/broadcast ops and
    constant-threshold comparisons, rejecting sliding-window (``Abs``/``Sub``/
    ``Less``/``LessOrEqual``) and causal (two-dynamic-input comparison) masks.
    """
    w_i = prod.get(mask_tensor)
    if w_i is None or graph.nodes[w_i].op_type != "Where":
        return False
    wh = graph.nodes[w_i]
    if len(wh.inputs) != 3:
        return False
    v_true = _scalar_const_value(graph, inits, prod, wh.inputs[1])
    v_false = _scalar_const_value(graph, inits, prod, wh.inputs[2])
    if v_true is None or v_false is None:
        return False
    if abs(v_true) > 1e-6 or v_false > -1e8:
        return False

    allowed_ops = {
        "Expand",
        "And",
        "Cast",
        "Reshape",
        "Flatten",
        "Gather",
        "Add",
        "Mul",
        "Range",
        "Unsqueeze",
        "Squeeze",
        "ConstantOfShape",
        "GreaterOrEqual",
        "Greater",
        "Equal",
        "NotEqual",
        "Constant",
        "Shape",
    }
    cmp_ops = {"GreaterOrEqual", "Greater", "Equal", "NotEqual"}

    queue = [wh.inputs[0]]
    seen: set[str] = set()
    saw_attention_mask = False
    while queue:
        cur = queue.pop(0)
        if not cur or cur in seen:
            continue
        seen.add(cur)
        if cur == "attention_mask":
            saw_attention_mask = True
            continue
        if cur in inits:
            continue
        ci = prod.get(cur)
        if ci is None:
            # Unknown graph input other than attention_mask (fail closed).
            return False
        cn = graph.nodes[ci]
        op = cn.op_type
        if op not in allowed_ops:
            return False
        if op in ("Constant", "Shape"):
            continue
        if op in cmp_ops:
            if len(cn.inputs) != 2:
                return False
            # Reject dynamic-vs-dynamic comparisons (e.g. causal q_pos >= k_pos).
            c0 = _scalar_const_value(graph, inits, prod, cn.inputs[0])
            c1 = _scalar_const_value(graph, inits, prod, cn.inputs[1])
            if c0 is None and c1 is None:
                return False
        # Do not recurse into Expand/Reshape/ConstantOfShape target-shape inputs.
        if op in ("Expand", "Reshape"):
            queue.append(cn.inputs[0])
        elif op == "ConstantOfShape":
            continue
        elif op == "Unsqueeze" or op == "Squeeze":
            queue.append(cn.inputs[0])
        else:
            queue.extend(cn.inputs)
    return saw_attention_mask


def fuse_modernbert_mha_3d(model: _OnnxModel) -> int:
    """Fuse ModernBERT 3D ``RotaryEmbedding`` + ``com.microsoft::MultiHeadAttention`` on global layers.

    Replaces each verified global-attention layer's 5D ``Reshape -> Split ->
    Squeeze x3 -> Transpose x3 -> RotaryEmbedding(4D) x2 -> MatMul(QK^T) ->
    scale -> Add(mask) -> Softmax -> MatMul(PV) -> Transpose -> Reshape``
    subgraph with a 3D ``Split(axis=-1) -> RotaryEmbedding(3D, num_heads=H) x2
    -> MultiHeadAttention`` using ``Cast(attention_mask, INT32)`` as
    ``key_padding_mask``.

    Bit-exact (``max|diff| == 0.0``) across all 6 ModernBERT models on padded and
    unpadded batches, cuts ``FrontTagger`` peak ``VmHWM`` by up to ~970 MB at
    ``L=4096``, speeds up CPU inference under ``arena=False``, and unlocks fused
    FMHA on CUDA.
    """
    if _main_opset_version(model) < 13:
        return 0
    graph = model.graph
    in_names = {vi.name for vi in graph.inputs}
    if "input_ids" not in in_names or "attention_mask" not in in_names:
        return 0

    inits = {i.name: i for i in graph.initializers}
    graph_outs = {o.name for o in graph.outputs}
    prod = {o: idx for idx, n in enumerate(graph.nodes) for o in n.outputs if o}
    cons: dict[str, list[int]] = {}
    for idx, n in enumerate(graph.nodes):
        for inp in n.inputs:
            if inp:
                cons.setdefault(inp, []).append(idx)

    def _strip_cast(t: str) -> str:
        c = t
        for _ in range(4):
            i = prod.get(c)
            if i is not None and graph.nodes[i].op_type == "Cast":
                c = graph.nodes[i].inputs[0]
            else:
                break
        return c

    global_mask_cache: dict[str, bool] = {}

    # Match every verified global attention layer with already-fused RotaryEmbedding.
    matches: list[tuple[int, str, str, str, str, float, int, int, str]] = []
    for sm in graph.nodes:
        if sm.op_type != "Softmax" or not sm.inputs or not sm.outputs:
            continue
        add_i = prod.get(sm.inputs[0])
        if add_i is None or graph.nodes[add_i].op_type != "Add":
            continue
        add_n = graph.nodes[add_i]
        matched_qk = _match_attention_qk_scale(graph, inits, prod, add_n)
        if matched_qk is None:
            continue
        q_raw, k_raw, _scale_t, scale_val, mask_t = matched_qk
        is_global = global_mask_cache.get(mask_t)
        if is_global is None:
            is_global = _is_global_padding_mask(graph, inits, prod, mask_t)
            global_mask_cache[mask_t] = is_global
        if not is_global:
            continue
        q_rot_t = _strip_cast(q_raw)
        k_rot_t = _strip_cast(k_raw)
        qr_i = prod.get(q_rot_t)
        kr_i = prod.get(k_rot_t)
        if qr_i is None or kr_i is None or qr_i == kr_i:
            continue
        qr_n, kr_n = graph.nodes[qr_i], graph.nodes[kr_i]
        if qr_n.op_type != "RotaryEmbedding" or kr_n.op_type != "RotaryEmbedding":
            continue
        if len(qr_n.inputs) < 4 or len(kr_n.inputs) < 4:
            continue
        # Require matching position_ids, cos_cache, sin_cache and non-interleaved RoPE.
        if (
            qr_n.inputs[1:4] != kr_n.inputs[1:4]
            or int(_node_attrs_dict(qr_n).get("interleaved", 0)) != 0
            or int(_node_attrs_dict(kr_n).get("interleaved", 0)) != 0
        ):
            continue

        # Follow Softmax -> [Cast] -> MatMul(probs, V) -> Transpose([0,2,1,3]) -> Reshape
        cur = sm.outputs[0]
        mm_v_i: int | None = None
        for _ in range(3):
            c_list = cons.get(cur, [])
            if len(c_list) != 1:
                break
            nxt = graph.nodes[c_list[0]]
            if nxt.op_type == "Cast":
                cur = nxt.outputs[0]
                continue
            if nxt.op_type == "MatMul" and nxt.inputs[0] == cur:
                mm_v_i = c_list[0]
            break
        if mm_v_i is None:
            continue
        v_4d_t = graph.nodes[mm_v_i].inputs[1]
        tr_out_list = cons.get(graph.nodes[mm_v_i].outputs[0], [])
        if len(tr_out_list) != 1:
            continue
        tr_out_n = graph.nodes[tr_out_list[0]]
        if tr_out_n.op_type != "Transpose" or list(_node_attrs_dict(tr_out_n).get("perm", [])) != [
            0,
            2,
            1,
            3,
        ]:
            continue
        rs_out_list = cons.get(tr_out_n.outputs[0], [])
        if len(rs_out_list) != 1 or graph.nodes[rs_out_list[0]].op_type != "Reshape":
            continue
        rs_out_i = rs_out_list[0]
        final_out = graph.nodes[rs_out_i].outputs[0]

        def _trace_qkv_branch(t: str, expected_out_idx: int) -> int | None:
            c = _strip_cast(t)
            ti = prod.get(c)
            if ti is None:
                return None
            tn = graph.nodes[ti]
            if tn.op_type != "Transpose" or list(_node_attrs_dict(tn).get("perm", [])) != [
                0,
                2,
                1,
                3,
            ]:
                return None
            sqi = prod.get(tn.inputs[0])
            if sqi is None or graph.nodes[sqi].op_type != "Squeeze":
                return None
            sq_in = graph.nodes[sqi].inputs[0]
            spi = prod.get(sq_in)
            if spi is None:
                return None
            spn = graph.nodes[spi]
            if spn.op_type != "Split" or len(spn.outputs) != 3:
                return None
            if int(_node_attrs_dict(spn).get("axis", 0)) not in (-3, 2):
                return None
            if spn.outputs[expected_out_idx] != sq_in:
                return None
            return spi

        sp_q = _trace_qkv_branch(qr_n.inputs[0], 0)
        sp_k = _trace_qkv_branch(kr_n.inputs[0], 1)
        sp_v = _trace_qkv_branch(v_4d_t, 2)
        if sp_q is None or sp_q != sp_k or sp_q != sp_v:
            continue
        sp_n = graph.nodes[sp_q]
        rsh_i = prod.get(sp_n.inputs[0])
        if rsh_i is None or graph.nodes[rsh_i].op_type != "Reshape":
            continue
        wqkv_out = graph.nodes[rsh_i].inputs[0]
        if wqkv_out in graph_outs:
            continue
        # Fail closed if Reshape/Split/Softmax/MatMul_V outputs escape to graph outputs.
        if (
            graph.nodes[rsh_i].outputs[0] in graph_outs
            or any(o in graph_outs for o in sp_n.outputs)
            or sm.outputs[0] in graph_outs
            or graph.nodes[mm_v_i].outputs[0] in graph_outs
            or tr_out_n.outputs[0] in graph_outs
        ):
            continue
        if len(cons.get(graph.nodes[rsh_i].outputs[0], ())) != 1:
            continue
        if any(len(cons.get(o, ())) != 1 for o in sp_n.outputs):
            continue

        # Infer 3 * hidden_size from either FP32 MatMul or pre-quantized MatMulInteger.
        wqkv_i = prod.get(wqkv_out)
        if wqkv_i is None:
            continue
        wqkv_n = graph.nodes[wqkv_i]
        hd3: int | None = None
        if wqkv_n.op_type == "MatMul" and len(wqkv_n.inputs) == 2 and wqkv_n.inputs[1] in inits:
            w_dims = inits[wqkv_n.inputs[1]].dims
            if len(w_dims) == 2:
                hd3 = int(w_dims[1])
        elif wqkv_n.op_type == "Mul" and len(wqkv_n.inputs) == 2:
            for inp in wqkv_n.inputs:
                ci = prod.get(inp)
                if ci is not None and graph.nodes[ci].op_type == "Cast":
                    mi = prod.get(graph.nodes[ci].inputs[0])
                    if mi is not None and graph.nodes[mi].op_type == "MatMulInteger":
                        w_t = graph.nodes[mi].inputs[1]
                        if w_t in inits and len(inits[w_t].dims) == 2:
                            hd3 = int(inits[w_t].dims[1])
                            break
        if hd3 is None or hd3 <= 0 or hd3 % 3 != 0:
            continue
        hidden = hd3 // 3
        head_dim = round(1.0 / (scale_val * scale_val))
        if (
            head_dim < 16
            or hidden % head_dim != 0
            or abs(scale_val - 1.0 / math.sqrt(head_dim)) > 1e-4
        ):
            continue
        num_heads = hidden // head_dim
        matches.append(
            (
                rs_out_i,
                wqkv_out,
                qr_n.inputs[1],
                qr_n.inputs[2],
                qr_n.inputs[3],
                scale_val,
                num_heads,
                hidden,
                final_out,
            )
        )

    if not matches:
        return 0

    p = "__gopt_mha_"
    new_inits: list[_OnnxInit] = []
    kpm_i32 = f"{p}kpm_i32"
    helper_nodes: list[_OnnxNode] = [
        _OnnxNode(
            "Cast",
            ["attention_mask"],
            [kpm_i32],
            f"{p}cast_kpm",
            raw_attrs=[_enc_attr_int("to", _DT_INT32)],
        )
    ]

    split_const_cache: dict[int, str] = {}
    repl_blocks: dict[int, list[_OnnxNode]] = {}
    for mi, (
        rs_out_i,
        wqkv_out,
        pos_ids,
        cos_2d,
        sin_2d,
        scale_val,
        num_heads,
        hidden,
        final_out,
    ) in enumerate(matches):
        split_const_name = split_const_cache.get(hidden)
        if split_const_name is None:
            split_const_name = f"{p}split3_{hidden}"
            new_inits.append(
                _OnnxInit.from_array(
                    split_const_name, np.array([hidden, hidden, hidden], dtype=np.int64)
                )
            )
            split_const_cache[hidden] = split_const_name
        lp = f"{p}L{mi}_"
        q3, k3, v3 = f"{lp}q3", f"{lp}k3", f"{lp}v3"
        q3r, k3r = f"{lp}q3r", f"{lp}k3r"
        repl_blocks[rs_out_i] = [
            _OnnxNode(
                "Split",
                [wqkv_out, split_const_name],
                [q3, k3, v3],
                f"{lp}split_qkv",
                raw_attrs=[_enc_attr_int("axis", -1)],
            ),
            _OnnxNode(
                "RotaryEmbedding",
                [q3, pos_ids, cos_2d, sin_2d],
                [q3r],
                f"{lp}rope_q",
                domain="com.microsoft",
                raw_attrs=[
                    _enc_attr_int("interleaved", 0),
                    _enc_attr_int("num_heads", num_heads),
                ],
            ),
            _OnnxNode(
                "RotaryEmbedding",
                [k3, pos_ids, cos_2d, sin_2d],
                [k3r],
                f"{lp}rope_k",
                domain="com.microsoft",
                raw_attrs=[
                    _enc_attr_int("interleaved", 0),
                    _enc_attr_int("num_heads", num_heads),
                ],
            ),
            _OnnxNode(
                "MultiHeadAttention",
                [q3r, k3r, v3, "", kpm_i32],
                [final_out],
                f"{lp}mha",
                domain="com.microsoft",
                raw_attrs=[
                    _enc_attr_int("num_heads", num_heads),
                    _enc_attr_float("scale", scale_val),
                ],
            ),
        ]

    model.ensure_opset("com.microsoft", 1)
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

    # Find every attention block (Form A: Mul(MatMul(Q, K^T), scale) + mask,
    # or Form B: MatMul(Mul(Q, s1), Mul(K^T, s2)) + mask).
    cons: dict[str, list[int]] = {}
    for idx, n in enumerate(graph.nodes):
        for inp in n.inputs:
            if inp:
                cons.setdefault(inp, []).append(idx)

    mask_to_layers: dict[str, list[tuple[int, str, str, str, str, float | None, str]]] = {}
    # tuple: (mm_v_idx, q_t, k_t, v_t, scale_t_or_empty, combined_scale_or_None, out_t)
    for sm_n in graph.nodes:
        if sm_n.op_type != "Softmax" or not sm_n.inputs:
            continue
        add_i = prod.get(sm_n.inputs[0])
        if add_i is None or graph.nodes[add_i].op_type != "Add":
            continue
        add_n = graph.nodes[add_i]
        matched_qk = _match_attention_qk_scale(graph, inits, prod, add_n)
        if matched_qk is None:
            continue
        q_t, k_t, scale_t, scale_val, mask_t = matched_qk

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
        mask_to_layers.setdefault(mask_t, []).append(
            (mm_v_idx, q_t, k_t, v_t, scale_t, scale_val if not scale_t else None, out_t)
        )

    # Pick the local mask (if any) with >= min_layers layers
    target_mask: str | None = None
    half_w: int = 0
    layers: list[tuple[int, str, str, str, str, float | None, str]] = []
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

    # Resolve any Form-B combined scale scalars into shared float32 initializers
    scale_cache: dict[float, str] = {}
    resolved_layers: list[tuple[int, str, str, str, str, str]] = []
    for mm_v_idx, q_t, k_t, v_t, scale_t, comb_sc, out_t in layers:
        if not scale_t:
            assert comb_sc is not None
            key_sc = float(np.float32(comb_sc))
            if key_sc not in scale_cache:
                scale_cache[key_sc] = _add_init(
                    f"{p}sc_{len(scale_cache)}", np.array(key_sc, dtype=np.float32)
                )
            scale_t = scale_cache[key_sc]
        resolved_layers.append((mm_v_idx, q_t, k_t, v_t, scale_t, out_t))
    layers_clean = resolved_layers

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
    first_q = layers_clean[0][1]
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
    for li, (mm_v_idx, q_t, k_t, v_t, scale_t, out_t) in enumerate(layers_clean):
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

    def _arr_fp16_safe(arr: np.ndarray, *, check_underflow: bool = False) -> bool:
        if arr.size == 0:
            return True
        abs_a = np.abs(arr)
        mx = float(np.max(abs_a))
        if not (bool(np.isfinite(mx)) and mx < 60000.0):
            return False
        if check_underflow:
            nz = abs_a[abs_a > 0.0]
            if nz.size:
                # Reject weights where >20% of nonzero entries fall into FP16
                # subnormal range (< 2^-14 ~= 6.1e-5) or FP16 round-trip relative
                # L2 error exceeds 2e-3 (e.g. heavily BN-scaled 1x1 projections).
                if float(np.mean(nz < 6.1e-5)) > 0.20:
                    return False
                w16 = arr.astype(np.float16).astype(np.float32)
                norm = float(np.linalg.norm(arr))
                if norm > 0.0 and float(np.linalg.norm(arr - w16)) / norm > 2e-3:
                    return False
        return True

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
            and not inits[n.inputs[1]].is_external
        ):
            x_name, w_name, y_name = n.inputs[0], n.inputs[1], n.outputs[0]
            has_bias = len(n.inputs) >= 3 and bool(n.inputs[2])
            if has_bias and (
                n.inputs[2] not in inits
                or inits[n.inputs[2]].data_type != _DT_FLOAT
                or inits[n.inputs[2]].is_external
            ):
                new_nodes.append(n)
                continue
            w_arr = inits[w_name].to_array()
            if not _arr_fp16_safe(w_arr, check_underflow=True):
                new_nodes.append(n)
                continue
            b_arr: np.ndarray | None = None
            if has_bias:
                b_arr = inits[n.inputs[2]].to_array()
                if not _arr_fp16_safe(b_arr):
                    new_nodes.append(n)
                    continue
            w16_name = f"{w_name}__f16"
            if w16_name not in new_inits:
                new_inits[w16_name] = _OnnxInit.from_array(w16_name, w_arr.astype(np.float16))
            removed_inits.add(w_name)
            x16 = _get_f16_activation(x_name, f"c{idx}")
            conv_in = [x16, w16_name]
            if has_bias and b_arr is not None:
                b_name = n.inputs[2]
                b16_name = f"{b_name}__f16"
                if b16_name not in new_inits:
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
            and not inits[n.inputs[1]].is_external
        ):
            w_init = inits[n.inputs[1]]
            if (
                len(w_init.dims) == 2
                and w_init.dims[0] >= min_matmul_dim
                and w_init.dims[1] >= min_matmul_dim
            ):
                a_name, w_name, y_name = n.inputs[0], n.inputs[1], n.outputs[0]
                w_arr = w_init.to_array()
                if not _arr_fp16_safe(w_arr):
                    new_nodes.append(n)
                    continue
                w16_name = f"{w_name}__f16"
                if w16_name not in new_inits:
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


def quantize_matmul_nbits(
    model: _OnnxModel,
    *,
    bits: int = 8,
    block_size: int = 64,
    accuracy_level: int = 4,
    include_substrings: tuple[str, ...] = ("/mlp/wo/",),
    exclude_substrings: tuple[str, ...] = ("head", "classifier", "emission", "feature"),
    min_dim: int = 128,
) -> int:
    """Pure-NumPy blockwise ``com.microsoft::MatMulNBits`` weight quantization for CPU ``MatMul``.

    Quantizes FP32 ``MatMul`` weights blockwise (default 8-bit, ``block_size=64``,
    ``accuracy_level=4``) so GeGLU ``/mlp/Wo`` projections — whose activation outliers
    degrade per-tensor ``DynamicQuantizeLinear`` — get ~4x smaller weights and
    ~1.3-1.6x faster CPU GEMM while matching or beating FP32 ``/mlp/Wo`` accuracy.
    """
    if bits not in (4, 8) or block_size < 16 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"Unsupported MatMulNBits config: bits={bits}, block_size={block_size}")
    graph = model.graph
    inits = {i.name: i for i in graph.initializers}
    new_nodes: list[_OnnxNode] = []
    new_inits: dict[str, _OnnxInit] = {}
    removed_inits: set[str] = set()
    converted = 0

    for n in graph.nodes:
        if (
            n.op_type != "MatMul"
            or len(n.inputs) != 2
            or n.inputs[1] not in inits
            or inits[n.inputs[1]].data_type != _DT_FLOAT
            or inits[n.inputs[1]].is_external
        ):
            new_nodes.append(n)
            continue
        nl = n.name.lower()
        if exclude_substrings and any(k in nl for k in exclude_substrings):
            new_nodes.append(n)
            continue
        if include_substrings and not any(k in nl for k in include_substrings):
            new_nodes.append(n)
            continue
        w_init = inits[n.inputs[1]]
        if len(w_init.dims) != 2 or w_init.dims[0] < min_dim or w_init.dims[1] < min_dim:
            new_nodes.append(n)
            continue
        k_dim, n_dim = int(w_init.dims[0]), int(w_init.dims[1])
        a_name, w_name, y_name = n.inputs[0], n.inputs[1], n.outputs[0]
        b_name = f"{w_name}__nb{bits}_b"
        s_name = f"{w_name}__nb{bits}_s"
        z_name = f"{w_name}__nb{bits}_z"
        if b_name not in new_inits:
            w_arr = w_init.to_array()
            if not bool(np.isfinite(w_arr).all()):
                new_nodes.append(n)
                continue
            w_nk = w_arr.T.astype(np.float32, copy=False)
            n_blocks = (k_dim + block_size - 1) // block_size
            k_pad = n_blocks * block_size
            if k_pad != k_dim:
                w_pad = np.zeros((n_dim, k_pad), dtype=np.float32)
                w_pad[:, :k_dim] = w_nk
            else:
                w_pad = w_nk
            w_blk = w_pad.reshape(n_dim, n_blocks, block_size)
            # Clamp [bmin, bmax] to include 0.0 so single-sign or constant
            # nonzero blocks never clip the uint8 zero point.
            bmin = np.minimum(w_blk.min(axis=2), np.float32(0.0))
            bmax = np.maximum(w_blk.max(axis=2), np.float32(0.0))
            qmax = np.float32(255.0 if bits == 8 else 15.0)
            scale = np.maximum((bmax - bmin) / qmax, np.float32(1e-12)).astype(np.float32)
            zp_u = np.rint(-bmin / scale).clip(0.0, float(qmax)).astype(np.uint8)
            q = (
                np.rint(w_blk / scale[:, :, None] + zp_u[:, :, None].astype(np.float32))
                .clip(0.0, float(qmax))
                .astype(np.uint8)
            )
            if bits == 8:
                b_packed = np.ascontiguousarray(q)
                zp_packed = np.ascontiguousarray(zp_u)
            else:
                b_packed = np.ascontiguousarray(
                    (q[:, :, 0::2] | (q[:, :, 1::2] << 4)).astype(np.uint8)
                )
                if n_blocks % 2 == 1:
                    zp_pad = np.concatenate([zp_u, np.full((n_dim, 1), 8, dtype=np.uint8)], axis=1)
                else:
                    zp_pad = zp_u
                zp_packed = np.ascontiguousarray(
                    (zp_pad[:, 0::2] | (zp_pad[:, 1::2] << 4)).astype(np.uint8)
                )
            new_inits[b_name] = _OnnxInit.from_array(b_name, b_packed)
            new_inits[s_name] = _OnnxInit.from_array(s_name, np.ascontiguousarray(scale))
            new_inits[z_name] = _OnnxInit.from_array(z_name, zp_packed)

        removed_inits.add(w_name)
        new_nodes.append(
            _OnnxNode(
                op_type="MatMulNBits",
                inputs=[a_name, b_name, s_name, z_name],
                outputs=[y_name],
                name=f"{n.name}_nb{bits}",
                domain="com.microsoft",
                raw_attrs=[
                    _enc_attr_int("K", k_dim),
                    _enc_attr_int("N", n_dim),
                    _enc_attr_int("bits", bits),
                    _enc_attr_int("block_size", block_size),
                    _enc_attr_int("accuracy_level", accuracy_level),
                ],
            )
        )
        converted += 1

    if converted:
        model.ensure_opset("com.microsoft", 1)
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
        from bibr.utils.onnx_providers import mark_graph_used

        mark_graph_used(pre_path)
        mark_graph_used(stp_path)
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
        # pre_m and stp_m share top-level _OnnxInit objects, so only release on stp_m.
        _atomic_write_model(pre_path, pre_m, keep_value_info=False, release=False)
        _atomic_write_model(stp_path, stp_m, keep_value_info=False, release=True)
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
    "sampling_offsets",
    "attention_weights",
)

# AE3-TL (D-FINE / HGNetV2 + HybridEncoder) CUDA mixed-FP16 exclusions:
# keep AIFI self-attention (encoder.0), encoder query heads, the entire
# deformable decoder, DFL integral, LQE layers, GridSample, LayerNorm, and
# Softmax strictly FP32 while running all 145 backbone/neck Convs in FP16.
_AE3_TL_FP16_EXCL = (
    "decoder",
    "encoder.0",
    "enc_output",
    "enc_score_head",
    "enc_bbox_head",
    "query_pos_head",
    "lqe_layers",
    "integral",
    "sampling_offsets",
    "attention_weights",
    "gridsample",
    "grid_sample",
    "layernormalization",
    "layer_norm",
    "softmax",
)


def prune_table_unused_outputs(graph: _OnnxGraph) -> bool:
    """Prune unused ``query_embeddings`` / ``encoder_indices`` outputs from AE3-TL.

    Bit-exact (``max|diff| == 0.0``) for the ``logits`` and ``boxes`` outputs
    read by :class:`~bibr.ocr.table_tsr.TableRecognizer`.
    """
    required = {"logits", "boxes"}
    out_names = {o.name for o in graph.outputs}
    drop = {"query_embeddings", "encoder_indices"} & out_names
    if not drop or not required.issubset(out_names):
        return False
    graph.outputs = [o for o in graph.outputs if o.name not in drop]
    _prune_dead_nodes_and_inits(graph)
    return True


# --- Pass H: PP-DocLayoutV4 lossless rewrites + selective CPU INT8 QDQ -------


def _node_attrs_dict(node: _OnnxNode) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for raw_a in node.raw_attrs:
        aname, _atype, aval = _parse_attr_name_and_payload(raw_a)
        out[aname] = aval
    return out


def prune_layout_unused_outputs(graph: _OnnxGraph) -> bool:
    """Prune unused ``warp_params`` output (``deform_head``, 144 nodes, 2.42 MB) from V4 layout.

    Bit-exact (``max|diff| == 0.0``) for the four outputs ``OnnxLayoutBackend`` reads
    (``logits``, ``pred_boxes``, ``relative_order_logits``, ``successor_order_logits``).
    """
    required = {"logits", "pred_boxes", "relative_order_logits", "successor_order_logits"}
    out_names = {o.name for o in graph.outputs}
    if "warp_params" not in out_names or not required.issubset(out_names):
        return False
    graph.outputs = [o for o in graph.outputs if o.name != "warp_params"]
    _prune_dead_nodes_and_inits(graph)
    return True


def _trace_topk_indices(
    tensor_name: str,
    prod: dict[str, _OnnxNode],
) -> str | None:
    """Trace ``Tile -> Expand -> Unsqueeze`` back to the underlying 2D ``TopK`` indices tensor."""
    n = prod.get(tensor_name)
    if n is None or n.op_type != "Tile" or not n.inputs:
        return None
    n = prod.get(n.inputs[0])
    if n is None or n.op_type != "Expand" or not n.inputs:
        return None
    n = prod.get(n.inputs[0])
    if n is None or n.op_type != "Unsqueeze" or not n.inputs:
        return None
    return n.inputs[0] or None


def hoist_layout_enc_bbox_head(graph: _OnnxGraph) -> bool:
    """Move PP-DocLayoutV4 ``enc_bbox_head`` after ``TopK(300)`` gather (43.75x fewer FLOPs).

    The exported graph runs the 3-layer ``enc_bbox_head`` MLP on all 13,125 encoder
    tokens and immediately discards 12,825 rows via ``GatherElements``. Feeding the
    already-gathered ``(B, 300, 256)`` features from ``GatherElements_1`` into
    ``enc_bbox_head`` and gathering the 300 anchor rows via
    ``Gather(Gather(anchors, 0, axis=0), TopK_indices, axis=0)`` is batch-safe for
    any ``B >= 1`` and mathematically bit-exact (``max|diff| == 0.0``).
    """
    by_name = {n.name: n for n in graph.nodes}
    inits = {i.name: i for i in graph.initializers}
    graph_outs = {o.name for o in graph.outputs}
    prod: dict[str, _OnnxNode] = {}
    cons: dict[str, list[_OnnxNode]] = {}
    for n in graph.nodes:
        for o in n.outputs:
            if o:
                prod[o] = n
        for inp in n.inputs:
            if inp:
                cons.setdefault(inp, []).append(n)

    l0 = by_name.get("/inner/model/enc_bbox_head/layers.0/MatMul")
    l2_add = by_name.get("/inner/model/enc_bbox_head/layers.2/Add")
    add39 = by_name.get("/inner/model/Add_39")
    ge_box = by_name.get("/inner/model/GatherElements")
    ge_feat = by_name.get("/inner/model/GatherElements_1")
    if l0 is None or l2_add is None or add39 is None or ge_box is None or ge_feat is None:
        return False
    enc_ln_out = "/inner/model/enc_output/enc_output.1/LayerNormalization_output_0"
    if (
        not l0.inputs
        or not ge_feat.inputs
        or l0.inputs[0] != enc_ln_out
        or ge_feat.inputs[0] != enc_ln_out
    ):
        return False
    if len(ge_box.inputs) < 2 or len(ge_feat.inputs) < 2 or not add39.outputs:
        return False
    if ge_box.inputs[0] != add39.outputs[0]:
        return False
    if int(_node_attrs_dict(ge_box).get("axis", 0)) != 1:
        return False
    if int(_node_attrs_dict(ge_feat).get("axis", 0)) != 1:
        return False
    # Verify both GatherElements nodes share the exact same 2D TopK index tensor.
    topk_box = _trace_topk_indices(ge_box.inputs[1], prod)
    topk_feat = _trace_topk_indices(ge_feat.inputs[1], prod)
    if topk_box is None or topk_box != topk_feat:
        return False
    if not l2_add.outputs or l2_add.outputs[0] not in add39.inputs or len(add39.inputs) != 2:
        return False
    anchor_tensor = add39.inputs[1] if add39.inputs[0] == l2_add.outputs[0] else add39.inputs[0]
    # Anchor tensor must be batch-invariant with leading dim 1 (e.g. Where_51 (1, 13125, 10)).
    if anchor_tensor != "/inner/model/Where_51_output_0":
        a_init = inits.get(anchor_tensor)
        if a_init is None or len(a_init.dims) != 3 or a_init.dims[0] != 1:
            return False
    add39_out = add39.outputs[0]
    if add39_out in graph_outs:
        return False
    # Every consumer of add39_out other than ge_box must solely feed ge_box (e.g. Shape_102 -> Tile)
    # and never escape to a graph output or another live node.
    visited: set[int] = set()
    stack = [c for c in cons.get(add39_out, ()) if c is not ge_box]
    while stack:
        cur = stack.pop()
        cid = id(cur)
        if cid in visited:
            continue
        visited.add(cid)
        for o in cur.outputs:
            if not o:
                continue
            if o in graph_outs:
                return False
            for nxt in cons.get(o, ()):
                if nxt is not ge_box:
                    stack.append(nxt)
    # Fail closed if any intermediate enc_bbox_head tensor leaks outside enc_bbox_head / add39.
    for n in graph.nodes:
        if "/enc_bbox_head/" in n.name:
            for out_t in n.outputs:
                if not out_t:
                    continue
                if out_t in graph_outs:
                    return False
                for cons_n in cons.get(out_t, ()):
                    if "/enc_bbox_head/" not in cons_n.name and cons_n is not add39:
                        return False

    l0.inputs[0] = ge_feat.outputs[0]
    l0.mark_dirty()

    orig_ge_out = ge_box.outputs[0]
    zero_idx_name = "/inner/model/enc_bbox_head/anchor_batch0_idx"
    if zero_idx_name not in inits:
        graph.initializers.append(_OnnxInit.from_array(zero_idx_name, np.int64(0)))
    anchors_2d = "/inner/model/enc_bbox_head/anchors_2d"
    gathered_anchors = "/inner/model/enc_bbox_head/gathered_anchors_300"

    # Replace GatherElements with batch-safe Gather(Gather(anchors, 0, axis=0), topk_idx, axis=0).
    ge_box.op_type = "Gather"
    ge_box.inputs = [anchor_tensor, zero_idx_name]
    ge_box.outputs = [anchors_2d]
    ge_box.raw_attrs = [_enc_attr_int("axis", 0)]
    ge_box.mark_dirty()
    graph.nodes.append(
        _OnnxNode(
            "Gather",
            [anchors_2d, topk_box],
            [gathered_anchors],
            name="/inner/model/enc_bbox_head/GatherAnchors",
            raw_attrs=[_enc_attr_int("axis", 0)],
        )
    )

    add39.inputs = [
        l2_add.outputs[0] if x == l2_add.outputs[0] else gathered_anchors for x in add39.inputs
    ]
    add39.outputs[0] = orig_ge_out
    add39.mark_dirty()

    _prune_dead_nodes_and_inits(graph)
    known = {vi.name for vi in graph.inputs} | {i.name for i in graph.initializers}
    graph.nodes = _topological_sort(graph.nodes, known)
    return True


def fold_layout_embedder_pads(graph: _OnnxGraph) -> int:
    """Fold HGNetV2 embedder zero-``Pad(0,0,1,1)`` into ``stem2a``, ``MaxPool``, ``stem2b``.

    Eliminates 2 ``Pad`` ops and 4 NCHWc ``ReorderInput``/``ReorderOutput`` passes at
    400x400 resolution on ORT CPU. Because the inputs come directly from ``Relu``
    (non-negative) and every 2x2 stride-1 ``MaxPool`` window contains an in-bounds
    pixel, folding ``pads=[0, 0, 1, 1]`` into both ``Conv`` and ``MaxPool`` is
    bit-exact (``max|diff| == 0.0``).
    """
    by_name = {n.name: n for n in graph.nodes}
    inits = {i.name: i for i in graph.initializers}
    cons: dict[str, list[_OnnxNode]] = {}
    prod: dict[str, _OnnxNode] = {}
    for n in graph.nodes:
        for o in n.outputs:
            if o:
                prod[o] = n
        for inp in n.inputs:
            if inp:
                cons.setdefault(inp, []).append(n)

    def _const_int_list(tensor_name: str) -> list[int] | None:
        init = inits.get(tensor_name)
        if init is not None and not init.is_external:
            return [int(v) for v in init.to_array().reshape(-1)]
        p_node = prod.get(tensor_name)
        if p_node is not None and p_node.op_type == "Constant":
            res = _get_constant_array(p_node)
            if res is not None:
                return [int(v) for v in res[1].reshape(-1)]
        return None

    def _set_pads_0011(node: _OnnxNode) -> bool:
        attrs = _node_attrs_dict(node)
        if list(attrs.get("kernel_shape", [])) != [2, 2]:
            return False
        if list(attrs.get("strides", [1, 1])) != [1, 1]:
            return False
        if list(attrs.get("pads", [0, 0, 0, 0])) != [0, 0, 0, 0]:
            return False
        new_attrs: list[bytes] = []
        replaced = False
        for raw_a in node.raw_attrs:
            aname, _atype, _aval = _parse_attr_name_and_payload(raw_a)
            if aname == "pads":
                new_attrs.append(_enc_attr_ints("pads", [0, 0, 1, 1]))
                replaced = True
            else:
                new_attrs.append(raw_a)
        if not replaced:
            new_attrs.append(_enc_attr_ints("pads", [0, 0, 1, 1]))
        node.raw_attrs = new_attrs
        node.mark_dirty()
        return True

    folded = 0
    targets = (
        (
            "/inner/model/backbone/model/embedder/Pad",
            "/inner/model/backbone/model/embedder/stem1/activation/Relu",
            (
                "/inner/model/backbone/model/embedder/stem2a/convolution/Conv",
                "/inner/model/backbone/model/embedder/pool/MaxPool",
            ),
        ),
        (
            "/inner/model/backbone/model/embedder/Pad_1",
            "/inner/model/backbone/model/embedder/stem2a/activation/Relu",
            ("/inner/model/backbone/model/embedder/stem2b/convolution/Conv",),
        ),
    )
    for pad_name, relu_name, consumer_names in targets:
        pad_n = by_name.get(pad_name)
        if pad_n is None or pad_n.op_type != "Pad" or len(pad_n.inputs) < 2 or not pad_n.outputs:
            continue
        pad_attrs = _node_attrs_dict(pad_n)
        mode = pad_attrs.get("mode", b"constant")
        if isinstance(mode, bytes) and mode not in (b"constant", b""):
            continue
        if len(pad_n.inputs) >= 3 and pad_n.inputs[2] != "":
            continue
        pads_val = _const_int_list(pad_n.inputs[1])
        if pads_val != [0, 0, 0, 0, 0, 0, 1, 1]:
            continue
        src_n = prod.get(pad_n.inputs[0])
        if src_n is None or src_n.name != relu_name or src_n.op_type != "Relu":
            continue
        actual_cons = cons.get(pad_n.outputs[0], [])
        if {c.name for c in actual_cons} != set(consumer_names):
            continue
        # Validate all consumers before mutating any of them.
        if not all(
            list(_node_attrs_dict(c).get("kernel_shape", [])) == [2, 2]
            and list(_node_attrs_dict(c).get("strides", [1, 1])) == [1, 1]
            and list(_node_attrs_dict(c).get("pads", [0, 0, 0, 0])) == [0, 0, 0, 0]
            for c in actual_cons
        ):
            continue
        for c in actual_cons:
            _set_pads_0011(c)
            c.inputs[0] = pad_n.inputs[0]
            c.mark_dirty()
        folded += 1

    if folded:
        _prune_dead_nodes_and_inits(graph)
    return folded


def fuse_layout_repvgg_blocks(graph: _OnnxGraph) -> int:
    """Reparameterize parallel ``Conv(3x3, pad=1) + Conv(1x1, pad=0) -> Add`` into one ``Conv(3x3)``.

    Fuses all 12 ``RepVggBlock`` pairs in PP-DocLayoutV4's FPN/PAN encoder in float64
    (eliminating 12 ``Conv``s, 12 ``Add``s, and 3.15 MB of redundant weights).
    """
    inits = {i.name: i for i in graph.initializers}
    graph_outs = {o.name for o in graph.outputs}
    prod = {o: idx for idx, n in enumerate(graph.nodes) for o in n.outputs if o}
    cons: dict[str, list[int]] = {}
    for idx, n in enumerate(graph.nodes):
        for inp in n.inputs:
            if inp:
                cons.setdefault(inp, []).append(idx)

    def _valid_opt_bias(conv: _OnnxNode) -> tuple[bool, np.ndarray | None]:
        if len(conv.inputs) < 3 or not conv.inputs[2]:
            return True, None
        bi = inits.get(conv.inputs[2])
        if bi is None or bi.data_type != _DT_FLOAT or bi.is_external:
            return False, None
        return True, bi.to_array().astype(np.float64)

    removed: set[int] = set()
    new_inits: list[_OnnxInit] = []
    fused = 0
    for idx_add, add_n in enumerate(graph.nodes):
        if add_n.op_type != "Add" or len(add_n.inputs) != 2 or not add_n.outputs:
            continue
        in0, in1 = add_n.inputs
        if in0 in graph_outs or in1 in graph_outs:
            continue
        p0, p1 = prod.get(in0), prod.get(in1)
        if p0 is None or p1 is None or p0 == p1:
            continue
        if len(cons.get(in0, ())) != 1 or len(cons.get(in1, ())) != 1:
            continue
        c0, c1 = graph.nodes[p0], graph.nodes[p1]
        if c0.op_type != "Conv" or c1.op_type != "Conv" or c0.inputs[0] != c1.inputs[0]:
            continue
        if len(c0.inputs) < 2 or len(c1.inputs) < 2:
            continue
        if c0.inputs[1] not in inits or c1.inputs[1] not in inits:
            continue
        w0, w1 = inits[c0.inputs[1]], inits[c1.inputs[1]]
        if (
            w0.data_type != _DT_FLOAT
            or w1.data_type != _DT_FLOAT
            or w0.is_external
            or w1.is_external
            or len(w0.dims) != 4
            or len(w1.dims) != 4
        ):
            continue
        if w0.dims[2:] == (3, 3) and w1.dims[2:] == (1, 1):
            c3, w3_i, i1x, c1x, w1_i = c0, w0, p1, c1, w1
        elif w1.dims[2:] == (3, 3) and w0.dims[2:] == (1, 1):
            c3, w3_i, i1x, c1x, w1_i = c1, w1, p0, c0, w0
        else:
            continue
        if w3_i.dims[:2] != w1_i.dims[:2]:
            continue
        a3, a1 = _node_attrs_dict(c3), _node_attrs_dict(c1x)
        if (
            a3.get("group", 1) != a1.get("group", 1)
            or list(a3.get("strides", [1, 1])) != list(a1.get("strides", [1, 1]))
            or list(a3.get("dilations", [1, 1])) != [1, 1]
            or list(a3.get("pads", [0, 0, 0, 0])) != [1, 1, 1, 1]
            or list(a1.get("pads", [0, 0, 0, 0])) != [0, 0, 0, 0]
        ):
            continue
        ok3, b3 = _valid_opt_bias(c3)
        ok1, b1 = _valid_opt_bias(c1x)
        if not ok3 or not ok1:
            continue

        w_fused = w3_i.to_array().astype(np.float64).copy()
        w_fused[:, :, 1:2, 1:2] += w1_i.to_array().astype(np.float64)
        w_fused_name = f"{c3.inputs[1]}__repvgg_{fused}"
        new_inits.append(_OnnxInit.from_array(w_fused_name, w_fused.astype(np.float32)))

        c3.inputs[1] = w_fused_name
        if b3 is not None or b1 is not None:
            b_sum = (b3 if b3 is not None else 0.0) + (b1 if b1 is not None else 0.0)
            b_name = f"{c3.name}__repvgg_b_{fused}"
            new_inits.append(_OnnxInit.from_array(b_name, np.asarray(b_sum, dtype=np.float32)))
            if len(c3.inputs) >= 3:
                c3.inputs[2] = b_name
            else:
                c3.inputs.append(b_name)
        c3.outputs[0] = add_n.outputs[0]
        c3.mark_dirty()
        removed.add(i1x)
        removed.add(idx_add)
        fused += 1

    if fused:
        graph.nodes = [n for idx, n in enumerate(graph.nodes) if idx not in removed]
        graph.initializers.extend(new_inits)
        _prune_dead_nodes_and_inits(graph)
    return fused


def fold_conv_mul_add(graph: _OnnxGraph) -> int:
    """Fold ``Conv -> Mul(1,C,1,1) -> [Add(1,C,1,1)]`` affine BN pairs into ``Conv`` in float64."""
    inits = {i.name: i for i in graph.initializers}
    graph_outs = {o.name for o in graph.outputs}
    cons: dict[str, list[int]] = {}
    for idx, n in enumerate(graph.nodes):
        for inp in n.inputs:
            if inp:
                cons.setdefault(inp, []).append(idx)

    removed: set[int] = set()
    new_inits: list[_OnnxInit] = []
    folded = 0
    for idx, n in enumerate(graph.nodes):
        if n.op_type != "Conv" or len(n.inputs) < 2 or not n.outputs or n.inputs[1] not in inits:
            continue
        if n.outputs[0] in graph_outs:
            continue
        w_init = inits[n.inputs[1]]
        if w_init.data_type != _DT_FLOAT or w_init.is_external or len(w_init.dims) != 4:
            continue
        c_out = w_init.dims[0]
        if len(n.inputs) >= 3 and n.inputs[2]:
            b_init = inits.get(n.inputs[2])
            if b_init is None or b_init.data_type != _DT_FLOAT or b_init.is_external:
                continue
            b = b_init.to_array().reshape(c_out).astype(np.float64)
        else:
            b = np.zeros(c_out, dtype=np.float64)
        c1 = cons.get(n.outputs[0], ())
        if len(c1) != 1:
            continue
        mul_i = c1[0]
        mul_n = graph.nodes[mul_i]
        if mul_n.op_type != "Mul" or len(mul_n.inputs) != 2 or not mul_n.outputs:
            continue
        other = mul_n.inputs[1] if mul_n.inputs[0] == n.outputs[0] else mul_n.inputs[0]
        s_init = inits.get(other)
        if s_init is None or s_init.data_type != _DT_FLOAT or s_init.is_external:
            continue
        # Only channel-axis NCHW broadcast shapes are valid; (C,) broadcasts over W.
        if s_init.dims not in ((1, c_out, 1, 1), (c_out, 1, 1)):
            continue
        scale = s_init.to_array().reshape(c_out).astype(np.float64)
        if not bool(np.isfinite(scale).all()):
            continue
        w = w_init.to_array().astype(np.float64)
        w_new = w * scale.reshape(c_out, 1, 1, 1)
        b_new = b * scale
        final_out = mul_n.outputs[0]
        removed.add(mul_i)

        c2 = cons.get(mul_n.outputs[0], ())
        if (
            mul_n.outputs[0] not in graph_outs
            and len(c2) == 1
            and graph.nodes[c2[0]].op_type == "Add"
        ):
            add_i = c2[0]
            add_n = graph.nodes[add_i]
            if len(add_n.inputs) == 2 and add_n.outputs:
                other2 = add_n.inputs[1] if add_n.inputs[0] == mul_n.outputs[0] else add_n.inputs[0]
                a_init = inits.get(other2)
                if (
                    a_init is not None
                    and a_init.data_type == _DT_FLOAT
                    and not a_init.is_external
                    and a_init.dims in ((1, c_out, 1, 1), (c_out, 1, 1))
                ):
                    add_arr = a_init.to_array().reshape(c_out).astype(np.float64)
                    if bool(np.isfinite(add_arr).all()):
                        b_new = b_new + add_arr
                        final_out = add_n.outputs[0]
                        removed.add(add_i)

        wn = f"{n.inputs[1]}__bnf{idx}"
        bn = f"{n.inputs[1]}__bnfb{idx}"
        new_inits.append(_OnnxInit.from_array(wn, w_new.astype(np.float32)))
        new_inits.append(_OnnxInit.from_array(bn, b_new.astype(np.float32)))
        n.inputs = [n.inputs[0], wn, bn]
        n.outputs[0] = final_out
        n.mark_dirty()
        folded += 1

    if folded:
        graph.nodes = [n for idx, n in enumerate(graph.nodes) if idx not in removed]
        graph.initializers.extend(new_inits)
        _prune_dead_nodes_and_inits(graph)
    return folded


def _u8_qparams(lo: float, hi: float) -> tuple[np.float32, np.uint8]:
    lo = min(float(lo), 0.0)
    hi = max(float(hi), 0.0)
    if hi - lo < 1e-7:
        hi = lo + 1e-5
    scale = np.float32((hi - lo) / 255.0)
    zp = max(0, min(255, int(np.rint(-lo / float(scale)))))
    return scale, np.uint8(zp)


def _layout_qdq_conv_eligible(node_name: str, group: int) -> bool:
    """Whether a PP-DocLayoutV4 ``Conv`` belongs to the verified 62-Conv INT8 QDQ scope."""
    if group != 1:
        return False
    low = node_name.lower()
    if any(
        tok in low
        for tok in (
            "embedder",
            "stages.3",
            "pan_blocks.0",
            "decoder",
            "deform_head",
            "bbox",
            "score",
            "class_embed",
            "enc_output",
            "enc_score",
            "enc_bbox",
            "order",
            "reading",
            "aifi",
        )
    ):
        return False
    return any(
        tok in low
        for tok in (
            "/stages.0/",
            "/stages.1/",
            "/stages.2/",
            "encoder_input_proj",
            "lateral_convs",
            "downsample_convs",
            "fpn_blocks.0",
            "fpn_blocks.1",
            "pan_blocks.1",
        )
    )


def quantize_layout_qdq_cpu(
    graph: _OnnxGraph,
    ranges: dict[str, tuple[float, float]],
    *,
    own_zero_points: bool = False,
) -> int:
    """Pure-NumPy zero-dependency selective QDQ INT8 quantization for PP-DocLayoutV4 CPU.

    Quantizes the 62 verified standard (``group=1``) Convs across HGNetV2 stages
    0..2, ``encoder_input_proj``, ``lateral_convs``, ``downsample_convs``,
    ``fpn_blocks.{0,1}``, and ``pan_blocks.1`` using per-channel symmetric ``QInt8``
    weights and asymmetric ``QUInt8`` activations (clamping post-``Relu`` lower
    bounds to 0.0 so ORT lowers every Conv to NHWC ``com.microsoft::QLinearConv``).
    Keeps ``embedder``, ``stages.3``, depthwise 5x5/3x3 Convs, ``pan_blocks.0``,
    ``aifi``, ``decoder``, and all task heads strictly FP32.
    """
    inits = {i.name: i for i in graph.initializers}
    cons: dict[str, list[_OnnxNode]] = {}
    for n in graph.nodes:
        for inp in n.inputs:
            if inp:
                cons.setdefault(inp, []).append(n)

    selected_convs: list[tuple[_OnnxNode, _OnnxNode | None]] = []
    for n in graph.nodes:
        if n.op_type != "Conv" or len(n.inputs) < 2 or not n.outputs or n.inputs[1] not in inits:
            continue
        w_init = inits[n.inputs[1]]
        if w_init.data_type != _DT_FLOAT or w_init.is_external or len(w_init.dims) != 4:
            continue
        if len(n.inputs) >= 3 and n.inputs[2]:
            b_init = inits.get(n.inputs[2])
            if b_init is None or b_init.data_type != _DT_FLOAT or b_init.is_external:
                continue
        grp = int(_node_attrs_dict(n).get("group", 1))
        if not _layout_qdq_conv_eligible(n.name, grp):
            continue
        c_out = n.outputs[0]
        out_cons = cons.get(c_out, ())
        relu_n = out_cons[0] if (len(out_cons) == 1 and out_cons[0].op_type == "Relu") else None
        y_t = relu_n.outputs[0] if (relu_n is not None and relu_n.outputs) else c_out
        if n.inputs[0] in ranges and y_t in ranges:
            selected_convs.append((n, relu_n))

    if not selected_convs:
        return 0

    new_inits: dict[str, _OnnxInit] = {}
    extra_nodes: list[_OnnxNode] = []

    def _add_init(name: str, arr: np.ndarray | np.generic) -> str:
        if name not in new_inits:
            new_inits[name] = _OnnxInit.from_array(name, arr)
        return name

    q_counter = 0
    # Maps original tensor name -> (scale_f32, zp_u8) from step 1
    producer_dq_qparams: dict[str, tuple[np.float32, np.uint8]] = {}
    input_qdq_cache: dict[str, tuple[str, np.float32]] = {}

    # 1. Insert Q -> DQ at each quantized Conv (or Conv -> Relu) output boundary.
    for conv_n, relu_n in selected_convs:
        y_node = relu_n if relu_n is not None else conv_n
        y_orig = y_node.outputs[0]
        y_raw = f"{y_orig}__lqdq_pre"
        y_node.outputs[0] = y_raw
        y_node.mark_dirty()

        lo, hi = ranges[y_orig]
        if relu_n is not None:
            lo = 0.0
        sc, zp = _u8_qparams(lo, hi)
        q_counter += 1
        tag = f"__lqdq_y{q_counter}"
        sc_n = _add_init(f"{tag}_s", sc)
        zp_q_n = _add_init(f"{tag}_zq", zp)
        zp_dq_n = _add_init(f"{tag}_zdq", zp) if own_zero_points else zp_q_n
        q_out = f"{y_orig}{tag}_q"
        extra_nodes.append(
            _OnnxNode("QuantizeLinear", [y_raw, sc_n, zp_q_n], [q_out], name=f"lqdq_yq_{q_counter}")
        )
        extra_nodes.append(
            _OnnxNode(
                "DequantizeLinear", [q_out, sc_n, zp_dq_n], [y_orig], name=f"lqdq_ydq_{q_counter}"
            )
        )
        producer_dq_qparams[y_orig] = (sc, zp)

    # 2. Quantize each selected Conv's activation input (if not already DQ), weights, and bias.
    for idx_c, (conv_n, _relu_n) in enumerate(selected_convs):
        x_t = conv_n.inputs[0]
        if x_t in producer_dq_qparams and (not own_zero_points or len(cons.get(x_t, ())) <= 1):
            x_dq = x_t
            x_dq_sc = producer_dq_qparams[x_t][0]
        elif not own_zero_points and x_t in input_qdq_cache:
            x_dq, x_dq_sc = input_qdq_cache[x_t]
        else:
            if x_t in producer_dq_qparams:
                sc, zp = producer_dq_qparams[x_t]
            else:
                lo, hi = ranges[x_t]
                sc, zp = _u8_qparams(lo, hi)
            q_counter += 1
            tag = f"__lqdq_x{q_counter}"
            sc_n = _add_init(f"{tag}_s", sc)
            zp_q_n = _add_init(f"{tag}_zq", zp)
            zp_dq_n = _add_init(f"{tag}_zdq", zp) if own_zero_points else zp_q_n
            q_out = f"{x_t}{tag}_q"
            x_dq = f"{x_t}{tag}_dq"
            extra_nodes.append(
                _OnnxNode(
                    "QuantizeLinear", [x_t, sc_n, zp_q_n], [q_out], name=f"lqdq_xq_{q_counter}"
                )
            )
            extra_nodes.append(
                _OnnxNode(
                    "DequantizeLinear", [q_out, sc_n, zp_dq_n], [x_dq], name=f"lqdq_xdq_{q_counter}"
                )
            )
            x_dq_sc = sc
            if not own_zero_points:
                input_qdq_cache[x_t] = (x_dq, x_dq_sc)

        w_init = inits[conv_n.inputs[1]]
        w = w_init.to_array()
        co = w.shape[0]
        w_max = np.max(np.abs(w.reshape(co, -1)), axis=1)
        w_sc = np.where(w_max > 0.0, w_max / np.float32(127.0), np.float32(1.0)).astype(np.float32)

        has_bias = len(conv_n.inputs) >= 3 and bool(conv_n.inputs[2]) and conv_n.inputs[2] in inits
        b_arr: np.ndarray | None = None
        if has_bias:
            b_arr = inits[conv_n.inputs[2]].to_array().reshape(co).astype(np.float32)
            # Raise per-channel weight scale on near-dead channels so quantized int32
            # bias stays <= 2^30 and b_sc == x_dq_sc * w_sc never underflows to 0.
            x_sc_f64 = max(float(x_dq_sc), 1e-30)
            min_b_sc = np.maximum(np.abs(b_arr.astype(np.float64)) / float(1 << 30), 1e-30)
            min_w_sc = min_b_sc / x_sc_f64
            w_sc = np.maximum(w_sc.astype(np.float64), min_w_sc).astype(np.float32)

        w_q = np.rint(w / w_sc.reshape(co, 1, 1, 1)).clip(-127, 127).astype(np.int8)
        w_zp = np.zeros((co,), dtype=np.int8)
        wq_n = _add_init(f"{conv_n.inputs[1]}__lqdq_wq_{idx_c}", w_q)
        ws_n = _add_init(f"{conv_n.inputs[1]}__lqdq_ws_{idx_c}", w_sc)
        wz_n = _add_init(f"{conv_n.inputs[1]}__lqdq_wz_{idx_c}", w_zp)
        w_dq = f"{conv_n.inputs[1]}__lqdq_wdq_{idx_c}"
        extra_nodes.append(
            _OnnxNode(
                "DequantizeLinear",
                [wq_n, ws_n, wz_n],
                [w_dq],
                name=f"lqdq_wdq_{idx_c}",
                raw_attrs=[_enc_attr_int("axis", 0)],
            )
        )

        new_inputs = [x_dq, w_dq]
        if b_arr is not None:
            b_sc = (np.float64(x_dq_sc) * w_sc.astype(np.float64)).astype(np.float32)
            b_q = (
                np.rint(b_arr.astype(np.float64) / b_sc.astype(np.float64))
                .clip(-2147483648, 2147483647)
                .astype(np.int32)
            )
            b_zp = np.zeros((co,), dtype=np.int32)
            bq_n = _add_init(f"{conv_n.inputs[2]}__lqdq_bq_{idx_c}", b_q)
            bs_n = _add_init(f"{conv_n.inputs[2]}__lqdq_bs_{idx_c}", b_sc)
            bz_n = _add_init(f"{conv_n.inputs[2]}__lqdq_bz_{idx_c}", b_zp)
            b_dq = f"{conv_n.inputs[2]}__lqdq_bdq_{idx_c}"
            extra_nodes.append(
                _OnnxNode(
                    "DequantizeLinear",
                    [bq_n, bs_n, bz_n],
                    [b_dq],
                    name=f"lqdq_bdq_{idx_c}",
                    raw_attrs=[_enc_attr_int("axis", 0)],
                )
            )
            new_inputs.append(b_dq)

        conv_n.inputs = new_inputs
        conv_n.mark_dirty()

    graph.nodes.extend(extra_nodes)
    graph.initializers.extend(new_inits.values())
    known = {vi.name for vi in graph.inputs} | {i.name for i in graph.initializers}
    graph.nodes = _topological_sort(graph.nodes, known)
    _prune_dead_nodes_and_inits(graph)
    return len(selected_convs)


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
                _attr_idx, arr = res
                if arr.dtype == np.float32 and (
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

    scope_low = tuple(sc.lower() for sc in scope_substrings)
    excl_low = tuple(ex.lower() for ex in exclude_substrings)

    for n in graph.nodes:
        inps = [remap_f16.get(x, x) for x in n.inputs]
        n_name = n.name or ""
        n_name_low = n_name.lower()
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
                if o:
                    fp16_tensors.add(o)
            continue

        if to == _DT_FLOAT16:
            new_nodes.append(
                _OnnxNode(op, inps, list(n.outputs), n.name, n.domain, list(n.raw_attrs))
            )
            for o in n.outputs:
                if o:
                    fp16_tensors.add(o)
            continue

        in_scope = (not scope_low or any(sc in n_name_low for sc in scope_low)) and not any(
            ex in n_name_low for ex in excl_low
        )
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
                    outs_f16 = [f"{o}__f16p" if o else "" for o in n.outputs]
                    new_nodes.append(
                        _OnnxNode(op, new_inps, outs_f16, n.name, n.domain, list(n.raw_attrs))
                    )
                    for o_orig, o_f16 in zip(n.outputs, outs_f16, strict=True):
                        if not o_orig:
                            continue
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
                    outs_f16 = [f"{o}__f16p" if o else "" for o in n.outputs]
                    new_nodes.append(
                        _OnnxNode(op, new_inps, outs_f16, n.name, n.domain, list(n.raw_attrs))
                    )
                    for o_orig, o_f16 in zip(n.outputs, outs_f16, strict=True):
                        if not o_orig:
                            continue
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
    model_fingerprint: str = "",
    model_size_bytes: int = 0,
    model_name: str = "",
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
        if prune_layout_unused_outputs(model.graph):
            changed = True
        if hoist_layout_enc_bbox_head(model.graph):
            changed = True
        if fuse_layout_repvgg_blocks(model.graph):
            changed = True
        if fold_conv_mul_add(model.graph):
            changed = True
        if is_cuda:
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
        else:
            if fold_layout_embedder_pads(model.graph):
                changed = True
            main_opset = max((v for d, v in model.opsets if d in ("", "ai.onnx")), default=0)
            if (
                layout_cpu_int8_enabled()
                and main_opset >= 13
                and model_fingerprint
                and model_size_bytes
            ):
                from bibr.utils._layout_v4_calib import get_pinned_layout_v4_qdq_ranges

                qdq_ranges = get_pinned_layout_v4_qdq_ranges(model_fingerprint, model_size_bytes)
                if qdq_ranges is not None:
                    n_q = quantize_layout_qdq_cpu(
                        model.graph, qdq_ranges, own_zero_points=own_zero_points
                    )
                    if n_q:
                        changed = True
                    if n_q != 62:
                        logger.warning("Expected 62 quantized PP-DocLayoutV4 Convs, got %d", n_q)
        if changed:
            _prune_dead_nodes_and_inits(model.graph)
        return changed

    if kind == "table":
        # On CPU, AE3-TL stays strictly FP32: empirical 78-table validation
        # showed static QDQ INT8 shifts ~9-14% of dense scientific table grids.
        # On CUDA, BN folding + backbone/encoder Conv mixed-FP16 + chain
        # propagation (keeping AIFI, decoder, heads, LayerNorm, Softmax, and
        # GridSample strictly FP32) cuts VRAM ~43 MB and unlocks FP16 Tensor
        # Cores with <1 px max edge shift and 98.7% exact table-grid parity.
        if not is_cuda:
            return changed
        if prune_table_unused_outputs(model.graph):
            changed = True
        if fold_conv_mul_add(model.graph):
            changed = True
        if do_fp16:
            nc, _ = convert_mixed_fp16_for_cuda(
                model.graph,
                include_conv=True,
                include_matmul=False,
                exclude_substrings=_AE3_TL_FP16_EXCL,
            )
            if nc:
                changed = True
                propagate_fp16_chains(
                    model.graph,
                    scope_substrings=("backbone", "encoder"),
                    exclude_substrings=_AE3_TL_FP16_EXCL,
                )
        if changed:
            _prune_dead_nodes_and_inits(model.graph)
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
        if fuse_modernbert_mha_3d(model):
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
        use_local_band = kind == "front" or (kind == "ner" and "segment" in model_name.lower())
        if use_local_band and rewrite_modernbert_local_attention(model):
            changed = True
        if fuse_modernbert_mha_3d(model):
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
            if (
                kind in ("section_cls", "paper_cls")
                and wo_matmul_nbits_enabled()
                and _main_opset_version(model) >= 13
                and quantize_matmul_nbits(
                    model,
                    bits=8,
                    block_size=64,
                    # On non-VNNI AVX2 (own_zero_points), use FP32 FMA accumulation
                    # (accuracy_level=1) to stay immune to vpmaddubsw int16 saturation.
                    accuracy_level=1 if own_zero_points else 4,
                    include_substrings=("/mlp/wo/",),
                    exclude_substrings=("head", "classifier"),
                    min_dim=128,
                )
            ):
                changed = True
        if changed:
            _prune_dead_nodes_and_inits(model.graph)
        return changed

    return False


def _skip_model_name(low: str, *, target_device: str = "cpu") -> bool:
    if any(tok in low for tok in ("geometry", "mfr_decoder", "formula_mfr_decoder")):
        return True
    if "tatr" in low:
        return True
    if target_device != "cuda":
        return "layout" not in low and any(tok in low for tok in ("table_tsr", "table"))
    return False


def _canonical_cpu_opt_kind(low: str) -> str:
    """Normalize display ``model_name`` variants so CPU fallbacks reuse one cache entry."""
    if not low:
        return ""
    if "layout" in low:
        return "layout"
    if "table" in low:
        return "table"
    if "formula_mfr_encoder" in low or "mfr_enc" in low:
        return "mfr_encoder"
    if "formula_mfr" in low:
        return "mfr_other"
    if "ner" in low or "ref" in low:
        return "ner_lwa" if "segment" in low else "ner"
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
    return low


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
    if _skip_model_name(low, target_device="cpu"):
        return None
    canon = _canonical_cpu_opt_kind(low)
    use_int8 = cpu_int8_enabled()
    is_layout = canon in ("layout", "")
    use_layout_int8 = is_layout and layout_cpu_int8_enabled()
    tag = f"{_OPT_SCHEMA_VERSION}|int8={int(use_int8)}|{canon}"
    if is_layout:
        tag += _layout_int8_tag(use_layout_int8)
    elif use_int8 and canon in ("section_cls", "paper_cls"):
        tag += f"|wonb8={int(wo_matmul_nbits_enabled())}"
    if (use_int8 or use_layout_int8) and exact_int8:
        tag += "|exact-int8"
    return tag


def get_lossless_layout_model_path(model_path: str | Path) -> Path:
    """Return a cached lossless-rewritten FP32 layout ONNX graph (RepVGG + enc_bbox_head + prune).

    Safe for OpenVINO CPU FP32/BF16 and any non-ORT backend: avoids CPU-only
    asymmetric Pad folding and INT8 QDQ. Returns ``Path(model_path)`` when disabled
    or inapplicable.
    """
    src = Path(model_path)
    if not graph_opt_enabled():
        return src
    try:
        if not src.is_file():
            return src
        resolved = src.resolve()
        st = resolved.stat()
    except OSError:
        return src
    if st.st_size < 5_000_000 and os.environ.get("BIBR_ONNX_GRAPH_OPT_FORCE_SMALL", "") != "1":
        return src

    from bibr.utils.onnx_providers import (
        _has_external_data,
        _model_content_fingerprint,
    )

    if _has_external_data(src) or (resolved != src and _has_external_data(resolved)):
        return src
    fp = _model_content_fingerprint(src, resolved, st.st_size)
    cache_key = f"{_OPT_SCHEMA_VERSION}|layout_lossless|{fp}|{st.st_size}"
    digest = hashlib.sha256(cache_key.encode()).hexdigest()[:24]
    cache_dir = _opt_cache_dir()
    cached = cache_dir / f"{digest}_opt.onnx"
    marker_noop = cache_dir / f"{digest}_noop"
    try:
        # Do not touch mtime here: OpenVINO's CACHE_DIR key includes source mtime.
        if cached.is_file() and cached.stat().st_size > 0:
            return cached
        if marker_noop.is_file():
            return src
    except OSError:
        pass
    try:
        model = _load_onnx(resolved)
        changed = False
        if rewrite_layout_mask_boxes(model.graph):
            changed = True
        if prune_layout_unused_outputs(model.graph):
            changed = True
        if hoist_layout_enc_bbox_head(model.graph):
            changed = True
        if fuse_layout_repvgg_blocks(model.graph):
            changed = True
        if fold_conv_mul_add(model.graph):
            changed = True
        if not changed:
            with contextlib.suppress(OSError):
                cache_dir.mkdir(parents=True, exist_ok=True)
                marker_noop.write_text("noop", encoding="utf-8")
            return src
        _prune_dead_nodes_and_inits(model.graph)
        _atomic_write_model(cached, model, keep_value_info=False, release=True)
        return cached
    except Exception:  # noqa: BLE001 — fail closed to original graph
        logger.warning("Lossless layout rewrite failed for %s; using original", src, exc_info=True)
        return src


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
        from bibr.utils.onnx_providers import _model_content_fingerprint

        resolved = src.resolve()
        size_bytes = resolved.stat().st_size
        fp = _model_content_fingerprint(
            src, resolved, size_bytes, verify_layout=target_device == "cpu"
        )
        if not fp:
            return src
        model = _load_onnx(resolved)
        kind = _classify_model_kind(model_name, model)
        if kind == "generic":
            return src
        modified = _optimize_model_inplace(
            model,
            kind=kind,
            target_device=target_device,
            own_zero_points=exact_int8,
            model_fingerprint=fp,
            model_size_bytes=size_bytes,
            model_name=model_name,
        )
        if not modified:
            return src
        with open(dst_path, "wb") as fh:
            model.encode_to_stream(fh, keep_value_info=False, release=True)
        del model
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
    if _skip_model_name(low, target_device=target_device):
        return src

    fp = _model_content_fingerprint(src, resolved, st.st_size, verify_layout=target_device == "cpu")
    if not fp:
        return src
    use_fp16 = target_device == "cuda" and cuda_fp16_enabled()
    use_int8 = target_device == "cpu" and cpu_int8_enabled()
    is_layout = "layout" in low or not low
    use_layout_int8 = target_device == "cpu" and is_layout and layout_cpu_int8_enabled()
    cache_key = (
        f"{_OPT_SCHEMA_VERSION}|{fp}|{st.st_size}|{target_device}|"
        f"fp16={int(use_fp16)}|int8={int(use_int8)}|{low}"
    )
    if is_layout and target_device == "cpu":
        cache_key += _layout_int8_tag(use_layout_int8)
    elif target_device == "cpu" and use_int8 and ("section" in low or "paper" in low):
        cache_key += f"|wonb8={int(wo_matmul_nbits_enabled())}"
    exact_int8 = (use_int8 or use_layout_int8) and cpu_clips_int8_sums(import_onnxruntime())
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
            model_fingerprint=fp,
            model_size_bytes=st.st_size,
            model_name=model_name,
        )
        if not modified:
            with contextlib.suppress(OSError):
                cache_dir.mkdir(parents=True, exist_ok=True)
                marker_noop.write_text("noop", encoding="utf-8")
            return src
        _atomic_write_model(cached, model, keep_value_info=False, release=True)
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
