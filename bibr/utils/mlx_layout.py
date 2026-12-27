"""Native Apple Silicon Metal GPU (MLX) float32 runtime for PP-DocLayout ONNX models.

On Apple Silicon (macOS arm64), ``PP-DocLayoutV4`` (4,396 ONNX nodes: HGNetv2
backbone + HybridEncoder + 6-layer Deformable DETR decoder + pairwise reading-order
heads) accounts for >50% of ``mode="fast"`` compute time when executed on CPU.

Rather than re-implementing model architecture layers by hand, this module parses
the pinned ``model.onnx`` directly via the zero-dependency ``mmap`` protobuf wire
reader in :mod:`bibr.utils.mlx_modernbert` (no ``onnx`` or ``protobuf`` runtime
dependency required), performs single-pass static shape propagation & NumPy
constant folding for fixed ``(1, 3, H, W)`` input (collapsing ~3,053 of 4,396
shape/anchor/ScatterND nodes into static constants), propagates NHWC layout across
the CNN backbone and FPN to eliminate redundant transposes, caches atomic
``weights.safetensors`` + ``ir.json`` under ``~/.cache/bibr/mlx_layout/<fp>/``,
and executes the remaining ~1,343 ops natively in **full ``float32``** on Apple
Metal via ``mlx`` (with ``mx.compile`` graph fusion).

Precision note: empirically measured on Apple M2 against ``PP-DocLayoutV4``,
``float16`` collapses box ``IoU@0.97`` to 44.9% and breaks reading order; pure
``float32`` is mandatory and preserves 100% layout parity.

Controlled via ``BIBR_MLX_LAYOUT``:
- ``"auto"`` (default on macOS arm64 when ``mlx`` is installed)
- ``"1"`` / ``"on"`` / ``"force"`` (enable on any host with ``mlx``)
- ``"0"`` / ``"off"`` (disable)
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import heapq
import json
import logging
import math
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from bibr.utils.mlx_modernbert import (
    _MLX_EXEC_LOCK,
    _ONNX_DTYPE_MAP,
    _configure_mlx_cache_limit,
    _NodeArg,
    _PbNode,
    _read_onnx_minimal,
    is_apple_silicon,
    mlx_available,
)

logger = logging.getLogger(__name__)

_CACHE_SCHEMA_VERSION = "v3"

_QUANTIZED_OPS = frozenset(
    {
        "MatMulInteger",
        "DynamicQuantizeLinear",
        "QLinearMatMul",
        "QLinearConv",
        "DequantizeLinear",
        "QuantizeLinear",
    }
)

# Elementwise binary ops that preserve NHWC when inputs are compatible.
_BIN_ELEMENTWISE = frozenset({"Add", "Sub", "Mul", "Div"})
_UNARY_ELEMENTWISE = frozenset({"Abs", "Relu", "Sigmoid", "Erf", "Log", "Floor", "Clip", "Cast"})


def mlx_layout_mode() -> str:
    """Return normalized ``BIBR_MLX_LAYOUT`` setting: ``"auto"``, ``"on"``, or ``"off"``."""
    raw = os.environ.get("BIBR_MLX_LAYOUT", "").strip().lower()
    if not raw:
        raw = os.environ.get("BIBR_MLX", "auto").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return "off"
    if raw in {"1", "true", "yes", "on", "force"}:
        return "on"
    return "auto"


def should_try_mlx_layout(model_path: Path, *, model_name: str = "") -> bool:
    """Whether a CPU-routed layout ONNX session should attempt native MLX on Metal."""
    mode = mlx_layout_mode()
    if mode == "off":
        return False
    if mode == "auto" and not is_apple_silicon():
        return False
    if not mlx_available():
        return False
    lower = (model_name or "").lower()
    if lower and not any(tok in lower for tok in ("layout", "table_tsr", "ae3")):
        return False
    try:
        if not model_path.is_file() or model_path.resolve().stat().st_size < 10_000_000:
            return False
    except OSError:
        return False
    return True


def _mlx_layout_cache_dir(model_path: Path) -> Path:
    from bibr.utils.onnx_providers import _model_content_fingerprint

    override = os.environ.get("BIBR_MLX_CACHE_DIR", "").strip()
    if override:
        root = Path(override) / "layout"
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        base = Path(xdg) if xdg else Path.home() / ".cache"
        root = base / "bibr" / "mlx_layout"
    resolved = model_path.resolve()
    size = resolved.stat().st_size
    fp = _model_content_fingerprint(model_path, resolved, size)
    digest = hashlib.sha256(f"{_CACHE_SCHEMA_VERSION}|{fp}|{size}".encode()).hexdigest()[:24]
    return root / digest


# ---------------------------------------------------------------------------
# Pure-NumPy static constant folder + shape propagator (zero onnx dependency)
# ---------------------------------------------------------------------------


def _broadcast_shape(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    ra, rb = len(a), len(b)
    n = max(ra, rb)
    pa = (1,) * (n - ra) + a
    pb = (1,) * (n - rb) + b
    out: list[int] = []
    for da, db in zip(pa, pb, strict=True):
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise ValueError(f"Incompatible broadcast shapes {a} and {b}")
    return tuple(out)


def _resolve_reshape(
    in_shape: tuple[int, ...], target: list[int], allowzero: int
) -> tuple[int, ...]:
    total = math.prod(in_shape) if in_shape else 1
    out = list(target)
    neg_idx = -1
    for i, d in enumerate(out):
        if d == 0 and not allowzero:
            out[i] = in_shape[i]
        elif d == -1:
            if neg_idx != -1:
                raise ValueError(f"Multiple -1 dims in Reshape target {target}")
            neg_idx = i
    if neg_idx != -1:
        known = math.prod(d for i, d in enumerate(out) if i != neg_idx)
        out[neg_idx] = total // known
    return tuple(out)


def _normalize_slice_spec(
    in_shape: tuple[int, ...],
    starts: list[int],
    ends: list[int],
    axes: list[int] | None,
    steps: list[int] | None,
) -> tuple[list[tuple[int | None, int | None, int]], tuple[int, ...]]:
    ndim = len(in_shape)
    ax_list = list(range(len(starts))) if axes is None else [a % ndim for a in axes]
    st_list = [1] * len(starts) if steps is None else list(steps)
    spec: list[tuple[int | None, int | None, int]] = [(0, d, 1) for d in in_shape]
    out_shape = list(in_shape)
    for ax, s, e, st in zip(ax_list, starts, ends, st_list, strict=True):
        dim = in_shape[ax]
        # Exact ONNX Slice clamping semantics (critical for step < 0 with INT64_MIN end!).
        s_norm = s + dim if s < 0 else s
        e_norm = e + dim if e < 0 else e
        if st > 0:
            s_c = max(0, min(s_norm, dim))
            e_c = max(0, min(e_norm, dim))
            spec[ax] = (s_c, e_c, st)
            out_shape[ax] = len(range(s_c, e_c, st))
        else:
            s_c = max(-1, min(s_norm, dim - 1))
            e_c = max(-1, min(e_norm, dim - 1))
            spec[ax] = (s_c if s_c >= 0 else None, e_c if e_c >= 0 else None, st)
            out_shape[ax] = len(range(s_c, e_c, st))
    return spec, tuple(out_shape)


def _eval_static_np(node: _PbNode, args: list[np.ndarray | None]) -> list[np.ndarray]:
    """Evaluate a static ONNX node in NumPy during constant folding."""
    op = node.op_type
    attrs = node.attrs
    if op == "Identity":
        assert args[0] is not None
        return [args[0]]
    if op == "Add":
        assert args[0] is not None and args[1] is not None
        return [np.add(args[0], args[1])]
    if op == "Sub":
        assert args[0] is not None and args[1] is not None
        return [np.subtract(args[0], args[1])]
    if op == "Mul":
        assert args[0] is not None and args[1] is not None
        return [np.multiply(args[0], args[1])]
    if op == "Div":
        assert args[0] is not None and args[1] is not None
        a, b = args[0], args[1]
        if np.issubdtype(a.dtype, np.integer) and np.issubdtype(b.dtype, np.integer):
            return [np.trunc(a / b).astype(a.dtype)]
        return [np.divide(a, b)]
    if op == "Log":
        assert args[0] is not None
        return [np.log(args[0])]
    if op == "Abs":
        assert args[0] is not None
        return [np.abs(args[0])]
    if op == "ReduceMean":
        assert args[0] is not None
        keepdims = bool(attrs.get("keepdims", 1))
        noop_empty = bool(attrs.get("noop_with_empty_axes", 0))
        axes_rm: tuple[int, ...] | None = None
        if len(args) >= 2 and args[1] is not None:
            axes_rm = tuple(int(x) for x in args[1].reshape(-1).tolist())
        elif "axes" in attrs and attrs["axes"] is not None:
            axes_rm = tuple(int(x) for x in attrs["axes"])
        if axes_rm == ():
            if noop_empty:
                return [args[0]]
            axes_rm = None
        return [np.mean(args[0], axis=axes_rm, keepdims=keepdims)]
    if op == "And":
        assert args[0] is not None and args[1] is not None
        return [np.logical_and(args[0], args[1])]
    if op == "Not":
        assert args[0] is not None
        return [np.logical_not(args[0])]
    if op == "Equal":
        assert args[0] is not None and args[1] is not None
        return [np.equal(args[0], args[1])]
    if op == "Greater":
        assert args[0] is not None and args[1] is not None
        return [np.greater(args[0], args[1])]
    if op == "Less":
        assert args[0] is not None and args[1] is not None
        return [np.less(args[0], args[1])]
    if op == "Where":
        assert args[0] is not None and args[1] is not None and args[2] is not None
        return [np.where(args[0], args[1], args[2])]
    if op == "Cast":
        assert args[0] is not None
        to_dt = _ONNX_DTYPE_MAP[int(attrs["to"])]
        return [args[0].astype(to_dt)]
    if op == "ConstantOfShape":
        assert args[0] is not None
        shape = tuple(int(x) for x in args[0].reshape(-1).tolist())
        val_t = attrs.get("value")
        if isinstance(val_t, np.ndarray) and val_t.size >= 1:
            return [np.full(shape, val_t.reshape(-1)[0], dtype=val_t.dtype)]
        return [np.zeros(shape, dtype=np.float32)]
    if op == "Concat":
        axis = int(attrs.get("axis", 0))
        return [np.concatenate([a for a in args if a is not None], axis=axis)]
    if op == "Expand":
        assert args[0] is not None and args[1] is not None
        target = tuple(int(x) for x in args[1].reshape(-1).tolist())
        out_sh = _broadcast_shape(args[0].shape, target)
        return [np.broadcast_to(args[0], out_sh).copy()]
    if op == "Gather":
        assert args[0] is not None and args[1] is not None
        axis = int(attrs.get("axis", 0))
        return [np.take(args[0], args[1], axis=axis)]
    if op == "Range":
        assert args[0] is not None and args[1] is not None and args[2] is not None
        s = args[0].reshape(-1)[0].item()
        lim = args[1].reshape(-1)[0].item()
        d = args[2].reshape(-1)[0].item()
        return [np.arange(s, lim, d, dtype=args[0].dtype)]
    if op == "ReduceSum":
        assert args[0] is not None
        keepdims = bool(attrs.get("keepdims", 1))
        axes: tuple[int, ...] | None = None
        if len(args) >= 2 and args[1] is not None:
            axes = tuple(int(x) for x in args[1].reshape(-1).tolist())
        elif "axes" in attrs and attrs["axes"] is not None:
            axes = tuple(int(x) for x in attrs["axes"])
        return [np.sum(args[0], axis=axes, keepdims=keepdims)]
    if op == "Reshape":
        assert args[0] is not None and args[1] is not None
        allowzero = int(attrs.get("allowzero", 0))
        target_dims = [int(x) for x in args[1].reshape(-1).tolist()]
        new_sh = _resolve_reshape(args[0].shape, target_dims, allowzero)
        return [args[0].reshape(new_sh)]
    if op == "Slice":
        assert args[0] is not None and args[1] is not None and args[2] is not None
        starts = [int(x) for x in args[1].reshape(-1).tolist()]
        ends = [int(x) for x in args[2].reshape(-1).tolist()]
        axes_l = (
            [int(x) for x in args[3].reshape(-1).tolist()]
            if len(args) >= 4 and args[3] is not None
            else None
        )
        steps_l = (
            [int(x) for x in args[4].reshape(-1).tolist()]
            if len(args) >= 5 and args[4] is not None
            else None
        )
        spec, _ = _normalize_slice_spec(args[0].shape, starts, ends, axes_l, steps_l)
        sl = tuple(slice(s, e, st) for s, e, st in spec)
        return [args[0][sl].copy()]
    if op == "Transpose":
        assert args[0] is not None
        perm = attrs.get("perm")
        return [np.transpose(args[0], perm).copy()]
    if op == "Unsqueeze":
        assert args[0] is not None
        if len(args) >= 2 and args[1] is not None:
            ax_l = [int(x) for x in args[1].reshape(-1).tolist()]
        else:
            ax_l = [int(x) for x in attrs["axes"]]
        out_ndim = args[0].ndim + len(ax_l)
        norm_axes = sorted(ax_i % out_ndim for ax_i in ax_l)
        arr = args[0]
        for ax_i in norm_axes:
            arr = np.expand_dims(arr, axis=ax_i)
        return [arr]
    if op == "Squeeze":
        assert args[0] is not None
        if len(args) >= 2 and args[1] is not None:
            ax_t = tuple(int(x) for x in args[1].reshape(-1).tolist())
            return [np.squeeze(args[0], axis=ax_t)]
        if "axes" in attrs and attrs["axes"] is not None:
            ax_t = tuple(int(x) for x in attrs["axes"])
            return [np.squeeze(args[0], axis=ax_t)]
        return [np.squeeze(args[0])]
    if op == "ScatterND":
        assert args[0] is not None and args[1] is not None and args[2] is not None
        data = args[0].copy()
        indices = args[1]
        updates = args[2]
        k_idx = indices.shape[-1]
        idx_flat = indices.reshape(-1, k_idx)
        upd_flat = updates.reshape(-1, *updates.shape[indices.ndim - 1 :])
        for idx_row, upd_val in zip(idx_flat, upd_flat, strict=True):
            data[tuple(int(i) for i in idx_row)] = upd_val
        return [data]
    if op == "Trilu":
        assert args[0] is not None
        upper = int(attrs.get("upper", 1))
        k_val = int(args[1].reshape(-1)[0]) if len(args) >= 2 and args[1] is not None else 0
        return [np.triu(args[0], k=k_val) if upper else np.tril(args[0], k=k_val)]
    raise ValueError(f"Unsupported static ONNX op during MLX layout folding: {op}")


def _infer_dynamic_node(
    node: _PbNode,
    shapes: dict[str, tuple[int, ...]],
    consts: dict[str, np.ndarray],
) -> tuple[dict[str, Any], list[tuple[int, ...]]]:
    """Lower one dynamic ONNX node into a static-shape IR record + output shapes."""
    op = node.op_type
    attrs = node.attrs
    inps = node.input

    def sh(name: str) -> tuple[int, ...]:
        return shapes[name]

    def c_ints(name: str) -> list[int]:
        return [int(x) for x in consts[name].reshape(-1).tolist()]

    if op in _BIN_ELEMENTWISE or op in {"Greater"}:
        out_sh = _broadcast_shape(sh(inps[0]), sh(inps[1]))
        return {"op": op, "in": [inps[0], inps[1]], "out": node.output}, [out_sh]

    if op in {"Abs", "Relu", "Sigmoid", "Erf", "Log", "Floor", "Identity"}:
        return {"op": op, "in": [inps[0]], "out": node.output}, [sh(inps[0])]

    if op == "Clip":
        ir_attrs: dict[str, Any] = {}
        if len(inps) >= 2 and inps[1]:
            ir_attrs["min"] = float(consts[inps[1]].reshape(-1)[0])
        if len(inps) >= 3 and inps[2]:
            ir_attrs["max"] = float(consts[inps[2]].reshape(-1)[0])
        return {"op": "Clip", "in": [inps[0]], "out": node.output, "a": ir_attrs}, [sh(inps[0])]

    if op == "Cast":
        to_code = int(attrs["to"])
        if to_code not in _ONNX_DTYPE_MAP:
            raise ValueError(f"Unsupported Cast target dtype {to_code}")
        return {"op": "Cast", "in": [inps[0]], "out": node.output, "a": {"to": to_code}}, [
            sh(inps[0])
        ]

    if op == "Where":
        out_sh = _broadcast_shape(_broadcast_shape(sh(inps[0]), sh(inps[1])), sh(inps[2]))
        return {"op": "Where", "in": [inps[0], inps[1], inps[2]], "out": node.output}, [out_sh]

    if op == "Conv":
        x_sh = sh(inps[0])
        w_sh = sh(inps[1])
        strides = list(attrs.get("strides", [1, 1]))
        pads = list(attrs.get("pads", [0, 0, 0, 0]))
        dilations = list(attrs.get("dilations", [1, 1]))
        group = int(attrs.get("group", 1))
        if pads[0] != pads[2] or pads[1] != pads[3]:
            raise ValueError(f"Asymmetric Conv padding {pads} unsupported")
        kh, kw = w_sh[2], w_sh[3]
        out_h = (x_sh[2] + pads[0] + pads[2] - dilations[0] * (kh - 1) - 1) // strides[0] + 1
        out_w = (x_sh[3] + pads[1] + pads[3] - dilations[1] * (kw - 1) - 1) // strides[1] + 1
        conv_in = [inps[0], inps[1]] + ([inps[2]] if len(inps) >= 3 and inps[2] else [])
        return (
            {
                "op": "Conv",
                "in": conv_in,
                "out": node.output,
                "a": {
                    "stride": strides,
                    "pad": [pads[0], pads[1]],
                    "dilation": dilations,
                    "group": group,
                },
            },
            [(x_sh[0], w_sh[0], out_h, out_w)],
        )

    if op == "MatMul":
        a_sh, b_sh = sh(inps[0]), sh(inps[1])
        if len(a_sh) == 1 and len(b_sh) == 1:
            out_sh = ()
        elif len(a_sh) == 1:
            out_sh = b_sh[:-2] + (b_sh[-1],)
        elif len(b_sh) == 1:
            out_sh = a_sh[:-1]
        else:
            batch = _broadcast_shape(a_sh[:-2], b_sh[:-2])
            out_sh = batch + (a_sh[-2], b_sh[-1])
        return {"op": "MatMul", "in": [inps[0], inps[1]], "out": node.output}, [out_sh]

    if op == "Gemm":
        a_sh, b_sh = sh(inps[0]), sh(inps[1])
        trans_a = int(attrs.get("transA", 0))
        trans_b = int(attrs.get("transB", 0))
        m_dim = a_sh[1] if trans_a else a_sh[0]
        n_dim = b_sh[0] if trans_b else b_sh[1]
        gemm_in = [inps[0], inps[1]] + ([inps[2]] if len(inps) >= 3 and inps[2] else [])
        return (
            {
                "op": "Gemm",
                "in": gemm_in,
                "out": node.output,
                "a": {
                    "alpha": float(attrs.get("alpha", 1.0)),
                    "beta": float(attrs.get("beta", 1.0)),
                    "transA": trans_a,
                    "transB": trans_b,
                },
            },
            [(m_dim, n_dim)],
        )

    if op == "LayerNormalization":
        axis = int(attrs.get("axis", -1))
        eps = float(attrs.get("epsilon", 1e-5))
        x_sh = sh(inps[0])
        if axis % len(x_sh) != len(x_sh) - 1:
            raise ValueError(f"LayerNormalization only supports last axis, got {axis}")
        ln_in = [inps[0], inps[1]] + ([inps[2]] if len(inps) >= 3 and inps[2] else [])
        return (
            {"op": "LayerNormalization", "in": ln_in, "out": [node.output[0]], "a": {"eps": eps}},
            [x_sh],
        )

    if op == "Softmax":
        axis = int(attrs.get("axis", -1))
        return {"op": "Softmax", "in": [inps[0]], "out": node.output, "a": {"axis": axis}}, [
            sh(inps[0])
        ]

    if op == "Transpose":
        x_sh = sh(inps[0])
        perm = list(attrs.get("perm") or range(len(x_sh) - 1, -1, -1))
        out_sh = tuple(x_sh[p] for p in perm)
        return {"op": "Transpose", "in": [inps[0]], "out": node.output, "a": {"perm": perm}}, [
            out_sh
        ]

    if op == "Reshape":
        x_sh = sh(inps[0])
        allowzero = int(attrs.get("allowzero", 0))
        target = c_ints(inps[1])
        out_sh = _resolve_reshape(x_sh, target, allowzero)
        return {
            "op": "Reshape",
            "in": [inps[0]],
            "out": node.output,
            "a": {"shape": list(out_sh)},
        }, [out_sh]

    if op == "Flatten":
        x_sh = sh(inps[0])
        axis = int(attrs.get("axis", 1)) % len(x_sh)
        d0 = math.prod(x_sh[:axis]) if axis > 0 else 1
        d1 = math.prod(x_sh[axis:])
        out_sh = (d0, d1)
        return {
            "op": "Reshape",
            "in": [inps[0]],
            "out": node.output,
            "a": {"shape": [d0, d1]},
        }, [out_sh]

    if op == "Unsqueeze":
        x_sh = sh(inps[0])
        ax_l = c_ints(inps[1]) if len(inps) >= 2 and inps[1] else list(attrs["axes"])
        out_ndim = len(x_sh) + len(ax_l)
        norm_ax = sorted(a % out_ndim for a in ax_l)
        out_list = list(x_sh)
        for a in norm_ax:
            out_list.insert(a, 1)
        out_sh = tuple(out_list)
        return {
            "op": "Reshape",
            "in": [inps[0]],
            "out": node.output,
            "a": {"shape": list(out_sh)},
        }, [out_sh]

    if op == "Squeeze":
        x_sh = sh(inps[0])
        if len(inps) >= 2 and inps[1]:
            ax_set = {a % len(x_sh) for a in c_ints(inps[1])}
        elif "axes" in attrs and attrs["axes"] is not None:
            ax_set = {a % len(x_sh) for a in attrs["axes"]}
        else:
            ax_set = {i for i, d in enumerate(x_sh) if d == 1}
        out_sh = tuple(d for i, d in enumerate(x_sh) if i not in ax_set)
        return {
            "op": "Reshape",
            "in": [inps[0]],
            "out": node.output,
            "a": {"shape": list(out_sh)},
        }, [out_sh]

    if op == "Slice":
        x_sh = sh(inps[0])
        starts = c_ints(inps[1])
        ends = c_ints(inps[2])
        axes_l = c_ints(inps[3]) if len(inps) >= 4 and inps[3] else None
        steps_l = c_ints(inps[4]) if len(inps) >= 5 and inps[4] else None
        spec, out_sh = _normalize_slice_spec(x_sh, starts, ends, axes_l, steps_l)
        return {
            "op": "Slice",
            "in": [inps[0]],
            "out": node.output,
            "a": {"spec": [list(t) for t in spec]},
        }, [out_sh]

    if op == "Concat":
        axis = int(attrs.get("axis", 0))
        x_sh0 = sh(inps[0])
        axis = axis % len(x_sh0)
        out_list = list(x_sh0)
        out_list[axis] = sum(sh(i)[axis] for i in inps)
        return {"op": "Concat", "in": list(inps), "out": node.output, "a": {"axis": axis}}, [
            tuple(out_list)
        ]

    if op == "Split":
        x_sh = sh(inps[0])
        axis = int(attrs.get("axis", 0)) % len(x_sh)
        if len(inps) >= 2 and inps[1]:
            splits = c_ints(inps[1])
        elif "split" in attrs and attrs["split"] is not None:
            splits = [int(x) for x in attrs["split"]]
        else:
            n_out = len(node.output)
            q, r = divmod(x_sh[axis], n_out)
            splits = [q + (1 if i < r else 0) for i in range(n_out)]
        out_shapes = []
        for s in splits:
            os_l = list(x_sh)
            os_l[axis] = s
            out_shapes.append(tuple(os_l))
        # Store cumulative split indices for mx.split.
        cum: list[int] = []
        acc = 0
        for s in splits[:-1]:
            acc += s
            cum.append(acc)
        return {
            "op": "Split",
            "in": [inps[0]],
            "out": list(node.output),
            "a": {"axis": axis, "indices": cum},
        }, out_shapes

    if op == "Gather":
        x_sh = sh(inps[0])
        idx_sh = sh(inps[1])
        axis = int(attrs.get("axis", 0)) % len(x_sh)
        out_sh = x_sh[:axis] + idx_sh + x_sh[axis + 1 :]
        return {
            "op": "Gather",
            "in": [inps[0], inps[1]],
            "out": node.output,
            "a": {"axis": axis},
        }, [out_sh]

    if op == "GatherElements":
        idx_sh = sh(inps[1])
        axis = int(attrs.get("axis", 0)) % len(sh(inps[0]))
        return {
            "op": "GatherElements",
            "in": [inps[0], inps[1]],
            "out": node.output,
            "a": {"axis": axis},
        }, [idx_sh]

    if op in {"ReduceMax", "ReduceMin", "ReduceSum", "ReduceMean"}:
        x_sh = sh(inps[0])
        keepdims = bool(attrs.get("keepdims", 1))
        noop_empty = bool(attrs.get("noop_with_empty_axes", 0))
        if len(inps) >= 2 and inps[1]:
            ax_l = [a % len(x_sh) for a in c_ints(inps[1])]
        elif "axes" in attrs and attrs["axes"] is not None:
            ax_l = [a % len(x_sh) for a in attrs["axes"]]
        else:
            ax_l = []
        if not ax_l:
            if noop_empty:
                return {"op": "Identity", "in": [inps[0]], "out": node.output}, [x_sh]
            ax_l = list(range(len(x_sh)))
        ax_set = set(ax_l)
        if keepdims:
            out_sh = tuple(1 if i in ax_set else d for i, d in enumerate(x_sh))
        else:
            out_sh = tuple(d for i, d in enumerate(x_sh) if i not in ax_set)
        return {
            "op": op,
            "in": [inps[0]],
            "out": node.output,
            "a": {"axes": ax_l, "keepdims": keepdims},
        }, [out_sh]

    if op == "ArgMax":
        x_sh = sh(inps[0])
        axis = int(attrs.get("axis", 0)) % len(x_sh)
        keepdims = bool(attrs.get("keepdims", 1))
        if keepdims:
            out_sh = tuple(1 if i == axis else d for i, d in enumerate(x_sh))
        else:
            out_sh = tuple(d for i, d in enumerate(x_sh) if i != axis)
        return {
            "op": "ArgMax",
            "in": [inps[0]],
            "out": node.output,
            "a": {"axis": axis, "keepdims": keepdims},
        }, [out_sh]

    if op == "TopK":
        x_sh = sh(inps[0])
        axis = int(attrs.get("axis", -1)) % len(x_sh)
        largest = bool(attrs.get("largest", 1))
        k_val = int(consts[inps[1]].reshape(-1)[0])
        out_l = list(x_sh)
        out_l[axis] = k_val
        out_sh = tuple(out_l)
        return {
            "op": "TopK",
            "in": [inps[0]],
            "out": list(node.output),
            "a": {"axis": axis, "k": k_val, "largest": largest},
        }, [out_sh, out_sh]

    if op == "Expand":
        x_sh = sh(inps[0])
        target_sh = tuple(c_ints(inps[1]))
        out_sh = _broadcast_shape(x_sh, target_sh)
        return {
            "op": "Expand",
            "in": [inps[0]],
            "out": node.output,
            "a": {"shape": list(out_sh)},
        }, [out_sh]

    if op == "Tile":
        x_sh = sh(inps[0])
        reps = c_ints(inps[1])
        out_sh = tuple(d * r for d, r in zip(x_sh, reps, strict=True))
        return {"op": "Tile", "in": [inps[0]], "out": node.output, "a": {"reps": reps}}, [out_sh]

    if op == "Pad":
        x_sh = sh(inps[0])
        mode = str(attrs.get("mode", "constant"))
        if mode != "constant":
            raise ValueError(f"Unsupported Pad mode {mode!r}")
        pads = c_ints(inps[1])
        ndim = len(x_sh)
        pairs = [[pads[i], pads[i + ndim]] for i in range(ndim)]
        cval = float(consts[inps[2]].reshape(-1)[0]) if len(inps) >= 3 and inps[2] else 0.0
        out_sh = tuple(x_sh[i] + pairs[i][0] + pairs[i][1] for i in range(ndim))
        return {
            "op": "Pad",
            "in": [inps[0]],
            "out": node.output,
            "a": {"pairs": pairs, "value": cval},
        }, [out_sh]

    if op == "MaxPool":
        x_sh = sh(inps[0])
        kh, kw = [int(v) for v in attrs.get("kernel_shape", [2, 2])]
        sh_, sw_ = [int(v) for v in attrs.get("strides", [1, 1])]
        pads = [int(v) for v in attrs.get("pads", [0, 0, 0, 0])]
        ceil_mode = int(attrs.get("ceil_mode", 0))
        if ceil_mode:
            out_h = math.ceil((x_sh[2] + pads[0] + pads[2] - kh) / sh_) + 1
            out_w = math.ceil((x_sh[3] + pads[1] + pads[3] - kw) / sw_) + 1
        else:
            out_h = (x_sh[2] + pads[0] + pads[2] - kh) // sh_ + 1
            out_w = (x_sh[3] + pads[1] + pads[3] - kw) // sw_ + 1
        return {
            "op": "MaxPool",
            "in": [inps[0]],
            "out": [node.output[0]],
            "a": {
                "kernel": [kh, kw],
                "stride": [sh_, sw_],
                "pads": pads,
                "out_hw": [out_h, out_w],
            },
        }, [(x_sh[0], x_sh[1], out_h, out_w)]

    if op == "Resize":
        x_sh = sh(inps[0])
        mode = str(attrs.get("mode", "nearest"))
        ctm = str(attrs.get("coordinate_transformation_mode", "half_pixel"))
        if mode not in {"nearest", "linear"}:
            raise ValueError(f"Unsupported Resize mode {mode!r}")
        if len(inps) >= 4 and inps[3]:
            sizes = c_ints(inps[3])
            out_h, out_w = sizes[2], sizes[3]
            scale_h = out_h / x_sh[2]
            scale_w = out_w / x_sh[3]
        elif len(inps) >= 3 and inps[2]:
            scales = [float(v) for v in consts[inps[2]].reshape(-1).tolist()]
            scale_h, scale_w = scales[2], scales[3]
            out_h = int(math.floor(x_sh[2] * scale_h))
            out_w = int(math.floor(x_sh[3] * scale_w))
        else:
            raise ValueError("Resize requires scales or sizes")
        ir_op = "ResizeNearest" if mode == "nearest" else "ResizeLinear"
        return {
            "op": ir_op,
            "in": [inps[0]],
            "out": node.output,
            "a": {
                "in_hw": [x_sh[2], x_sh[3]],
                "out_hw": [out_h, out_w],
                "scale_hw": [scale_h, scale_w],
                "ctm": ctm,
            },
        }, [(x_sh[0], x_sh[1], out_h, out_w)]

    if op == "GridSample":
        x_sh = sh(inps[0])
        g_sh = sh(inps[1])
        align = int(attrs.get("align_corners", 0))
        mode = str(attrs.get("mode", "bilinear"))
        pad_mode = str(attrs.get("padding_mode", "zeros"))
        if mode != "bilinear" or pad_mode != "zeros" or align != 0:
            raise ValueError(f"Unsupported GridSample ({mode}, {pad_mode}, align={align})")
        return {
            "op": "GridSample",
            "in": [inps[0], inps[1]],
            "out": node.output,
            "a": {"in_hw": [x_sh[2], x_sh[3]], "out_hw": [g_sh[1], g_sh[2]]},
        }, [(x_sh[0], x_sh[1], g_sh[1], g_sh[2])]

    raise ValueError(f"Unsupported dynamic ONNX op in MLX layout compiler: {op}")


def _lower_nhwc(
    ir_nodes: list[dict[str, Any]],
    shapes: dict[str, tuple[int, ...]],
    const_pool: dict[str, np.ndarray],
    graph_outputs: list[str],
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Propagate NHWC tensor layout through 4D CNN/FPN ops to minimize transposes.

    - All ``Conv`` weights are pre-transposed once from ``[O, I, kH, kW]`` to
      ``[O, kH, kW, I]`` for ``mx.conv2d``.
    - 4D activations stay in NHWC across ``Conv``, ``Relu``, ``Sigmoid``, ``Clip``,
      elementwise ops, ``Pad``, ``MaxPool``, ``ResizeNearest``, and ``Concat(axis=1)``.
    - Boundary ``NchwToNhwc`` / ``NhwcToNchw`` ops are inserted only where needed
      and memoized per tensor name so a tensor is never converted twice.
    """
    is_nhwc: dict[str, bool] = {}
    conv_to_nhwc: dict[str, str] = {}
    conv_to_nchw: dict[str, str] = {}
    new_nodes: list[dict[str, Any]] = []
    live_consts: dict[str, np.ndarray] = dict(const_pool)
    nhwc_const_map: dict[str, str] = {}

    def need_nhwc(name: str) -> str:
        if name in live_consts:
            arr = live_consts[name]
            if arr.ndim == 4:
                key = nhwc_const_map.get(name)
                if key is None:
                    key = f"{name}__nhwc"
                    live_consts[key] = np.ascontiguousarray(arr.transpose(0, 2, 3, 1))
                    nhwc_const_map[name] = key
                return key
            return name
        if is_nhwc.get(name, False):
            return name
        if name in conv_to_nhwc:
            return conv_to_nhwc[name]
        dst = f"{name}__to_nhwc"
        new_nodes.append(
            {"op": "Transpose", "in": [name], "out": [dst], "a": {"perm": [0, 2, 3, 1]}}
        )
        conv_to_nhwc[name] = dst
        is_nhwc[dst] = True
        return dst

    def need_nchw(name: str) -> str:
        if name in live_consts or not is_nhwc.get(name, False):
            return name
        if name in conv_to_nchw:
            return conv_to_nchw[name]
        dst = f"{name}__to_nchw"
        new_nodes.append(
            {"op": "Transpose", "in": [name], "out": [dst], "a": {"perm": [0, 3, 1, 2]}}
        )
        conv_to_nchw[name] = dst
        is_nhwc[dst] = False
        return dst

    for node in ir_nodes:
        op = node["op"]
        inps = node["in"]
        outs = node["out"]
        a = dict(node.get("a") or {})

        if op == "Conv":
            x_nhwc = need_nhwc(inps[0])
            w_name = inps[1]
            w_ohwi_name = f"{w_name}__ohwi"
            if w_ohwi_name not in live_consts:
                live_consts[w_ohwi_name] = np.ascontiguousarray(
                    live_consts[w_name].transpose(0, 2, 3, 1)
                )
            new_in = [x_nhwc, w_ohwi_name] + inps[2:]
            new_nodes.append({"op": "ConvNhwc", "in": new_in, "out": outs, "a": a})
            is_nhwc[outs[0]] = True
            continue

        if op in _UNARY_ELEMENTWISE:
            src = inps[0]
            new_nodes.append({"op": op, "in": [src], "out": outs, "a": a})
            is_nhwc[outs[0]] = is_nhwc.get(src, False)
            continue

        if op in _BIN_ELEMENTWISE:
            s0, s1 = inps[0], inps[1]
            n0, n1 = is_nhwc.get(s0, False), is_nhwc.get(s1, False)
            sh0, sh1 = shapes[s0], shapes[s1]
            # Stay NHWC when at least one dynamic input is NHWC and both sides are 4D or scalar.
            can_nhwc = (n0 or n1) and (len(sh0) in (0, 4)) and (len(sh1) in (0, 4))
            if can_nhwc:
                new_nodes.append({"op": op, "in": [need_nhwc(s0), need_nhwc(s1)], "out": outs})
                is_nhwc[outs[0]] = True
            else:
                new_nodes.append({"op": op, "in": [need_nchw(s0), need_nchw(s1)], "out": outs})
                is_nhwc[outs[0]] = False
            continue

        if op == "Pad" and is_nhwc.get(inps[0], False) and len(shapes[inps[0]]) == 4:
            p = a["pairs"]
            a["pairs"] = [p[0], p[2], p[3], p[1]]
            new_nodes.append({"op": "Pad", "in": [inps[0]], "out": outs, "a": a})
            is_nhwc[outs[0]] = True
            continue

        if op == "MaxPool" and len(shapes[inps[0]]) == 4:
            x_nhwc = need_nhwc(inps[0])
            new_nodes.append({"op": "MaxPoolNhwc", "in": [x_nhwc], "out": outs, "a": a})
            is_nhwc[outs[0]] = True
            continue

        if op in {"ResizeNearest", "ResizeLinear"} and len(shapes[inps[0]]) == 4:
            x_nhwc = need_nhwc(inps[0])
            new_nodes.append({"op": f"{op}Nhwc", "in": [x_nhwc], "out": outs, "a": a})
            is_nhwc[outs[0]] = True
            continue

        if (
            op == "Concat"
            and len(shapes[inps[0]]) == 4
            and any(is_nhwc.get(i, False) for i in inps)
        ):
            ax = a["axis"]
            ax_map = {0: 0, 1: 3, 2: 1, 3: 2}
            a["axis"] = ax_map[ax]
            new_nodes.append(
                {"op": "Concat", "in": [need_nhwc(i) for i in inps], "out": outs, "a": a}
            )
            is_nhwc[outs[0]] = True
            continue

        if op == "GridSample":
            # GridSample gathers directly in NHWC for zero intermediate NCHW transpose!
            x_nhwc = need_nhwc(inps[0])
            g_nchw = need_nchw(inps[1])
            new_nodes.append(
                {"op": "GridSampleNhwcIn", "in": [x_nhwc, g_nchw], "out": outs, "a": a}
            )
            is_nhwc[outs[0]] = False
            continue

        # Default: convert any NHWC inputs back to NCHW.
        new_in = [need_nchw(i) for i in inps]
        entry: dict[str, Any] = {"op": op, "in": new_in, "out": outs}
        if a:
            entry["a"] = a
        new_nodes.append(entry)
        for o in outs:
            is_nhwc[o] = False

    # Ensure graph outputs are NCHW.
    final_outputs = [need_nchw(o) for o in graph_outputs]
    if final_outputs != graph_outputs:
        for orig, mapped in zip(graph_outputs, final_outputs, strict=True):
            if orig != mapped:
                new_nodes.append({"op": "Identity", "in": [mapped], "out": [orig]})

    # Fuse ConvNhwc -> channelwise Mul(scale) -> channelwise Add(bias) into ConvNhwc.
    use_counts: dict[str, int] = {}
    for node in new_nodes:
        for inp in node["in"]:
            use_counts[inp] = use_counts.get(inp, 0) + 1
    for o in graph_outputs:
        use_counts[o] = use_counts.get(o, 0) + 1

    fused_nodes: list[dict[str, Any]] = []
    i_n = 0
    while i_n < len(new_nodes):
        cur = new_nodes[i_n]
        if cur["op"] == "ConvNhwc" and i_n + 1 < len(new_nodes):
            c_out = cur["out"][0]
            w_name = cur["in"][1]
            w_arr = live_consts[w_name]
            out_c = w_arr.shape[0]
            b_arr = (
                live_consts[cur["in"][2]].reshape(out_c).astype(np.float32)
                if len(cur["in"]) == 3
                else None
            )

            # Check for single-consumer channelwise Mul right after ConvNhwc.
            nxt = new_nodes[i_n + 1]
            if nxt["op"] == "Mul" and use_counts.get(c_out, 0) == 1 and c_out in nxt["in"]:
                other = nxt["in"][1] if nxt["in"][0] == c_out else nxt["in"][0]
                s_arr = live_consts.get(other)
                if (
                    s_arr is not None
                    and s_arr.size == out_c
                    and s_arr.shape in ((out_c,), (1, 1, 1, out_c))
                ):
                    scale = s_arr.reshape(out_c).astype(np.float32)
                    w_new = (w_arr.astype(np.float32) * scale.reshape(out_c, 1, 1, 1)).astype(
                        np.float32
                    )
                    b_new = (
                        (b_arr * scale) if b_arr is not None else np.zeros(out_c, dtype=np.float32)
                    )
                    cur_out_name = nxt["out"][0]
                    step = 2

                    # Also check for single-consumer channelwise Add right after Mul.
                    if i_n + 2 < len(new_nodes):
                        nxt2 = new_nodes[i_n + 2]
                        if (
                            nxt2["op"] == "Add"
                            and use_counts.get(cur_out_name, 0) == 1
                            and cur_out_name in nxt2["in"]
                        ):
                            other2 = (
                                nxt2["in"][1] if nxt2["in"][0] == cur_out_name else nxt2["in"][0]
                            )
                            t_arr = live_consts.get(other2)
                            if (
                                t_arr is not None
                                and t_arr.size == out_c
                                and t_arr.shape in ((out_c,), (1, 1, 1, out_c))
                            ):
                                b_new = b_new + t_arr.reshape(out_c).astype(np.float32)
                                cur_out_name = nxt2["out"][0]
                                step = 3

                    w_fused_key = f"{w_name}__f{i_n}"
                    b_fused_key = f"{w_name}__fb{i_n}"
                    live_consts[w_fused_key] = np.ascontiguousarray(w_new)
                    live_consts[b_fused_key] = np.ascontiguousarray(b_new)
                    fused_nodes.append(
                        {
                            "op": "ConvNhwc",
                            "in": [cur["in"][0], w_fused_key, b_fused_key],
                            "out": [cur_out_name],
                            "a": cur["a"],
                        }
                    )
                    i_n += step
                    continue
        fused_nodes.append(cur)
        i_n += 1
    new_nodes = fused_nodes

    # Fuse parallel RepVGG blocks: ConvNhwc(3x3, pad=[1,1]) + ConvNhwc(1x1, pad=[0,0]) -> Add.
    # Weights here are already in OHWI [O, kH, kW, I] layout.
    prod_idx = {o: idx for idx, node in enumerate(new_nodes) for o in node["out"] if o}
    cons_cnt: dict[str, int] = {}
    for node in new_nodes:
        for inp in node["in"]:
            cons_cnt[inp] = cons_cnt.get(inp, 0) + 1
    for o in graph_outputs:
        cons_cnt[o] = cons_cnt.get(o, 0) + 1

    removed_rep: set[int] = set()
    rep_count = 0
    for idx_add, node in enumerate(new_nodes):
        if node["op"] != "Add" or len(node["in"]) != 2:
            continue
        in0, in1 = node["in"]
        p0, p1 = prod_idx.get(in0), prod_idx.get(in1)
        if p0 is None or p1 is None or p0 == p1:
            continue
        if cons_cnt.get(in0, 0) != 1 or cons_cnt.get(in1, 0) != 1:
            continue
        c0, c1 = new_nodes[p0], new_nodes[p1]
        if c0["op"] != "ConvNhwc" or c1["op"] != "ConvNhwc" or c0["in"][0] != c1["in"][0]:
            continue
        w0 = live_consts.get(c0["in"][1])
        w1 = live_consts.get(c1["in"][1])
        if w0 is None or w1 is None or w0.ndim != 4 or w1.ndim != 4:
            continue
        if w0.shape[1:3] == (3, 3) and w1.shape[1:3] == (1, 1):
            c3, w3_arr, i1x, c1x, w1_arr = c0, w0, p1, c1, w1
        elif w1.shape[1:3] == (3, 3) and w0.shape[1:3] == (1, 1):
            c3, w3_arr, i1x, c1x, w1_arr = c1, w1, p0, c0, w0
        else:
            continue
        if (w3_arr.shape[0], w3_arr.shape[3]) != (w1_arr.shape[0], w1_arr.shape[3]):
            continue
        a3, a1 = c3["a"], c1x["a"]
        if (
            a3["group"] != a1["group"]
            or a3["stride"] != a1["stride"]
            or a3["dilation"] != [1, 1]
            or a3["pad"] != [1, 1]
            or a1["pad"] != [0, 0]
        ):
            continue
        wf = w3_arr.astype(np.float64).copy()
        wf[:, 1:2, 1:2, :] += w1_arr.astype(np.float64)
        w_key = f"{c3['in'][1]}__repvgg_{rep_count}"
        live_consts[w_key] = np.ascontiguousarray(wf.astype(np.float32))
        b3 = live_consts[c3["in"][2]].astype(np.float64) if len(c3["in"]) == 3 else None
        b1 = live_consts[c1x["in"][2]].astype(np.float64) if len(c1x["in"]) == 3 else None
        new_in = [c3["in"][0], w_key]
        if b3 is not None or b1 is not None:
            b_sum = (b3 if b3 is not None else 0.0) + (b1 if b1 is not None else 0.0)
            b_key = f"{c3['in'][1]}__repvgg_b_{rep_count}"
            live_consts[b_key] = np.ascontiguousarray(np.asarray(b_sum, dtype=np.float32))
            new_in.append(b_key)
        c3["in"] = new_in
        c3["out"] = list(node["out"])
        removed_rep.add(i1x)
        removed_rep.add(idx_add)
        rep_count += 1
    if removed_rep:
        new_nodes = [n for idx, n in enumerate(new_nodes) if idx not in removed_rep]

    # Keep only constants actually referenced by lowered IR nodes.
    referenced: set[str] = set()
    for node in new_nodes:
        referenced.update(node["in"])
    pruned_consts = {k: v for k, v in live_consts.items() if k in referenced}
    return new_nodes, pruned_consts


def _extract_layout_bundle(
    onnx_path: Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray]] | None:
    """Compile a PP-DocLayout ONNX graph into ``(ir_spec, tensors)``, or ``None``."""
    try:
        parsed = _read_onnx_minimal(onnx_path, parse_attrs=True)
    except (OSError, ValueError, UnicodeDecodeError):
        logger.debug("Could not parse layout ONNX graph for MLX: %s", onnx_path, exc_info=True)
        return None
    if parsed is None:
        return None

    nodes, inits, consts, inputs_meta, outputs_meta = parsed

    if any(n.op_type in _QUANTIZED_OPS for n in nodes):
        return None
    if len(inputs_meta) != 1 or inputs_meta[0]["name"] not in ("pixel_values", "images"):
        return None
    in_name = str(inputs_meta[0]["name"])

    # Prune unused PP-DocLayoutV4 warp_params (deform_head: 144 ops, 2.42 MB)
    # when all four detection outputs are present, and unused AE3-TL outputs
    # (query_embeddings, encoder_indices) when logits + boxes are present.
    _v4_req = {"logits", "pred_boxes", "relative_order_logits", "successor_order_logits"}
    _ae3_req = {"logits", "boxes"}
    _meta_names = {m["name"] for m in outputs_meta}
    if "warp_params" in _meta_names and _v4_req.issubset(_meta_names):
        outputs_meta = [m for m in outputs_meta if m["name"] != "warp_params"]
    elif _ae3_req.issubset(_meta_names) and ({"query_embeddings", "encoder_indices"} & _meta_names):
        outputs_meta = [
            m for m in outputs_meta if m["name"] not in ("query_embeddings", "encoder_indices")
        ]

    # Hoist PP-DocLayoutV4 enc_bbox_head after TopK(300) GatherElements_1
    # (13,125 -> 300 tokens, 43.75x fewer FLOPs, bit-exact).
    _idx_by_name = {n.name: i for i, n in enumerate(nodes)}
    _prod_pb = {o: n for n in nodes for o in n.output if o}
    _cons_pb: dict[str, list[_PbNode]] = {}
    for _nd in nodes:
        for _inp in _nd.input:
            if _inp:
                _cons_pb.setdefault(_inp, []).append(_nd)
    _out_set_pb = {m["name"] for m in outputs_meta}

    def _trace_topk_pb(tensor_name: str) -> str | None:
        _p = _prod_pb.get(tensor_name)
        if _p is None or _p.op_type != "Tile" or not _p.input:
            return None
        _p = _prod_pb.get(_p.input[0])
        if _p is None or _p.op_type != "Expand" or not _p.input:
            return None
        _p = _prod_pb.get(_p.input[0])
        if _p is None or _p.op_type != "Unsqueeze" or not _p.input:
            return None
        return _p.input[0] or None

    _l0 = (
        nodes[_idx_by_name["/inner/model/enc_bbox_head/layers.0/MatMul"]]
        if "/inner/model/enc_bbox_head/layers.0/MatMul" in _idx_by_name
        else None
    )
    _l2_add = (
        nodes[_idx_by_name["/inner/model/enc_bbox_head/layers.2/Add"]]
        if "/inner/model/enc_bbox_head/layers.2/Add" in _idx_by_name
        else None
    )
    _add39 = (
        nodes[_idx_by_name["/inner/model/Add_39"]]
        if "/inner/model/Add_39" in _idx_by_name
        else None
    )
    _ge_box = (
        nodes[_idx_by_name["/inner/model/GatherElements"]]
        if "/inner/model/GatherElements" in _idx_by_name
        else None
    )
    _ge_feat = (
        nodes[_idx_by_name["/inner/model/GatherElements_1"]]
        if "/inner/model/GatherElements_1" in _idx_by_name
        else None
    )
    _enc_ln_out = "/inner/model/enc_output/enc_output.1/LayerNormalization_output_0"
    _topk_box = (
        _trace_topk_pb(_ge_box.input[1])
        if (_ge_box is not None and len(_ge_box.input) >= 2)
        else None
    )
    _topk_feat = (
        _trace_topk_pb(_ge_feat.input[1])
        if (_ge_feat is not None and len(_ge_feat.input) >= 2)
        else None
    )
    _can_hoist = (
        _l0 is not None
        and _l2_add is not None
        and _add39 is not None
        and _ge_box is not None
        and _ge_feat is not None
        and _l0.input
        and _ge_feat.input
        and _l0.input[0] == _enc_ln_out
        and _ge_feat.input[0] == _enc_ln_out
        and _ge_box.input
        and _add39.output
        and _ge_box.input[0] == _add39.output[0]
        and int(_ge_box.attrs.get("axis", 0)) == 1
        and int(_ge_feat.attrs.get("axis", 0)) == 1
        and _topk_box is not None
        and _topk_box == _topk_feat
        and _l2_add.output
        and len(_add39.input) == 2
        and _l2_add.output[0] in _add39.input
        and _add39.output[0] not in _out_set_pb
        and not any(
            out_t in _out_set_pb
            or any(
                "/enc_bbox_head/" not in cons_n.name and cons_n is not _add39
                for cons_n in _cons_pb.get(out_t, ())
            )
            for bn in nodes
            if "/enc_bbox_head/" in bn.name
            for out_t in bn.output
            if out_t
        )
    )
    if _can_hoist:
        assert _l0 is not None and _l2_add is not None and _add39 is not None
        assert _ge_box is not None and _ge_feat is not None and _topk_box is not None
        _anchor_t = _add39.input[1] if _add39.input[0] == _l2_add.output[0] else _add39.input[0]
        # Verify anchor has leading dim 1 and non-ge_box consumers of Add_39 only feed ge_box.
        _anchor_ok = _anchor_t == "/inner/model/Where_51_output_0" or (
            _anchor_t in inits and inits[_anchor_t].ndim == 3 and inits[_anchor_t].shape[0] == 1
        )
        _aux_ok = True
        _vis: set[int] = set()
        _stk = [c for c in _cons_pb.get(_add39.output[0], ()) if c is not _ge_box]
        while _stk and _aux_ok:
            _cur = _stk.pop()
            if id(_cur) in _vis:
                continue
            _vis.add(id(_cur))
            for _o in _cur.output:
                if not _o:
                    continue
                if _o in _out_set_pb:
                    _aux_ok = False
                    break
                for _nxt in _cons_pb.get(_o, ()):
                    if _nxt is not _ge_box:
                        _stk.append(_nxt)
        if _anchor_ok and _aux_ok:
            nodes = list(nodes)
            inits = dict(inits)
            _z0 = "/inner/model/enc_bbox_head/anchor_batch0_idx"
            inits[_z0] = np.array(0, dtype=np.int64)
            _a2d = "/inner/model/enc_bbox_head/anchors_2d"
            _g_anch = "/inner/model/enc_bbox_head/gathered_anchors_300"
            nodes[_idx_by_name[_l0.name]] = _PbNode(
                _l0.name,
                _l0.op_type,
                [_ge_feat.output[0], *_l0.input[1:]],
                list(_l0.output),
                _l0.attrs,
            )
            _orig_ge_out = _ge_box.output[0]
            nodes[_idx_by_name[_ge_box.name]] = _PbNode(
                _ge_box.name,
                "Gather",
                [_anchor_t, _z0],
                [_a2d],
                {"axis": 0},
            )
            nodes.append(
                _PbNode(
                    "/inner/model/enc_bbox_head/GatherAnchors",
                    "Gather",
                    [_a2d, _topk_box],
                    [_g_anch],
                    {"axis": 0},
                )
            )
            nodes[_idx_by_name[_add39.name]] = _PbNode(
                _add39.name,
                _add39.op_type,
                [_l2_add.output[0] if x == _l2_add.output[0] else _g_anch for x in _add39.input],
                [_orig_ge_out],
                _add39.attrs,
            )
            # Prune dead nodes (e.g. Shape_102 -> Tile) before Kahn topological sort.
            _prod_after = {o: idx for idx, nd in enumerate(nodes) for o in nd.output if o}
            _live_idx: set[int] = set()
            _live_stk = [m["name"] for m in outputs_meta]
            while _live_stk:
                _t = _live_stk.pop()
                _p_idx = _prod_after.get(_t)
                if _p_idx is None or _p_idx in _live_idx:
                    continue
                _live_idx.add(_p_idx)
                _live_stk.extend(inp for inp in nodes[_p_idx].input if inp)
            nodes = [nd for idx, nd in enumerate(nodes) if idx in _live_idx]

            # Stable O(V + E log V) Kahn topological sort so GatherElements_1 precedes enc_bbox_head.
            _known = {in_name, *inits.keys(), *consts.keys()}
            _n_nodes = len(nodes)
            _cons: dict[str, list[int]] = {}
            _in_deg = [0] * _n_nodes
            for _idx, _nd in enumerate(nodes):
                _unmet: set[str] = set()
                for _t in _nd.input:
                    if _t and _t not in _known and _t not in _unmet:
                        _unmet.add(_t)
                        _cons.setdefault(_t, []).append(_idx)
                        _in_deg[_idx] += 1
            _ready = [_idx for _idx in range(_n_nodes) if _in_deg[_idx] == 0]
            heapq.heapify(_ready)
            _ordered: list[_PbNode] = []
            while _ready:
                _idx = heapq.heappop(_ready)
                _nd = nodes[_idx]
                _ordered.append(_nd)
                for _o in _nd.output:
                    if not _o or _o in _known:
                        continue
                    _known.add(_o)
                    for _c in _cons.get(_o, ()):
                        _in_deg[_c] -= 1
                        if _in_deg[_c] == 0:
                            heapq.heappush(_ready, _c)
            if len(_ordered) != _n_nodes:
                logger.warning("MLX layout enc_bbox_head hoist produced cyclic graph; aborting")
                return None
            nodes = _ordered

    in_dims = inputs_meta[0]["shape"]
    if (
        len(in_dims) != 4
        or not isinstance(in_dims[1], int)
        or not isinstance(in_dims[2], int)
        or not isinstance(in_dims[3], int)
    ):
        return None
    static_in_shape = (1, int(in_dims[1]), int(in_dims[2]), int(in_dims[3]))

    # Seed constant pool + shapes.
    const_vals: dict[str, np.ndarray] = {}
    shapes: dict[str, tuple[int, ...]] = {in_name: static_in_shape}
    for k, v in inits.items():
        const_vals[k] = v
        shapes[k] = tuple(v.shape)
    for k, v in consts.items():
        const_vals[k] = v
        shapes[k] = tuple(v.shape)

    ir_nodes: list[dict[str, Any]] = []
    try:
        for node in nodes:
            if node.op_type == "Constant":
                continue
            if node.op_type == "Shape":
                src = node.input[0]
                if src not in shapes:
                    return None
                arr = np.asarray(shapes[src], dtype=np.int64)
                out_name = node.output[0]
                const_vals[out_name] = arr
                shapes[out_name] = arr.shape
                continue

            # If every non-empty input is a static constant, fold in NumPy!
            non_empty = [i for i in node.input if i]
            if all(i in const_vals for i in non_empty):
                args = [const_vals[i] if i else None for i in node.input]
                outs = _eval_static_np(node, args)
                for o_name, o_val in zip(node.output, outs, strict=True):
                    if o_name:
                        const_vals[o_name] = o_val
                        shapes[o_name] = tuple(o_val.shape)
                continue

            ir_rec, out_shapes = _infer_dynamic_node(node, shapes, const_vals)
            for o_name, o_sh in zip(ir_rec["out"], out_shapes, strict=True):
                if o_name:
                    shapes[o_name] = o_sh
            ir_nodes.append(ir_rec)
    except Exception:  # noqa: BLE001 — fail closed so ORT handles unsupported graphs
        logger.debug("MLX layout static compilation failed for %s", onnx_path, exc_info=True)
        return None

    out_names = [m["name"] for m in outputs_meta]
    lowered_nodes, live_consts = _lower_nhwc(ir_nodes, shapes, const_vals, out_names)

    # Dead-code eliminate nodes whose outputs never reach any graph output.
    needed: set[str] = set(out_names)
    kept_rev: list[dict[str, Any]] = []
    for node in reversed(lowered_nodes):
        if any(o in needed for o in node["out"]):
            kept_rev.append(node)
            needed.update(node["in"])
    final_nodes = list(reversed(kept_rev))

    # Re-prune constants + map tensor names to short safe safetensors keys.
    ref_consts: set[str] = set()
    for node in final_nodes:
        ref_consts.update(node["in"])
    ref_consts.update(out_names)

    # Compute last-use step for every intermediate tensor so runtime frees buffers promptly.
    last_use: dict[str, int] = {}
    for idx, node in enumerate(final_nodes):
        for inp in node["in"]:
            if inp not in live_consts and inp != in_name:
                last_use[inp] = idx
    for o in out_names:
        last_use[o] = len(final_nodes)

    free_after: list[list[str]] = [[] for _ in final_nodes]
    for name, idx in last_use.items():
        if idx < len(final_nodes):
            free_after[idx].append(name)

    # Split tiny scalar/1D integer constants into JSON vs weight tensors into safetensors.
    tensors: dict[str, np.ndarray] = {}
    key_map: dict[str, str] = {}
    for idx, k in enumerate(sorted(ref_consts & live_consts.keys())):
        arr = live_consts[k]
        sk = f"c{idx}"
        key_map[k] = sk
        # safetensors supports float32/int32/int64/bool/uint8/int8/float16 cleanly;
        # upcast float64 constants to float32 (Metal GPU has no float64).
        if arr.dtype == np.float64:
            arr = arr.astype(np.float32)
        # Preserve 0D scalar rank (np.ascontiguousarray promotes 0D -> 1D!).
        tensors[sk] = arr.copy() if arr.ndim == 0 else np.ascontiguousarray(arr)

    # Rewrite constant names inside IR nodes to their safetensors keys.
    for node in final_nodes:
        node["in"] = [key_map.get(i, i) for i in node["in"]]

    # Populate concrete compiler-inferred trailing dimensions in outputs_meta
    # (preserving symbolic batch axis 0) so downstream validators like
    # TableRecognizer._load never see symbolic or empty output shapes.
    resolved_outputs_meta: list[dict[str, Any]] = []
    for meta in outputs_meta:
        oname = meta["name"]
        inferred = shapes.get(oname)
        if inferred is not None and len(inferred) >= 1:
            orig_sh = meta.get("shape") or []
            lead = orig_sh[0] if (orig_sh and isinstance(orig_sh[0], str)) else "batch"
            resolved_sh: list[int | str] = [lead, *(int(d) for d in inferred[1:])]
            resolved_outputs_meta.append({**meta, "shape": resolved_sh})
        else:
            resolved_outputs_meta.append(meta)

    spec: dict[str, Any] = {
        "schema_version": _CACHE_SCHEMA_VERSION,
        "input_name": in_name,
        "input_shape": list(static_in_shape),
        "outputs": resolved_outputs_meta,
        "inputs": inputs_meta,
        "const_outputs": {o: key_map[o] for o in out_names if o in key_map},
        "nodes": final_nodes,
        "free_after": free_after,
    }
    return spec, tensors


def _load_or_build_layout_cache(onnx_path: Path) -> tuple[dict[str, Any], Path] | None:
    """Return ``(spec, safetensors_path)``, compiling and caching atomically on miss."""
    import mlx.core as mx

    cache_dir = _mlx_layout_cache_dir(onnx_path)
    spec_path = cache_dir / "ir.json"
    weights_path = cache_dir / "weights.safetensors"

    if spec_path.is_file() and weights_path.is_file():
        try:
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            if isinstance(spec, dict) and spec.get("schema_version") == _CACHE_SCHEMA_VERSION:
                return spec, weights_path
        except (OSError, ValueError):
            logger.debug("Corrupt MLX layout cache at %s; rebuilding", cache_dir)

    extracted = _extract_layout_bundle(onnx_path)
    if extracted is None:
        return None
    spec, np_tensors = extracted

    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = cache_dir.parent / f".{cache_dir.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_weights = tmp_dir / "weights.safetensors"
        tmp_spec = tmp_dir / "ir.json"
        mx.save_safetensors(str(tmp_weights), {k: mx.array(v) for k, v in np_tensors.items()})
        tmp_spec.write_text(json.dumps(spec, separators=(",", ":")), encoding="utf-8")
        try:
            os.replace(tmp_dir, cache_dir)
        except OSError:
            if spec_path.is_file() and weights_path.is_file():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            else:
                cache_dir.mkdir(parents=True, exist_ok=True)
                os.replace(tmp_weights, weights_path)
                os.replace(tmp_spec, spec_path)
                shutil.rmtree(tmp_dir, ignore_errors=True)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return spec, weights_path


# ---------------------------------------------------------------------------
# MLX IR Interpreter + mx.compile Runtime
# ---------------------------------------------------------------------------


def _mlx_cast_dtype(mx: Any, code: int) -> Any:
    mapping = {
        1: mx.float32,
        2: mx.uint8,
        3: mx.int8,
        6: mx.int32,
        7: mx.int64,
        9: mx.bool_,
        10: mx.float16,
        11: mx.float32,  # Metal has no float64
    }
    return mapping[code]


@functools.lru_cache(maxsize=1)
def _grid_sample_kernel(mx: Any) -> Any:
    """Fuse the decoder's four corner gathers and bilinear interpolation on Metal."""
    return mx.fast.metal_kernel(
        name="bibr_bilinear_zero",
        input_names=["x", "grid"],
        output_names=["out"],
        source="""
        // Preserve the eager path's float32 rounding at every multiply and add.
        _Pragma("clang fp contract(off)")
        _Pragma("clang fp reassociate(off)")
        uint i = thread_position_in_grid.x;
        uint c = i % C;
        uint p = i / C;
        uint base = (p / P) * H * W * C;
        float ix = ((grid[p*2] + 1.0f)*W - 1.0f) * 0.5f;
        float iy = ((grid[p*2+1] + 1.0f)*H - 1.0f) * 0.5f;
        int x0 = int(floor(ix));
        int y0 = int(floor(iy));
        float dx = ix - floor(ix);
        float dy = iy - floor(iy);
        float sum = 0.0f;
        for (int r = 0; r <= 1; ++r) {
            int sy = y0 + r;
            for (int k = 0; k <= 1; ++k) {
                int sx = x0 + k;
                if (sy >= 0 && sy < H && sx >= 0 && sx < W) {
                    float w = (r ? dy : 1.0f-dy) * (k ? dx : 1.0f-dx);
                    sum += x[base + (sy*W + sx)*C + c] * w;
                }
            }
        }
        out[i] = sum;
        """,
    )


def _mlx_grid_sample_nhwc_in(
    mx: Any, x_nhwc: Any, grid: Any, in_hw: list[int], out_hw: list[int]
) -> Any:
    """Exact ONNX bilinear ``GridSample`` (``align_corners=0, padding_mode='zeros'``).

    Takes ``x_nhwc`` of shape ``(N, H, W, C)`` and ``grid`` of shape
    ``(N, H_out, W_out, 2)``, returning NCHW ``(N, C, H_out, W_out)``.
    """
    n = x_nhwc.shape[0]
    h, w = in_hw[0], in_hw[1]
    oh, ow = out_hw[0], out_hw[1]
    c = x_nhwc.shape[3]

    if (
        hasattr(getattr(mx, "fast", None), "metal_kernel")
        and mx.default_device() == mx.gpu
        and x_nhwc.dtype == grid.dtype == mx.float32
        and x_nhwc.shape == (n, h, w, c)
        and grid.shape == (n, oh, ow, 2)
    ):
        kernel = _grid_sample_kernel(mx)
        out = kernel(
            inputs=[x_nhwc, grid],
            template=[("C", c), ("H", h), ("W", w), ("P", oh * ow)],
            grid=(n * oh * ow * c, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n, oh, ow, c)],
            output_dtypes=[mx.float32],
        )[0]
        return out.transpose(0, 3, 1, 2)

    gx = grid[..., 0]  # (N, oh, ow)
    gy = grid[..., 1]

    ix = ((gx + 1.0) * w - 1.0) * 0.5
    iy = ((gy + 1.0) * h - 1.0) * 0.5

    x0_f = mx.floor(ix)
    y0_f = mx.floor(iy)
    x0 = x0_f.astype(mx.int32)
    y0 = y0_f.astype(mx.int32)
    x1 = x0 + 1
    y1 = y0 + 1

    wx1 = ix - x0_f
    wx0 = 1.0 - wx1
    wy1 = iy - y0_f
    wy0 = 1.0 - wy1

    vx0 = (x0 >= 0) & (x0 < w)
    vx1 = (x1 >= 0) & (x1 < w)
    vy0 = (y0 >= 0) & (y0 < h)
    vy1 = (y1 >= 0) & (y1 < h)

    cx0 = mx.clip(x0, 0, w - 1)
    cx1 = mx.clip(x1, 0, w - 1)
    cy0 = mx.clip(y0, 0, h - 1)
    cy1 = mx.clip(y1, 0, h - 1)

    # Flatten (N, H*W, C) and gather 4 corners via batch offset + flat spatial index.
    x_flat = x_nhwc.reshape(n * h * w, c)
    b_off = (mx.arange(n, dtype=mx.int32) * (h * w))[:, None, None]

    i00 = (b_off + cy0 * w + cx0).reshape(-1)
    i01 = (b_off + cy0 * w + cx1).reshape(-1)
    i10 = (b_off + cy1 * w + cx0).reshape(-1)
    i11 = (b_off + cy1 * w + cx1).reshape(-1)

    w00 = (wy0 * wx0 * (vy0 & vx0).astype(mx.float32)).reshape(-1, 1)
    w01 = (wy0 * wx1 * (vy0 & vx1).astype(mx.float32)).reshape(-1, 1)
    w10 = (wy1 * wx0 * (vy1 & vx0).astype(mx.float32)).reshape(-1, 1)
    w11 = (wy1 * wx1 * (vy1 & vx1).astype(mx.float32)).reshape(-1, 1)

    out = x_flat[i00] * w00 + x_flat[i01] * w01 + x_flat[i10] * w10 + x_flat[i11] * w11
    return out.reshape(n, oh, ow, c).transpose(0, 3, 1, 2)


def _mlx_maxpool_nhwc(mx: Any, x: Any, a: dict[str, Any]) -> Any:
    kh, kw = a["kernel"]
    sh_, sw_ = a["stride"]
    pads = a["pads"]
    oh, ow = a["out_hw"]
    h, w = x.shape[1], x.shape[2]
    pad_top, pad_left, pad_bottom, pad_right = pads[0], pads[1], pads[2], pads[3]
    req_h = (oh - 1) * sh_ + kh
    req_w = (ow - 1) * sw_ + kw
    extra_b = max(0, req_h - (h + pad_top + pad_bottom))
    extra_r = max(0, req_w - (w + pad_left + pad_right))
    if pad_top or pad_left or pad_bottom or pad_right or extra_b or extra_r:
        x = mx.pad(
            x,
            [(0, 0), (pad_top, pad_bottom + extra_b), (pad_left, pad_right + extra_r), (0, 0)],
            constant_values=-float("inf"),
        )
    acc = None
    for dy in range(kh):
        y_end = dy + oh * sh_
        for dx in range(kw):
            x_end = dx + ow * sw_
            sl = x[:, dy:y_end:sh_, dx:x_end:sw_, :]
            acc = sl if acc is None else mx.maximum(acc, sl)
    return acc


def _mlx_resize_nearest_nhwc(mx: Any, x: Any, a: dict[str, Any]) -> Any:
    ih, iw = a["in_hw"]
    oh, ow = a["out_hw"]
    sh_, sw_ = a["scale_hw"]
    if oh == ih * 2 and ow == iw * 2:
        return mx.repeat(mx.repeat(x, 2, axis=1), 2, axis=2)
    idx_h = mx.clip(mx.floor(mx.arange(oh, dtype=mx.float32) / sh_).astype(mx.int32), 0, ih - 1)
    idx_w = mx.clip(mx.floor(mx.arange(ow, dtype=mx.float32) / sw_).astype(mx.int32), 0, iw - 1)
    return mx.take(mx.take(x, idx_h, axis=1), idx_w, axis=2)


def _mlx_resize_linear_nhwc(mx: Any, x: Any, a: dict[str, Any]) -> Any:
    ih, iw = a["in_hw"]
    oh, ow = a["out_hw"]
    sh_, sw_ = a["scale_hw"]
    ctm = a.get("ctm", "half_pixel")

    def _axis_coords(in_n: int, out_n: int, scale: float) -> tuple[Any, Any, Any, Any]:
        dst = mx.arange(out_n, dtype=mx.float32)
        if ctm == "align_corners":
            src = dst * ((in_n - 1.0) / max(1.0, out_n - 1.0)) if out_n > 1 else mx.zeros_like(dst)
        elif ctm == "asymmetric":
            src = dst / scale
        else:  # half_pixel / pytorch_half_pixel
            src = (
                (dst + 0.5) / scale - 0.5
                if (ctm == "half_pixel" or out_n > 1)
                else mx.zeros_like(dst)
            )
        src = mx.clip(src, 0.0, float(in_n - 1))
        i0_f = mx.floor(src)
        i0 = i0_f.astype(mx.int32)
        i1 = mx.minimum(i0 + 1, in_n - 1)
        w1 = src - i0_f
        w0 = 1.0 - w1
        return i0, i1, w0, w1

    y0, y1, wy0, wy1 = _axis_coords(ih, oh, sh_)
    x0, x1, wx0, wx1 = _axis_coords(iw, ow, sw_)
    # Separable bilinear resize: y pass then x pass in NHWC.
    y_interp = (
        mx.take(x, y0, axis=1) * wy0[None, :, None, None]
        + mx.take(x, y1, axis=1) * wy1[None, :, None, None]
    )
    return (
        mx.take(y_interp, x0, axis=2) * wx0[None, None, :, None]
        + mx.take(y_interp, x1, axis=2) * wx1[None, None, :, None]
    )


class MlxLayoutSession:
    """ORT ``InferenceSession``-compatible Metal GPU runner for PP-DocLayout & AE3-TL models."""

    _optimal_requests = 1
    _input_name: str = "pixel_values"

    def __init__(self, spec: dict[str, Any], weights_path: Path, model_name: str = "") -> None:
        import mlx.core as mx

        _configure_mlx_cache_limit(mx)
        self._mx = mx
        self._spec = spec
        self._input_name = str(spec.get("input_name", "pixel_values"))
        self._model_name = model_name
        self._closed = False

        loaded = mx.load(str(weights_path))
        if not isinstance(loaded, dict):
            raise RuntimeError(f"Expected safetensors mapping at {weights_path}")
        self._consts: dict[str, Any] = dict(loaded)
        if self._consts:
            mx.eval(*self._consts.values())

        self._nodes: list[dict[str, Any]] = spec["nodes"]
        self._free_after: list[list[str]] = spec["free_after"]
        self._const_outputs: dict[str, str] = spec.get("const_outputs") or {}
        self._out_names: list[str] = [m["name"] for m in spec["outputs"]]
        self._inputs = [
            _NodeArg(name=m["name"], shape=list(m["shape"]), type=m["type"]) for m in spec["inputs"]
        ]
        self._outputs = [
            _NodeArg(name=m["name"], shape=list(m["shape"]), type=m["type"])
            for m in spec["outputs"]
        ]

        # Eager MLX with immediate dead-tensor eviction (free_after) measured 18%
        # faster and -41 MB lower peak RAM than mx.compile on Apple M2; keep
        # mx.compile opt-in via BIBR_MLX_LAYOUT_COMPILE=1.
        self._compiled_fn: Any = None
        use_compile = os.environ.get("BIBR_MLX_LAYOUT_COMPILE", "0").strip().lower() in {
            "1",
            "true",
            "on",
        }
        if use_compile and hasattr(mx, "compile"):
            try:
                self._compiled_fn = mx.compile(self._exec_single)
            except Exception:  # noqa: BLE001
                self._compiled_fn = None

    def get_inputs(self) -> list[_NodeArg]:
        return list(self._inputs)

    def get_outputs(self) -> list[_NodeArg]:
        return list(self._outputs)

    def get_providers(self) -> list[str]:
        return ["MLXExecutionProvider"]

    def get_provider_options(self) -> dict[str, dict[str, str]]:
        return {"MLXExecutionProvider": {"device_type": "gpu", "dtype": "float32"}}

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._consts = {}
        self._compiled_fn = None
        with contextlib.suppress(Exception):
            if hasattr(self._mx, "clear_cache"):
                self._mx.clear_cache()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def _exec_single(self, pixel_values: Any) -> tuple[Any, ...]:
        mx = self._mx
        env: dict[str, Any] = dict(self._consts)
        env[self._input_name] = pixel_values

        for idx, node in enumerate(self._nodes):
            op = node["op"]
            inps = node["in"]
            outs = node["out"]
            a: dict[str, Any] = node.get("a") or {}

            if op == "ConvNhwc":
                x = env[inps[0]]
                w = env[inps[1]]
                y = mx.conv2d(
                    x,
                    w,
                    stride=tuple(a["stride"]),
                    padding=tuple(a["pad"]),
                    dilation=tuple(a["dilation"]),
                    groups=a["group"],
                )
                if len(inps) == 3:
                    y = y + env[inps[2]]
                env[outs[0]] = y
            elif op == "Add":
                env[outs[0]] = env[inps[0]] + env[inps[1]]
            elif op == "Sub":
                env[outs[0]] = env[inps[0]] - env[inps[1]]
            elif op == "Mul":
                env[outs[0]] = env[inps[0]] * env[inps[1]]
            elif op == "Div":
                env[outs[0]] = env[inps[0]] / env[inps[1]]
            elif op == "Relu":
                env[outs[0]] = mx.maximum(env[inps[0]], 0.0)
            elif op == "Abs":
                env[outs[0]] = mx.abs(env[inps[0]])
            elif op == "Sigmoid":
                env[outs[0]] = mx.sigmoid(env[inps[0]])
            elif op == "MatMul":
                env[outs[0]] = env[inps[0]] @ env[inps[1]]
            elif op == "Gemm":
                a_t = env[inps[0]]
                b_t = env[inps[1]]
                if a.get("transA"):
                    a_t = a_t.T
                if a.get("transB"):
                    b_t = b_t.T
                y = a_t @ b_t
                alpha = float(a.get("alpha", 1.0))
                if alpha != 1.0:
                    y = y * alpha
                if len(inps) == 3:
                    c_t = env[inps[2]]
                    beta = float(a.get("beta", 1.0))
                    if beta != 1.0:
                        c_t = c_t * beta
                    y = y + c_t
                env[outs[0]] = y
            elif op == "Reshape":
                env[outs[0]] = env[inps[0]].reshape(a["shape"])
            elif op == "Transpose":
                env[outs[0]] = env[inps[0]].transpose(*a["perm"])
            elif op == "Slice":
                sl = tuple(slice(s, e, st) for s, e, st in a["spec"])
                env[outs[0]] = env[inps[0]][sl]
            elif op == "Concat":
                env[outs[0]] = mx.concatenate([env[i] for i in inps], axis=a["axis"])
            elif op == "LayerNormalization":
                x = env[inps[0]]
                w = env[inps[1]]
                b = env[inps[2]] if len(inps) == 3 else None
                env[outs[0]] = mx.fast.layer_norm(x, w, b, a["eps"])
            elif op == "Softmax":
                env[outs[0]] = mx.softmax(env[inps[0]], axis=a["axis"])
            elif op == "Clip":
                x = env[inps[0]]
                env[outs[0]] = mx.clip(x, a.get("min"), a.get("max"))
            elif op == "Gather":
                # Keep scalar indices on device too. The Python int overload
                # fails for negative indices on MLX 0.32.4 and forces a sync.
                idx_arr = env[inps[1]].astype(mx.int32)
                env[outs[0]] = mx.take(env[inps[0]], idx_arr, axis=a["axis"])
            elif op == "GatherElements":
                env[outs[0]] = mx.take_along_axis(
                    env[inps[0]], env[inps[1]].astype(mx.int32), axis=a["axis"]
                )
            elif op == "GridSampleNhwcIn":
                env[outs[0]] = _mlx_grid_sample_nhwc_in(
                    mx, env[inps[0]], env[inps[1]], a["in_hw"], a["out_hw"]
                )
            elif op == "MaxPoolNhwc":
                env[outs[0]] = _mlx_maxpool_nhwc(mx, env[inps[0]], a)
            elif op == "ResizeNearestNhwc":
                env[outs[0]] = _mlx_resize_nearest_nhwc(mx, env[inps[0]], a)
            elif op == "ResizeLinearNhwc":
                env[outs[0]] = _mlx_resize_linear_nhwc(mx, env[inps[0]], a)
            elif op == "Pad":
                env[outs[0]] = mx.pad(env[inps[0]], a["pairs"], constant_values=a["value"])
            elif op == "ReduceMax":
                env[outs[0]] = mx.max(env[inps[0]], axis=tuple(a["axes"]), keepdims=a["keepdims"])
            elif op == "ReduceMin":
                env[outs[0]] = mx.min(env[inps[0]], axis=tuple(a["axes"]), keepdims=a["keepdims"])
            elif op == "ReduceSum":
                env[outs[0]] = mx.sum(env[inps[0]], axis=tuple(a["axes"]), keepdims=a["keepdims"])
            elif op == "ReduceMean":
                env[outs[0]] = mx.mean(env[inps[0]], axis=tuple(a["axes"]), keepdims=a["keepdims"])
            elif op == "Log":
                env[outs[0]] = mx.log(env[inps[0]])
            elif op == "Erf":
                env[outs[0]] = mx.erf(env[inps[0]])
            elif op == "Floor":
                env[outs[0]] = mx.floor(env[inps[0]])
            elif op == "Cast":
                env[outs[0]] = env[inps[0]].astype(_mlx_cast_dtype(mx, a["to"]))
            elif op == "Expand":
                env[outs[0]] = mx.broadcast_to(env[inps[0]], a["shape"])
            elif op == "Tile":
                env[outs[0]] = mx.tile(env[inps[0]], a["reps"])
            elif op == "Split":
                parts = mx.split(env[inps[0]], a["indices"], axis=a["axis"])
                for o_name, part in zip(outs, parts, strict=True):
                    if o_name:
                        env[o_name] = part
            elif op == "ArgMax":
                env[outs[0]] = mx.argmax(
                    env[inps[0]], axis=a["axis"], keepdims=a["keepdims"]
                ).astype(mx.int64)
            elif op == "TopK":
                x = env[inps[0]]
                ax = a["axis"]
                k = a["k"]
                key = -x if a["largest"] else x
                # argpartition + sort top-k is O(N + k log k) vs O(N log N).
                part = mx.argpartition(key, kth=k - 1, axis=ax)
                sl_topk: list[slice] = [slice(None)] * x.ndim
                sl_topk[ax] = slice(0, k)
                top_idx = part[tuple(sl_topk)]
                top_key = mx.take_along_axis(key, top_idx, axis=ax)
                order = mx.argsort(top_key, axis=ax)
                sorted_idx = mx.take_along_axis(top_idx, order, axis=ax)
                sorted_vals = mx.take_along_axis(x, sorted_idx, axis=ax)
                if outs[0]:
                    env[outs[0]] = sorted_vals
                if len(outs) > 1 and outs[1]:
                    env[outs[1]] = sorted_idx.astype(mx.int64)
            elif op == "Greater":
                env[outs[0]] = env[inps[0]] > env[inps[1]]
            elif op == "Where":
                env[outs[0]] = mx.where(env[inps[0]], env[inps[1]], env[inps[2]])
            elif op == "Identity":
                env[outs[0]] = env[inps[0]]
            else:
                raise RuntimeError(f"Unexpected IR op {op!r} in MlxLayoutSession")

            for dead in self._free_after[idx]:
                env.pop(dead, None)

        result: list[Any] = []
        for o in self._out_names:
            if o in env:
                result.append(env[o])
            else:
                result.append(self._consts[self._const_outputs[o]])
        return tuple(result)

    def _run_one(self, pv_np: np.ndarray) -> dict[str, np.ndarray]:
        mx = self._mx
        x = mx.array(np.ascontiguousarray(pv_np, dtype=np.float32))
        if self._compiled_fn is not None:
            try:
                outs = self._compiled_fn(x)
            except Exception as exc:  # noqa: BLE001 — fall back to eager MLX
                logger.debug("mx.compile failed for MLX layout (%s); using eager MLX", exc)
                self._compiled_fn = None
                outs = self._exec_single(x)
        else:
            outs = self._exec_single(x)
        mx.eval(*outs)
        return {
            name: np.asarray(arr, dtype=np.float32)
            for name, arr in zip(self._out_names, outs, strict=True)
        }

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, Any],
        run_options: Any = None,
    ) -> list[np.ndarray]:
        del run_options
        if self._closed:
            raise RuntimeError("MlxLayoutSession has been closed")
        pv = np.asarray(input_feed[self._input_name], dtype=np.float32)
        want = list(output_names) if output_names is not None else list(self._out_names)
        missing = [name for name in want if name not in self._out_names]
        if missing:
            raise ValueError(
                f"MlxLayoutSession does not expose output(s) {missing!r} (has {self._out_names!r})"
            )
        if pv.shape[0] == 0:
            raise ValueError(f"MlxLayoutSession received an empty batch for {self._input_name!r}")

        with _MLX_EXEC_LOCK:
            if pv.shape[0] == 1:
                out_map = self._run_one(pv)
            else:
                per_item = [self._run_one(pv[i : i + 1]) for i in range(pv.shape[0])]
                out_map = {
                    name: np.concatenate([item[name] for item in per_item], axis=0) for name in want
                }
        return [out_map[name] for name in want]


def create_mlx_layout_session(
    onnx_path: str | Path,
    *,
    model_name: str = "PP-DocLayout",
) -> MlxLayoutSession | None:
    """Attempt to construct a native MLX Metal float32 session for a layout ONNX graph."""
    path = Path(onnx_path)
    loaded = _load_or_build_layout_cache(path)
    if loaded is None:
        return None
    spec, weights_path = loaded
    session = MlxLayoutSession(spec, weights_path, model_name=model_name)
    logger.info(
        "MLX Metal float32 layout session ready for %s (%d lowered ops, %d tensors)",
        model_name or path.name,
        len(spec["nodes"]),
        len(session._consts),
    )
    return session
