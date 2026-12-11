"""Native Apple Silicon Metal GPU (MLX) runtime for wtpsplit SaT XLM-RoBERTa ONNX models.

On Apple Silicon (macOS arm64), ``sat-6l-sm`` (6-layer XLM-RoBERTa, 224 ONNX nodes,
float16 weights with a 250k x 768 = 384 MB embedding table) accounts for ~25% of
``mode="fast"`` compute time when executed on CPU via ONNX Runtime.

This module reads the pinned ``model_optimized.onnx`` directly via the
zero-dependency ``mmap`` protobuf wire reader in :mod:`bibr.utils.mlx_modernbert`
(no ``onnx`` or ``protobuf`` runtime dependency required), caches atomic
``weights.safetensors`` + ``spec.json`` under ``~/.cache/bibr/mlx_sat/<fp>/``,
and runs the 6-layer encoder natively on Apple Metal via ``mlx``.

The 384 MB embedding table stays in compact ``float16`` inside
``weights.safetensors`` so ``mx.load`` mmaps it and only token rows actually
present in a document page into unified memory.

Controlled via ``BIBR_MLX_SAT``:
- ``"auto"`` (default on macOS arm64 when ``mlx`` is installed)
- ``"1"`` / ``"on"`` / ``"force"`` (enable on any host with ``mlx``)
- ``"0"`` / ``"off"`` (disable)

Precision controlled via ``BIBR_MLX_SAT_DTYPE`` (``"float32"`` or ``"float16"``;
defaults to ``"float32"`` for exact parity unless benchmarked otherwise).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from bibr.utils.mlx_modernbert import (
    _MLX_EXEC_LOCK,
    _configure_mlx_cache_limit,
    _NodeArg,
    _PbNode,
    _read_onnx_minimal,
    is_apple_silicon,
    mlx_available,
)

logger = logging.getLogger(__name__)

_CACHE_SCHEMA_VERSION = "v2"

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

_LAYER_IDX_RE = re.compile(r"roberta\.encoder\.layer\.(\d+)\.")


def mlx_sat_mode() -> str:
    """Return normalized ``BIBR_MLX_SAT`` setting: ``"auto"``, ``"on"``, or ``"off"``."""
    raw = os.environ.get("BIBR_MLX_SAT", "").strip().lower()
    if not raw:
        raw = os.environ.get("BIBR_MLX", "auto").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return "off"
    if raw in {"1", "true", "yes", "on", "force"}:
        return "on"
    return "auto"


def should_try_mlx_sat(model_path: Path) -> bool:
    """Whether a CPU-routed wtpsplit-sat session should attempt native MLX on Metal."""
    mode = mlx_sat_mode()
    if mode == "off":
        return False
    if mode == "auto" and not is_apple_silicon():
        return False
    if not mlx_available():
        return False
    try:
        if not model_path.is_file() or model_path.resolve().stat().st_size < 1_000_000:
            return False
    except OSError:
        return False
    return True


def _mlx_sat_cache_dir(model_path: Path) -> Path:
    from bibr.utils.onnx_providers import _model_content_fingerprint

    override = os.environ.get("BIBR_MLX_CACHE_DIR", "").strip()
    if override:
        root = Path(override) / "sat"
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        base = Path(xdg) if xdg else Path.home() / ".cache"
        root = base / "bibr" / "mlx_sat"
    resolved = model_path.resolve()
    size = resolved.stat().st_size
    fp = _model_content_fingerprint(model_path, resolved, size)
    digest = hashlib.sha256(f"{_CACHE_SCHEMA_VERSION}|{fp}|{size}".encode()).hexdigest()[:24]
    return root / digest


def _find_matmul_weight(
    nodes: list[_PbNode],
    inits: dict[str, np.ndarray],
    path_fragment: str,
) -> np.ndarray | None:
    for n in nodes:
        if n.op_type == "MatMul" and path_fragment in n.name:
            for inp in n.input:
                if inp in inits:
                    return inits[inp]
    return None


def _find_matmul_weight_by_output(
    nodes: list[_PbNode],
    inits: dict[str, np.ndarray],
    output_fragment: str,
) -> np.ndarray | None:
    for n in nodes:
        if n.op_type == "MatMul" and any(output_fragment in o for o in n.output):
            for inp in n.input:
                if inp in inits:
                    return inits[inp]
    return None


def _find_ln_epsilon(
    nodes: list[_PbNode],
    weight_name: str,
    default: float = 1e-5,
) -> float:
    for n in nodes:
        if n.op_type in {"LayerNormalization", "SkipLayerNormalization"} and weight_name in n.input:
            eps = n.attrs.get("epsilon")
            if isinstance(eps, (int, float)) and eps > 0:
                return float(eps)
    return default


def _extract_sat_bundle(
    onnx_path: Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray]] | None:
    """Parse a wtpsplit SaT XLM-RoBERTa ``.onnx`` file into ``(spec, tensors)``, or ``None``.

    Fails closed (returns ``None``) if the graph is corrupt, quantized, uses LoRA
    or unsupported ops, or lacks any required XLM-RoBERTa encoder / classifier tensor.
    """
    try:
        parsed = _read_onnx_minimal(onnx_path, parse_attrs=True)
    except (OSError, ValueError, UnicodeDecodeError):
        logger.debug("Could not parse SaT ONNX graph for MLX: %s", onnx_path, exc_info=True)
        return None
    if parsed is None:
        return None

    nodes, inits, consts, inputs_meta, outputs_meta = parsed

    if any(n.op_type in _QUANTIZED_OPS for n in nodes):
        return None

    input_names = [m["name"] for m in inputs_meta]
    if "input_ids" not in input_names or "attention_mask" not in input_names:
        return None
    if len(input_names) != 2 or len(outputs_meta) != 1:
        return None

    # Reject graphs with LoRA adapters or custom unmerged branches.
    if any("lora" in k.lower() for k in inits):
        return None

    word_emb = inits.get("roberta.embeddings.word_embeddings.weight")
    pos_emb = inits.get("roberta.embeddings.position_embeddings.weight")
    tt_emb = inits.get("roberta.embeddings.token_type_embeddings.weight")
    emb_ln_w = inits.get("roberta.embeddings.LayerNorm.weight")
    emb_ln_b = inits.get("roberta.embeddings.LayerNorm.bias")
    if (
        word_emb is None
        or pos_emb is None
        or tt_emb is None
        or emb_ln_w is None
        or emb_ln_b is None
    ):
        return None
    if word_emb.ndim != 2 or pos_emb.ndim != 2 or tt_emb.ndim != 2:
        return None

    vocab_size, hidden_size = int(word_emb.shape[0]), int(word_emb.shape[1])
    max_position_embeddings = int(pos_emb.shape[0])
    if int(pos_emb.shape[1]) != hidden_size or int(tt_emb.shape[1]) != hidden_size:
        return None
    if emb_ln_w.shape != (hidden_size,) or emb_ln_b.shape != (hidden_size,):
        return None

    # Confirm token_type_ids source (if sliced from a constant buffer) is all zeros so
    # adding token_type_embeddings[0] is mathematically exact.
    for n in nodes:
        if n.op_type == "Slice" and n.input and n.input[0] in consts:
            arr = consts[n.input[0]]
            if (
                arr.ndim == 2
                and arr.shape[0] == 1
                and arr.shape[1] == max_position_embeddings
                and np.any(arr != 0)
            ):
                return None

    # Read pad_token_id from Equal(input_ids, const) in embeddings.
    pad_token_id = 1
    found_pad = False
    for n in nodes:
        if n.op_type == "Equal" and "input_ids" in n.input:
            for inp in n.input:
                if inp != "input_ids" and inp in consts and consts[inp].size == 1:
                    pad_token_id = int(consts[inp].reshape(-1)[0])
                    found_pad = True
                    break
            if found_pad:
                break

    # Detect attention mask fill value from Mul(Sub(1, mask), fill_val).
    mask_fill = -65504.0 if word_emb.dtype == np.float16 else -1e9
    for n in nodes:
        if n.op_type == "Mul" and any("Mul_1" in o for o in n.output):
            for inp in n.input:
                if inp in consts and consts[inp].size == 1:
                    val = float(consts[inp].reshape(-1)[0])
                    if val < -100.0:
                        mask_fill = val
                        break

    # Discover contiguous layer indices 0..L-1.
    layer_indices: set[int] = set()
    for name in inits:
        m = _LAYER_IDX_RE.match(name)
        if m:
            layer_indices.add(int(m.group(1)))
    if not layer_indices:
        return None
    num_layers = max(layer_indices) + 1
    if layer_indices != set(range(num_layers)):
        return None

    # Determine head_dim / num_heads from layer 0 Div constant (sqrt(head_dim)) or Reshape shape.
    head_dim: int | None = None
    for n in nodes:
        if n.op_type == "Div" and "layer.0/attention/self" in (n.output[0] if n.output else ""):
            for inp in n.input:
                if inp in consts and consts[inp].size == 1:
                    sqrt_hd = float(consts[inp].reshape(-1)[0])
                    if sqrt_hd > 0:
                        cand = round(sqrt_hd * sqrt_hd)
                        if cand > 0 and hidden_size % cand == 0:
                            head_dim = cand
                            break
    if head_dim is None:
        for n in nodes:
            if n.op_type == "Reshape" and "layer.0/attention/self" in (
                n.output[0] if n.output else ""
            ):
                for inp in n.input:
                    if inp in consts and consts[inp].shape == (4,):
                        vals = [int(v) for v in consts[inp].tolist()]
                        if vals[2] > 0 and vals[3] > 0 and vals[2] * vals[3] == hidden_size:
                            head_dim = vals[3]
                            break
    if head_dim is None or hidden_size % head_dim != 0:
        return None
    num_heads = hidden_size // head_dim

    # Detect activation kind (BiasGelu uses exact erf in ORT CPU; verify via op_type).
    has_bias_gelu = any(n.op_type == "BiasGelu" for n in nodes)
    has_fast_gelu = any(n.op_type == "FastGelu" for n in nodes)
    gelu_approx = "tanh" if has_fast_gelu and not has_bias_gelu else "exact"

    emb_ln_eps = _find_ln_epsilon(nodes, "roberta.embeddings.LayerNorm.weight", default=1e-5)

    tensors: dict[str, np.ndarray] = {
        # Keep word embeddings in native dtype (float16 = 384 MB -> mmap on demand).
        "emb.word": np.ascontiguousarray(word_emb),
        "emb.pos": np.ascontiguousarray(pos_emb),
        "emb.tt0": np.ascontiguousarray(tt_emb[0]),
        "emb.ln_w": np.ascontiguousarray(emb_ln_w),
        "emb.ln_b": np.ascontiguousarray(emb_ln_b),
    }

    layer_specs: list[dict[str, Any]] = []
    intermediate_size: int | None = None

    for i in range(num_layers):
        prefix = f"roberta.encoder.layer.{i}"
        out_prefix = f"/roberta/encoder/layer.{i}"

        wq = _find_matmul_weight_by_output(
            nodes, inits, f"{out_prefix}/attention/self/query/MatMul"
        )
        wk = _find_matmul_weight_by_output(nodes, inits, f"{out_prefix}/attention/self/key/MatMul")
        wv = _find_matmul_weight_by_output(
            nodes, inits, f"{out_prefix}/attention/self/value/MatMul"
        )
        wo = _find_matmul_weight_by_output(
            nodes, inits, f"{out_prefix}/attention/output/dense/MatMul"
        )
        w1 = _find_matmul_weight_by_output(nodes, inits, f"{out_prefix}/intermediate/dense/MatMul")
        w2 = _find_matmul_weight_by_output(nodes, inits, f"{out_prefix}/output/dense/MatMul")

        # Fallback: standard HF ONNX export names weights directly as initializers.
        if wq is None:
            wq = _find_matmul_weight(nodes, inits, f"layer.{i}/attention/self/query/MatMul")
        if wk is None:
            wk = _find_matmul_weight(nodes, inits, f"layer.{i}/attention/self/key/MatMul")
        if wv is None:
            wv = _find_matmul_weight(nodes, inits, f"layer.{i}/attention/self/value/MatMul")
        if wo is None:
            wo = _find_matmul_weight(nodes, inits, f"layer.{i}/attention/output/dense/MatMul")
        if w1 is None:
            w1 = _find_matmul_weight(nodes, inits, f"layer.{i}/intermediate/dense/MatMul")
        if w2 is None:
            w2 = _find_matmul_weight(nodes, inits, f"layer.{i}/output/dense/MatMul")

        bq = inits.get(f"{prefix}.attention.self.query.bias")
        bk = inits.get(f"{prefix}.attention.self.key.bias")
        bv = inits.get(f"{prefix}.attention.self.value.bias")
        bo = inits.get(f"{prefix}.attention.output.dense.bias")
        attn_ln_w = inits.get(f"{prefix}.attention.output.LayerNorm.weight")
        attn_ln_b = inits.get(f"{prefix}.attention.output.LayerNorm.bias")
        b1 = inits.get(f"{prefix}.intermediate.dense.bias")
        b2 = inits.get(f"{prefix}.output.dense.bias")
        ffn_ln_w = inits.get(f"{prefix}.output.LayerNorm.weight")
        ffn_ln_b = inits.get(f"{prefix}.output.LayerNorm.bias")

        required = (
            wq,
            wk,
            wv,
            wo,
            w1,
            w2,
            bq,
            bk,
            bv,
            bo,
            attn_ln_w,
            attn_ln_b,
            b1,
            b2,
            ffn_ln_w,
            ffn_ln_b,
        )
        if any(t is None for t in required):
            return None
        assert (
            wq is not None
            and wk is not None
            and wv is not None
            and wo is not None
            and w1 is not None
            and w2 is not None
            and bq is not None
            and bk is not None
            and bv is not None
            and bo is not None
            and attn_ln_w is not None
            and attn_ln_b is not None
            and b1 is not None
            and b2 is not None
            and ffn_ln_w is not None
            and ffn_ln_b is not None
        )

        if (
            wq.shape != (hidden_size, hidden_size)
            or wk.shape != (hidden_size, hidden_size)
            or wv.shape != (hidden_size, hidden_size)
            or wo.shape != (hidden_size, hidden_size)
        ):
            return None
        if w1.ndim != 2 or w1.shape[0] != hidden_size:
            return None
        inter = int(w1.shape[1])
        if intermediate_size is None:
            intermediate_size = inter
        elif intermediate_size != inter:
            return None
        if w2.shape != (inter, hidden_size):
            return None

        # Fuse Q, K, V projections into one [H, 3*H] GEMM for lower Metal dispatch overhead.
        tensors[f"l{i}.qkv_w"] = np.ascontiguousarray(np.concatenate([wq, wk, wv], axis=1))
        tensors[f"l{i}.qkv_b"] = np.ascontiguousarray(np.concatenate([bq, bk, bv], axis=0))
        tensors[f"l{i}.o_w"] = np.ascontiguousarray(wo)
        tensors[f"l{i}.o_b"] = np.ascontiguousarray(bo)
        tensors[f"l{i}.attn_ln_w"] = np.ascontiguousarray(attn_ln_w)
        tensors[f"l{i}.attn_ln_b"] = np.ascontiguousarray(attn_ln_b)
        tensors[f"l{i}.w1"] = np.ascontiguousarray(w1)
        tensors[f"l{i}.b1"] = np.ascontiguousarray(b1)
        tensors[f"l{i}.w2"] = np.ascontiguousarray(w2)
        tensors[f"l{i}.b2"] = np.ascontiguousarray(b2)
        tensors[f"l{i}.ffn_ln_w"] = np.ascontiguousarray(ffn_ln_w)
        tensors[f"l{i}.ffn_ln_b"] = np.ascontiguousarray(ffn_ln_b)

        layer_specs.append(
            {
                "attn_ln_eps": _find_ln_epsilon(
                    nodes, f"{prefix}.attention.output.LayerNorm.weight", default=1e-5
                ),
                "ffn_ln_eps": _find_ln_epsilon(
                    nodes, f"{prefix}.output.LayerNorm.weight", default=1e-5
                ),
            }
        )

    # Classifier head: MatMul + Add -> logits
    cls_w = _find_matmul_weight_by_output(nodes, inits, "/classifier/MatMul")
    if cls_w is None:
        cls_w = _find_matmul_weight(nodes, inits, "classifier/MatMul")
    cls_b = inits.get("classifier.bias")
    if cls_w is None or cls_b is None:
        return None
    if cls_w.ndim != 2 or cls_w.shape[0] != hidden_size or cls_b.shape != (cls_w.shape[1],):
        return None

    tensors["cls.w"] = np.ascontiguousarray(cls_w)
    tensors["cls.b"] = np.ascontiguousarray(cls_b)

    out_type = outputs_meta[0]["type"]
    out_dtype = "float16" if out_type == "tensor(float16)" else "float32"

    spec: dict[str, Any] = {
        "schema_version": _CACHE_SCHEMA_VERSION,
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "intermediate_size": intermediate_size,
        "num_layers": num_layers,
        "max_position_embeddings": max_position_embeddings,
        "pad_token_id": pad_token_id,
        "mask_fill": mask_fill,
        "emb_ln_eps": emb_ln_eps,
        "gelu_approx": gelu_approx,
        "layers": layer_specs,
        "out_dim": int(cls_w.shape[1]),
        "out_dtype": out_dtype,
        "inputs": inputs_meta,
        "outputs": outputs_meta,
    }
    return spec, tensors


def _load_or_build_sat_cache(onnx_path: Path) -> tuple[dict[str, Any], Path, Path] | None:
    """Return ``(spec, safetensors_path, word_emb_npy_path)``, caching atomically on miss."""
    import mlx.core as mx

    cache_dir = _mlx_sat_cache_dir(onnx_path)
    spec_path = cache_dir / "spec.json"
    weights_path = cache_dir / "weights.safetensors"
    word_emb_path = cache_dir / "word_emb.npy"

    if spec_path.is_file() and weights_path.is_file() and word_emb_path.is_file():
        try:
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            if isinstance(spec, dict) and spec.get("schema_version") == _CACHE_SCHEMA_VERSION:
                return spec, weights_path, word_emb_path
        except (OSError, ValueError):
            logger.debug("Corrupt MLX SaT cache at %s; rebuilding", cache_dir)

    extracted = _extract_sat_bundle(onnx_path)
    if extracted is None:
        return None
    spec, np_tensors = extracted
    word_emb = np_tensors.pop("emb.word")

    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = cache_dir.parent / f".{cache_dir.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_weights = tmp_dir / "weights.safetensors"
        tmp_word_emb = tmp_dir / "word_emb.npy"
        tmp_spec = tmp_dir / "spec.json"
        mx.save_safetensors(str(tmp_weights), {k: mx.array(v) for k, v in np_tensors.items()})
        np.save(str(tmp_word_emb), np.ascontiguousarray(word_emb))
        tmp_spec.write_text(json.dumps(spec, sort_keys=True), encoding="utf-8")
        try:
            os.replace(tmp_dir, cache_dir)
        except OSError:
            if spec_path.is_file() and weights_path.is_file() and word_emb_path.is_file():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            else:
                cache_dir.mkdir(parents=True, exist_ok=True)
                os.replace(tmp_weights, weights_path)
                os.replace(tmp_word_emb, word_emb_path)
                os.replace(tmp_spec, spec_path)
                shutil.rmtree(tmp_dir, ignore_errors=True)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return spec, weights_path, word_emb_path


def _resolve_sat_compute_dtype(mx: Any, *, source_out_dtype: str = "float32") -> tuple[Any, str]:
    raw = os.environ.get("BIBR_MLX_SAT_DTYPE", "auto").strip().lower()
    if raw in {"fp16", "float16", "f16"}:
        return mx.float16, "float16"
    if raw in {"fp32", "float32", "f32"}:
        return mx.float32, "float32"
    # Match native fp16 weights (e.g. sat-6l-sm): 4.36x faster than ORT CPU with
    # 0/3,483 boundary flips (max|dProb|=0.0035) and -565 MB peak RAM on M2.
    if source_out_dtype == "float16":
        return mx.float16, "float16"
    return mx.float32, "float32"


class MlxSatSession:
    """ORT ``InferenceSession``-compatible Metal GPU runner for wtpsplit SaT models."""

    _optimal_requests = 1

    def __init__(
        self,
        spec: dict[str, Any],
        weights_path: Path,
        word_emb_path: Path,
        model_name: str = "",
    ) -> None:
        import mlx.core as mx

        _configure_mlx_cache_limit(mx)
        self._mx = mx
        self._spec = spec
        self._model_name = model_name
        self._closed = False
        self._compute_dtype, self._compute_dtype_name = _resolve_sat_compute_dtype(
            mx, source_out_dtype=str(spec.get("out_dtype", "float32"))
        )

        loaded = mx.load(str(weights_path))
        if not isinstance(loaded, dict):
            raise RuntimeError(f"Expected safetensors mapping at {weights_path}")

        self._hidden = int(spec["hidden_size"])
        self._num_heads = int(spec["num_heads"])
        self._head_dim = int(spec["head_dim"])
        self._num_layers = int(spec["num_layers"])
        self._pad_token_id = int(spec["pad_token_id"])
        self._scale = 1.0 / math.sqrt(self._head_dim)
        self._emb_ln_eps = float(spec["emb_ln_eps"])
        self._gelu_approx = str(spec.get("gelu_approx", "exact"))
        self._out_np_dtype = np.float16 if spec.get("out_dtype") == "float16" else np.float32
        self._mask_fill = (
            float(spec.get("mask_fill", -65504.0))
            if self._compute_dtype_name == "float16"
            else -1e9
        )

        # Keep the 384 MB (250k x 768 float16) word embedding table OS-mmap'd
        # via numpy (zero-copy, thread-safe, no lazy MLX Load primitive bound to
        # the creator thread's CPU stream) so only referenced rows page in.
        self._word_emb_mmap: np.ndarray | None = np.load(str(word_emb_path), mmap_mode="r")
        dt = self._compute_dtype
        self._pos_emb = loaded["emb.pos"].astype(dt)
        self._tt0 = loaded["emb.tt0"].astype(dt)
        self._emb_ln_w = loaded["emb.ln_w"].astype(dt)
        self._emb_ln_b = loaded["emb.ln_b"].astype(dt)

        self._layers: list[dict[str, Any]] = []
        for i, lspec in enumerate(spec["layers"]):
            self._layers.append(
                {
                    "qkv_w": loaded[f"l{i}.qkv_w"].astype(dt),
                    "qkv_b": loaded[f"l{i}.qkv_b"].astype(dt),
                    "o_w": loaded[f"l{i}.o_w"].astype(dt),
                    "o_b": loaded[f"l{i}.o_b"].astype(dt),
                    "attn_ln_w": loaded[f"l{i}.attn_ln_w"].astype(dt),
                    "attn_ln_b": loaded[f"l{i}.attn_ln_b"].astype(dt),
                    "attn_ln_eps": float(lspec["attn_ln_eps"]),
                    "w1": loaded[f"l{i}.w1"].astype(dt),
                    "b1": loaded[f"l{i}.b1"].astype(dt),
                    "w2": loaded[f"l{i}.w2"].astype(dt),
                    "b2": loaded[f"l{i}.b2"].astype(dt),
                    "ffn_ln_w": loaded[f"l{i}.ffn_ln_w"].astype(dt),
                    "ffn_ln_b": loaded[f"l{i}.ffn_ln_b"].astype(dt),
                    "ffn_ln_eps": float(lspec["ffn_ln_eps"]),
                }
            )

        self._cls_w = loaded["cls.w"].astype(dt)
        self._cls_b = loaded["cls.b"].astype(dt)

        # Materialize the small encoder weights once (leave self._word_emb lazy/mmap'd!).
        to_eval = [
            self._pos_emb,
            self._tt0,
            self._emb_ln_w,
            self._emb_ln_b,
            self._cls_w,
            self._cls_b,
        ]
        for layer in self._layers:
            for k, v in layer.items():
                if not k.endswith("_eps"):
                    to_eval.append(v)
        mx.eval(*to_eval)

        self._inputs = [
            _NodeArg(name=m["name"], shape=list(m["shape"]), type=m["type"]) for m in spec["inputs"]
        ]
        self._outputs = [
            _NodeArg(name=m["name"], shape=list(m["shape"]), type=m["type"])
            for m in spec["outputs"]
        ]

    def get_inputs(self) -> list[_NodeArg]:
        return list(self._inputs)

    def get_outputs(self) -> list[_NodeArg]:
        return list(self._outputs)

    def get_providers(self) -> list[str]:
        return ["MLXExecutionProvider"]

    def get_provider_options(self) -> dict[str, dict[str, str]]:
        return {
            "MLXExecutionProvider": {
                "device_type": "gpu",
                "dtype": self._compute_dtype_name,
            }
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._word_emb_mmap = None
        self._pos_emb = None
        self._tt0 = None
        self._emb_ln_w = None
        self._emb_ln_b = None
        self._layers = []
        self._cls_w = None
        self._cls_b = None
        with contextlib.suppress(Exception):
            if hasattr(self._mx, "clear_cache"):
                self._mx.clear_cache()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def _gelu(self, x: Any) -> Any:
        mx = self._mx
        if self._gelu_approx == "tanh":
            return 0.5 * x * (1.0 + mx.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))
        return 0.5 * x * (1.0 + mx.erf(x * (1.0 / math.sqrt(2.0))))

    def _forward(self, input_ids_np: np.ndarray, attention_mask_np: np.ndarray) -> np.ndarray:
        mx = self._mx
        dt = self._compute_dtype

        ids_np = np.ascontiguousarray(input_ids_np, dtype=np.int32)
        bsz, seq_len = int(ids_np.shape[0]), int(ids_np.shape[1])

        # Gather only touched rows from the mmap'd 384 MB table and compute RoBERTa
        # position IDs in NumPy (microseconds, zero Metal CPU-stream cross-thread state).
        assert self._word_emb_mmap is not None
        word_vecs = np.ascontiguousarray(self._word_emb_mmap[ids_np])
        not_pad = (ids_np != self._pad_token_id).astype(np.int32)
        pos_ids_np = np.cumsum(not_pad, axis=1, dtype=np.int32) * not_pad + self._pad_token_id

        pos_ids = mx.array(pos_ids_np)
        x = mx.array(word_vecs).astype(dt) + self._tt0 + self._pos_emb[pos_ids]
        x = mx.fast.layer_norm(x, self._emb_ln_w, self._emb_ln_b, self._emb_ln_eps)

        mask_raw = np.ascontiguousarray(attention_mask_np)
        if np.all(mask_raw > 0.5):
            attn_mask = None
        else:
            m_arr = mx.array(mask_raw.astype(np.float32, copy=False)).astype(dt)
            attn_mask = (1.0 - m_arr[:, None, None, :]) * self._mask_fill

        H = self._hidden
        nh = self._num_heads
        hd = self._head_dim
        scale = self._scale

        for layer in self._layers:
            qkv = x @ layer["qkv_w"] + layer["qkv_b"]
            q = qkv[:, :, :H].reshape(bsz, seq_len, nh, hd).transpose(0, 2, 1, 3)
            k = qkv[:, :, H : 2 * H].reshape(bsz, seq_len, nh, hd).transpose(0, 2, 1, 3)
            v = qkv[:, :, 2 * H :].reshape(bsz, seq_len, nh, hd).transpose(0, 2, 1, 3)

            attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=attn_mask)
            attn_out = attn_out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, H)
            x = mx.fast.layer_norm(
                x + (attn_out @ layer["o_w"] + layer["o_b"]),
                layer["attn_ln_w"],
                layer["attn_ln_b"],
                layer["attn_ln_eps"],
            )

            ffn = self._gelu(x @ layer["w1"] + layer["b1"])
            x = mx.fast.layer_norm(
                x + (ffn @ layer["w2"] + layer["b2"]),
                layer["ffn_ln_w"],
                layer["ffn_ln_b"],
                layer["ffn_ln_eps"],
            )

        logits = x @ self._cls_w + self._cls_b
        mx.eval(logits)
        return np.asarray(logits, dtype=self._out_np_dtype)

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, Any],
        run_options: Any = None,
    ) -> list[np.ndarray]:
        del run_options
        if self._closed:
            raise RuntimeError("MlxSatSession has been closed")
        input_ids = np.asarray(input_feed["input_ids"])
        attention_mask = np.asarray(input_feed["attention_mask"])
        with _MLX_EXEC_LOCK:
            logits = self._forward(input_ids, attention_mask)
        if output_names is None or len(output_names) == 1:
            return [logits]
        return [logits for _ in output_names]


def create_mlx_sat_session(
    onnx_path: str | Path,
    *,
    model_name: str = "wtpsplit-sat",
) -> MlxSatSession | None:
    """Attempt to construct a native MLX Metal session for a wtpsplit SaT ONNX graph.

    Returns ``None`` if the graph is not a supported float XLM-RoBERTa SaT model
    so the caller can fall back to OpenVINO / ONNX Runtime cleanly.
    """
    path = Path(onnx_path)
    loaded = _load_or_build_sat_cache(path)
    if loaded is None:
        return None
    spec, weights_path, word_emb_path = loaded
    session = MlxSatSession(spec, weights_path, word_emb_path, model_name=model_name)
    logger.info(
        "MLX Metal %s session ready for %s (%d layers, hidden=%d, heads=%d)",
        session._compute_dtype_name,
        model_name or path.name,
        spec["num_layers"],
        spec["hidden_size"],
        spec["num_heads"],
    )
    return session
