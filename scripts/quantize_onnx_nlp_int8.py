"""Quantize bibr ONNX NLP/SaT bundles for stock ONNX Runtime CPU (zero extra runtime deps).

Supports three verified quantization modes:

1. ``emb-int8`` — Per-row INT8 quantization of a large float embedding table
   (``Gather`` -> ``Gather_q(int8) + Cast + Gather_s(fp32) + Mul``). Matches
   the exact layout already used by ``ner_parser-v8`` and ``ref_text_seg-v2``,
   and stays 100% compatible with both stock ORT and :mod:`bibr.utils.mlx_modernbert`.
   Measured on ``front_tagger-v2``: 562.6 MB -> 268.7 MB (-294 MB), 100.0% argmax parity.

2. ``dyn-int8`` — Stock ORT per-channel ``QInt8`` dynamic quantization
   (``DynamicQuantizeLinear + MatMulInteger``). Measured on ``ner_parser-v8``:
   268.7 -> 142.9 MB, 1.93x faster, 120/120 exact CRF reference parity.
   Measured on ``sat-6l-sm`` (with ``--quantize-embeddings``): 470.6 -> 238.2 MB,
   2.48x faster.

3. ``nbits-8`` — Stock ORT ``com.microsoft::MatMulNBits`` 8-bit symmetric
   weight-only quantization (``block_size=32``, ``accuracy_level=4`` for AVX-VNNI
   / SDOT kernels while preserving activation precision). Ideal for models whose
   activations have outliers that degrade under per-tensor ``DynamicQuantizeLinear``
   (e.g. ``section_cls-v6``: 638.9 -> 321.8 MB, 1.19x faster, 64/64 exact type +
   top-level; ``sat-6l-sm``: 470.6 -> 243.2 MB, 99/100 exact paragraphs).

Usage::

    python scripts/quantize_onnx_nlp_int8.py \\
        --input /path/to/model.onnx \\
        --output /path/to/model_int8.onnx \\
        --mode emb-int8
"""

from __future__ import annotations

import argparse
import math
import tempfile
from pathlib import Path

import numpy as np


def _upcast_fp16_graph_to_fp32(model) -> None:
    """Convert FP16 tensors/casts/value_infos in-place to FP32 (for FP16 SaT exports)."""
    from onnx import TensorProto, helper, numpy_helper

    if not any(op.domain == "com.microsoft" for op in model.opset_import):
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    for init in model.graph.initializer:
        if init.data_type == TensorProto.FLOAT16:
            arr = numpy_helper.to_array(init).astype(np.float32)
            init.CopyFrom(numpy_helper.from_array(arr, name=init.name))
    for vi in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        if vi.type.tensor_type.elem_type == TensorProto.FLOAT16:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT
    for node in model.graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT16:
                    arr = numpy_helper.to_array(attr.t).astype(np.float32)
                    attr.t.CopyFrom(numpy_helper.from_array(arr, name=attr.t.name))
        elif node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == TensorProto.FLOAT16:
                    attr.i = TensorProto.FLOAT


def quantize_embedding_table_inplace(model, *, min_vocab: int = 100_000) -> bool:
    """Quantize the large float ``[V, H]`` embedding ``Gather`` to per-row INT8 in-place."""
    from onnx import TensorProto, helper, numpy_helper

    inits = {i.name: i for i in model.graph.initializer}
    for node in list(model.graph.node):
        if node.op_type != "Gather" or not node.input or node.input[0] not in inits:
            continue
        arr = numpy_helper.to_array(inits[node.input[0]])
        if arr.ndim != 2 or arr.shape[0] < min_vocab or arr.dtype not in (np.float32, np.float16):
            continue

        w_name, idx_name, out_name = node.input[0], node.input[1], node.output[0]
        orig_dtype = arr.dtype
        w_fp32 = arr.astype(np.float32)
        max_abs = np.max(np.abs(w_fp32), axis=1, keepdims=True)
        scale = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float32)
        q_arr = np.clip(np.rint(w_fp32 / scale), -127, 127).astype(np.int8)

        model.graph.initializer.remove(inits[w_name])
        q_name = f"{w_name}_int8"
        s_name = f"{w_name}_scale"
        model.graph.initializer.append(numpy_helper.from_array(q_arr, name=q_name))
        model.graph.initializer.append(numpy_helper.from_array(scale, name=s_name))

        g_idx = list(model.graph.node).index(node)
        base = node.name or "emb_gather"
        mul_out = out_name if orig_dtype == np.float32 else f"{out_name}_f32"
        replacement = [
            helper.make_node(
                "Gather", [q_name, idx_name], [f"{out_name}_q"], name=f"{base}_q", axis=0
            ),
            helper.make_node(
                "Cast",
                [f"{out_name}_q"],
                [f"{out_name}_qf"],
                name=f"{base}_cast",
                to=TensorProto.FLOAT,
            ),
            helper.make_node(
                "Gather", [s_name, idx_name], [f"{out_name}_s"], name=f"{base}_s", axis=0
            ),
            helper.make_node(
                "Mul", [f"{out_name}_qf", f"{out_name}_s"], [mul_out], name=f"{base}_mul"
            ),
        ]
        if orig_dtype == np.float16:
            replacement.append(
                helper.make_node(
                    "Cast", [mul_out], [out_name], name=f"{base}_f16", to=TensorProto.FLOAT16
                )
            )
        model.graph.node.remove(node)
        for offset, new_node in enumerate(replacement):
            model.graph.node.insert(g_idx + offset, new_node)
        return True
    return False


def pack_matmul_nbits_8bit_sym(
    model,
    *,
    block_size: int = 32,
    accuracy_level: int = 4,
    exclude_substrings: tuple[str, ...] = ("head_", "classifier"),
) -> int:
    """Replace constant-B FP32 ``MatMul`` nodes with 8-bit symmetric ``MatMulNBits``."""
    from onnx import helper, numpy_helper

    if not any(op.domain == "com.microsoft" for op in model.opset_import):
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    inits = {i.name: i for i in model.graph.initializer}
    removed_candidates: set[str] = set()
    new_nodes = []
    converted = 0
    for node in model.graph.node:
        if (
            node.op_type == "MatMul"
            and len(node.input) == 2
            and node.input[1] in inits
            and not any(tok in node.name for tok in exclude_substrings)
        ):
            w = numpy_helper.to_array(inits[node.input[1]])
            if w.ndim == 2 and w.dtype == np.float32 and w.shape[0] >= 128 and w.shape[1] >= 128:
                k_dim, n_dim = int(w.shape[0]), int(w.shape[1])
                wt = w.T  # (N, K)
                n_blocks = math.ceil(k_dim / block_size)
                pad_k = n_blocks * block_size - k_dim
                if pad_k:
                    wt = np.pad(wt, ((0, 0), (0, pad_k)))
                wt_blk = wt.reshape(n_dim, n_blocks, block_size)
                max_abs = np.max(np.abs(wt_blk), axis=-1)
                scales = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float32)
                # Symmetric 8-bit stored as uint8 = q_signed + 128 (implicit zp=128).
                q_arr = (
                    np.clip(np.rint(wt_blk / scales[:, :, None]), -127, 127).astype(np.int32) + 128
                ).astype(np.uint8)
                q_name = f"{node.input[1]}_nb8_q"
                s_name = f"{node.input[1]}_nb8_s"
                model.graph.initializer.append(
                    numpy_helper.from_array(np.ascontiguousarray(q_arr), name=q_name)
                )
                model.graph.initializer.append(
                    numpy_helper.from_array(np.ascontiguousarray(scales.reshape(-1)), name=s_name)
                )
                removed_candidates.add(node.input[1])
                new_nodes.append(
                    helper.make_node(
                        "MatMulNBits",
                        inputs=[node.input[0], q_name, s_name],
                        outputs=list(node.output),
                        name=f"{node.name}_nb8",
                        domain="com.microsoft",
                        K=k_dim,
                        N=n_dim,
                        bits=8,
                        block_size=block_size,
                        accuracy_level=accuracy_level,
                    )
                )
                converted += 1
                continue
        new_nodes.append(node)

    still_used = {inp for n in new_nodes for inp in n.input}
    for name in removed_candidates - still_used:
        model.graph.initializer.remove(inits[name])
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    return converted


def quantize_model(
    src: Path,
    dst: Path,
    *,
    mode: str,
    quantize_embeddings: bool = False,
    upcast_fp16: bool = False,
    block_size: int = 32,
    accuracy_level: int = 4,
    exclude_substrings: tuple[str, ...] = ("head_", "classifier"),
) -> None:
    import onnx
    from onnx import TensorProto
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model = onnx.load(str(src))
    if upcast_fp16:
        _upcast_fp16_graph_to_fp32(model)
    if mode == "emb-int8" or quantize_embeddings:
        did_emb = quantize_embedding_table_inplace(model)
        if mode == "emb-int8" and not did_emb:
            raise RuntimeError(f"No float embedding table (>=100k vocab) found in {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "emb-int8":
        onnx.save(model, str(dst))
    elif mode == "nbits-8":
        converted = pack_matmul_nbits_8bit_sym(
            model,
            block_size=block_size,
            accuracy_level=accuracy_level,
            exclude_substrings=exclude_substrings,
        )
        onnx.save(model, str(dst))
        print(
            f"Packed {converted} MatMul nodes into MatMulNBits(8-bit, bs={block_size}, acc={accuracy_level})."
        )
    elif mode == "dyn-int8":
        excl = [
            n.name for n in model.graph.node if any(tok in n.name for tok in exclude_substrings)
        ]
        with tempfile.TemporaryDirectory() as td:
            tmp_in = Path(td) / "in.onnx"
            onnx.save(model, str(tmp_in))
            quantize_dynamic(
                str(tmp_in),
                str(dst),
                op_types_to_quantize=["MatMul"],
                nodes_to_exclude=excl,
                per_channel=True,
                weight_type=QuantType.QInt8,
                extra_options={"DefaultTensorType": TensorProto.FLOAT},
            )
    else:
        raise ValueError(f"Unknown quantization mode: {mode!r}")

    s0 = src.stat().st_size / 1e6
    s1 = dst.stat().st_size / 1e6
    print(f"Saved {dst}: {s0:.1f} MB -> {s1:.1f} MB ({s1 - s0:+.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input ONNX model path")
    parser.add_argument("--output", type=Path, required=True, help="Output quantized ONNX path")
    parser.add_argument(
        "--mode",
        choices=("emb-int8", "dyn-int8", "nbits-8"),
        required=True,
        help="Quantization strategy",
    )
    parser.add_argument(
        "--quantize-embeddings",
        action="store_true",
        help="Also apply per-row INT8 embedding quantization (for dyn-int8 / nbits-8)",
    )
    parser.add_argument(
        "--upcast-fp16",
        action="store_true",
        help="Convert FP16 graph (e.g. sat-6l-sm) to FP32 before INT8 quantization",
    )
    parser.add_argument(
        "--block-size", type=int, default=32, help="MatMulNBits block size (default 32)"
    )
    parser.add_argument(
        "--accuracy-level",
        type=int,
        default=4,
        help="MatMulNBits accuracy_level (4=INT8 VNNI/SDOT, 1=FP32)",
    )
    args = parser.parse_args()
    quantize_model(
        args.input,
        args.output,
        mode=args.mode,
        quantize_embeddings=args.quantize_embeddings,
        upcast_fp16=args.upcast_fp16,
        block_size=args.block_size,
        accuracy_level=args.accuracy_level,
    )


if __name__ == "__main__":
    main()
