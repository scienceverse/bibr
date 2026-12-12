"""Unit tests for the native Apple Silicon MLX wtpsplit SaT runtime."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from bibr.utils.mlx_sat import (
    _extract_sat_bundle,
    mlx_sat_mode,
    should_try_mlx_sat,
)


def _make_synthetic_sat_onnx(
    path: Path,
    *,
    num_layers: int = 2,
    hidden: int = 16,
    num_heads: int = 2,
    inter: int = 32,
    vocab: int = 64,
    max_pos: int = 32,
    pad_id: int = 1,
    dtype: np.dtype = np.dtype(np.float16),
    add_lora: bool = False,
    nonzero_token_types: bool = False,
    quantized: bool = False,
) -> Path:
    rng = np.random.default_rng(7)
    proto_dt = TensorProto.FLOAT16 if dtype == np.float16 else TensorProto.FLOAT
    head_dim = hidden // num_heads

    inits = [
        numpy_helper.from_array(
            rng.standard_normal((vocab, hidden)).astype(dtype),
            "roberta.embeddings.word_embeddings.weight",
        ),
        numpy_helper.from_array(
            rng.standard_normal((max_pos, hidden)).astype(dtype),
            "roberta.embeddings.position_embeddings.weight",
        ),
        numpy_helper.from_array(
            rng.standard_normal((1, hidden)).astype(dtype),
            "roberta.embeddings.token_type_embeddings.weight",
        ),
        numpy_helper.from_array(
            np.ones((hidden,), dtype=dtype), "roberta.embeddings.LayerNorm.weight"
        ),
        numpy_helper.from_array(
            np.zeros((hidden,), dtype=dtype), "roberta.embeddings.LayerNorm.bias"
        ),
    ]
    if add_lora:
        inits.append(numpy_helper.from_array(np.zeros((hidden, 4), dtype=dtype), "lora_A.weight"))

    tt_buf = (
        np.ones((1, max_pos), dtype=np.int64)
        if nonzero_token_types
        else np.zeros((1, max_pos), dtype=np.int64)
    )
    nodes = [
        helper.make_node("Constant", [], ["tt_buf"], value=numpy_helper.from_array(tt_buf)),
        helper.make_node("Slice", ["tt_buf"], ["tt_slice"]),
        helper.make_node(
            "Constant",
            [],
            ["pad_c"],
            value=numpy_helper.from_array(np.array(pad_id, dtype=np.int64)),
        ),
        helper.make_node("Equal", ["input_ids", "pad_c"], ["eq_pad"]),
        helper.make_node(
            "Constant",
            [],
            ["mask_fill_c"],
            value=numpy_helper.from_array(np.array(-65504.0, dtype=dtype)),
        ),
        helper.make_node("Mul", ["attention_mask", "mask_fill_c"], ["/roberta/Mul_1_output_0"]),
        helper.make_node(
            "LayerNormalization",
            [
                "emb_sum",
                "roberta.embeddings.LayerNorm.weight",
                "roberta.embeddings.LayerNorm.bias",
            ],
            ["emb_out"],
            epsilon=1e-5,
        ),
    ]

    prev = "emb_out"
    for i in range(num_layers):
        p = f"roberta.encoder.layer.{i}"
        op = f"/roberta/encoder/layer.{i}"
        for proj, sh in (
            ("attention/self/query", (hidden, hidden)),
            ("attention/self/key", (hidden, hidden)),
            ("attention/self/value", (hidden, hidden)),
            ("attention/output/dense", (hidden, hidden)),
            ("intermediate/dense", (hidden, inter)),
            ("output/dense", (inter, hidden)),
        ):
            w_name = f"onnx::MatMul_{i}_{proj.replace('/', '_')}"
            b_name = f"{p}.{proj.replace('/', '.')}.bias"
            inits.append(numpy_helper.from_array(rng.standard_normal(sh).astype(dtype), w_name))
            inits.append(numpy_helper.from_array(np.zeros((sh[1],), dtype=dtype), b_name))
            nodes.append(
                helper.make_node(
                    "MatMulInteger"
                    if (quantized and i == 0 and proj.endswith("query"))
                    else "MatMul",
                    [prev, w_name],
                    [f"{op}/{proj}/MatMul_output_0"],
                    name=f"{op}/{proj}/MatMul",
                )
            )
        if i == 0:
            nodes.append(
                helper.make_node(
                    "Constant",
                    [],
                    ["div_c"],
                    value=numpy_helper.from_array(np.array(np.sqrt(head_dim), dtype=dtype)),
                )
            )
            nodes.append(
                helper.make_node(
                    "Div",
                    ["qkt", "div_c"],
                    [f"{op}/attention/self/Div_output_0"],
                )
            )
        for ln_part in ("attention.output.LayerNorm", "output.LayerNorm"):
            inits.append(
                numpy_helper.from_array(np.ones((hidden,), dtype=dtype), f"{p}.{ln_part}.weight")
            )
            inits.append(
                numpy_helper.from_array(np.zeros((hidden,), dtype=dtype), f"{p}.{ln_part}.bias")
            )
            nodes.append(
                helper.make_node(
                    "SkipLayerNormalization",
                    [prev, prev, f"{p}.{ln_part}.weight", f"{p}.{ln_part}.bias"],
                    [f"{op}/{ln_part}_out"],
                    epsilon=1e-5,
                )
            )
        nodes.append(
            helper.make_node(
                "BiasGelu",
                [f"{op}/intermediate/dense/MatMul_output_0", f"{p}.intermediate.dense.bias"],
                [f"{op}/gelu_out"],
            )
        )
        prev = f"{op}/output.LayerNorm_out"

    inits.append(
        numpy_helper.from_array(rng.standard_normal((hidden, 1)).astype(dtype), "onnx::MatMul_cls")
    )
    inits.append(numpy_helper.from_array(np.zeros((1,), dtype=dtype), "classifier.bias"))
    nodes.append(
        helper.make_node(
            "MatMul",
            [prev, "onnx::MatMul_cls"],
            ["/classifier/MatMul_output_0"],
            name="/classifier/MatMul",
        )
    )
    nodes.append(
        helper.make_node("Add", ["classifier.bias", "/classifier/MatMul_output_0"], ["logits"])
    )

    graph = helper.make_graph(
        nodes,
        "synthetic_sat",
        [
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "sequence"]),
            helper.make_tensor_value_info("attention_mask", proto_dt, ["batch", "sequence"]),
        ],
        [helper.make_tensor_value_info("logits", proto_dt, ["batch", "sequence", 1])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, str(path))
    return path


def test_mlx_sat_mode_and_global_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BIBR_MLX_SAT", raising=False)
    monkeypatch.delenv("BIBR_MLX", raising=False)
    assert mlx_sat_mode() == "auto"

    monkeypatch.setenv("BIBR_MLX", "0")
    assert mlx_sat_mode() == "off"

    monkeypatch.setenv("BIBR_MLX_SAT", "1")
    assert mlx_sat_mode() == "on"


def test_should_try_mlx_sat_checks_mode_and_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny = tmp_path / "tiny.onnx"
    tiny.write_bytes(b"1234")
    monkeypatch.setenv("BIBR_MLX_SAT", "1")
    monkeypatch.setattr("bibr.utils.mlx_sat.mlx_available", lambda: True)
    assert not should_try_mlx_sat(tiny)

    big = tmp_path / "big.onnx"
    big.write_bytes(b"\0" * 1_100_000)
    assert should_try_mlx_sat(big)

    monkeypatch.setenv("BIBR_MLX_SAT", "0")
    assert not should_try_mlx_sat(big)


def test_extract_sat_bundle_fuses_qkv_and_reads_spec(tmp_path: Path) -> None:
    p = _make_synthetic_sat_onnx(
        tmp_path / "sat.onnx", num_layers=2, hidden=16, num_heads=2, inter=32
    )
    extracted = _extract_sat_bundle(p)
    assert extracted is not None
    spec, tensors = extracted
    assert spec["num_layers"] == 2
    assert spec["hidden_size"] == 16
    assert spec["num_heads"] == 2
    assert spec["head_dim"] == 8
    assert spec["pad_token_id"] == 1
    assert spec["out_dtype"] == "float16"
    assert spec["gelu_approx"] == "exact"
    assert tensors["emb.word"].shape == (64, 16)
    assert tensors["emb.word"].dtype == np.float16
    assert tensors["l0.qkv_w"].shape == (16, 48)
    assert tensors["l0.qkv_b"].shape == (48,)
    assert tensors["cls.w"].shape == (16, 1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"add_lora": True},
        {"nonzero_token_types": True},
        {"quantized": True},
    ],
)
def test_extract_sat_bundle_fails_closed(tmp_path: Path, kwargs: dict) -> None:
    p = _make_synthetic_sat_onnx(tmp_path / "bad_sat.onnx", **kwargs)
    assert _extract_sat_bundle(p) is None


def test_segmenter_sub_batch_size_caps_mlx_to_16() -> None:
    from bibr.segmenter_base import BaseSentenceSegmenter

    seg = object.__new__(BaseSentenceSegmenter)
    seg._cpu_session = False
    seg._settings = MagicMock(SEGMENTER_CPU_SUB_BATCH_SIZE=1, SEGMENTER_SUB_BATCH_SIZE=32)
    fake_sess = MagicMock()
    fake_sess.get_providers.return_value = ["MLXExecutionProvider"]
    seg.model = MagicMock()
    seg.model.model.ort_session = fake_sess

    assert seg._sub_batch_size() == 16
