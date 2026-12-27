"""Unit tests for bibr.utils.mlx_modernbert (routing, guards, and ORT-compatible surface)."""

from __future__ import annotations

import sys
import types

import numpy as np

from bibr.utils import mlx_modernbert as mm


def test_mlx_mmbert_mode_env(monkeypatch):
    monkeypatch.delenv("BIBR_MLX_MMBERT", raising=False)
    assert mm.mlx_mmbert_mode() == "auto"
    monkeypatch.setenv("BIBR_MLX_MMBERT", "0")
    assert mm.mlx_mmbert_mode() == "off"
    monkeypatch.setenv("BIBR_MLX_MMBERT", "1")
    assert mm.mlx_mmbert_mode() == "on"


def test_should_try_mlx_mmbert_guards(tmp_path, monkeypatch):
    big = tmp_path / "model.onnx"
    big.write_bytes(b"x" * 10_000_016)
    small = tmp_path / "tiny.onnx"
    small.write_bytes(b"x" * 1024)

    monkeypatch.delenv("BIBR_MLX_MMBERT", raising=False)
    monkeypatch.setattr(mm, "mlx_available", lambda: True)
    monkeypatch.setattr(mm, "is_apple_silicon", lambda: False)
    assert mm.should_try_mlx_mmbert(big, model_name="NER reference parser") is False

    monkeypatch.setattr(mm, "is_apple_silicon", lambda: True)
    assert mm.should_try_mlx_mmbert(big, model_name="NER reference parser") is True
    assert mm.should_try_mlx_mmbert(big, model_name="section classifier") is True
    assert mm.should_try_mlx_mmbert(small, model_name="NER reference parser") is False
    assert mm.should_try_mlx_mmbert(big, model_name="layout (PP-DocLayoutV4 ONNX)") is False
    assert mm.should_try_mlx_mmbert(big, model_name="wtpsplit-sat") is False
    assert mm.should_try_mlx_mmbert(big, model_name="statement tagger") is True
    assert mm.should_try_mlx_mmbert(big, model_name="geometry line tagger") is False

    monkeypatch.setenv("BIBR_MLX", "0")
    assert mm.should_try_mlx_mmbert(big, model_name="NER reference parser") is False
    monkeypatch.delenv("BIBR_MLX", raising=False)

    monkeypatch.setenv("BIBR_MLX_MMBERT", "off")
    assert mm.should_try_mlx_mmbert(big, model_name="NER reference parser") is False

    monkeypatch.setenv("BIBR_MLX_MMBERT", "1")
    monkeypatch.setattr(mm, "is_apple_silicon", lambda: False)
    assert mm.should_try_mlx_mmbert(big, model_name="NER reference parser") is True


def test_extract_modernbert_bundle_fails_closed_on_non_modernbert(tmp_path, monkeypatch):
    """Non-ModernBERT, empty, or corrupt ONNX files fail closed without needing the onnx package."""
    import onnx
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    node = helper.make_node("Relu", ["x"], ["y"])
    graph = helper.make_graph([node], "tiny", [x], [y])
    model = helper.make_model(graph)
    p = tmp_path / "tiny.onnx"
    onnx.save(model, str(p))

    # Block the optional `onnx` package to prove extraction is pure-stdlib + numpy.
    monkeypatch.setitem(sys.modules, "onnx", None)
    assert mm._extract_modernbert_bundle(p) is None

    empty = tmp_path / "empty.onnx"
    empty.write_bytes(b"")
    assert mm._extract_modernbert_bundle(empty) is None

    corrupt = tmp_path / "corrupt.onnx"
    corrupt.write_bytes(b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff")
    assert mm._extract_modernbert_bundle(corrupt) is None


def test_read_onnx_minimal_decodes_raw_and_typed_fields_without_onnx_import(tmp_path, monkeypatch):
    """Zero-dependency ONNX wire reader matches onnx.numpy_helper across raw, float, and int fields."""
    import onnx
    from onnx import TensorProto, helper

    raw_w = np.arange(6, dtype=np.float32).reshape(2, 3)
    raw_i8 = np.array([[-128, 0, 127]], dtype=np.int8)
    raw_t = helper.make_tensor("raw_w", TensorProto.FLOAT, [2, 3], raw_w.tobytes(), raw=True)
    i8_t = helper.make_tensor("raw_i8", TensorProto.INT8, [1, 3], raw_i8.tobytes(), raw=True)
    # Non-raw float_data & int32_data (as emitted by ONNX quantizers for uint8 zero_point / float scale)
    f_t = helper.make_tensor("f_scale", TensorProto.FLOAT, [], [0.125], raw=False)
    u8_t = helper.make_tensor("u8_zp", TensorProto.UINT8, [], [128], raw=False)
    i64_t = helper.make_tensor("i64_idx", TensorProto.INT64, [2], [-1, 42], raw=False)

    const_val = helper.make_tensor("cval", TensorProto.FLOAT, [2], [1.5, -2.5], raw=False)
    c_node = helper.make_node("Constant", [], ["c_out"], name="/c0", value=const_val)
    r_node = helper.make_node("Relu", ["x"], ["y"], name="/r0")

    x = helper.make_tensor_value_info("x", TensorProto.INT64, ["batch", 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 3])
    graph = helper.make_graph(
        [c_node, r_node], "g", [x], [y], initializer=[raw_t, i8_t, f_t, u8_t, i64_t]
    )
    p = tmp_path / "wire.onnx"
    onnx.save(helper.make_model(graph), str(p))

    monkeypatch.setitem(sys.modules, "onnx", None)
    parsed = mm._read_onnx_minimal(p)
    assert parsed is not None
    nodes, inits, consts, inputs_meta, outputs_meta = parsed

    assert [n.op_type for n in nodes] == ["Constant", "Relu"]
    assert np.array_equal(inits["raw_w"], raw_w)
    assert np.array_equal(inits["raw_i8"], raw_i8)
    assert inits["f_scale"].dtype == np.float32 and float(inits["f_scale"]) == 0.125
    assert inits["u8_zp"].dtype == np.uint8 and int(inits["u8_zp"]) == 128
    assert inits["i64_idx"].dtype == np.int64 and list(inits["i64_idx"]) == [-1, 42]
    assert np.allclose(consts["c_out"], np.array([1.5, -2.5], dtype=np.float32))
    assert inputs_meta == [{"name": "x", "shape": ["batch", 8], "type": "tensor(int64)"}]
    assert outputs_meta == [{"name": "y", "shape": ["batch", 3], "type": "tensor(float)"}]


def test_mlx_session_surface_and_close_with_mock_mlx(monkeypatch):
    """MlxModernBertSession exposes ORT-compatible metadata, _optimal_requests=1, and clears cache."""
    cleared = []
    fake_mx = types.ModuleType("mlx.core")
    fake_mx.eval = lambda *_a, **_k: None
    fake_mx.clear_cache = lambda: cleared.append(True)
    fake_pkg = types.ModuleType("mlx")
    fake_pkg.core = fake_mx
    monkeypatch.setitem(sys.modules, "mlx", fake_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)

    spec = {
        "schema": mm._CACHE_SCHEMA_VERSION,
        "num_layers": 22,
        "hidden_size": 384,
        "num_heads": 6,
        "head_dim": 64,
        "rope_theta": 160000.0,
        "local_half_window": 64,
        "global_attn_every": 3,
        "emb_kind": "int8_rowscale",
        "head_kind": "ref_seg",
        "head_meta": {},
        "inputs": [
            {"name": "input_ids", "shape": ["b", "t"], "type": "tensor(int64)"},
            {"name": "attention_mask", "shape": ["b", "t"], "type": "tensor(int64)"},
        ],
        "outputs": [{"name": "logits", "shape": ["b", "t", 3], "type": "tensor(float)"}],
    }
    sess = mm.MlxModernBertSession(spec, {"dummy": np.zeros(1, dtype=np.float32)})
    assert sess._optimal_requests == 1
    assert sess.get_providers() == ["MLXExecutionProvider"]
    assert [i.name for i in sess.get_inputs()] == ["input_ids", "attention_mask"]
    assert [o.name for o in sess.get_outputs()] == ["logits"]

    monkeypatch.setattr(
        sess,
        "_forward_locked",
        lambda feed: {"logits": np.ones((1, 2, 3), dtype=np.float32)},
    )
    out = sess.run(
        ["logits"], {"input_ids": np.array([[1, 2]]), "attention_mask": np.array([[1, 1]])}
    )
    assert len(out) == 1
    assert out[0].shape == (1, 2, 3)

    sess.close()
    sess.close()  # idempotent
    assert sess._w is None
    assert cleared == [True]


def test_configure_mlx_cache_limit_respects_memory_and_env(monkeypatch):
    """Metal buffer cache cap defaults to 64 MB on <=16 GB Macs, 128 MB on >16 GB, and honors env."""
    calls: list[int] = []

    class _FakeMx:
        def __init__(self, mem_gb: int) -> None:
            self._mem = mem_gb * 1024**3

        def device_info(self) -> dict[str, int]:
            return {"memory_size": self._mem}

        def set_cache_limit(self, n: int) -> None:
            calls.append(n)

    monkeypatch.delenv("BIBR_MLX_CACHE_LIMIT_MB", raising=False)
    monkeypatch.setattr(mm, "_MLX_CACHE_CONFIGURED", False)
    mm._configure_mlx_cache_limit(_FakeMx(8))
    assert calls == [64 * 1024 * 1024]

    calls.clear()
    monkeypatch.setattr(mm, "_MLX_CACHE_CONFIGURED", False)
    mm._configure_mlx_cache_limit(_FakeMx(64))
    assert calls == [128 * 1024 * 1024]

    calls.clear()
    monkeypatch.setenv("BIBR_MLX_CACHE_LIMIT_MB", "0")
    monkeypatch.setattr(mm, "_MLX_CACHE_CONFIGURED", False)
    mm._configure_mlx_cache_limit(_FakeMx(8))
    assert calls == []

    calls.clear()
    monkeypatch.setenv("BIBR_MLX_CACHE_LIMIT_MB", "96")
    monkeypatch.setattr(mm, "_MLX_CACHE_CONFIGURED", False)
    mm._configure_mlx_cache_limit(_FakeMx(8))
    assert calls == [96 * 1024 * 1024]


def test_find_linear_weight_dequantizes_matmul_integer():
    """Dynamic-INT8 MatMulInteger weights dequantize accurately for MLX ModernBERT."""
    w_q = np.array([[10, -20], [30, 40]], dtype=np.int8)
    w_zp = np.array([2, -4], dtype=np.int8)
    w_scale = np.array([0.5, 0.25], dtype=np.float32)
    inits = {
        "w_quantized": w_q,
        "w_zero_point": w_zp,
        "w_scale": w_scale,
    }
    nodes = [
        mm._PbNode(
            name="/inner/encoder/layers.0/attn/Wqkv/MatMul_quant_scales_mul",
            op_type="Mul",
            input=["act_scale", "w_scale"],
            output=["combined_scale"],
        ),
        mm._PbNode(
            name="/inner/encoder/layers.0/attn/Wqkv/MatMul_quant",
            op_type="MatMulInteger",
            input=["act_q", "w_quantized", "act_zp", "w_zero_point"],
            output=["out_q"],
        ),
    ]
    got = mm._find_linear_weight(nodes, inits, "/inner/encoder/layers.0/attn/Wqkv/MatMul")
    assert got is not None
    expected = (w_q.astype(np.float32) - w_zp.astype(np.float32)) * w_scale
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-6)


def test_block_local_attention_matches_dense_mask_with_padding():
    """Check both window boundaries, the short final block and fully masked rows."""
    rng = np.random.default_rng(42)
    q, k, v = rng.normal(size=(3, 2, 3, 19, 8))
    mask = np.ones((2, 19), dtype=np.int64)
    mask[0, 7] = 0
    mask[1, 10:] = 0

    def sdpa(q, k, v, *, scale, mask):
        logits = q @ k.swapaxes(-1, -2) * scale + mask
        weights = np.exp(logits)
        with np.errstate(invalid="ignore"):
            return (weights / weights.sum(axis=-1, keepdims=True)) @ v

    mx = types.SimpleNamespace(
        take=np.take, pad=np.pad, fast=types.SimpleNamespace(scaled_dot_product_attention=sdpa)
    )
    indices, bias = mm._local_windows(mask, 4)
    assert bias.shape == (10, 1, 4, 12)
    actual = mm._local_attention(mx, q, k, v, indices, bias, 0.25)
    valid = np.abs(np.subtract.outer(np.arange(19), np.arange(19))) <= 4
    dense_mask = np.where(valid & (mask[:, None, None, :] != 0), 0.0, -np.inf)
    expected = sdpa(q, k, v, scale=0.25, mask=dense_mask)
    np.testing.assert_allclose(actual, expected, equal_nan=True)


def test_metal_local_attention_matches_masked_sdpa():
    import pytest

    mx = pytest.importorskip("mlx.core")
    rng = np.random.default_rng(42)
    length = 1037
    mask = np.ones((2, length), dtype=np.int32)
    mask[1, 861:] = 0
    q, k, v = (
        mx.array(rng.standard_normal((2, 2, length, 64), dtype=np.float32)) for _ in range(3)
    )
    indices, bias = mm._local_windows(mask, 64)
    got = mm._local_attention(mx, q, k, v, mx.array(indices), mx.array(bias), 0.125)
    positions = mx.arange(length)
    band = mx.abs(positions[:, None] - positions[None, :]) <= 64
    allowed = band & (mx.array(mask)[:, None, None, :] != 0)
    expected = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=0.125, mask=mx.where(allowed, 0.0, -float("inf"))
    )
    # Metal can return either zero or NaN for an entirely masked row depending
    # on the kernel's tile size. Match the session's IsNaN guard for those rows.
    actual = np.asarray(got)
    assert np.isfinite(actual[0]).all() and np.isfinite(actual[1, :, :925]).all()
    np.testing.assert_allclose(
        np.where(np.isnan(actual), 0, actual),
        np.asarray(mx.where(mx.isnan(expected), 0.0, expected)),
        rtol=2e-5,
        atol=2e-6,
    )


def test_mlx_modernbert_session_keeps_embedding_tables_lazy(monkeypatch):
    """Embedding tensors (emb.*) are not eagerly mx.eval'd on session startup."""
    eval_calls: list[list[str]] = []
    fake_mx = types.ModuleType("mlx.core")
    fake_mx.eval = lambda *tensors: eval_calls.append(list(tensors))
    fake_mx.clear_cache = lambda: None
    fake_pkg = types.ModuleType("mlx")
    fake_pkg.core = fake_mx
    monkeypatch.setitem(sys.modules, "mlx", fake_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setattr(mm, "_configure_mlx_cache_limit", lambda _mx: None)
    spec = {
        "schema": mm._CACHE_SCHEMA_VERSION,
        "num_layers": 0,
        "hidden_size": 4,
        "num_heads": 1,
        "head_dim": 4,
        "rope_theta": 160000.0,
        "local_half_window": 64,
        "global_attn_every": 3,
        "emb_kind": "fp32",
        "head_kind": "ref_seg",
        "head_meta": {},
        "inputs": [{"name": "input_ids", "shape": ["b", "t"], "type": "tensor(int64)"}],
        "outputs": [{"name": "logits", "shape": ["b", "t", 3], "type": "tensor(float)"}],
    }
    sess = mm.MlxModernBertSession(
        spec,
        {"emb.weight": "EMB_TENSOR", "layer0.w": "LAYER_TENSOR"},
    )
    assert eval_calls == [["LAYER_TENSOR"]]
    sess.close()
