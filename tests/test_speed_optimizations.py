"""Unit tests for GPU + CPU speed optimizations (graph optimizer, CUDA runtime,
MFR split/IOBinding, decoupled serve layout batcher, non-ONNX hot paths, PDFium pool)."""

from __future__ import annotations

import asyncio
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

# ---------------------------------------------------------------------------
# 1. Zero-dependency ONNX graph optimizer (bibr.utils.onnx_graph_opt)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [np.float32(0.5), np.int8(0)])
def test_scalar_onnx_initializer_is_a_rank_zero_array(value):
    from bibr.utils.onnx_graph_opt import _decode_tensor, _OnnxInit

    init = _OnnxInit.from_array("constant", value)
    arr = init.to_array()
    assert isinstance(arr, np.ndarray)
    assert arr.shape == () and arr.dtype == value.dtype
    assert init.encode() == _OnnxInit.from_array("constant", np.asarray(value)).encode()
    _, _, decoded, _ = _decode_tensor(init.encode())
    assert decoded.shape == () and decoded.item() == value


@pytest.mark.parametrize("value", [0.5, [0.5, 1.25]])
def test_onnx_initializer_normalizes_byte_order(value):
    from bibr.utils.onnx_graph_opt import _enc_tensor, _OnnxInit

    values = np.asarray(value, dtype=">f4")
    init = _OnnxInit.from_array("constant", values)
    assert init.encode() == _enc_tensor("constant", values.astype("<f4"))
    np.testing.assert_array_equal(init.to_array(), values)


def test_onnx_initializer_replaces_external_data_with_a_scalar():
    from bibr.utils.onnx_graph_opt import _DT_FLOAT, _decode_tensor, _OnnxInit

    init = _OnnxInit("constant", _DT_FLOAT, (2,), b"external", is_external=True)
    init.set_array(np.int8(-1))
    assert init.raw_bytes is None and not init.is_external
    assert isinstance(init.to_array(), np.ndarray)
    assert init.dims == init.to_array().shape == ()
    _, dtype, decoded, _ = _decode_tensor(init.encode())
    assert dtype == init.data_type
    assert decoded.dtype == np.int8 and decoded.item() == -1


@pytest.mark.parametrize("value", [np.complex64(1), np.str_("x")])
def test_onnx_initializer_rejects_unsupported_dtypes_before_mutation(value):
    from bibr.utils.onnx_graph_opt import _OnnxInit

    init = _OnnxInit.from_array("constant", np.float32(0.5))
    original = init.encode()
    with pytest.raises(ValueError, match="Unsupported ONNX tensor dtype"):
        init.set_array(value)
    assert init.encode() == original
    with pytest.raises(ValueError, match="Unsupported ONNX tensor dtype"):
        _OnnxInit.from_array("constant", value)


def _build_synthetic_transformer_model() -> bytes:
    """Build a small valid ONNX graph via onnx_graph_opt's own wire encoder (no onnx dep)."""
    from bibr.utils.onnx_graph_opt import (
        _DT_BOOL,
        _DT_FLOAT,
        _DT_INT64,
        _enc_attr_int,
        _enc_attr_tensor,
        _make_tensor_value_info,
        _OnnxGraph,
        _OnnxInit,
        _OnnxModel,
        _OnnxNode,
    )

    rng = np.random.default_rng(42)
    w_q = rng.standard_normal((128, 128)).astype(np.float32) * 0.05
    w_k = rng.standard_normal((128, 128)).astype(np.float32) * 0.05
    w_head = rng.standard_normal((128, 128)).astype(np.float32) * 0.05
    emb = rng.standard_normal((100, 128)).astype(np.float32) * 0.1

    inits = [
        _OnnxInit.from_array("emb_w", emb),
        _OnnxInit.from_array("w_q", w_q),
        _OnnxInit.from_array("w_k", w_k),
        _OnnxInit.from_array("w_head", w_head),
        _OnnxInit.from_array("sqrt2", np.float32(np.sqrt(2.0))),
        _OnnxInit.from_array("one", np.float32(1.0)),
        _OnnxInit.from_array("half", np.float32(0.5)),
        _OnnxInit.from_array("zero", np.float32(0.0)),
        _OnnxInit.from_array("neg_inf", np.float32(-np.inf)),
    ]
    nodes = [
        _OnnxNode("Gather", ["input_ids", "ids_dummy"], ["_unused"], name="skip_me"),
        _OnnxNode(
            "Gather",
            ["emb_w", "input_ids"],
            ["x"],
            name="emb_gather",
            raw_attrs=[_enc_attr_int("axis", 0)],
        ),
        # Duplicate attention mask Where nodes
        _OnnxNode("Where", ["mask_cond", "zero", "neg_inf"], ["m1"], name="mask_where_1"),
        _OnnxNode("Where", ["mask_cond", "zero", "neg_inf"], ["m2"], name="mask_where_2"),
        # Sibling MatMuls reading the same activation x
        _OnnxNode("MatMul", ["x", "w_q"], ["q"], name="/encoder/layer.0/q/MatMul"),
        _OnnxNode("MatMul", ["x", "w_k"], ["k"], name="/encoder/layer.0/k/MatMul"),
        _OnnxNode("Add", ["q", "k"], ["qk"], name="add_qk"),
        _OnnxNode("Add", ["qk", "m1"], ["scores1"], name="add_m1"),
        _OnnxNode(
            "Softmax", ["scores1"], ["sm"], name="attn_sm", raw_attrs=[_enc_attr_int("axis", -1)]
        ),
        _OnnxNode("IsNaN", ["sm"], ["sm_nan"], name="attn_isnan"),
        _OnnxNode("Where", ["sm_nan", "zero", "sm"], ["sm_clean"], name="attn_clean"),
        _OnnxNode("Add", ["sm_clean", "m2"], ["scores2"], name="add_m2"),
        _OnnxNode(
            "Softmax", ["scores2"], ["sm2"], name="attn_sm2", raw_attrs=[_enc_attr_int("axis", -1)]
        ),
        # Exact Erf GeLU pattern
        _OnnxNode("Div", ["sm2", "sqrt2"], ["g_div"], name="gelu_div"),
        _OnnxNode("Erf", ["g_div"], ["g_erf"], name="gelu_erf"),
        _OnnxNode("Add", ["g_erf", "one"], ["g_add"], name="gelu_add"),
        _OnnxNode("Mul", ["sm2", "g_add"], ["g_mul1"], name="gelu_mul1"),
        _OnnxNode("Mul", ["g_mul1", "half"], ["g_out"], name="gelu_mul2"),
        # Excluded head MatMul
        _OnnxNode("MatMul", ["g_out", "w_head"], ["logits"], name="/classifier/head/MatMul"),
    ]
    # Drop unused dummy gather
    nodes = nodes[1:]
    # Add a Constant node with -inf to verify constant clamping too
    nodes.insert(
        1,
        _OnnxNode(
            "Constant",
            [],
            ["c_neginf"],
            name="const_neginf",
            raw_attrs=[_enc_attr_tensor("value", np.float32(-np.inf))],
        ),
    )
    graph = _OnnxGraph(
        name="synthetic_modernbert",
        nodes=nodes,
        initializers=inits,
        inputs=[
            _make_tensor_value_info("input_ids", _DT_INT64, ["B", "S"]),
            _make_tensor_value_info("mask_cond", _DT_BOOL, ["B", "S", 128]),
        ],
        outputs=[_make_tensor_value_info("logits", _DT_FLOAT, ["B", "S", 128])],
    )
    model = _OnnxModel(ir_version=8, opsets=[("", 17)], graph=graph)
    return model.encode(keep_value_info=False)


def test_onnx_graph_opt_zero_dep_fusions_fp16_dyn_int8_and_dequant(tmp_path):
    """All graph passes execute with onnx blocked from sys.modules and match ORT outputs."""
    ort = pytest.importorskip("onnxruntime")

    raw = _build_synthetic_transformer_model()
    src_path = tmp_path / "src.onnx"
    src_path.write_bytes(raw)

    ids = np.array([[1, 2, 3, 4]], dtype=np.int64)
    mask_cond = np.ones((1, 4, 128), dtype=bool)
    mask_cond[:, :, -8:] = False

    def _run(path):
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = 1
        s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        return s.run(["logits"], {"input_ids": ids, "mask_cond": mask_cond})[0]

    ref = _run(src_path)

    # Run all graph rewrites with onnx completely unimportable!
    with patch.dict(sys.modules, {"onnx": None}):
        from bibr.utils.onnx_graph_opt import (
            _parse_model,
            convert_mixed_fp16_for_cuda,
            dequantize_dyn_int8_for_cuda,
            fuse_modernbert_exact,
            quantize_dynamic_matmul_int8,
            quantize_embedding_tables_u8,
        )

        # 1. Exact ModernBERT fusions (Gelu + IsNaN + dedup mask Where) -> bit-exact!
        m_fused = _parse_model(raw)
        stats = fuse_modernbert_exact(m_fused)
        assert stats == {"gelu": 1, "drop_isnan_where": 1, "dedup_mask_where": 1}
        p_fused = tmp_path / "fused.onnx"
        p_fused.write_bytes(m_fused.encode())

        # 2. Mixed FP16 with shared activation Cast + head exclusion
        m_fp16 = _parse_model(p_fused.read_bytes())
        nc, nm = convert_mixed_fp16_for_cuda(
            m_fp16.graph,
            include_conv=False,
            include_matmul=True,
            exclude_substrings=("head",),
            min_matmul_dim=64,
        )
        assert nc == 0 and nm == 2
        # Sibling MatMuls (w_q, w_k) share ONE Cast(x -> FP16)!
        cast_in_nodes = [n for n in m_fp16.graph.nodes if n.op_type == "Cast" and n.inputs == ["x"]]
        assert len(cast_in_nodes) == 1
        p_fp16 = tmp_path / "fp16.onnx"
        p_fp16.write_bytes(m_fp16.encode())

        # 3. CPU dyn-int8 with shared DQL + embedding UINT8
        m_int8 = _parse_model(p_fused.read_bytes())
        n_emb = quantize_embedding_tables_u8(m_int8.graph, min_vocab=50)
        n_q = quantize_dynamic_matmul_int8(m_int8.graph, exclude_substrings=("head",), min_dim=64)
        assert n_emb == 1 and n_q == 2
        dql_nodes = [n for n in m_int8.graph.nodes if n.op_type == "DynamicQuantizeLinear"]
        assert len(dql_nodes) == 1  # Shared across w_q and w_k!
        p_int8 = tmp_path / "int8.onnx"
        p_int8.write_bytes(m_int8.encode())

        # 4. Dequantize dyn-int8 back to FP32 for CUDA (fixes StatementTagger v2 178 hops!)
        m_deq = _parse_model(p_int8.read_bytes())
        n_deq = dequantize_dyn_int8_for_cuda(m_deq.graph)
        assert n_deq == 2
        assert not any(n.op_type == "MatMulInteger" for n in m_deq.graph.nodes)
        assert not any(n.op_type == "DynamicQuantizeLinear" for n in m_deq.graph.nodes)
        p_deq = tmp_path / "deq.onnx"
        p_deq.write_bytes(m_deq.encode())

    out_fused = _run(p_fused)
    out_fp16 = _run(p_fp16)
    out_int8 = _run(p_int8)
    out_deq = _run(p_deq)

    # Masking -inf -> -1e9 changes m2 on masked cols, so compare unmasked cols
    np.testing.assert_allclose(out_fused[:, :, :120], ref[:, :, :120], atol=1e-5)
    np.testing.assert_allclose(out_fp16[:, :, :120], out_fused[:, :, :120], atol=2e-3)
    np.testing.assert_allclose(out_int8[:, :, :120], out_fused[:, :, :120], atol=2e-2)
    np.testing.assert_allclose(out_deq[:, :, :120], out_fused[:, :, :120], atol=2e-2)


# ---------------------------------------------------------------------------
# 2. CUDA EP options & throttled CUDA arena shrinkage
# ---------------------------------------------------------------------------


def test_cuda_provider_uses_tf32_and_heuristic_conv_search():
    mock_ort = MagicMock()
    mock_ort.get_available_providers.return_value = [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]

    with patch.dict(sys.modules, {"onnxruntime": mock_ort}):
        from bibr.utils.onnx_providers import get_ort_providers

        layout_p = get_ort_providers(enable_cuda=True, model_name="PP-DocLayoutV4")
        table_p = get_ort_providers(enable_cuda=True, model_name="table_tsr")

    assert layout_p[0][1]["use_tf32"] == 1
    assert layout_p[0][1]["cudnn_conv_algo_search"] == "HEURISTIC"
    assert table_p[0][1]["use_tf32"] == 1
    assert table_p[0][1]["cudnn_conv_algo_search"] == "HEURISTIC"


def test_cuda_arena_shrinkage_throttling_and_mem_limit(monkeypatch):
    from bibr.utils import onnx_providers

    class _FakeSess:
        def __init__(self):
            self.calls = []

        def run(self, out, feed, opts=None):
            self.calls.append(("run", opts))
            return []

        def run_with_iobinding(self, iob, opts=None):
            self.calls.append(("iob", opts))

    fake = _FakeSess()
    now = [100.0]
    monkeypatch.setattr(onnx_providers.time, "monotonic", lambda: now[0])
    wrapped = onnx_providers._ArenaShrinkingSession(fake, "SHRINK", shrink_interval_s=15.0)

    # Call 1 shrinks immediately (warmup / unit-test contract)
    wrapped.run(None, {})
    assert fake.calls[-1] == ("run", "SHRINK")

    # Call 2 within 15s skips shrink (no cudaFree stall between batches!)
    now[0] = 105.0
    wrapped.run(None, {})
    assert fake.calls[-1] == ("run", None)

    # IOBinding call within 15s also skips shrink
    wrapped.run_with_iobinding("iob")
    assert fake.calls[-1] == ("iob", None)

    # Call after >=15s shrinks again to bound long-run VRAM
    now[0] = 116.0
    wrapped.run_with_iobinding("iob")
    assert fake.calls[-1] == ("iob", "SHRINK")

    # Explicit gpu_mem_limit or non-shared arena forces strict per-run shrinkage (interval=0);
    # shared kNextPowerOfTwo CUDA env arena uses a periodic 30s shrink to bound peak VRAM.
    monkeypatch.delenv("BIBR_CUDA_ARENA_SHRINK_INTERVAL", raising=False)
    assert onnx_providers._cuda_arena_shrink_interval(gpu_mem_limit=1024) == 0.0
    assert onnx_providers._cuda_arena_shrink_interval(gpu_mem_limit=None) == 0.0
    assert onnx_providers._cuda_arena_shrink_interval(gpu_mem_limit=None, shared_arena=True) == 30.0
    monkeypatch.setenv("BIBR_CUDA_ARENA_SHRINK_INTERVAL", "2.5")
    assert onnx_providers._cuda_arena_shrink_interval(gpu_mem_limit=None, shared_arena=True) == 2.5


# ---------------------------------------------------------------------------
# 3. Trivial single-sentence fast-path in segmenter_base
# ---------------------------------------------------------------------------


def test_trivial_single_sentence_fast_path():
    from bibr.segmenter_base import _is_trivial_single_sentence

    assert _is_trivial_single_sentence("Introduction")
    assert _is_trivial_single_sentence("Methods and Materials.")
    assert _is_trivial_single_sentence("Figure 1: Overview of the architecture (simplified).")
    assert _is_trivial_single_sentence("What causes this effect?")
    assert not _is_trivial_single_sentence("First sentence. Second sentence.")
    assert not _is_trivial_single_sentence("Dr. Smith analyzed the data.")
    assert not _is_trivial_single_sentence("We observed p = 0.05 across samples.")
    assert not _is_trivial_single_sentence("Clause one; clause two.")
    assert not _is_trivial_single_sentence("Line one\nLine two")
    assert not _is_trivial_single_sentence("a" * 301)


def test_serve_segmenter_skips_trivial_before_gpubatcher():
    from bibr.serve.batching import GpuBatcher
    from bibr.serve.deployments.segmenter import SentenceSegmenter

    seg = object.__new__(SentenceSegmenter)
    seg._cpu_session = False
    seg._threshold = 0.25
    seg._settings = MagicMock()
    seg._settings.SEGMENTER_SUB_BATCH_SIZE = 32
    seg._settings.SEGMENTER_BATCH_TIMEOUT_MS = 0
    # Mark real ort_session present so the fast-path activates
    seg.model = MagicMock()
    seg.model.model.ort_session = object()

    batched_seen: list[str] = []

    def _fake_split(batch: list[str]) -> list[list[str]]:
        batched_seen.extend(batch)
        return [[t] for t in batch]

    seg._batcher = GpuBatcher(_fake_split, max_batch_size=8, batch_timeout=0.0, name="test-seg")
    texts = [
        "Introduction",
        "First sentence. Second sentence.",
        "Methods and Materials.",
        "We tested p = 0.05 here.",
    ]

    async def _go():
        try:
            return await seg.segment_batch(texts)
        finally:
            await seg._batcher.close()

    res = asyncio.run(_go())
    assert res == [[t] for t in texts]
    # Trivial headings never entered the GpuBatcher!
    assert batched_seen == ["We tested p = 0.05 here.", "First sentence. Second sentence."]


def test_onnx_graph_opt_rope_and_local_window_attention(tmp_path):
    """Verify zero-dep fuse_modernbert_rope and rewrite_modernbert_local_attention parity."""
    ort = pytest.importorskip("onnxruntime")
    from bibr.utils.onnx_graph_opt import (
        _DT_FLOAT,
        _DT_INT64,
        _enc_attr_int,
        _enc_attr_ints,
        _make_tensor_value_info,
        _OnnxGraph,
        _OnnxInit,
        _OnnxModel,
        _OnnxNode,
        _parse_model,
        fuse_modernbert_rope,
        rewrite_modernbert_local_attention,
    )

    H, D, W = 2, 8, 16
    rng = np.random.default_rng(123)
    inv_freq = (1.0 / (10000.0 ** (np.arange(0, D, 2, dtype=np.float32) / D))).reshape(1, D // 2)
    inits = [
        _OnnxInit.from_array("inv_freq", inv_freq),
        _OnnxInit.from_array("c0", np.array(0, dtype=np.int64)),
        _OnnxInit.from_array("c1", np.array(1, dtype=np.int64)),
        _OnnxInit.from_array("c0_1d", np.array([0], dtype=np.int64)),
        _OnnxInit.from_array("c1_1d", np.array([1], dtype=np.int64)),
        _OnnxInit.from_array("c2_1d", np.array([2], dtype=np.int64)),
        _OnnxInit.from_array("c3_1d", np.array([3], dtype=np.int64)),
        _OnnxInit.from_array("half_d_1d", np.array([D // 2], dtype=np.int64)),
        _OnnxInit.from_array("full_d_1d", np.array([D], dtype=np.int64)),
        _OnnxInit.from_array("cW", np.array(W, dtype=np.int64)),
        _OnnxInit.from_array("zero_f", np.array(0.0, dtype=np.float32)),
        _OnnxInit.from_array("neg_f", np.array(-1e9, dtype=np.float32)),
        _OnnxInit.from_array("scale_f", np.array(D**-0.5, dtype=np.float32)),
        _OnnxInit.from_array("ax01", np.array([0, 1], dtype=np.int64)),
        _OnnxInit.from_array("ax12", np.array([1, 2], dtype=np.int64)),
    ]
    nodes = [
        # Build cos_4d, sin_4d of shape (1, 1, L, D)
        _OnnxNode("Shape", ["input_ids"], ["sh_in"], "sh_in"),
        _OnnxNode("Gather", ["sh_in", "c1"], ["L_sc"], "get_L"),
        _OnnxNode("Range", ["c0", "L_sc", "c1"], ["pos_1d"], "rng_L"),
        _OnnxNode(
            "Cast", ["pos_1d"], ["pos_f"], "cast_pos", raw_attrs=[_enc_attr_int("to", _DT_FLOAT)]
        ),
        _OnnxNode("Unsqueeze", ["pos_f", "c1_1d"], ["pos_col"], "unsq_pos"),
        _OnnxNode("MatMul", ["pos_col", "inv_freq"], ["freqs"], "mm_freq"),
        _OnnxNode(
            "Concat",
            ["freqs", "freqs"],
            ["freqs2"],
            "cat_freq",
            raw_attrs=[_enc_attr_int("axis", 1)],
        ),
        _OnnxNode("Cos", ["freqs2"], ["cos_2d"], "cos_n"),
        _OnnxNode("Sin", ["freqs2"], ["sin_2d"], "sin_n"),
        _OnnxNode("Unsqueeze", ["cos_2d", "ax01"], ["cos_4d"], "unsq_cos"),
        _OnnxNode("Unsqueeze", ["sin_2d", "ax01"], ["sin_4d"], "unsq_sin"),
        # Build dense sliding-window mask (B, 1, L, L) gated by Abs(i-j) <= W and attention_mask
        _OnnxNode("Unsqueeze", ["pos_1d", "c1_1d"], ["row_i"], "unsq_ri"),
        _OnnxNode("Unsqueeze", ["pos_1d", "c0_1d"], ["col_j"], "unsq_cj"),
        _OnnxNode("Sub", ["row_i", "col_j"], ["diff_ij"], "sub_ij"),
        _OnnxNode("Abs", ["diff_ij"], ["abs_ij"], "abs_ij"),
        _OnnxNode("LessOrEqual", ["abs_ij", "cW"], ["win_ok"], "le_W"),
        _OnnxNode("Unsqueeze", ["win_ok", "ax01"], ["win_4d"], "unsq_w"),
        _OnnxNode("Greater", ["attention_mask", "c0"], ["am_bool"], "gt_am"),
        _OnnxNode("Unsqueeze", ["am_bool", "ax12"], ["am_4d"], "unsq_am"),
        _OnnxNode("And", ["win_4d", "am_4d"], ["cond_4d"], "and_m"),
        _OnnxNode("Where", ["cond_4d", "zero_f", "neg_f"], ["local_mask"], "where_lm"),
        # RoPE on Q
        _OnnxNode("Mul", ["Q", "cos_4d"], ["q_c"], "q_mul_c"),
        _OnnxNode("Slice", ["Q", "c0_1d", "half_d_1d", "c3_1d"], ["q_lo"], "q_sl0"),
        _OnnxNode("Slice", ["Q", "half_d_1d", "full_d_1d", "c3_1d"], ["q_hi"], "q_sl1"),
        _OnnxNode("Neg", ["q_hi"], ["q_nhi"], "q_neg"),
        _OnnxNode(
            "Concat", ["q_nhi", "q_lo"], ["q_rot"], "q_cat", raw_attrs=[_enc_attr_int("axis", -1)]
        ),
        _OnnxNode("Mul", ["q_rot", "sin_4d"], ["q_s"], "q_mul_s"),
        _OnnxNode("Add", ["q_c", "q_s"], ["Q_rope"], "q_add"),
        # RoPE on K
        _OnnxNode("Mul", ["K", "cos_4d"], ["k_c"], "k_mul_c"),
        _OnnxNode("Slice", ["K", "c0_1d", "half_d_1d", "c3_1d"], ["k_lo"], "k_sl0"),
        _OnnxNode("Slice", ["K", "half_d_1d", "full_d_1d", "c3_1d"], ["k_hi"], "k_sl1"),
        _OnnxNode("Neg", ["k_hi"], ["k_nhi"], "k_neg"),
        _OnnxNode(
            "Concat", ["k_nhi", "k_lo"], ["k_rot"], "k_cat", raw_attrs=[_enc_attr_int("axis", -1)]
        ),
        _OnnxNode("Mul", ["k_rot", "sin_4d"], ["k_s"], "k_mul_s"),
        _OnnxNode("Add", ["k_c", "k_s"], ["K_rope"], "k_add"),
        # Dense masked attention
        _OnnxNode(
            "Transpose",
            ["K_rope"],
            ["K_t"],
            "tr_k",
            raw_attrs=[_enc_attr_ints("perm", [0, 1, 3, 2])],
        ),
        _OnnxNode("MatMul", ["Q_rope", "K_t"], ["scores"], "mm_qk"),
        _OnnxNode("Mul", ["scores", "scale_f"], ["scores_s"], "mul_sc"),
        _OnnxNode("Add", ["scores_s", "local_mask"], ["scores_m"], "add_lm"),
        _OnnxNode("Softmax", ["scores_m"], ["probs"], "sm", raw_attrs=[_enc_attr_int("axis", -1)]),
        _OnnxNode("MatMul", ["probs", "V"], ["Y"], "mm_v"),
    ]
    g = _OnnxGraph(
        name="synthetic_rope_lwa",
        nodes=nodes,
        initializers=inits,
        inputs=[
            _make_tensor_value_info("input_ids", _DT_INT64, ["B", "L"]),
            _make_tensor_value_info("attention_mask", _DT_INT64, ["B", "L"]),
            _make_tensor_value_info("Q", _DT_FLOAT, ["B", H, "L", D]),
            _make_tensor_value_info("K", _DT_FLOAT, ["B", H, "L", D]),
            _make_tensor_value_info("V", _DT_FLOAT, ["B", H, "L", D]),
        ],
        outputs=[_make_tensor_value_info("Y", _DT_FLOAT, ["B", H, "L", D])],
    )
    raw = _OnnxModel(ir_version=8, opsets=[("", 17)], graph=g).encode(keep_value_info=False)
    src_p = tmp_path / "rope_lwa_src.onnx"
    src_p.write_bytes(raw)

    with patch.dict(sys.modules, {"onnx": None}):
        m_opt = _parse_model(raw)
        assert fuse_modernbert_rope(m_opt) == 2
        assert rewrite_modernbert_local_attention(m_opt, min_layers=1) == 1
        opt_p = tmp_path / "rope_lwa_opt.onnx"
        opt_p.write_bytes(m_opt.encode(keep_value_info=False))

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    s_ref = ort.InferenceSession(str(src_p), so, providers=["CPUExecutionProvider"])
    s_opt = ort.InferenceSession(str(opt_p), so, providers=["CPUExecutionProvider"])
    for L in (1, 17, 45):
        am = np.ones((2, L), dtype=np.int64)
        if L > 5:
            am[1, -3:] = 0
        feed = {
            "input_ids": np.ones((2, L), dtype=np.int64),
            "attention_mask": am,
            "Q": rng.standard_normal((2, H, L, D)).astype(np.float32),
            "K": rng.standard_normal((2, H, L, D)).astype(np.float32),
            "V": rng.standard_normal((2, H, L, D)).astype(np.float32),
        }
        y_ref = s_ref.run(["Y"], feed)[0]
        y_opt = s_opt.run(["Y"], feed)[0]
        np.testing.assert_allclose(y_opt, y_ref, atol=1e-5)


# ---------------------------------------------------------------------------
# 4. Decoupled serve LayoutDetector GpuBatcher
# ---------------------------------------------------------------------------


def test_serve_layout_detector_decouples_preprocess_and_postprocess():
    from bibr.config import GlobalSettings
    from bibr.serve.deployments.layout import LayoutDetector, _PreprocessedPage

    det = object.__new__(LayoutDetector)
    det._runtime = "onnx"
    det._cpu_dp = False
    det._device = MagicMock(type="cuda")
    det._settings = GlobalSettings()
    det._settings.layout.batch_size = 2
    det._settings.layout.batch_timeout_ms = 0

    calls = []

    class _FakeOnnxModel:
        device = "cuda"

        def preprocess(self, imgs):
            calls.append(("preprocess", len(imgs)))
            return np.zeros((len(imgs), 3, 8, 8), dtype=np.float32)

        def run_preprocessed(self, pv, orig_sizes):
            calls.append(("run_preprocessed", pv.shape, list(orig_sizes)))
            return [{"idx": i} for i in range(len(orig_sizes))]

    det._model = _FakeOnnxModel()
    det._postprocess = lambda raw, w, h: [{"i": raw["idx"], "w": w, "h": h}]
    det._batcher = det._build_batcher()
    imgs = [Image.new("RGB", (100 + i * 10, 200)) for i in range(3)]

    async def _go():
        try:
            return await det.detect_batch(imgs)
        finally:
            await det._batcher.close()

    res = asyncio.run(_go())
    assert len(res) == 3
    assert [r[0]["w"] for r in res] == [100, 110, 120]
    assert any(c[0] == "preprocess" for c in calls)
    assert any(c[0] == "run_preprocessed" for c in calls)
    # Also verify _detect_images remains backward-compatible with raw PIL images
    det._detect_onnx = lambda raw, orig_sizes, pixel_values=None: [[{"raw": len(raw)}]] * len(raw)
    assert det._detect_images([imgs[0]]) == [[{"raw": 1}]]
    assert isinstance(_PreprocessedPage(imgs[0], np.zeros((3, 8, 8)), 200, 100), _PreprocessedPage)


# ---------------------------------------------------------------------------
# 5. MFR CUDA IOBinding zero-KV-PCIe decode
# ---------------------------------------------------------------------------


def test_mfr_split_cuda_iobinding_keeps_kv_on_gpu():
    from bibr.ocr.formula_mfr import Pix2TextMfrRecognizer

    class _FakeOrtVal:
        def __init__(self, arr):
            self._arr = arr

        def numpy(self):
            return self._arr

    class _FakeIOB:
        def __init__(self, outputs_seq):
            self.cpu_in = {}
            self.ort_in = {}
            self.out_dev = {}
            self._seq = outputs_seq
            self._cur_out = None

        def bind_cpu_input(self, name, arr):
            self.cpu_in[name] = arr.copy()

        def bind_ortvalue_input(self, name, ov):
            self.ort_in[name] = ov

        def bind_output(self, name, device_type="cpu", device_id=0):
            self.out_dev[name] = (device_type, device_id)

        def get_outputs(self):
            return [self._cur_out[k] for k in self.out_dev]

    recorded_iobs = []

    class _FakeSession:
        def __init__(self, outputs_seq):
            self._seq = list(outputs_seq)

        def io_binding(self):
            return _FakeIOB(self._seq)

        def run_with_iobinding(self, iob):
            iob._cur_out = iob._seq.pop(0)
            recorded_iobs.append((dict(iob.cpu_in), dict(iob.ort_in), dict(iob.out_dev)))

    rec = object.__new__(Pix2TextMfrRecognizer)
    rec._device = "cuda"
    rec._gpu_device_id = 0
    rec._split_mode = True
    rec._split_has_argmax = True
    rec._enc_out_name = "last_hidden_state"
    rec._bos_id = 1
    rec._eos_id = 2
    rec._step0_out_names = ["next_tokens", "present.0.decoder.key", "present.0.encoder.key"]
    rec._step0_past_names = ["past_key_values.0.decoder.key", "past_key_values.0.encoder.key"]
    rec._stepn_out_names = ["next_tokens", "present.0.decoder.key"]
    rec._stepn_past_names = ["past_key_values.0.decoder.key"]
    rec._tok = MagicMock()
    rec._tok.decode.side_effect = lambda ids, skip_special_tokens=True: " ".join(map(str, ids))

    enc_ov = _FakeOrtVal(np.zeros((2, 4, 8), dtype=np.float32))
    kv_dec0 = _FakeOrtVal(np.zeros((2, 2, 1, 4), dtype=np.float32))
    kv_enc0 = _FakeOrtVal(np.zeros((2, 2, 4, 4), dtype=np.float32))
    kv_dec1 = _FakeOrtVal(np.zeros((2, 2, 2, 4), dtype=np.float32))

    # Seq 0 emits [10, EOS]; Seq 1 emits [20, 30, EOS]
    rec._enc = _FakeSession([{"last_hidden_state": enc_ov}])
    rec._dec_prefill = _FakeSession(
        [
            {
                "next_tokens": _FakeOrtVal(np.array([[10], [20]], dtype=np.int64)),
                "present.0.decoder.key": kv_dec0,
                "present.0.encoder.key": kv_enc0,
            }
        ]
    )
    rec._dec_step = _FakeSession(
        [
            {
                "next_tokens": _FakeOrtVal(np.array([[2], [30]], dtype=np.int64)),
                "present.0.decoder.key": kv_dec1,
            },
            {
                "next_tokens": _FakeOrtVal(np.array([[2], [2]], dtype=np.int64)),
                "present.0.decoder.key": kv_dec1,
            },
        ]
    )

    preds = rec._decode_chunk_split_cuda(
        np.zeros((2, 3, 384, 384), dtype=np.float32), bs=2, cap=10, defer_enc_shrink=False
    )
    assert [p.raw_latex for p in preds] == ["10", "20 30"]
    assert all(p.hit_eos for p in preds)
    # Encoder output and all KV outputs bound strictly on cuda:0; ONLY next_tokens bound to cpu!
    assert recorded_iobs[0][2]["last_hidden_state"] == ("cuda", 0)
    assert recorded_iobs[1][2]["next_tokens"] == ("cpu", 0)
    assert recorded_iobs[1][2]["present.0.decoder.key"] == ("cuda", 0)
    assert recorded_iobs[1][2]["present.0.encoder.key"] == ("cuda", 0)
    assert recorded_iobs[2][1]["past_key_values.0.decoder.key"] is kv_dec0
    assert recorded_iobs[3][1]["past_key_values.0.decoder.key"] is kv_dec1


# ---------------------------------------------------------------------------
# 6. Bit-exact non-ONNX optimizations (resize, gbm_bundle, inline_markup, pdfium_pool)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["white", "gray", "color", "mixed"])
def test_resize_u8_hwc_bit_exact_against_planar(kind):
    from bibr.layout_onnx import _resize_u8_hwc, _resize_u8_planar

    rng = np.random.default_rng(7)
    if kind == "white":
        hwc = np.full((120, 95, 3), 255, dtype=np.uint8)
    elif kind == "gray":
        g = rng.integers(0, 256, size=(120, 95, 1), dtype=np.uint8)
        g[10:40] = 255
        hwc = np.repeat(g, 3, axis=2)
    elif kind == "color":
        hwc = rng.integers(0, 256, size=(120, 95, 3), dtype=np.uint8)
    else:
        g = rng.integers(0, 256, size=(120, 95, 1), dtype=np.uint8)
        hwc = np.repeat(g, 3, axis=2)
        hwc[0:32] = 255
        hwc[64:96] = rng.integers(0, 256, size=(32, 95, 3), dtype=np.uint8)

    ref = np.transpose(_resize_u8_planar(np.transpose(hwc, (2, 0, 1)), 64, 64), (1, 2, 0))
    got = _resize_u8_hwc(hwc, 64, 64, parallel=False)
    np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("kind", ["white", "gray", "color", "mixed"])
def test_resize_float_from_u8_hwc_bit_exact_against_float_ref(kind):
    from bibr.layout_onnx import _resize_float_from_u8_hwc, resize_bicubic_float

    rng = np.random.default_rng(11)
    if kind == "white":
        hwc = np.full((120, 95, 3), 255, dtype=np.uint8)
    elif kind == "gray":
        g = rng.integers(0, 256, size=(120, 95, 1), dtype=np.uint8)
        g[10:40] = 255
        hwc = np.repeat(g, 3, axis=2)
    elif kind == "color":
        hwc = rng.integers(0, 256, size=(120, 95, 3), dtype=np.uint8)
    else:
        g = rng.integers(0, 256, size=(120, 95, 1), dtype=np.uint8)
        hwc = np.repeat(g, 3, axis=2)
        hwc[0:32] = 255
        hwc[64:96] = rng.integers(0, 256, size=(32, 95, 3), dtype=np.uint8)

    chw_f = np.transpose(hwc, (2, 0, 1)).astype(np.float32)
    ref = np.clip(
        np.rint(np.transpose(resize_bicubic_float(chw_f, 64, 64), (1, 2, 0))), 0, 255
    ).astype(np.uint8)
    got = _resize_float_from_u8_hwc(hwc, 64, 64, parallel=False)
    np.testing.assert_array_equal(got, ref)


def test_gbm_leaf_values_chunked_bit_exact_with_and_without_nans():
    from bibr.utils.gbm_bundle import TreeEnsemble

    arrays = {
        "baseline": np.array([0.1], dtype=np.float64),
        "feature_idx": np.array([0, 1, 0, 0, 0, 2, 0, 0], dtype=np.int64),
        "threshold": np.array([0.5, -0.2, 0.0, 0.0, 0.0, 0.3, 0.0, 0.0], dtype=np.float64),
        "missing_go_to_left": np.array([True, False, False, False, False, True, False, False]),
        "left": np.array([1, 2, 0, 0, 0, 1, 0, 0], dtype=np.int64),
        "right": np.array([4, 3, 0, 0, 0, 2, 0, 0], dtype=np.int64),
        "is_leaf": np.array([False, False, True, True, True, False, True, True]),
        "value": np.array([0.0, 0.0, 1.5, -0.5, 2.0, 0.0, 0.25, -0.75], dtype=np.float64),
        "tree_offsets": np.array([0, 5, 8], dtype=np.int64),
        "tree_class": np.array([0, 0], dtype=np.int64),
    }
    ens = TreeEnsemble(arrays, classes=[0, 1], loss="binomial", n_features=3)
    x = np.array(
        [
            [0.2, -0.5, 0.1],
            [0.8, 0.1, 0.9],
            [np.nan, np.nan, np.nan],
        ],
        dtype=np.float64,
    )
    vals = ens._leaf_values(x)
    np.testing.assert_array_equal(vals, np.array([[1.5, 0.25], [2.0, -0.75], [-0.5, 0.25]]))
    # NaN-free path
    vals_clean = ens._leaf_values(x[:2])
    np.testing.assert_array_equal(vals_clean, np.array([[1.5, 0.25], [2.0, -0.75]]))
    # Ensembles too large for the int32 tables take the same paths.
    ens._walk_i32 = None
    np.testing.assert_array_equal(ens._leaf_values(x), vals)


def test_pdfium_pool_lifecycle_and_render():
    from bibr.ocr.pdfium_pool import (
        pdfium_pool_active,
        render_pdf_pages_in_pool,
        shutdown_pdfium_pool,
        start_pdfium_pool,
    )

    # Minimal 1-page valid PDF
    pdf_bytes = (
        b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Count 1/Kids[3 0 R]>>endobj\n"
        b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 100 100]>>endobj\n"
        b"xref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n"
        b"0000000054 00000 n \n0000000105 00000 n \n"
        b"trailer<</Size 4/Root 1 0 R>>\nstartxref\n171\n%%EOF\n"
    )
    try:
        n = start_pdfium_pool(workers=1)
        assert n == 1 and pdfium_pool_active()
        res = asyncio.run(
            render_pdf_pages_in_pool(
                pdf_bytes,
                dpi=72,
                start_page=None,
                end_page=None,
                max_render_pixels=10_000_000,
                max_render_dimension=4096,
                min_dpi=50,
            )
        )
        assert res is not None
        pages, reduced = res
        assert len(pages) == 1
        assert pages[0][0] == 0
        assert pages[0][1].size == (100, 100)
        assert reduced == []
    finally:
        shutdown_pdfium_pool()
        assert not pdfium_pool_active()


# ---------------------------------------------------------------------------
# Sprint 1 & 2 helpers: True-FP16 chain propagation, GPU Resize preprocessor,
# fixed-batch tail padding, vectorized token_to_char_probs, legacy math skip
# ---------------------------------------------------------------------------


def test_propagate_fp16_chains_cancels_casts_and_runs_in_ort():
    """True-FP16 chain propagation folds Cast(FP16->FP32)->Relu->Add->Cast(FP32->FP16) into FP16."""
    import onnxruntime as ort

    from bibr.utils.onnx_graph_opt import (
        _enc_attr_ints,
        _enc_ld,
        _enc_str,
        _enc_tag,
        _enc_tensor,
        _enc_varint,
        _make_tensor_value_info,
        _parse_model,
        convert_mixed_fp16_for_cuda,
        propagate_fp16_chains,
    )

    def _node(op_type: str, inputs: list[str], outputs: list[str], name: str, attrs=()) -> bytes:
        parts = [_enc_str(1, x) for x in inputs] + [_enc_str(2, x) for x in outputs]
        parts += [_enc_str(3, name), _enc_str(4, op_type)]
        parts += [_enc_ld(5, a) for a in attrs]
        return b"".join(parts)

    rng = np.random.default_rng(7)
    w1 = rng.standard_normal((8, 4, 3, 3)).astype(np.float32) * 0.25
    b1 = rng.standard_normal((8,)).astype(np.float32) * 0.1
    w2 = rng.standard_normal((8, 8, 1, 1)).astype(np.float32) * 0.25
    b2 = rng.standard_normal((8,)).astype(np.float32) * 0.1

    nodes = [
        _node(
            "Conv",
            ["x", "w1", "b1"],
            ["c1"],
            "backbone/conv1",
            [_enc_attr_ints("pads", [1, 1, 1, 1])],
        ),
        _node("Relu", ["c1"], ["r1"], "backbone/relu1"),
        _node("Add", ["r1", "c1"], ["a1"], "backbone/add1"),
        _node(
            "Conv",
            ["a1", "w2", "b2"],
            ["y"],
            "backbone/conv2",
            [_enc_attr_ints("pads", [0, 0, 0, 0])],
        ),
    ]
    inits = [
        _enc_tensor("w1", w1),
        _enc_tensor("b1", b1),
        _enc_tensor("w2", w2),
        _enc_tensor("b2", b2),
    ]
    graph = b"".join(
        [_enc_ld(1, n) for n in nodes]
        + [_enc_str(2, "fp16_chain_test")]
        + [_enc_ld(5, init) for init in inits]
        + [_enc_ld(11, _make_tensor_value_info("x", 1, [1, 4, 8, 8]).raw_bytes)]
        + [_enc_ld(12, _make_tensor_value_info("y", 1, [1, 8, 8, 8]).raw_bytes)]
    )
    opset = _enc_str(1, "") + _enc_tag(2, 0) + _enc_varint(17)
    raw_bytes = _enc_tag(1, 0) + _enc_varint(9) + _enc_ld(7, graph) + _enc_ld(8, opset)

    model = _parse_model(raw_bytes)
    n_conv, _n_mm = convert_mixed_fp16_for_cuda(
        model.graph, include_conv=True, include_matmul=True, min_matmul_dim=0
    )
    n_prop, n_cancel = propagate_fp16_chains(model.graph)
    assert n_conv == 2
    assert n_prop == 2
    assert n_cancel >= 1
    assert sum(1 for n in model.graph.nodes if n.op_type == "Cast") == 2
    opt_bytes = model.encode()

    x = rng.standard_normal((1, 4, 8, 8)).astype(np.float32)
    ref = ort.InferenceSession(raw_bytes, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    got = ort.InferenceSession(opt_bytes, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)


def test_v4_gpu_preprocessor_matches_pil_bicubic():
    """ONNX uint8->NCHW float32 bicubic Resize matches PIL Image.BICUBIC within ~1px."""
    import onnxruntime as ort
    from PIL import Image

    from bibr.layout_onnx import _build_v4_gpu_preprocessor_bytes

    pre_bytes = _build_v4_gpu_preprocessor_bytes(64, 64, 1.0 / 255.0)
    sess = ort.InferenceSession(pre_bytes, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    img_u8 = rng.integers(0, 256, size=(120, 90, 3), dtype=np.uint8)
    out = sess.run(None, {"img_u8": img_u8[None, ...]})[0]
    assert out.shape == (1, 3, 64, 64)
    assert out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0

    yy, xx = np.mgrid[0:120, 0:90]
    grad = np.stack([xx * 2, yy * 2, (xx + yy)], axis=-1).astype(np.uint8)
    out_grad = sess.run(None, {"img_u8": grad[None, ...]})[0][0]
    pil_ref = (
        np.asarray(
            Image.fromarray(grad).resize((64, 64), Image.Resampling.BICUBIC), dtype=np.float32
        )
        / 255.0
    ).transpose(2, 0, 1)
    assert float(np.abs(out_grad - pil_ref).max()) < 0.03


def test_fast_token_to_char_probs_matches_reference():
    """Vectorized token_to_char_probs matches wtpsplit_lite's loop bit-closely."""
    import wtpsplit_lite._utils as utils_mod

    from bibr.segmenter_base import _install_fast_token_to_char_probs

    ref_fn = utils_mod.token_to_char_probs
    tok = MagicMock(
        cls_token="<s>",  # noqa: S106
        sep_token="</s>",  # noqa: S106
        pad_token="<pad>",  # noqa: S106
    )
    text = "Hello world. Dr. Smith ran p < 0.05! Café naïve."
    tokens = [
        "<s>",
        "Hello",
        " world",
        ".",
        " Dr",
        ".",
        " Smith",
        " ran",
        " p",
        " <",
        " 0.05",
        "!",
        " Café",
        " naïve",
        ".",
        "</s>",
    ]
    offsets = [(0, 0)]
    pos = 0
    for chunk in tokens[1:-1]:
        offsets.append((pos, pos + len(chunk)))
        pos += len(chunk)
    offsets.append((0, 0))
    rng = np.random.default_rng(123)
    token_logits = rng.standard_normal((len(offsets), 3)).astype(np.float32)

    ref = ref_fn(text, tokens, token_logits, tok, offsets)
    _install_fast_token_to_char_probs()
    got = utils_mod.token_to_char_probs(text, tokens, token_logits, tok, offsets)
    assert got.shape == ref.shape
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)


def test_layout_fixed_batch_tail_padding_slices_outputs():
    """Fixed-batch padding pads partial batches to fixed_batch and slices results back."""
    from bibr.layout_onnx import PP_DOCLAYOUT_V4, OnnxLayoutBackend

    backend = object.__new__(OnnxLayoutBackend)
    backend.architecture = PP_DOCLAYOUT_V4
    backend.device = "cuda"
    backend._input_name = "image"
    backend.output_names = ("logits", "pred_boxes")
    backend.size = (8, 8)
    backend.rescale_factor = 1.0 / 255.0
    backend.image_mean = [0.0, 0.0, 0.0]
    backend.image_std = [1.0, 1.0, 1.0]
    backend.rescale_before_resize = True
    backend.threshold = 0.5
    backend._gpu_pre_session = None

    seen_shapes: list[tuple[int, ...]] = []

    class _FakeSess:
        def run(self, _out, feed):
            b = feed["image"].shape[0]
            seen_shapes.append(feed["image"].shape)
            logits = np.arange(b * 6, dtype=np.float32).reshape(b, 6)
            boxes = np.arange(b * 4, dtype=np.float32).reshape(b, 4)
            return [logits, boxes]

    backend.session = _FakeSess()
    pv = np.zeros((2, 3, 8, 8), dtype=np.float32)
    outs = backend.forward(pv, fixed_batch=4)
    assert seen_shapes == [(4, 3, 8, 8)]
    assert outs[0].shape == (2, 6)
    assert outs[1].shape == (2, 4)
    assert outs[0][1, 0] == 6.0


def test_classify_model_kind_routes_text_reference_segmenter_to_ner():
    from bibr.utils.onnx_graph_opt import _classify_model_kind, _OnnxModel

    m = _OnnxModel()
    assert _classify_model_kind("text reference segmenter", m) == "ner"
    assert _classify_model_kind("wtpsplit-sat", m) == "sat"


def test_release_unneeded_page_images_drops_pure_native_pages_only():
    from types import SimpleNamespace

    from bibr.pipeline.stages.native_text import _release_unneeded_page_images

    fs = SimpleNamespace(
        page_images=["img0", "img1", "img2", "img3"],
        layout_results=[
            [{"task_type": "text", "_native_text_used": True}],
            [{"task_type": "text", "_native_text_used": False}],
            [{"task_type": "table", "_native_text_used": True}],
            [{"task_type": "skip", "_native_text_used": True}],
        ],
    )
    released = _release_unneeded_page_images(fs, emit_figures=False, consensus_enabled=False)
    assert released == 2
    assert fs.page_images == [None, "img1", "img2", None]

    fs2 = SimpleNamespace(
        page_images=["img0"],
        layout_results=[[{"task_type": "skip", "_native_text_used": True}]],
    )
    assert _release_unneeded_page_images(fs2, emit_figures=True, consensus_enabled=False) == 0
    assert fs2.page_images == ["img0"]
    assert _release_unneeded_page_images(fs2, emit_figures=False, consensus_enabled=True) == 0
