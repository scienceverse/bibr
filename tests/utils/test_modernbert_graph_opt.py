"""Unit and ORT parity tests for ModernBERT 3D-RoPE+MHA, MatMulNBits Q8, streaming codec, and teardown fixes."""

from __future__ import annotations

import io
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from bibr.utils.onnx_graph_opt import (
    _DT_BOOL,
    _DT_FLOAT,
    _DT_INT64,
    _OPT_SCHEMA_VERSION,
    _atomic_write_model,
    _enc_attr_int,
    _enc_attr_ints,
    _enc_attr_tensor,
    _enc_ld,
    _enc_str,
    _enc_tag,
    _enc_varint,
    _make_tensor_value_info,
    _OnnxGraph,
    _OnnxInit,
    _OnnxModel,
    _OnnxNode,
    _optimize_model_inplace,
    _parse_model,
    convert_mixed_fp16_for_cuda,
    cpu_opt_cache_tag,
    fuse_modernbert_exact,
    fuse_modernbert_mha_3d,
    fuse_modernbert_rope,
    prepare_mfr_split_decoders,
    quantize_dynamic_matmul_int8,
    quantize_matmul_nbits,
    rewrite_modernbert_local_attention,
    wo_matmul_nbits_enabled,
)


def _build_modernbert_attention_model(
    *,
    hidden: int = 128,
    num_heads: int = 2,
    scale_form: str = "A",
    local_window: int | None = None,
    split_axis: int = -3,
    kt_perm: list[int] | None = None,
    expose_split_out: bool = False,
    prequant_wqkv: bool = False,
    scale_override: float | None = None,
) -> _OnnxModel:
    """Build a minimal valid opset-17 ModernBERT attention graph (Form A or B, global or local)."""
    rng = np.random.default_rng(17)
    head_dim = hidden // num_heads
    assert head_dim * num_heads == hidden
    half_d = head_dim // 2

    w_emb = rng.standard_normal((64, hidden)).astype(np.float32) * 0.2
    w_qkv = rng.standard_normal((hidden, 3 * hidden)).astype(np.float32) * 0.15
    w_o = rng.standard_normal((hidden, hidden)).astype(np.float32) * 0.15

    inits: list[_OnnxInit] = [
        _OnnxInit.from_array("w_emb", w_emb),
        _OnnxInit.from_array("w_qkv", w_qkv),
        _OnnxInit.from_array("w_o", w_o),
        _OnnxInit.from_array("c_zero", np.array(0, dtype=np.int64)),
        _OnnxInit.from_array("c_one", np.array(1, dtype=np.int64)),
        _OnnxInit.from_array("c_zero_1d", np.array([0], dtype=np.int64)),
        _OnnxInit.from_array("c_one_1d", np.array([1], dtype=np.int64)),
        _OnnxInit.from_array("c_two_1d", np.array([2], dtype=np.int64)),
        _OnnxInit.from_array("c_three_1d", np.array([3], dtype=np.int64)),
        _OnnxInit.from_array("c_head_dim_1d", np.array([head_dim], dtype=np.int64)),
        _OnnxInit.from_array("c_num_heads_1d", np.array([num_heads], dtype=np.int64)),
        _OnnxInit.from_array("c_hidden_1d", np.array([hidden], dtype=np.int64)),
        _OnnxInit.from_array("c_split3", np.array([1, 1, 1], dtype=np.int64)),
        _OnnxInit.from_array("c_sq_ax", np.array([split_axis], dtype=np.int64)),
        _OnnxInit.from_array("c_ax01", np.array([0, 1], dtype=np.int64)),
        _OnnxInit.from_array("c_ax12", np.array([1, 2], dtype=np.int64)),
        _OnnxInit.from_array("c_ax2", np.array([2], dtype=np.int64)),
        _OnnxInit.from_array("c_ax3", np.array([3], dtype=np.int64)),
        _OnnxInit.from_array("c_half_d", np.array([half_d], dtype=np.int64)),
        _OnnxInit.from_array("c_full_d", np.array([head_dim], dtype=np.int64)),
        _OnnxInit.from_array("c_zero_f", np.array(0.0, dtype=np.float32)),
        _OnnxInit.from_array("c_neg_f", np.array(-1e9, dtype=np.float32)),
        _OnnxInit.from_array(
            "inv_freq",
            (1.0 / (10000.0 ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))).reshape(
                1, half_d
            ),
        ),
    ]

    nodes: list[_OnnxNode] = [
        _OnnxNode(
            "Gather",
            ["w_emb", "input_ids"],
            ["x"],
            name="emb",
            raw_attrs=[_enc_attr_int("axis", 0)],
        ),
        _OnnxNode("Shape", ["input_ids"], ["sh_in"], name="sh_in"),
        _OnnxNode("Slice", ["sh_in", "c_zero_1d", "c_one_1d", "c_zero_1d"], ["dim_B"], name="sl_B"),
        _OnnxNode("Slice", ["sh_in", "c_one_1d", "c_two_1d", "c_zero_1d"], ["dim_S"], name="sl_S"),
        _OnnxNode(
            "Gather",
            ["sh_in", "c_one"],
            ["s_scalar"],
            name="g_s",
            raw_attrs=[_enc_attr_int("axis", 0)],
        ),
        # RoPE cos/sin (1, 1, S, D)
        _OnnxNode("Range", ["c_zero", "s_scalar", "c_one"], ["pos_1d"], name="rng_pos"),
        _OnnxNode(
            "Cast",
            ["pos_1d"],
            ["pos_f"],
            name="cast_pos",
            raw_attrs=[_enc_attr_int("to", _DT_FLOAT)],
        ),
        _OnnxNode("Unsqueeze", ["pos_f", "c_one_1d"], ["pos_col"], name="unsq_pos"),
        _OnnxNode("MatMul", ["pos_col", "inv_freq"], ["freqs"], name="mm_freq"),
        _OnnxNode(
            "Concat",
            ["freqs", "freqs"],
            ["emb_ang"],
            name="cat_freq",
            raw_attrs=[_enc_attr_int("axis", -1)],
        ),
        _OnnxNode("Cos", ["emb_ang"], ["cos_2d"], name="cos_op"),
        _OnnxNode("Sin", ["emb_ang"], ["sin_2d"], name="sin_op"),
        _OnnxNode("Unsqueeze", ["cos_2d", "c_ax01"], ["cos_4d"], name="unsq_cos"),
        _OnnxNode("Unsqueeze", ["sin_2d", "c_ax01"], ["sin_4d"], name="unsq_sin"),
        # Attention mask (global or local sliding-window)
        _OnnxNode("Greater", ["attention_mask", "c_zero"], ["am_bool"], name="am_gt"),
        _OnnxNode("Unsqueeze", ["am_bool", "c_ax12"], ["am_4d"], name="am_unsq"),
    ]

    if local_window is not None:
        inits.append(_OnnxInit.from_array("c_win", np.array(local_window, dtype=np.int64)))
        nodes.extend(
            [
                _OnnxNode("Unsqueeze", ["pos_1d", "c_one_1d"], ["pos_r"], name="pos_r"),
                _OnnxNode("Unsqueeze", ["pos_1d", "c_zero_1d"], ["pos_c"], name="pos_c"),
                _OnnxNode("Sub", ["pos_r", "pos_c"], ["dist"], name="dist_sub"),
                _OnnxNode("Abs", ["dist"], ["abs_dist"], name="dist_abs"),
                _OnnxNode("LessOrEqual", ["abs_dist", "c_win"], ["in_win"], name="dist_le"),
                _OnnxNode("Unsqueeze", ["in_win", "c_ax01"], ["in_win_4d"], name="win_unsq"),
                _OnnxNode("And", ["am_4d", "in_win_4d"], ["mask_cond"], name="mask_and"),
            ]
        )
        mask_cond = "mask_cond"
    else:
        mask_cond = "am_4d"

    nodes.append(
        _OnnxNode("Where", [mask_cond, "c_zero_f", "c_neg_f"], ["attn_mask"], name="mask_where")
    )

    # Wqkv -> Reshape(B, S, 3, H, D) -> Split(axis=split_axis) -> Squeeze -> Transpose
    nodes.extend(
        [
            _OnnxNode("MatMul", ["x", "w_qkv"], ["qkv"], name="/encoder/layers.0/attn/Wqkv/MatMul"),
            _OnnxNode(
                "Concat",
                ["dim_B", "dim_S", "c_three_1d", "c_num_heads_1d", "c_head_dim_1d"],
                ["sh_qkv5"],
                name="cat_qkv5",
                raw_attrs=[_enc_attr_int("axis", 0)],
            ),
            _OnnxNode("Reshape", ["qkv", "sh_qkv5"], ["qkv5"], name="rsh_qkv5"),
            _OnnxNode(
                "Split",
                ["qkv5", "c_split3"],
                ["q5", "k5", "v5"],
                name="split_qkv",
                raw_attrs=[_enc_attr_int("axis", split_axis)],
            ),
            _OnnxNode("Squeeze", ["q5", "c_sq_ax"], ["q4_bshd"], name="sq_q"),
            _OnnxNode("Squeeze", ["k5", "c_sq_ax"], ["k4_bshd"], name="sq_k"),
            _OnnxNode("Squeeze", ["v5", "c_sq_ax"], ["v4_bshd"], name="sq_v"),
            _OnnxNode(
                "Transpose",
                ["q4_bshd"],
                ["q4"],
                name="tr_q",
                raw_attrs=[_enc_attr_ints("perm", [0, 2, 1, 3])],
            ),
            _OnnxNode(
                "Transpose",
                ["k4_bshd"],
                ["k4"],
                name="tr_k",
                raw_attrs=[_enc_attr_ints("perm", [0, 2, 1, 3])],
            ),
            _OnnxNode(
                "Transpose",
                ["v4_bshd"],
                ["v4"],
                name="tr_v",
                raw_attrs=[_enc_attr_ints("perm", [0, 2, 1, 3])],
            ),
            # Decomposed RoPE on Q
            _OnnxNode("Slice", ["q4", "c_zero_1d", "c_half_d", "c_ax3"], ["q_lo"], name="q_sl_lo"),
            _OnnxNode("Slice", ["q4", "c_half_d", "c_full_d", "c_ax3"], ["q_hi"], name="q_sl_hi"),
            _OnnxNode("Neg", ["q_hi"], ["q_neg"], name="q_neg"),
            _OnnxNode(
                "Concat",
                ["q_neg", "q_lo"],
                ["q_rot_h"],
                name="q_cat",
                raw_attrs=[_enc_attr_int("axis", -1)],
            ),
            _OnnxNode("Mul", ["q4", "cos_4d"], ["q_c"], name="q_mc"),
            _OnnxNode("Mul", ["q_rot_h", "sin_4d"], ["q_s"], name="q_ms"),
            _OnnxNode("Add", ["q_c", "q_s"], ["q_rot"], name="q_rope_add"),
            # Decomposed RoPE on K
            _OnnxNode("Slice", ["k4", "c_zero_1d", "c_half_d", "c_ax3"], ["k_lo"], name="k_sl_lo"),
            _OnnxNode("Slice", ["k4", "c_half_d", "c_full_d", "c_ax3"], ["k_hi"], name="k_sl_hi"),
            _OnnxNode("Neg", ["k_hi"], ["k_neg"], name="k_neg"),
            _OnnxNode(
                "Concat",
                ["k_neg", "k_lo"],
                ["k_rot_h"],
                name="k_cat",
                raw_attrs=[_enc_attr_int("axis", -1)],
            ),
            _OnnxNode("Mul", ["k4", "cos_4d"], ["k_c"], name="k_mc"),
            _OnnxNode("Mul", ["k_rot_h", "sin_4d"], ["k_s"], name="k_ms"),
            _OnnxNode("Add", ["k_c", "k_s"], ["k_rot"], name="k_rope_add"),
            # K^T
            _OnnxNode(
                "Transpose",
                ["k_rot"],
                ["k_t"],
                name="tr_kt",
                raw_attrs=[_enc_attr_ints("perm", kt_perm or [0, 1, 3, 2])],
            ),
        ]
    )

    eff_scale = scale_override if scale_override is not None else 1.0 / math.sqrt(head_dim)
    if scale_form == "A":
        inits.append(_OnnxInit.from_array("c_scale", np.array(eff_scale, dtype=np.float32)))
        nodes.extend(
            [
                _OnnxNode("MatMul", ["q_rot", "k_t"], ["qk"], name="mm_qk"),
                _OnnxNode("Mul", ["qk", "c_scale"], ["qk_s"], name="mul_scale"),
            ]
        )
    else:
        s_half = math.sqrt(eff_scale)
        inits.append(_OnnxInit.from_array("c_s1", np.array(s_half, dtype=np.float32)))
        inits.append(_OnnxInit.from_array("c_s2", np.array(s_half, dtype=np.float32)))
        nodes.extend(
            [
                _OnnxNode("Mul", ["q_rot", "c_s1"], ["q_sc"], name="mul_q_s1"),
                _OnnxNode("Mul", ["k_t", "c_s2"], ["k_sc"], name="mul_k_s2"),
                _OnnxNode("MatMul", ["q_sc", "k_sc"], ["qk_s"], name="mm_qk"),
            ]
        )

    nodes.extend(
        [
            _OnnxNode("Add", ["qk_s", "attn_mask"], ["scores"], name="add_mask"),
            _OnnxNode(
                "Softmax", ["scores"], ["probs"], name="sm", raw_attrs=[_enc_attr_int("axis", -1)]
            ),
            _OnnxNode("MatMul", ["probs", "v4"], ["ctx4"], name="mm_pv"),
            _OnnxNode(
                "Transpose",
                ["ctx4"],
                ["ctx_bshd"],
                name="tr_out",
                raw_attrs=[_enc_attr_ints("perm", [0, 2, 1, 3])],
            ),
            _OnnxNode(
                "Concat",
                ["dim_B", "dim_S", "c_hidden_1d"],
                ["sh_out3"],
                name="cat_out3",
                raw_attrs=[_enc_attr_int("axis", 0)],
            ),
            _OnnxNode("Reshape", ["ctx_bshd", "sh_out3"], ["ctx3"], name="rsh_out3"),
            _OnnxNode(
                "MatMul", ["ctx3", "w_o"], ["logits"], name="/encoder/layers.0/attn/Wo/MatMul"
            ),
        ]
    )

    outputs = [_make_tensor_value_info("logits", _DT_FLOAT, ["B", "S", hidden])]
    if expose_split_out:
        outputs.append(_make_tensor_value_info("q5", _DT_FLOAT, ["B", "S", 1, num_heads, head_dim]))

    graph = _OnnxGraph(
        name="synthetic_modernbert_attn",
        nodes=nodes,
        initializers=inits,
        inputs=[
            _make_tensor_value_info("input_ids", _DT_INT64, ["B", "S"]),
            _make_tensor_value_info("attention_mask", _DT_INT64, ["B", "S"]),
        ],
        outputs=outputs,
    )
    model = _OnnxModel(ir_version=9, opsets=[("", 17)], graph=graph)
    if prequant_wqkv:
        assert (
            quantize_dynamic_matmul_int8(model.graph, exclude_substrings=("/wo/",), min_dim=64) == 1
        )
    return model


def _run_ort(
    raw: bytes, feeds: dict[str, np.ndarray], *, exact_int8: bool = False
) -> list[np.ndarray]:
    ort = pytest.importorskip("onnxruntime")
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    if exact_int8:
        so.add_session_config_entry("session.x64quantprecision", "1")
    sess = ort.InferenceSession(raw, sess_options=so, providers=["CPUExecutionProvider"])
    return [np.asarray(o) for o in sess.run(None, feeds)]


def test_encode_to_stream_matches_encode_byte_for_byte(tmp_path: Path):
    """Streaming protobuf encoder matches in-memory encode() identically and frees buffers."""
    model = _build_modernbert_attention_model(hidden=128, num_heads=2, scale_form="A")
    # Mix raw_bytes initializers, decoded ndarray initializers, and 0-d scalars.
    roundtripped = _parse_model(model.encode(keep_value_info=True))
    _ = roundtripped.graph.initializers[0].to_array()  # decoded + raw_bytes cleared
    assert roundtripped.graph.initializers[0].raw_bytes is None
    assert roundtripped.graph.initializers[1].raw_bytes is not None  # untouched raw_bytes

    for keep_vi in (False, True):
        expected = roundtripped.encode(keep_value_info=keep_vi)
        buf = io.BytesIO()
        roundtripped.encode_to_stream(buf, keep_value_info=keep_vi, release=False)
        assert buf.getvalue() == expected

    # Atomic write with release=True writes identical bytes and clears initializer payloads.
    out_path = tmp_path / "streamed.onnx"
    expected_final = roundtripped.encode(keep_value_info=False)
    _atomic_write_model(out_path, roundtripped, keep_value_info=False, release=True)
    assert out_path.read_bytes() == expected_final
    assert all(i.raw_bytes is None and i._arr is None for i in roundtripped.graph.initializers)


@pytest.mark.parametrize("scale_form", ["A", "B"])
@pytest.mark.parametrize("prequant_wqkv", [False, True])
def test_fuse_modernbert_mha_3d_exact_parity_on_padded_batch(scale_form: str, prequant_wqkv: bool):
    """3D RoPE + MultiHeadAttention matches decomposed attention bit-accurately on padded batches."""
    pytest.importorskip("onnxruntime")
    model = _build_modernbert_attention_model(
        hidden=128, num_heads=2, scale_form=scale_form, prequant_wqkv=prequant_wqkv
    )
    raw_src = model.encode(keep_value_info=False)

    m_opt = _parse_model(raw_src)
    assert fuse_modernbert_rope(m_opt) == 2
    assert fuse_modernbert_mha_3d(m_opt) == 1
    assert any(n.op_type == "MultiHeadAttention" for n in m_opt.graph.nodes)
    assert not any(n.op_type == "Transpose" for n in m_opt.graph.nodes)

    rng = np.random.default_rng(99)
    ids = rng.integers(0, 64, size=(3, 24), dtype=np.int64)
    am = np.ones((3, 24), dtype=np.int64)
    am[1, 15:] = 0
    am[2, 9:] = 0
    feeds = {"input_ids": ids, "attention_mask": am}

    ref = _run_ort(raw_src, feeds)[0]
    got = _run_ort(m_opt.encode(keep_value_info=False), feeds)[0]
    valid = am.astype(bool)
    assert float(np.max(np.abs(got[valid] - ref[valid]))) < 1e-5
    assert float(np.max(np.abs(got - ref))) < 1e-5


def test_fuse_modernbert_mha_3d_fail_closed_guards():
    """MHA fusion refuses local/causal masks, escaping intermediates, wrong/missing perms, and bad scale."""
    # Local sliding-window layer stays untouched
    m_local = _build_modernbert_attention_model(local_window=16)
    assert fuse_modernbert_rope(m_local) == 2
    assert fuse_modernbert_mha_3d(m_local) == 0

    # Causal mask (dynamic-vs-dynamic GreaterOrEqual(q_pos, k_pos)) must be rejected!
    m_causal = _build_modernbert_attention_model(local_window=16)
    for n in m_causal.graph.nodes:
        if n.op_type == "LessOrEqual":
            n.op_type = "GreaterOrEqual"
            n.inputs = ["pos_r", "pos_c"]
            n.mark_dirty()
    assert fuse_modernbert_rope(m_causal) == 2
    assert fuse_modernbert_mha_3d(m_causal) == 0

    # Window written with Less (not LessOrEqual) must also be rejected!
    m_less = _build_modernbert_attention_model(local_window=16)
    for n in m_less.graph.nodes:
        if n.op_type == "LessOrEqual":
            n.op_type = "Less"
            n.mark_dirty()
    assert fuse_modernbert_rope(m_less) == 2
    assert fuse_modernbert_mha_3d(m_less) == 0

    # Escaping Split output
    m_esc = _build_modernbert_attention_model(expose_split_out=True)
    assert fuse_modernbert_rope(m_esc) == 2
    assert fuse_modernbert_mha_3d(m_esc) == 0

    # Non-standard K^T transpose perm
    m_perm = _build_modernbert_attention_model(kt_perm=[0, 2, 1, 3])
    assert fuse_modernbert_rope(m_perm) == 2
    assert fuse_modernbert_mha_3d(m_perm) == 0

    # Missing perm attribute on K^T Transpose (ONNX default reverses all dims [3,2,1,0])
    m_noperm = _build_modernbert_attention_model()
    for n in m_noperm.graph.nodes:
        if n.name == "tr_kt":
            n.raw_attrs = []
            n.mark_dirty()
    assert fuse_modernbert_rope(m_noperm) == 2
    assert fuse_modernbert_mha_3d(m_noperm) == 0

    # Mismatched scale constant
    m_bad_scale = _build_modernbert_attention_model(scale_override=0.5)
    assert fuse_modernbert_rope(m_bad_scale) == 2
    assert fuse_modernbert_mha_3d(m_bad_scale) == 0


def test_rewrite_modernbert_local_attention_form_b_and_ref_seg_routing():
    """Form-B sliding-window local attention rewrites accurately and routes text ref segmenter."""
    pytest.importorskip("onnxruntime")
    model = _build_modernbert_attention_model(
        hidden=128, num_heads=2, scale_form="B", local_window=16
    )
    raw_src = model.encode(keep_value_info=False)

    m_opt = _parse_model(raw_src)
    assert fuse_modernbert_rope(m_opt) == 2
    assert rewrite_modernbert_local_attention(m_opt, min_layers=1) == 1
    assert any(n.name.startswith("__gopt_lwa_") for n in m_opt.graph.nodes)

    rng = np.random.default_rng(7)
    ids = rng.integers(0, 64, size=(2, 40), dtype=np.int64)
    am = np.ones((2, 40), dtype=np.int64)
    am[1, 25:] = 0
    feeds = {"input_ids": ids, "attention_mask": am}
    ref = _run_ort(raw_src, feeds)[0]
    got = _run_ort(m_opt.encode(keep_value_info=False), feeds)[0]
    valid = am.astype(bool)
    assert float(np.max(np.abs(got[valid] - ref[valid]))) < 1e-5

    # Verify _optimize_model_inplace only applies local-window banding to text reference segmenter
    m_ner = _parse_model(raw_src)
    _optimize_model_inplace(
        m_ner, kind="ner", target_device="cpu", model_name="NER reference parser (ONNX)"
    )
    assert not any(n.name.startswith("__gopt_lwa_") for n in m_ner.graph.nodes)

    # With min_layers=4 default, verify routing flag via a 4-layer patch on rewrite_modernbert_local_attention
    m_seg = _parse_model(raw_src)
    with patch(
        "bibr.utils.onnx_graph_opt.rewrite_modernbert_local_attention",
        side_effect=lambda mod: rewrite_modernbert_local_attention(mod, min_layers=1),
    ) as mock_lwa:
        _optimize_model_inplace(
            m_seg, kind="ner", target_device="cpu", model_name="text reference segmenter"
        )
        assert mock_lwa.call_count == 1
        assert any(n.name.startswith("__gopt_lwa_") for n in m_seg.graph.nodes)


def test_quantize_matmul_nbits_parity_non_multiple_k_and_exact_int8(monkeypatch, tmp_path: Path):
    """MatMulNBits Q8 handles non-multiple-of-64 K, exact-INT8 mode, guards, and env/cache tags."""
    pytest.importorskip("onnxruntime")
    rng = np.random.default_rng(2026)
    k_dim, n_dim = 150, 128  # 150 is intentionally not a multiple of block_size=64
    w_wo = rng.standard_normal((k_dim, n_dim)).astype(np.float32) * 0.2
    w_head = rng.standard_normal((n_dim, 8)).astype(np.float32) * 0.2
    w_nan = w_wo.copy()
    w_nan[0, 0] = np.nan

    g = _OnnxGraph(
        name="wo_test",
        nodes=[
            _OnnxNode("MatMul", ["x", "w_wo"], ["h"], name="/encoder/layers.0/mlp/Wo/MatMul"),
            _OnnxNode("MatMul", ["h", "w_head"], ["y"], name="/classifier/head/MatMul"),
        ],
        initializers=[
            _OnnxInit.from_array("w_wo", w_wo),
            _OnnxInit.from_array("w_head", w_head),
        ],
        inputs=[_make_tensor_value_info("x", _DT_FLOAT, ["B", "S", k_dim])],
        outputs=[_make_tensor_value_info("y", _DT_FLOAT, ["B", "S", 8])],
    )
    m_src = _OnnxModel(ir_version=9, opsets=[("", 17)], graph=g)
    raw_src = m_src.encode(keep_value_info=False)

    m_q = _parse_model(raw_src)
    assert (
        quantize_matmul_nbits(
            m_q, bits=8, block_size=64, accuracy_level=4, include_substrings=("/mlp/wo/",)
        )
        == 1
    )
    nb_nodes = [n for n in m_q.graph.nodes if n.op_type == "MatMulNBits"]
    assert len(nb_nodes) == 1 and nb_nodes[0].domain == "com.microsoft"
    assert any(
        n.op_type == "MatMul" and n.name == "/classifier/head/MatMul" for n in m_q.graph.nodes
    )

    x = rng.standard_normal((2, 16, k_dim)).astype(np.float32)
    ref = _run_ort(raw_src, {"x": x})[0]
    raw_q = m_q.encode(keep_value_info=False)
    got = _run_ort(raw_q, {"x": x})[0]
    got_exact = _run_ort(raw_q, {"x": x}, exact_int8=True)[0]
    rel_err = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
    rel_err_exact = float(np.max(np.abs(got_exact - ref)) / np.max(np.abs(ref)))
    assert rel_err < 0.02
    assert rel_err_exact < 0.02
    assert np.allclose(got, got_exact, atol=1e-4)

    # Non-finite weight fails closed
    g_nan = _OnnxGraph(
        name="nan_test",
        nodes=[_OnnxNode("MatMul", ["x", "w_nan"], ["h"], name="/encoder/layers.0/mlp/Wo/MatMul")],
        initializers=[_OnnxInit.from_array("w_nan", w_nan)],
        inputs=[_make_tensor_value_info("x", _DT_FLOAT, ["B", "S", k_dim])],
        outputs=[_make_tensor_value_info("h", _DT_FLOAT, ["B", "S", n_dim])],
    )
    assert quantize_matmul_nbits(_OnnxModel(ir_version=9, opsets=[("", 17)], graph=g_nan)) == 0

    with pytest.raises(ValueError, match="Unsupported MatMulNBits"):
        quantize_matmul_nbits(_parse_model(raw_src), bits=3)

    # Env toggle and canonical cpu_opt_cache_tag deduplication
    dummy = tmp_path / "m.onnx"
    dummy.write_bytes(b"\x00" * 16)
    monkeypatch.setenv("BIBR_ONNX_GRAPH_OPT_FORCE_SMALL", "1")
    monkeypatch.setenv("BIBR_CPU_INT8", "1")
    monkeypatch.setenv("BIBR_CPU_WO_NBITS", "1")
    assert wo_matmul_nbits_enabled()
    tag_main = cpu_opt_cache_tag(dummy, model_name="section classifier (ONNX)")
    tag_fallback = cpu_opt_cache_tag(dummy, model_name="section classifier (ONNX, CPU)")
    assert tag_main == tag_fallback
    assert tag_main == f"{_OPT_SCHEMA_VERSION}|int8=1|section_cls|wonb8=1"

    monkeypatch.setenv("BIBR_CPU_WO_NBITS", "0")
    assert not wo_matmul_nbits_enabled()
    tag_off = cpu_opt_cache_tag(dummy, model_name="section classifier (ONNX)")
    assert tag_off == f"{_OPT_SCHEMA_VERSION}|int8=1|section_cls|wonb8=0"
    assert tag_off != tag_main

    # NER parser vs text reference segmenter get distinct cache tags (lwa vs no-lwa)
    assert cpu_opt_cache_tag(dummy, model_name="NER reference parser (ONNX)") == (
        cpu_opt_cache_tag(dummy, model_name="NER reference parser (ONNX, CPU)")
    )
    assert cpu_opt_cache_tag(dummy, model_name="text reference segmenter") != (
        cpu_opt_cache_tag(dummy, model_name="NER reference parser (ONNX)")
    )


def test_drop_isnan_where_fails_closed_without_clamped_neginf():
    """Softmax -> IsNaN -> Where is preserved if no -inf/-FLT_MAX constant was clamped."""
    g = _OnnxGraph(
        name="no_neginf",
        nodes=[
            _OnnxNode("Softmax", ["x"], ["sm"], name="sm", raw_attrs=[_enc_attr_int("axis", -1)]),
            _OnnxNode("IsNaN", ["sm"], ["is_nan"], name="isnan"),
            _OnnxNode("Where", ["is_nan", "zero", "sm"], ["y"], name="clean"),
        ],
        initializers=[_OnnxInit.from_array("zero", np.float32(0.0))],
        inputs=[_make_tensor_value_info("x", _DT_FLOAT, [2, 8])],
        outputs=[_make_tensor_value_info("y", _DT_FLOAT, [2, 8])],
    )
    m = _OnnxModel(ir_version=9, opsets=[("", 17)], graph=g)
    stats = fuse_modernbert_exact(
        m, exact_gelu=False, drop_isnan_where=True, dedup_mask_where=False
    )
    assert stats["drop_isnan_where"] == 0
    assert any(n.op_type == "IsNaN" for n in m.graph.nodes)


def test_convert_mixed_fp16_guards_overflow_and_non_init_bias():
    """CUDA mixed-FP16 skips weights >= 60000, non-finite weights, and non-initializer Conv bias."""
    w_big = np.full((64, 64), 70000.0, dtype=np.float32)
    w_ok = np.ones((64, 64), dtype=np.float32) * 0.1
    cw_ok = np.ones((8, 8, 3, 3), dtype=np.float32) * 0.1
    g = _OnnxGraph(
        name="fp16_guard",
        nodes=[
            _OnnxNode("MatMul", ["x", "w_big"], ["h1"], name="mm_big"),
            _OnnxNode("MatMul", ["h1", "w_ok"], ["h2"], name="mm_ok"),
            _OnnxNode(
                "Constant",
                [],
                ["dyn_b"],
                name="c_bias",
                raw_attrs=[_enc_attr_tensor("value", np.zeros((8,), dtype=np.float32))],
            ),
            _OnnxNode("Conv", ["img", "cw_ok", "dyn_b"], ["c_out"], name="conv_noninit_b"),
        ],
        initializers=[
            _OnnxInit.from_array("w_big", w_big),
            _OnnxInit.from_array("w_ok", w_ok),
            _OnnxInit.from_array("cw_ok", cw_ok),
        ],
        inputs=[
            _make_tensor_value_info("x", _DT_FLOAT, [1, 4, 64]),
            _make_tensor_value_info("img", _DT_FLOAT, [1, 8, 8, 8]),
        ],
        outputs=[
            _make_tensor_value_info("h2", _DT_FLOAT, [1, 4, 64]),
            _make_tensor_value_info("c_out", _DT_FLOAT, [1, 8, 6, 6]),
        ],
    )
    nc, nm = convert_mixed_fp16_for_cuda(
        g, include_conv=True, include_matmul=True, min_matmul_dim=64
    )
    assert nc == 0 and nm == 1
    assert any(n.name == "mm_big" for n in g.nodes)
    assert any(n.name == "mm_ok_f16" for n in g.nodes)
    assert any(n.name == "conv_noninit_b" for n in g.nodes)


def test_unload_all_ref_models_and_openvino_nncf_version_key(tmp_path: Path):
    """unload_all_ref_models clears all ref singletons; OpenVINO IR cache key includes NNCF version."""
    from bibr.extract import ref_models
    from bibr.utils.openvino_runtime import _compressed_ir_path

    with ref_models._LOAD_LOCK:
        saved = dict(ref_models._LOADED)
    try:
        with ref_models._LOAD_LOCK:
            ref_models._LOADED["NER_PARSER_CKPT"] = (("k1",), object())
            ref_models._LOADED["REF_TEXT_SEG_MODEL_ID"] = (("k2",), object())
            ref_models._LOADED["REF_GEOM_TAGGER_MODEL_ID"] = (("k3",), object())
        ref_models.unload_ner_parser()
        assert "NER_PARSER_CKPT" not in ref_models._LOADED
        assert "REF_TEXT_SEG_MODEL_ID" in ref_models._LOADED
        ref_models.unload_all_ref_models()
        assert ref_models._LOADED == {}
    finally:
        with ref_models._LOAD_LOCK:
            ref_models._LOADED.clear()
            ref_models._LOADED.update(saved)

    dummy = tmp_path / "ov_model.onnx"
    dummy.write_bytes(b"onnx-placeholder")
    p1 = _compressed_ir_path(dummy, "2025.1.0", nncf_version="2.15.0")
    p2 = _compressed_ir_path(dummy, "2025.1.0", nncf_version="2.16.0")
    assert p1 != p2


def test_encode_to_stream_all_dtypes_scalars_and_empty_arrays():
    """Zero-copy uint8 view streaming works for float16, bool, scalars, and empty arrays."""
    arrays = [
        ("f32", np.array([[1.5, -2.5]], dtype=np.float32)),
        ("f16", np.array([[1.5, -2.5]], dtype=np.float16)),
        ("f64", np.array([3.14159], dtype=np.float64)),
        ("u8", np.array([0, 128, 255], dtype=np.uint8)),
        ("i8", np.array([-128, 0, 127], dtype=np.int8)),
        ("i32", np.array([-1000, 1000], dtype=np.int32)),
        ("i64", np.array([1, 2, 3], dtype=np.int64)),
        ("bool", np.array([True, False, True], dtype=np.bool_)),
        ("scalar_f16", np.float16(0.5)),
        ("scalar_bool", np.bool_(True)),
        ("empty_f16", np.empty((0, 4), dtype=np.float16)),
    ]
    inits = [_OnnxInit.from_array(nm, a) for nm, a in arrays]
    m = _OnnxModel(ir_version=9, opsets=[("", 17)], graph=_OnnxGraph(name="dt", initializers=inits))
    expected = m.encode(keep_value_info=False)
    buf = io.BytesIO()
    m.encode_to_stream(buf, keep_value_info=False, release=True)
    assert buf.getvalue() == expected


def test_prepare_mfr_split_decoders_shared_top_level_inits(monkeypatch, tmp_path: Path):
    """Splitting an If decoder whose branches share top-level initializers writes both files cleanly."""
    pytest.importorskip("onnxruntime")
    monkeypatch.setenv("BIBR_ORT_CACHE_DIR", str(tmp_path / "cache"))
    w_shared = np.eye(4, dtype=np.float32) * 2.0

    def _enc_attr_graph(name: str, g: _OnnxGraph) -> bytes:
        return _enc_str(1, name) + _enc_ld(6, g.encode()) + _enc_tag(20, 0) + _enc_varint(5)

    else_g = _OnnxGraph(
        name="else_b",
        nodes=[_OnnxNode("MatMul", ["x", "w_shared"], ["logits_e"], name="mm_e")],
        outputs=[_make_tensor_value_info("logits_e", _DT_FLOAT, [1, 1, 4])],
    )
    then_g = _OnnxGraph(
        name="then_b",
        nodes=[_OnnxNode("MatMul", ["x", "w_shared"], ["logits_t"], name="mm_t")],
        outputs=[_make_tensor_value_info("logits_t", _DT_FLOAT, [1, 1, 4])],
    )
    top_g = _OnnxGraph(
        name="merged_dec",
        nodes=[
            _OnnxNode(
                "If",
                ["use_cache"],
                ["logits"],
                name="dec_if",
                raw_attrs=[
                    _enc_attr_graph("else_branch", else_g),
                    _enc_attr_graph("then_branch", then_g),
                ],
            )
        ],
        initializers=[_OnnxInit.from_array("w_shared", w_shared)],
        inputs=[
            _make_tensor_value_info("use_cache", _DT_BOOL, []),
            _make_tensor_value_info("x", _DT_FLOAT, [1, 1, 4]),
        ],
        outputs=[_make_tensor_value_info("logits", _DT_FLOAT, [1, 1, 4])],
    )
    merged_path = tmp_path / "decoder_model_merged.onnx"
    merged_path.write_bytes(_OnnxModel(ir_version=9, opsets=[("", 17)], graph=top_g).encode())

    split = prepare_mfr_split_decoders(merged_path, target_device="cpu", append_argmax=True)
    assert split is not None
    pre_path, stp_path = split
    assert pre_path.is_file() and pre_path.stat().st_size > 0
    assert stp_path.is_file() and stp_path.stat().st_size > 0

    x = np.array([[[0.1, 0.9, 0.2, 0.3]]], dtype=np.float32)
    assert int(_run_ort(pre_path.read_bytes(), {"x": x})[0].reshape(-1)[0]) == 1
    assert int(_run_ort(stp_path.read_bytes(), {"x": x})[0].reshape(-1)[0]) == 1


def test_quantize_matmul_nbits_single_sign_blocks_and_ort_version_gate(monkeypatch):
    """Single-sign / constant nonzero blocks decode accurately and old ORT versions fail closed."""
    pytest.importorskip("onnxruntime")
    # Block 0: all-positive [1.0, 1.1]; Block 1: constant 2.0 (previously clipped zero point!)
    w = np.empty((128, 128), dtype=np.float32)
    w[:64, :] = np.linspace(1.0, 1.1, 64, dtype=np.float32)[:, None]
    w[64:, :] = 2.0
    g = _OnnxGraph(
        name="single_sign_nb8",
        nodes=[_OnnxNode("MatMul", ["x", "w"], ["y"], name="/encoder/layers.0/mlp/Wo/MatMul")],
        initializers=[_OnnxInit.from_array("w", w)],
        inputs=[_make_tensor_value_info("x", _DT_FLOAT, [1, 4, 128])],
        outputs=[_make_tensor_value_info("y", _DT_FLOAT, [1, 4, 128])],
    )
    raw_src = _OnnxModel(ir_version=9, opsets=[("", 17)], graph=g).encode()
    x = np.ones((1, 4, 128), dtype=np.float32) * 0.1
    ref = _run_ort(raw_src, {"x": x})[0]
    for acc_lvl in (4, 1):
        m_q = _parse_model(raw_src)
        assert quantize_matmul_nbits(m_q, bits=8, block_size=64, accuracy_level=acc_lvl) == 1
        got = _run_ort(m_q.encode(), {"x": x})[0]
        assert float(np.max(np.abs(got - ref))) < 0.2

    # Old ORT version (< 1.22) disables wo_matmul_nbits_enabled() cleanly
    from types import SimpleNamespace

    fake_old_ort = SimpleNamespace(__version__="1.20.1")
    monkeypatch.setenv("BIBR_CPU_INT8", "1")
    monkeypatch.setenv("BIBR_CPU_WO_NBITS", "1")
    assert not wo_matmul_nbits_enabled(fake_old_ort)


def test_create_session_cold_and_warm_prepack_cache_parity(monkeypatch, tmp_path: Path):
    """Production create_session path (cold prepack build + warm mmap reload) matches reference."""
    pytest.importorskip("onnxruntime")
    from bibr.utils.onnx_providers import create_session

    monkeypatch.setenv("BIBR_ORT_CACHE_DIR", str(tmp_path / "ort_cache"))
    monkeypatch.setenv("BIBR_ONNX_GRAPH_OPT_FORCE_SMALL", "1")
    model = _build_modernbert_attention_model(hidden=128, num_heads=2, scale_form="B")
    src_path = tmp_path / "section_synth.onnx"
    raw_src = model.encode(keep_value_info=False)
    src_path.write_bytes(raw_src)

    rng = np.random.default_rng(31)
    ids = rng.integers(0, 64, size=(2, 20), dtype=np.int64)
    am = np.ones((2, 20), dtype=np.int64)
    am[1, 12:] = 0
    feeds = {"input_ids": ids, "attention_mask": am}
    ref = _run_ort(raw_src, feeds)[0]

    # Cold cache build through create_session
    sess_cold, dev1 = create_session(
        src_path,
        device="cpu",
        model_name="NER reference parser (ONNX)",
        allow_openvino=False,
        allow_mlx=False,
    )
    assert dev1 == "cpu"
    out_cold = np.asarray(sess_cold.run(None, feeds)[0])
    del sess_cold

    # Warm mmap reload from prepack cache
    sess_warm, dev2 = create_session(
        src_path,
        device="cpu",
        model_name="NER reference parser (ONNX)",
        allow_openvino=False,
        allow_mlx=False,
    )
    assert dev2 == "cpu"
    out_warm = np.asarray(sess_warm.run(None, feeds)[0])
    del sess_warm

    assert np.array_equal(out_cold, out_warm)
    # Quantized INT8 MatMuls match FP32 reference closely
    valid = am.astype(bool)
    assert float(np.max(np.abs(out_warm[valid] - ref[valid]))) < 0.15


def test_cpu_inference_pool_covers_sat_workers_on_8_and_12_cpu_hosts(monkeypatch):
    """Shared CPU DP pool sizes up to cover SaT's 2-thread sessions on 8-18 CPU hosts."""
    import bibr.utils.onnx_providers as op

    monkeypatch.setattr(op, "_cpu_inference_pool", None)
    monkeypatch.setattr(op, "_cpu_inference_pool_workers", 0)
    monkeypatch.setattr(op, "_onnx_thread_settings", lambda: (0, False))
    created = []
    try:
        monkeypatch.setattr(op, "available_cpu_count", lambda: 12)
        pool12 = op.get_cpu_inference_pool()
        created.append(pool12)
        assert pool12._max_workers == 6  # covers cpu_data_parallel_workers(2, cap=8) == 6
        monkeypatch.setattr(op, "available_cpu_count", lambda: 8)
        pool8 = op.get_cpu_inference_pool()
        created.append(pool8)
        assert pool8._max_workers == 4  # covers cpu_data_parallel_workers(2, cap=8) == 4
    finally:
        for p in created:
            p.shutdown(wait=False)
