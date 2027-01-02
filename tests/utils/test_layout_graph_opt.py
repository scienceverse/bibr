"""Unit and numerical parity tests for PP-DocLayoutV4 graph rewrites and selective QDQ INT8."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from bibr.utils._layout_v4_calib import (
    PINNED_LAYOUT_V4_BYTES,
    PINNED_LAYOUT_V4_FINGERPRINTS,
    get_pinned_layout_v4_qdq_ranges,
)
from bibr.utils.onnx_graph_opt import (
    _DT_FLOAT,
    _DT_INT64,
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
    _parse_model,
    convert_mixed_fp16_for_cuda,
    cpu_opt_cache_tag,
    fold_conv_mul_add,
    fold_layout_embedder_pads,
    fuse_layout_repvgg_blocks,
    get_lossless_layout_model_path,
    hoist_layout_enc_bbox_head,
    layout_cpu_int8_enabled,
    propagate_fp16_chains,
    prune_layout_unused_outputs,
    quantize_layout_qdq_cpu,
)


def _enc_attr_str(name: str, val: str) -> bytes:
    return _enc_str(1, name) + _enc_ld(4, val.encode("utf-8")) + _enc_tag(20, 0) + _enc_varint(3)


def _run_ort(
    raw_bytes: bytes, feed: dict[str, np.ndarray], *, extra_cfg: dict[str, str] | None = None
):
    ort = pytest.importorskip("onnxruntime")
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = 1
    if extra_cfg:
        for k, v in extra_cfg.items():
            so.add_session_config_entry(k, v)
    sess = ort.InferenceSession(raw_bytes, sess_options=so, providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    return dict(zip(names, sess.run(names, feed), strict=True))


def test_prune_layout_unused_outputs_drops_warp_params_and_fails_closed() -> None:
    def _make(outputs: list[str]) -> _OnnxModel:
        inits = [_OnnxInit.from_array("w_warp", np.ones((2, 2), dtype=np.float32))]
        nodes = [
            _OnnxNode("Identity", ["x"], ["logits"], name="id_l"),
            _OnnxNode("Identity", ["x"], ["pred_boxes"], name="id_b"),
            _OnnxNode("Identity", ["x"], ["relative_order_logits"], name="id_r"),
            _OnnxNode("Identity", ["x"], ["successor_order_logits"], name="id_s"),
            _OnnxNode("MatMul", ["x", "w_warp"], ["warp_params"], name="/deform_head/MatMul"),
        ]
        g = _OnnxGraph(
            name="v4_prune",
            nodes=nodes,
            initializers=inits,
            inputs=[_make_tensor_value_info("x", _DT_FLOAT, [1, 2])],
            outputs=[_make_tensor_value_info(o, _DT_FLOAT, [1, 2]) for o in outputs],
        )
        return _OnnxModel(ir_version=8, opsets=[("", 17)], graph=g)

    m = _make(
        ["logits", "pred_boxes", "relative_order_logits", "successor_order_logits", "warp_params"]
    )
    assert prune_layout_unused_outputs(m.graph) is True
    assert [o.name for o in m.graph.outputs] == [
        "logits",
        "pred_boxes",
        "relative_order_logits",
        "successor_order_logits",
    ]
    assert not any(n.name == "/deform_head/MatMul" for n in m.graph.nodes)
    assert not any(i.name == "w_warp" for i in m.graph.initializers)

    # Fail closed if a required output is missing.
    m_partial = _make(["logits", "pred_boxes", "warp_params"])
    assert prune_layout_unused_outputs(m_partial.graph) is False
    assert any(o.name == "warp_params" for o in m_partial.graph.outputs)


def test_hoist_layout_enc_bbox_head_bit_exact_multibatch_and_fail_closed() -> None:
    """Verify bit-exactness across batch B=3 with distinct TopK indices per page."""
    rng = np.random.default_rng(7)
    batch, n_tok, k_top, dim = 3, 32, 6, 8
    w0 = rng.standard_normal((dim, dim)).astype(np.float32) * 0.2
    b0 = rng.standard_normal((dim,)).astype(np.float32) * 0.1
    w1 = rng.standard_normal((dim, dim)).astype(np.float32) * 0.2
    b1 = rng.standard_normal((dim,)).astype(np.float32) * 0.1
    w2 = rng.standard_normal((dim, 4)).astype(np.float32) * 0.2
    b2 = rng.standard_normal((4,)).astype(np.float32) * 0.1
    # Anchors intentionally have batch dim == 1 (matching PP-DocLayoutV4 Where_51).
    anchors = rng.standard_normal((1, n_tok, 4)).astype(np.float32) * 0.1
    topk_2d = np.array(
        [
            [0, 5, 11, 17, 23, 31],
            [30, 22, 14, 9, 3, 1],
            [7, 8, 12, 19, 25, 29],
        ],
        dtype=np.int64,
    )

    enc_ln_out = "/inner/model/enc_output/enc_output.1/LayerNormalization_output_0"

    def _build(*, leak_add39: bool = False, mismatch_topk: bool = False) -> _OnnxModel:
        inits = [
            _OnnxInit.from_array("w0", w0),
            _OnnxInit.from_array("b0", b0),
            _OnnxInit.from_array("w1", w1),
            _OnnxInit.from_array("b1", b1),
            _OnnxInit.from_array("w2", w2),
            _OnnxInit.from_array("b2", b2),
            _OnnxInit.from_array("anchors", anchors),
            _OnnxInit.from_array("unsq_ax", np.array([2], dtype=np.int64)),
            _OnnxInit.from_array("exp_shape", np.array([1, 1, 1], dtype=np.int64)),
            _OnnxInit.from_array("tile_box", np.array([1, 1, 4], dtype=np.int64)),
            _OnnxInit.from_array("tile_feat", np.array([1, 1, dim], dtype=np.int64)),
            _OnnxInit.from_array("idx_2", np.array(2, dtype=np.int64)),
        ]
        nodes = [
            _OnnxNode("Identity", ["x"], [enc_ln_out], name="enc_ln"),
            _OnnxNode(
                "Unsqueeze", ["topk_idx", "unsq_ax"], ["u_idx"], name="/inner/model/Unsqueeze_63"
            ),
            _OnnxNode("Expand", ["u_idx", "exp_shape"], ["e_box"], name="/inner/model/Expand_69"),
            _OnnxNode("Tile", ["e_box", "tile_box"], ["t_box"], name="/inner/model/Tile"),
            _OnnxNode(
                "Unsqueeze",
                ["topk_idx_other" if mismatch_topk else "topk_idx", "unsq_ax"],
                ["u_idx_f"],
                name="/inner/model/Unsqueeze_63_f",
            ),
            _OnnxNode(
                "Expand", ["u_idx_f", "exp_shape"], ["e_feat"], name="/inner/model/Expand_70"
            ),
            _OnnxNode("Tile", ["e_feat", "tile_feat"], ["t_feat"], name="/inner/model/Tile_1"),
            _OnnxNode(
                "MatMul",
                [enc_ln_out, "w0"],
                ["h0m"],
                name="/inner/model/enc_bbox_head/layers.0/MatMul",
            ),
            _OnnxNode(
                "Add", ["h0m", "b0"], ["h0a"], name="/inner/model/enc_bbox_head/layers.0/Add"
            ),
            _OnnxNode("Relu", ["h0a"], ["h0r"], name="/inner/model/enc_bbox_head/Relu"),
            _OnnxNode(
                "MatMul", ["h0r", "w1"], ["h1m"], name="/inner/model/enc_bbox_head/layers.1/MatMul"
            ),
            _OnnxNode(
                "Add", ["h1m", "b1"], ["h1a"], name="/inner/model/enc_bbox_head/layers.1/Add"
            ),
            _OnnxNode("Relu", ["h1a"], ["h1r"], name="/inner/model/enc_bbox_head/Relu_1"),
            _OnnxNode(
                "MatMul", ["h1r", "w2"], ["h2m"], name="/inner/model/enc_bbox_head/layers.2/MatMul"
            ),
            _OnnxNode(
                "Add", ["h2m", "b2"], ["h2a"], name="/inner/model/enc_bbox_head/layers.2/Add"
            ),
            _OnnxNode("Add", ["h2a", "anchors"], ["all_boxes"], name="/inner/model/Add_39"),
            # Auxiliary Shape node that feeds only into ge_box (must prune cleanly).
            _OnnxNode("Shape", ["all_boxes"], ["box_shape"], name="/inner/model/Shape_102"),
            _OnnxNode(
                "Gather",
                ["box_shape", "idx_2"],
                ["box_dim2"],
                name="/inner/model/Gather_18",
                raw_attrs=[_enc_attr_int("axis", 0)],
            ),
            _OnnxNode(
                "GatherElements",
                ["all_boxes", "t_box"],
                ["top_boxes"],
                name="/inner/model/GatherElements",
                raw_attrs=[_enc_attr_int("axis", 1)],
            ),
            _OnnxNode(
                "GatherElements",
                [enc_ln_out, "t_feat"],
                ["top_feats"],
                name="/inner/model/GatherElements_1",
                raw_attrs=[_enc_attr_int("axis", 1)],
            ),
        ]
        inputs = [
            _make_tensor_value_info("x", _DT_FLOAT, ["B", n_tok, dim]),
            _make_tensor_value_info("topk_idx", _DT_INT64, ["B", k_top]),
        ]
        if mismatch_topk:
            inputs.append(_make_tensor_value_info("topk_idx_other", _DT_INT64, ["B", k_top]))
        outs = [
            _make_tensor_value_info("top_boxes", _DT_FLOAT, ["B", k_top, 4]),
            _make_tensor_value_info("top_feats", _DT_FLOAT, ["B", k_top, dim]),
        ]
        if leak_add39:
            nodes.append(_OnnxNode("Identity", ["all_boxes"], ["leaked"], name="leak_node"))
            outs.append(_make_tensor_value_info("leaked", _DT_FLOAT, ["B", n_tok, 4]))
        g = _OnnxGraph(
            name="v4_hoist",
            nodes=nodes,
            initializers=inits,
            inputs=inputs,
            outputs=outs,
        )
        return _OnnxModel(ir_version=8, opsets=[("", 17)], graph=g)

    m_orig = _build()
    m_opt = _build()
    with patch.dict(sys.modules, {"onnx": None}):
        assert hoist_layout_enc_bbox_head(m_opt.graph) is True

    l0 = next(
        n for n in m_opt.graph.nodes if n.name == "/inner/model/enc_bbox_head/layers.0/MatMul"
    )
    assert l0.inputs[0] == "top_feats"

    feed = {
        "x": rng.standard_normal((batch, n_tok, dim)).astype(np.float32),
        "topk_idx": topk_2d,
    }
    o_orig = _run_ort(m_orig.encode(), feed)
    o_opt = _run_ort(m_opt.encode(), feed)
    assert o_opt["top_boxes"].shape == (batch, k_top, 4)
    for k in o_orig:
        np.testing.assert_array_equal(o_opt[k], o_orig[k])

    assert hoist_layout_enc_bbox_head(_build(leak_add39=True).graph) is False
    assert hoist_layout_enc_bbox_head(_build(mismatch_topk=True).graph) is False


def test_fold_layout_embedder_pads_bit_exact_and_validates_pad_values() -> None:
    rng = np.random.default_rng(13)
    w2a = rng.standard_normal((4, 3, 2, 2)).astype(np.float32) * 0.2
    w2b = rng.standard_normal((4, 4, 2, 2)).astype(np.float32) * 0.2

    def _build(pads: list[int], mode: str = "constant") -> _OnnxModel:
        inits = [
            _OnnxInit.from_array("w2a", w2a),
            _OnnxInit.from_array("w2b", w2b),
            _OnnxInit.from_array("p0", np.array(pads, dtype=np.int64)),
            _OnnxInit.from_array("p1", np.array(pads, dtype=np.int64)),
        ]
        nodes = [
            _OnnxNode(
                "Relu",
                ["x"],
                ["r1"],
                name="/inner/model/backbone/model/embedder/stem1/activation/Relu",
            ),
            _OnnxNode(
                "Pad",
                ["r1", "p0"],
                ["pad0"],
                name="/inner/model/backbone/model/embedder/Pad",
                raw_attrs=[_enc_attr_str("mode", mode)],
            ),
            _OnnxNode(
                "Conv",
                ["pad0", "w2a"],
                ["c2a"],
                name="/inner/model/backbone/model/embedder/stem2a/convolution/Conv",
                raw_attrs=[
                    _enc_attr_ints("kernel_shape", [2, 2]),
                    _enc_attr_ints("strides", [1, 1]),
                    _enc_attr_ints("pads", [0, 0, 0, 0]),
                ],
            ),
            _OnnxNode(
                "MaxPool",
                ["pad0"],
                ["mp"],
                name="/inner/model/backbone/model/embedder/pool/MaxPool",
                raw_attrs=[
                    _enc_attr_ints("kernel_shape", [2, 2]),
                    _enc_attr_ints("strides", [1, 1]),
                    _enc_attr_ints("pads", [0, 0, 0, 0]),
                ],
            ),
            _OnnxNode(
                "Relu",
                ["c2a"],
                ["r2a"],
                name="/inner/model/backbone/model/embedder/stem2a/activation/Relu",
            ),
            _OnnxNode(
                "Pad",
                ["r2a", "p1"],
                ["pad1"],
                name="/inner/model/backbone/model/embedder/Pad_1",
                raw_attrs=[_enc_attr_str("mode", mode)],
            ),
            _OnnxNode(
                "Conv",
                ["pad1", "w2b"],
                ["c2b"],
                name="/inner/model/backbone/model/embedder/stem2b/convolution/Conv",
                raw_attrs=[
                    _enc_attr_ints("kernel_shape", [2, 2]),
                    _enc_attr_ints("strides", [1, 1]),
                    _enc_attr_ints("pads", [0, 0, 0, 0]),
                ],
            ),
            _OnnxNode(
                "Concat", ["mp", "c2b"], ["y"], name="cat", raw_attrs=[_enc_attr_int("axis", 1)]
            ),
        ]
        g = _OnnxGraph(
            name="v4_pad",
            nodes=nodes,
            initializers=inits,
            inputs=[_make_tensor_value_info("x", _DT_FLOAT, [1, 3, 8, 8])],
            outputs=[_make_tensor_value_info("y", _DT_FLOAT, [1, 7, 8, 8])],
        )
        return _OnnxModel(ir_version=8, opsets=[("", 17)], graph=g)

    m_orig = _build([0, 0, 0, 0, 0, 0, 1, 1])
    m_opt = _build([0, 0, 0, 0, 0, 0, 1, 1])
    assert fold_layout_embedder_pads(m_opt.graph) == 2
    assert not any(n.op_type == "Pad" for n in m_opt.graph.nodes)

    feed = {"x": rng.standard_normal((1, 3, 8, 8)).astype(np.float32)}
    o_orig = _run_ort(m_orig.encode(), feed)
    o_opt = _run_ort(m_opt.encode(), feed)
    np.testing.assert_array_equal(o_opt["y"], o_orig["y"])

    # Wrong pad tensor or non-constant mode must fail closed.
    assert fold_layout_embedder_pads(_build([0, 0, 1, 1, 0, 0, 1, 1]).graph) == 0
    assert fold_layout_embedder_pads(_build([0, 0, 0, 0, 0, 0, 1, 1], mode="reflect").graph) == 0


def test_fuse_repvgg_and_fold_conv_mul_add_parity_and_guards() -> None:
    rng = np.random.default_rng(19)
    w3 = rng.standard_normal((8, 4, 3, 3)).astype(np.float32) * 0.2
    b3 = rng.standard_normal((8,)).astype(np.float32) * 0.1
    w1 = rng.standard_normal((8, 4, 1, 1)).astype(np.float32) * 0.2
    b1 = rng.standard_normal((8,)).astype(np.float32) * 0.1
    bn_s = rng.uniform(0.5, 1.5, size=(1, 8, 1, 1)).astype(np.float32)
    bn_b = rng.standard_normal((1, 8, 1, 1)).astype(np.float32) * 0.1

    def _build(*, bn_shape: tuple[int, ...] = (1, 8, 1, 1), const_bias: bool = False) -> _OnnxModel:
        inits = [
            _OnnxInit.from_array("w3", w3),
            _OnnxInit.from_array("w1", w1),
            _OnnxInit.from_array("b1", b1),
            _OnnxInit.from_array("bn_s", bn_s.reshape(bn_shape)),
            _OnnxInit.from_array("bn_b", bn_b.reshape(bn_shape)),
        ]
        nodes: list[_OnnxNode] = []
        if const_bias:
            nodes.append(
                _OnnxNode(
                    "Constant",
                    [],
                    ["b3"],
                    name="const_b3",
                    raw_attrs=[_enc_attr_tensor("value", b3)],
                )
            )
        else:
            inits.append(_OnnxInit.from_array("b3", b3))
        nodes.extend(
            [
                _OnnxNode(
                    "Conv",
                    ["x", "w3", "b3"],
                    ["c3"],
                    name="rep_c3",
                    raw_attrs=[
                        _enc_attr_ints("kernel_shape", [3, 3]),
                        _enc_attr_ints("strides", [1, 1]),
                        _enc_attr_ints("pads", [1, 1, 1, 1]),
                        _enc_attr_ints("dilations", [1, 1]),
                        _enc_attr_int("group", 1),
                    ],
                ),
                _OnnxNode(
                    "Conv",
                    ["x", "w1", "b1"],
                    ["c1"],
                    name="rep_c1",
                    raw_attrs=[
                        _enc_attr_ints("kernel_shape", [1, 1]),
                        _enc_attr_ints("strides", [1, 1]),
                        _enc_attr_ints("pads", [0, 0, 0, 0]),
                        _enc_attr_ints("dilations", [1, 1]),
                        _enc_attr_int("group", 1),
                    ],
                ),
                _OnnxNode("Add", ["c3", "c1"], ["rep_out"], name="rep_add"),
                _OnnxNode("Mul", ["rep_out", "bn_s"], ["bn_mul"], name="bn_m"),
                _OnnxNode("Add", ["bn_mul", "bn_b"], ["y"], name="bn_a"),
            ]
        )
        g = _OnnxGraph(
            name="repvgg_bn",
            nodes=nodes,
            initializers=inits,
            inputs=[_make_tensor_value_info("x", _DT_FLOAT, [1, 4, 8, 8])],
            outputs=[_make_tensor_value_info("y", _DT_FLOAT, [1, 8, 8, 8])],
        )
        return _OnnxModel(ir_version=8, opsets=[("", 17)], graph=g)

    m_orig = _build()
    m_opt = _build()
    assert fuse_layout_repvgg_blocks(m_opt.graph) == 1
    assert fold_conv_mul_add(m_opt.graph) == 1
    assert [n.op_type for n in m_opt.graph.nodes] == ["Conv"]

    feed = {"x": rng.standard_normal((1, 4, 8, 8)).astype(np.float32)}
    o_orig = _run_ort(m_orig.encode(), feed)
    o_opt = _run_ort(m_opt.encode(), feed)
    np.testing.assert_allclose(o_opt["y"], o_orig["y"], atol=1e-5, rtol=1e-5)

    # (C,) broadcasts over W in NCHW, NOT channels — fold_conv_mul_add must refuse it!
    m_bad_bcast = _build(bn_shape=(8,))
    assert fuse_layout_repvgg_blocks(m_bad_bcast.graph) == 1
    assert fold_conv_mul_add(m_bad_bcast.graph) == 0

    # (C, 1, 1) IS a valid channel broadcast — must succeed!
    m_c11 = _build(bn_shape=(8, 1, 1))
    assert fuse_layout_repvgg_blocks(m_c11.graph) == 1
    assert fold_conv_mul_add(m_c11.graph) == 1

    # Non-initializer bias (from Constant node) must not be silently dropped!
    m_cb = _build(const_bias=True)
    assert fuse_layout_repvgg_blocks(m_cb.graph) == 0


def test_quantize_layout_qdq_cpu_scope_bias_clamp_and_exact_int8_parity() -> None:
    from bibr.utils import onnx_providers

    ort = pytest.importorskip("onnxruntime")
    rng = np.random.default_rng(29)
    w_emb = rng.standard_normal((8, 3, 3, 3)).astype(np.float32) * 0.2
    b_emb = rng.standard_normal((8,)).astype(np.float32) * 0.05
    w_s0 = rng.standard_normal((8, 8, 3, 3)).astype(np.float32) * 0.2
    # Channel 0 is near-dead (tiny weights, large bias) to exercise int32 bias scale clamp!
    w_s0[0] = 1e-10
    b_s0 = rng.standard_normal((8,)).astype(np.float32) * 0.05
    b_s0[0] = 2.0
    w_dw = rng.standard_normal((8, 1, 3, 3)).astype(np.float32) * 0.2
    w_s1 = rng.standard_normal((8, 8, 1, 1)).astype(np.float32) * 0.2
    b_s1 = rng.standard_normal((8,)).astype(np.float32) * 0.05
    w_s3 = rng.standard_normal((8, 16, 1, 1)).astype(np.float32) * 0.2

    def _build() -> _OnnxModel:
        inits = [
            _OnnxInit.from_array("w_emb", w_emb),
            _OnnxInit.from_array("b_emb", b_emb),
            _OnnxInit.from_array("w_s0", w_s0),
            _OnnxInit.from_array("b_s0", b_s0),
            _OnnxInit.from_array("w_dw", w_dw),
            _OnnxInit.from_array("w_s1", w_s1),
            _OnnxInit.from_array("b_s1", b_s1),
            _OnnxInit.from_array("w_s3", w_s3),
        ]
        nodes = [
            _OnnxNode(
                "Conv",
                ["x", "w_emb", "b_emb"],
                ["emb_c"],
                name="/inner/model/backbone/model/embedder/stem1/Conv",
                raw_attrs=[_enc_attr_ints("pads", [1, 1, 1, 1]), _enc_attr_int("group", 1)],
            ),
            _OnnxNode("Relu", ["emb_c"], ["emb_r"], name="emb_relu"),
            _OnnxNode(
                "Conv",
                ["emb_r", "w_s0", "b_s0"],
                ["s0_c"],
                name="/inner/model/backbone/model/encoder/stages.0/blocks.0/Conv",
                raw_attrs=[_enc_attr_ints("pads", [1, 1, 1, 1]), _enc_attr_int("group", 1)],
            ),
            _OnnxNode("Relu", ["s0_c"], ["s0_r"], name="s0_relu"),
            _OnnxNode(
                "Conv",
                ["s0_r", "w_dw"],
                ["dw_c"],
                name="/inner/model/backbone/model/encoder/stages.1/dw/Conv",
                raw_attrs=[_enc_attr_ints("pads", [1, 1, 1, 1]), _enc_attr_int("group", 8)],
            ),
            _OnnxNode(
                "Conv",
                ["s0_r", "w_s1", "b_s1"],
                ["s1_c"],
                name="/inner/model/backbone/model/encoder/stages.1/pw/Conv",
                raw_attrs=[_enc_attr_int("group", 1)],
            ),
            _OnnxNode(
                "Concat",
                ["dw_c", "s1_c"],
                ["cat_out"],
                name="cat",
                raw_attrs=[_enc_attr_int("axis", 1)],
            ),
            _OnnxNode(
                "Conv",
                ["cat_out", "w_s3"],
                ["y"],
                name="/inner/model/backbone/model/encoder/stages.3/blocks.0/Conv",
                raw_attrs=[_enc_attr_int("group", 1)],
            ),
        ]
        g = _OnnxGraph(
            name="v4_qdq_unit",
            nodes=nodes,
            initializers=inits,
            inputs=[_make_tensor_value_info("x", _DT_FLOAT, [1, 3, 12, 12])],
            outputs=[_make_tensor_value_info("y", _DT_FLOAT, [1, 8, 12, 12])],
        )
        return _OnnxModel(ir_version=8, opsets=[("", 17)], graph=g)

    ranges = {
        "emb_r": (0.0, 2.5),
        "s0_r": (-0.5, 3.0),
        "s1_c": (-2.0, 2.0),
    }

    m_fp32 = _build()
    m_q = _build()
    m_q_exact = _build()
    assert quantize_layout_qdq_cpu(m_q.graph, ranges, own_zero_points=False) == 2
    assert quantize_layout_qdq_cpu(m_q_exact.graph, ranges, own_zero_points=True) == 2

    # Verify excluded Convs stayed FP32, post-Relu zp == 0, and near-dead channel bias did not clip!
    by_name = {n.name: n for n in m_q.graph.nodes}
    assert by_name["/inner/model/backbone/model/embedder/stem1/Conv"].inputs[1] == "w_emb"
    assert by_name["/inner/model/backbone/model/encoder/stages.1/dw/Conv"].inputs[1] == "w_dw"
    assert by_name["/inner/model/backbone/model/encoder/stages.3/blocks.0/Conv"].inputs[1] == "w_s3"
    s0_q = next(
        n
        for n in m_q.graph.nodes
        if n.op_type == "QuantizeLinear" and n.inputs[0] == "s0_r__lqdq_pre"
    )
    zp_init = next(i for i in m_q.graph.initializers if i.name == s0_q.inputs[2])
    assert int(zp_init.to_array().item()) == 0
    bq_init = next(i for i in m_q.graph.initializers if i.name == "b_s0__lqdq_bq_0")
    assert int(np.max(np.abs(bq_init.to_array()))) <= (1 << 30)

    feed = {"x": rng.random((1, 3, 12, 12), dtype=np.float32)}
    o_fp32 = _run_ort(m_fp32.encode(), feed)["y"]
    o_q_x64 = _run_ort(m_q_exact.encode(), feed, extra_cfg={"session.x64quantprecision": "1"})["y"]
    np.testing.assert_allclose(o_q_x64, o_fp32, atol=0.05)

    # On VNNI/ARM hosts (non-clipping), default QDQ must match exact x64quantprecision bit-for-bit.
    if not onnx_providers.cpu_clips_int8_sums(ort):
        o_q = _run_ort(m_q.encode(), feed)["y"]
        np.testing.assert_array_equal(o_q, o_q_x64)


def test_layout_v4_calib_pin_gating() -> None:
    for fp in PINNED_LAYOUT_V4_FINGERPRINTS:
        ranges = get_pinned_layout_v4_qdq_ranges(fp, PINNED_LAYOUT_V4_BYTES)
        assert ranges is not None
        assert len(ranges) == 104
    assert get_pinned_layout_v4_qdq_ranges("wrong_fp", PINNED_LAYOUT_V4_BYTES) is None
    any_fp = next(iter(PINNED_LAYOUT_V4_FINGERPRINTS))
    assert get_pinned_layout_v4_qdq_ranges(any_fp, PINNED_LAYOUT_V4_BYTES + 1) is None


@pytest.mark.parametrize("graph_cache", ["0", "1"])
def test_layout_precision_follows_the_bytes_across_cache_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, graph_cache: str
) -> None:
    """Run a single eligible convolution through both CPU graph build paths."""
    pytest.importorskip("onnxruntime")
    from bibr.utils import _layout_v4_calib as calib
    from bibr.utils.onnx_providers import create_session

    x = "/inner/model/backbone/model/embedder/stem4/activation/Relu_output_0"
    y = "/inner/model/backbone/model/encoder/stages.0/blocks.0/Concat_output_0"
    shape = [1, 256, 1, 1]

    def model(weight: float) -> bytes:
        weights = np.eye(256, dtype=np.float32)[:, :, None, None]
        # Outside the leading, middle and trailing 64 KiB of the file.
        weights[70, 70] = weight
        graph = _OnnxGraph(
            name="layout",
            nodes=[_OnnxNode("Conv", [x, "w"], [y], name="/stages.0/Conv")],
            initializers=[_OnnxInit.from_array("w", weights)],
            inputs=[_make_tensor_value_info(x, _DT_FLOAT, shape)],
            outputs=[_make_tensor_value_info(y, _DT_FLOAT, shape)],
        )
        return _OnnxModel(opsets=[("", 17)], graph=graph).encode()

    pinned, changed = model(1.0), model(2.0)
    assert len(pinned) == len(changed)
    sha = hashlib.sha256(pinned).hexdigest()
    monkeypatch.setattr(calib, "PINNED_LAYOUT_V4_BYTES", len(pinned))
    monkeypatch.setattr(calib, "PINNED_LAYOUT_V4_FINGERPRINTS", {f"sha256:{sha}"})
    monkeypatch.setenv("BIBR_ONNX_GRAPH_OPT_FORCE_SMALL", "1")
    monkeypatch.setenv("BIBR_ONNX_GRAPH_OPT", "1")
    monkeypatch.setenv("BIBR_ORT_GRAPH_CACHE", graph_cache)
    cache = tmp_path / "cache"
    monkeypatch.setenv("BIBR_ORT_CACHE_DIR", str(cache))
    monkeypatch.delenv("BIBR_CPU_INT8", raising=False)
    monkeypatch.delenv("BIBR_LAYOUT_CPU_INT8", raising=False)
    plain, blob = tmp_path / "model.onnx", tmp_path / ("b" * 64)
    plain.write_bytes(pinned)
    blob.write_bytes(pinned)
    alias = tmp_path / "snapshot.onnx"
    try:
        alias.symlink_to(blob)
    except OSError:  # Windows without permission to create symlinks
        alias = blob

    def run(path: Path) -> float:
        session, _ = create_session(
            path,
            device="cpu",
            model_name="layout",
            cpu_intra_threads=1,
            allow_openvino=False,
            allow_mlx=False,
        )
        # INT8 clips the input at its calibrated maximum of 9.7216.
        return float(session.run([y], {x: np.full(shape, 20, np.float32)})[0][0, 70, 0, 0])

    assert run(plain) == run(alias) == 20
    monkeypatch.setenv("BIBR_LAYOUT_CPU_INT8", "1")
    assert 9 < run(alias) == run(plain) < 10
    if graph_cache == "1":
        assert len(list(cache.glob("*.onnx"))) == 2  # one per precision
    # Neither a stale warm alias nor a file named after the pin proves identity.
    for path in (blob, plain):
        stat = path.stat()
        path.write_bytes(changed)
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert run(alias if path == blob else path) == 40
    impostor = tmp_path / sha
    impostor.write_bytes(changed)
    assert run(impostor) == 40

    # A failed identity check must never pick up the warm quantized graph.
    blob.write_bytes(pinned)
    assert 9 < run(alias) < 10
    monkeypatch.setattr(hashlib, "file_digest", MagicMock(side_effect=OSError))
    assert run(alias) == 20


def test_layout_cpu_int8_env_cache_tags_and_lossless_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BIBR_ORT_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("BIBR_ONNX_GRAPH_OPT", "1")
    monkeypatch.setenv("BIBR_ONNX_GRAPH_OPT_FORCE_SMALL", "1")
    monkeypatch.delenv("BIBR_CPU_INT8", raising=False)
    monkeypatch.delenv("BIBR_LAYOUT_CPU_INT8", raising=False)
    assert layout_cpu_int8_enabled() is False

    monkeypatch.setenv("BIBR_LAYOUT_CPU_INT8", "0")
    assert layout_cpu_int8_enabled() is False

    monkeypatch.setenv("BIBR_LAYOUT_CPU_INT8", "1")
    assert layout_cpu_int8_enabled() is True
    monkeypatch.setenv("BIBR_CPU_INT8", "0")
    assert layout_cpu_int8_enabled() is False

    dummy = tmp_path / "dummy.onnx"
    dummy.write_bytes(b"1234")
    monkeypatch.setenv("BIBR_CPU_INT8", "1")
    monkeypatch.setenv("BIBR_LAYOUT_CPU_INT8", "1")
    tag_named_1 = cpu_opt_cache_tag(dummy, model_name="layout")
    tag_unnamed_1 = cpu_opt_cache_tag(dummy, model_name="")
    monkeypatch.setenv("BIBR_LAYOUT_CPU_INT8", "0")
    tag_named_0 = cpu_opt_cache_tag(dummy, model_name="layout")
    tag_unnamed_0 = cpu_opt_cache_tag(dummy, model_name="")
    assert tag_named_1 is not None and "lint8=1" in tag_named_1
    assert tag_named_0 is not None and "lint8=0" in tag_named_0
    assert tag_named_1 != tag_named_0
    assert tag_unnamed_1 != tag_unnamed_0

    # get_lossless_layout_model_path rewrites RepVGG + BN fold without touching mtime on hit
    rng = np.random.default_rng(5)
    m = _OnnxModel(
        ir_version=8,
        opsets=[("", 17)],
        graph=_OnnxGraph(
            name="lossless_test",
            nodes=[
                _OnnxNode(
                    "Conv",
                    ["x", "w3"],
                    ["c3"],
                    name="c3",
                    raw_attrs=[_enc_attr_ints("pads", [1, 1, 1, 1]), _enc_attr_int("group", 1)],
                ),
                _OnnxNode(
                    "Conv",
                    ["x", "w1"],
                    ["c1"],
                    name="c1",
                    raw_attrs=[_enc_attr_ints("pads", [0, 0, 0, 0]), _enc_attr_int("group", 1)],
                ),
                _OnnxNode("Add", ["c3", "c1"], ["y"], name="add"),
            ],
            initializers=[
                _OnnxInit.from_array("w3", rng.standard_normal((4, 3, 3, 3)).astype(np.float32)),
                _OnnxInit.from_array("w1", rng.standard_normal((4, 3, 1, 1)).astype(np.float32)),
            ],
            inputs=[_make_tensor_value_info("x", _DT_FLOAT, [1, 3, 8, 8])],
            outputs=[_make_tensor_value_info("y", _DT_FLOAT, [1, 4, 8, 8])],
        ),
    )
    src = tmp_path / "rep_src.onnx"
    src.write_bytes(m.encode())
    opt_p = get_lossless_layout_model_path(src)
    assert opt_p != src and opt_p.is_file()
    mtime1 = opt_p.stat().st_mtime_ns
    opt_p2 = get_lossless_layout_model_path(src)
    assert opt_p2 == opt_p and opt_p2.stat().st_mtime_ns == mtime1
    parsed = _parse_model(opt_p.read_bytes())
    assert [n.op_type for n in parsed.graph.nodes] == ["Conv"]


def test_propagate_fp16_chains_converts_f32_constant_node() -> None:
    """Regression test: Constant nodes with FP32 arrays must convert cleanly during FP16 chain prop."""
    rng = np.random.default_rng(31)
    m = _OnnxModel(
        ir_version=8,
        opsets=[("", 17)],
        graph=_OnnxGraph(
            name="fp16_const",
            nodes=[
                _OnnxNode(
                    "Constant",
                    [],
                    ["c_scale"],
                    name="/backbone/const_s",
                    raw_attrs=[_enc_attr_tensor("value", np.array([[[[0.5]]]], dtype=np.float32))],
                ),
                _OnnxNode(
                    "Conv",
                    ["x", "w1"],
                    ["c1"],
                    name="/backbone/conv1",
                    raw_attrs=[_enc_attr_ints("pads", [1, 1, 1, 1])],
                ),
                _OnnxNode("Mul", ["c1", "c_scale"], ["m1"], name="/backbone/mul1"),
                _OnnxNode(
                    "Conv",
                    ["m1", "w2"],
                    ["y"],
                    name="/backbone/conv2",
                    raw_attrs=[_enc_attr_ints("pads", [1, 1, 1, 1])],
                ),
            ],
            initializers=[
                _OnnxInit.from_array(
                    "w1", rng.standard_normal((4, 3, 3, 3)).astype(np.float32) * 0.1
                ),
                _OnnxInit.from_array(
                    "w2", rng.standard_normal((4, 4, 3, 3)).astype(np.float32) * 0.1
                ),
            ],
            inputs=[_make_tensor_value_info("x", _DT_FLOAT, [1, 3, 8, 8])],
            outputs=[_make_tensor_value_info("y", _DT_FLOAT, [1, 4, 8, 8])],
        ),
    )
    nc, _ = convert_mixed_fp16_for_cuda(m.graph, include_conv=True, include_matmul=False)
    assert nc == 2
    n_prop, n_cancel = propagate_fp16_chains(m.graph, scope_substrings=("backbone",))
    assert n_prop >= 1 and n_cancel >= 1
    assert any(i.name == "c_scale__fp16c" for i in m.graph.initializers)


def test_open_ort_session_refuses_clipping_fallback_and_uses_build_source_when_cache_unwritable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bibr.utils import onnx_providers

    dummy_model = tmp_path / "layout_int8.onnx"
    dummy_model.write_bytes(b"fake")
    fake_ort = MagicMock()
    fake_ort.InferenceSession.side_effect = RuntimeError("shared zero point")
    fake_opts = MagicMock()

    monkeypatch.setattr(onnx_providers, "cpu_clips_int8_sums", lambda _ort: True)
    with pytest.raises(RuntimeError, match="shared zero point"):
        onnx_providers.open_ort_session(
            fake_ort,
            dummy_model,
            fake_opts,
            ["CPUExecutionProvider"],
            use_graph_cache=False,
            opt_tag="gopt-v6|int8=1|layout|lint8=1|exact-int8",
        )
    # Must NOT have silently flipped session.x64quantprecision to "0".
    fake_opts.add_session_config_entry.assert_not_called()

    # When cache write returns None, build_source must still be invoked instead of opening raw src.
    seen_paths: list[str] = []
    fake_ort2 = MagicMock()
    fake_ort2.InferenceSession.side_effect = lambda p, **kw: seen_paths.append(p) or MagicMock()
    monkeypatch.setattr(onnx_providers, "_graph_cache_path", lambda *a, **kw: tmp_path / "c")
    monkeypatch.setattr(onnx_providers, "_open_cached_graph", lambda *a, **kw: None)
    monkeypatch.setattr(onnx_providers, "_write_cached_graph", lambda *a, **kw: None)

    def _build(td: Path) -> Path:
        out = td / "rebuilt.onnx"
        out.write_bytes(b"opt")
        return out

    onnx_providers.open_ort_session(
        fake_ort2,
        dummy_model,
        MagicMock(),
        ["CPUExecutionProvider"],
        use_graph_cache=True,
        build_source=_build,
    )
    assert len(seen_paths) == 1 and seen_paths[0].endswith("rebuilt.onnx")
