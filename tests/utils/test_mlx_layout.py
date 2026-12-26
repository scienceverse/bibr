"""Unit tests for the native Apple Silicon MLX PP-DocLayout compiler & runtime."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from bibr.utils.mlx_layout import (
    _extract_layout_bundle,
    _normalize_slice_spec,
    mlx_layout_mode,
    should_try_mlx_layout,
)


def _make_synthetic_layout_onnx(
    path: Path,
    *,
    quantized: bool = False,
) -> Path:
    """Build a mini Conv -> BN(Mul+Add) -> Relu -> Pad -> MaxPool -> Resize -> GridSample graph."""
    rng = np.random.default_rng(11)
    w_conv = rng.standard_normal((8, 3, 3, 3)).astype(np.float32)
    bn_s = rng.uniform(0.5, 1.5, size=(1, 8, 1, 1)).astype(np.float32)
    bn_b = rng.standard_normal((1, 8, 1, 1)).astype(np.float32)
    w_fc = rng.standard_normal((8, 4)).astype(np.float32)
    grid_c = np.zeros((1, 2, 2, 2), dtype=np.float32)

    inits = [
        numpy_helper.from_array(w_conv, "conv1.weight"),
        numpy_helper.from_array(bn_s, "bn1.scale"),
        numpy_helper.from_array(bn_b, "bn1.bias"),
        numpy_helper.from_array(w_fc, "fc.weight"),
        numpy_helper.from_array(grid_c, "static_grid"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 1, 1], dtype=np.int64), "pad_spec"),
        numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), "resize_scales"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "zero_scalar"),
    ]
    # Include a Shape + Slice(reverse) static chain that must constant-fold cleanly!
    nodes = [
        helper.make_node("Shape", ["pixel_values"], ["pv_shape"]),
        helper.make_node(
            "Constant", [], ["c_s"], value=numpy_helper.from_array(np.array([-1], dtype=np.int64))
        ),
        helper.make_node(
            "Constant",
            [],
            ["c_e"],
            value=numpy_helper.from_array(np.array([-9223372036854775807], dtype=np.int64)),
        ),
        helper.make_node(
            "Constant", [], ["c_ax"], value=numpy_helper.from_array(np.array([0], dtype=np.int64))
        ),
        helper.make_node(
            "Constant", [], ["c_st"], value=numpy_helper.from_array(np.array([-1], dtype=np.int64))
        ),
        helper.make_node("Slice", ["pv_shape", "c_s", "c_e", "c_ax", "c_st"], ["rev_shape"]),
        helper.make_node(
            "QLinearConv" if quantized else "Conv",
            ["pixel_values", "conv1.weight"],
            ["c1"],
            strides=[2, 2],
            pads=[1, 1, 1, 1],
            dilations=[1, 1],
            group=1,
        ),
        helper.make_node("Mul", ["c1", "bn1.scale"], ["c1_mul"]),
        helper.make_node("Add", ["c1_mul", "bn1.bias"], ["c1_bn"]),
        helper.make_node("Relu", ["c1_bn"], ["c1_relu"]),
        helper.make_node("Pad", ["c1_relu", "pad_spec"], ["c1_pad"], mode="constant"),
        helper.make_node(
            "MaxPool", ["c1_pad"], ["c1_pool"], kernel_shape=[2, 2], strides=[1, 1], ceil_mode=1
        ),
        helper.make_node(
            "Resize",
            ["c1_pool", "", "resize_scales"],
            ["c1_up"],
            mode="nearest",
            coordinate_transformation_mode="asymmetric",
            nearest_mode="floor",
        ),
        helper.make_node(
            "GridSample",
            ["c1_up", "static_grid"],
            ["sampled"],
            mode="bilinear",
            padding_mode="zeros",
            align_corners=0,
        ),
        helper.make_node(
            "Constant",
            [],
            ["flat_sh"],
            value=numpy_helper.from_array(np.array([1, 4, 8], dtype=np.int64)),
        ),
        helper.make_node("Transpose", ["sampled"], ["sampled_t"], perm=[0, 2, 3, 1]),
        helper.make_node("Reshape", ["sampled_t", "flat_sh"], ["flat"]),
        helper.make_node("MatMul", ["flat", "fc.weight"], ["logits"]),
    ]

    graph = helper.make_graph(
        nodes,
        "synthetic_layout",
        [helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, ["batch", 3, 16, 16])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 4, 4])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, str(path))
    return path


def test_mlx_layout_mode_and_size_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BIBR_MLX_LAYOUT", raising=False)
    monkeypatch.delenv("BIBR_MLX", raising=False)
    assert mlx_layout_mode() == "auto"

    monkeypatch.setenv("BIBR_MLX", "0")
    assert mlx_layout_mode() == "off"

    monkeypatch.setenv("BIBR_MLX_LAYOUT", "1")
    assert mlx_layout_mode() == "on"

    tiny = tmp_path / "layout.onnx"
    tiny.write_bytes(b"\0" * 100)
    monkeypatch.setattr("bibr.utils.mlx_layout.mlx_available", lambda: True)
    assert not should_try_mlx_layout(tiny, model_name="layout (PP-DocLayoutV4 ONNX)")
    assert not should_try_mlx_layout(tiny, model_name="ner parser")


def test_normalize_slice_spec_handles_reverse_int64_min() -> None:
    spec, out_sh = _normalize_slice_spec(
        (4,), starts=[-1], ends=[-9223372036854775807], axes=[0], steps=[-1]
    )
    assert out_sh == (4,)
    assert spec == [(3, None, -1)]
    arr = np.array([10, 20, 30, 40])
    assert arr[slice(*spec[0])].tolist() == [40, 30, 20, 10]


def test_extract_layout_bundle_folds_static_and_fuses_conv_bn(tmp_path: Path) -> None:
    p = _make_synthetic_layout_onnx(tmp_path / "layout.onnx")
    extracted = _extract_layout_bundle(p)
    assert extracted is not None
    spec, tensors = extracted
    ops = [n["op"] for n in spec["nodes"]]
    # Shape + reverse Slice folded completely; Conv + Mul + Add fused into ConvNhwc!
    assert "Shape" not in ops
    assert "Slice" not in ops
    assert "Mul" not in ops
    assert "Add" not in ops
    assert "ConvNhwc" in ops
    assert "MaxPoolNhwc" in ops
    assert "ResizeNearestNhwc" in ops
    assert "GridSampleNhwcIn" in ops
    # Verify Conv weight was pre-transposed from [8, 3, 3, 3] -> OHWI [8, 3, 3, 3] and fused with bias.
    conv_node = next(n for n in spec["nodes"] if n["op"] == "ConvNhwc")
    assert len(conv_node["in"]) == 3
    assert tensors[conv_node["in"][1]].shape == (8, 3, 3, 3)
    assert tensors[conv_node["in"][2]].shape == (8,)


def test_extract_layout_bundle_rejects_quantized_graph(tmp_path: Path) -> None:
    p = _make_synthetic_layout_onnx(tmp_path / "q_layout.onnx", quantized=True)
    assert _extract_layout_bundle(p) is None


def test_local_layout_uses_double_buffer_not_cpu_dp_for_mlx() -> None:
    from PIL import Image

    from bibr.local.layout import LayoutDetector

    det = object.__new__(LayoutDetector)
    det._runtime = "onnx"
    det._device = MagicMock(type="cpu")
    det._settings = MagicMock(LAYOUT_BATCH_SIZE=0)
    det._runs_on_gpu = lambda: False

    fake_sess = MagicMock()
    fake_sess.get_providers.return_value = ["MLXExecutionProvider"]
    fake_sess._optimal_requests = 1

    called_preprocessed: list[int] = []

    fake_model = MagicMock()
    fake_model.session = fake_sess
    fake_model.supports_gpu_preprocess = False
    fake_model.preprocess.side_effect = lambda imgs: np.zeros(
        (len(imgs), 3, 8, 8), dtype=np.float32
    )

    def _fake_detect_images(chunk, *, pixel_values=None):
        assert pixel_values is not None
        called_preprocessed.append(len(chunk))
        return [[{"label": "text", "score": 0.9}] for _ in chunk]

    det._model = fake_model
    det._detect_images = _fake_detect_images

    imgs = [Image.new("RGB", (32, 32)) for _ in range(3)]
    res = det._detect_sync(imgs)
    assert len(res) == 3
    assert called_preprocessed == [1, 1, 1]


def test_metal_grid_sample_handles_batches_and_zero_padding(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    if mx.default_device() != mx.gpu or not hasattr(mx.fast, "metal_kernel"):
        pytest.skip("requires MLX Metal")
    from bibr.utils.mlx_layout import _mlx_grid_sample_nhwc_in

    rng = np.random.default_rng(42)
    x = mx.array(rng.standard_normal((2, 5, 7, 3)).astype(np.float32))
    coords = rng.uniform(-1.6, 1.6, size=(2, 3, 4, 2)).astype(np.float32)
    coords[0, 0] = [[-1, -1], [1, 1], [0, 0], [1.01, -0.5]]
    grid = mx.array(coords)
    got = _mlx_grid_sample_nhwc_in(mx, x, grid, [5, 7], [3, 4])
    monkeypatch.delattr(mx.fast, "metal_kernel")
    expected = _mlx_grid_sample_nhwc_in(mx, x, grid, [5, 7], [3, 4])
    np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))


def test_mlx_gather_negative_scalar():
    mx = pytest.importorskip("mlx.core")
    from bibr.utils.mlx_layout import MlxLayoutSession

    session = object.__new__(MlxLayoutSession)
    session._mx = mx
    session._consts = {"index": mx.array(-1)}
    session._nodes = [
        {"op": "Gather", "in": ["pixel_values", "index"], "out": ["y"], "a": {"axis": 1}}
    ]
    session._free_after = [[]]
    session._out_names = ["y"]
    (result,) = session._exec_single(mx.array([[1, 2], [3, 4]]))
    np.testing.assert_array_equal(np.asarray(result), [2, 4])


def test_extract_layout_bundle_fuses_repvgg_and_prunes_warp_params(tmp_path: Path) -> None:
    rng = np.random.default_rng(23)
    w3 = rng.standard_normal((8, 3, 3, 3)).astype(np.float32) * 0.2
    b3 = rng.standard_normal((8,)).astype(np.float32) * 0.1
    w1 = rng.standard_normal((8, 3, 1, 1)).astype(np.float32) * 0.2
    b1 = rng.standard_normal((8,)).astype(np.float32) * 0.1
    w_warp = rng.standard_normal((8, 3, 1, 1)).astype(np.float32) * 0.1

    inits = [
        numpy_helper.from_array(w3, "rep3.w"),
        numpy_helper.from_array(b3, "rep3.b"),
        numpy_helper.from_array(w1, "rep1.w"),
        numpy_helper.from_array(b1, "rep1.b"),
        numpy_helper.from_array(w_warp, "warp.w"),
    ]
    nodes = [
        helper.make_node(
            "Conv",
            ["pixel_values", "rep3.w", "rep3.b"],
            ["c3"],
            strides=[1, 1],
            pads=[1, 1, 1, 1],
            dilations=[1, 1],
            group=1,
        ),
        helper.make_node(
            "Conv",
            ["pixel_values", "rep1.w", "rep1.b"],
            ["c1"],
            strides=[1, 1],
            pads=[0, 0, 0, 0],
            dilations=[1, 1],
            group=1,
        ),
        helper.make_node("Add", ["c3", "c1"], ["logits"]),
        helper.make_node("Identity", ["logits"], ["pred_boxes"]),
        helper.make_node("Identity", ["logits"], ["relative_order_logits"]),
        helper.make_node("Identity", ["logits"], ["successor_order_logits"]),
        helper.make_node(
            "Conv",
            ["pixel_values", "warp.w"],
            ["warp_params"],
            strides=[1, 1],
            pads=[0, 0, 0, 0],
            dilations=[1, 1],
            group=1,
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "repvgg_warp_mlx",
        [helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, ["batch", 3, 8, 8])],
        [
            helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 8, 8, 8]),
            helper.make_tensor_value_info("pred_boxes", TensorProto.FLOAT, ["batch", 8, 8, 8]),
            helper.make_tensor_value_info(
                "relative_order_logits", TensorProto.FLOAT, ["batch", 8, 8, 8]
            ),
            helper.make_tensor_value_info(
                "successor_order_logits", TensorProto.FLOAT, ["batch", 8, 8, 8]
            ),
            helper.make_tensor_value_info("warp_params", TensorProto.FLOAT, ["batch", 8, 8, 8]),
        ],
        initializer=inits,
    )
    p = tmp_path / "rep_mlx.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(p))

    extracted = _extract_layout_bundle(p)
    assert extracted is not None
    spec, tensors = extracted
    out_names = [o["name"] for o in spec["outputs"]]
    assert out_names == ["logits", "pred_boxes", "relative_order_logits", "successor_order_logits"]
    convs = [n for n in spec["nodes"] if n["op"] == "ConvNhwc"]
    assert len(convs) == 1
    assert not any(n["op"] == "Add" for n in spec["nodes"])
    # Verify OHWI fused kernel equals transposed w3 with w1 added at center [1, 1]
    expected_w = np.transpose(w3.astype(np.float64), (0, 2, 3, 1))
    expected_w[:, 1:2, 1:2, :] += np.transpose(w1.astype(np.float64), (0, 2, 3, 1))
    np.testing.assert_allclose(tensors[convs[0]["in"][1]], expected_w.astype(np.float32), atol=1e-6)
    np.testing.assert_allclose(tensors[convs[0]["in"][2]], (b3 + b1).astype(np.float32), atol=1e-6)
