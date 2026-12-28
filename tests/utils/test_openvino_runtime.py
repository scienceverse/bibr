"""Tests for bibr.utils.openvino_runtime — routing guards, session shim, and cache keys."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from bibr.utils import openvino_runtime as ovr


def test_backend_mode_reads_env(monkeypatch):
    monkeypatch.delenv("BIBR_ONNX_BACKEND", raising=False)
    monkeypatch.delenv("BIBR_OPENVINO_INT8", raising=False)
    # Opt-in defaults: ORT + FP32 parity-safe unless explicitly opted in.
    assert ovr.openvino_backend_mode() == "ort"
    assert ovr.openvino_int8_enabled() is False
    monkeypatch.setenv("BIBR_OPENVINO_INT8", "1")
    assert ovr.openvino_int8_enabled() is True
    monkeypatch.setenv("BIBR_ONNX_BACKEND", "auto")
    assert ovr.openvino_backend_mode() == "auto"
    monkeypatch.setenv("BIBR_ONNX_BACKEND", "ort")
    assert ovr.openvino_backend_mode() == "ort"
    monkeypatch.setenv("BIBR_ONNX_BACKEND", "openvino")
    assert ovr.openvino_backend_mode() == "openvino"


def test_is_ort_quantized_onnx_detects_markers(tmp_path, monkeypatch):
    monkeypatch.setattr(ovr, "_QUANT_SCAN_CACHE", {})
    fp32 = tmp_path / "fp32.onnx"
    fp32.write_bytes(b"MatMul\x00Add\x00LayerNormalization")
    q = tmp_path / "qint8.onnx"
    q.write_bytes(b"foo\x00DynamicQuantizeLinear\x00MatMulInteger\x00bar")

    assert ovr.is_ort_quantized_onnx(fp32) is False
    assert ovr.is_ort_quantized_onnx(q) is True


def test_should_use_openvino_cpu_guards(tmp_path, monkeypatch):
    monkeypatch.setattr(ovr, "_QUANT_SCAN_CACHE", {})
    small = tmp_path / "tiny.onnx"
    small.write_bytes(b"x" * 128)
    big_fp32 = tmp_path / "big.onnx"
    big_fp32.write_bytes(b"x" * (ovr._MIN_AUTO_OV_BYTES + 16))
    big_quant = tmp_path / "quant.onnx"
    big_quant.write_bytes(b"DynamicQuantizeLinear" + b"x" * ovr._MIN_AUTO_OV_BYTES)

    monkeypatch.setattr(ovr, "openvino_available", lambda: True)
    monkeypatch.delenv("BIBR_ONNX_BACKEND", raising=False)
    assert ovr.should_use_openvino_cpu(big_fp32) is False

    monkeypatch.setenv("BIBR_ONNX_BACKEND", "auto")
    assert ovr.should_use_openvino_cpu(small) is False
    assert ovr.should_use_openvino_cpu(big_fp32) is True
    assert ovr.should_use_openvino_cpu(big_quant) is False

    monkeypatch.setenv("BIBR_ONNX_BACKEND", "ort")
    assert ovr.should_use_openvino_cpu(big_fp32) is False

    monkeypatch.setenv("BIBR_ONNX_BACKEND", "openvino")
    assert ovr.should_use_openvino_cpu(small) is True

    monkeypatch.setattr(ovr, "openvino_available", lambda: False)
    with pytest.raises(ImportError, match="bibr\\[openvino\\]"):
        ovr.should_use_openvino_cpu(big_fp32)


def test_model_profile_keeps_sat_and_text_segmenter_off_throughput_streams():
    """FP16 wtpsplit-sat and sequential reference text segmenter must stay on LATENCY."""
    assert ovr._resolve_model_profile("wtpsplit-sat").dp is False
    assert ovr._resolve_model_profile("reference text segmenter").dp is False
    assert ovr._resolve_model_profile("layout (ONNX)").dp is True
    assert ovr._resolve_model_profile("NER reference parser (ONNX)").dp is True
    assert ovr._resolve_model_profile("section classifier (ONNX)").dp is False
    assert ovr._resolve_model_profile("layout (ONNX)").force_f32 is True
    assert ovr._resolve_model_profile("NER reference parser (ONNX)").force_f32 is True


def test_x86_auto_layout_skips_openvino_without_int8_ir(tmp_path, monkeypatch):
    """x86_64 OpenVINO FP32 layout is slower than ORT FP32; auto skips it unless INT8 IR exists."""
    monkeypatch.setattr(ovr, "_QUANT_SCAN_CACHE", {})
    monkeypatch.setattr(ovr, "openvino_available", lambda: True)
    monkeypatch.setenv("BIBR_ONNX_BACKEND", "auto")
    monkeypatch.delenv("BIBR_LAYOUT_OV_INT8_IR", raising=False)

    layout_onnx = tmp_path / "model.onnx"
    layout_onnx.write_bytes(b"x" * (ovr._MIN_AUTO_OV_BYTES + 16))

    monkeypatch.setattr(ovr.platform, "machine", lambda: "x86_64")
    assert (
        ovr.should_use_openvino_cpu(layout_onnx, model_name="layout (PP-DocLayoutV4 ONNX)") is False
    )

    # ARM64 FP32 OpenVINO layout beats ORT by 1.44x, so auto keeps it enabled.
    monkeypatch.setattr(ovr.platform, "machine", lambda: "arm64")
    assert (
        ovr.should_use_openvino_cpu(layout_onnx, model_name="layout (PP-DocLayoutV4 ONNX)") is True
    )

    # With a prebuilt hybrid INT8 IR present, x86_64 auto enables OpenVINO layout.
    monkeypatch.setattr(ovr.platform, "machine", lambda: "x86_64")
    (tmp_path / "model_ov_int8.xml").write_text("<net/>")
    (tmp_path / "model_ov_int8.bin").write_bytes(b"bin")
    assert (
        ovr.should_use_openvino_cpu(layout_onnx, model_name="layout (PP-DocLayoutV4 ONNX)") is True
    )


def test_openvino_session_wrapper_matches_ort_surface():
    """OpenVinoSession exposes ORT-compatible inputs/outputs/providers and dtype coercion."""

    class _Dim:
        def __init__(self, val):
            self._val = val
            self.is_static = val is not None

        def get_length(self):
            return self._val

    class _Port:
        def __init__(self, name, shape, etype):
            self._name = name
            self._shape = [_Dim(d) for d in shape]
            self._etype = etype

        def get_any_name(self):
            return self._name

        def get_names(self):
            return {self._name}

        def get_partial_shape(self):
            return self._shape

        def get_element_type(self):
            return self._etype

    seen_feeds: list[dict] = []

    class _FakeReq:
        def infer(self, feed):
            seen_feeds.append(feed)
            return {
                0: np.array([[1.0, 2.0]], dtype=np.float32),
                1: np.array([[3.0]], dtype=np.float32),
            }

    compiled = SimpleNamespace(
        inputs=[
            _Port("input_ids", [None, None], "i64"),
            _Port("attention_mask", [None, None], "f16"),
        ],
        outputs=[_Port("logits", [None, 2], "f32"), _Port("scores", [None, 1], "f32")],
        create_infer_request=lambda: _FakeReq(),
    )
    sess = ovr.OpenVinoSession(compiled, optimal_requests=2)
    assert sess.get_providers() == ["OpenVINOExecutionProvider"]
    assert [(i.name, i.type, i.shape) for i in sess.get_inputs()] == [
        ("input_ids", "tensor(int64)", ["dim", "dim"]),
        ("attention_mask", "tensor(float16)", ["dim", "dim"]),
    ]
    assert [o.name for o in sess.get_outputs()] == ["logits", "scores"]

    # Pass float32 attention_mask — OpenVinoSession coerces it to float16 automatically.
    out = sess.run(
        ["scores"],
        {
            "input_ids": np.array([[1, 2]], dtype=np.int32),
            "attention_mask": np.array([[1.0, 1.0]], dtype=np.float32),
        },
    )
    assert len(out) == 1
    assert np.array_equal(out[0], np.array([[3.0]], dtype=np.float32))
    assert seen_feeds[0]["input_ids"].dtype == np.int64
    assert seen_feeds[0]["attention_mask"].dtype == np.float16

    sess.close()
    assert sess._compiled is None


def test_find_prequantized_layout_ir(tmp_path, monkeypatch):
    onnx_file = tmp_path / "model.onnx"
    onnx_file.write_bytes(b"onnx")
    monkeypatch.delenv("BIBR_LAYOUT_OV_INT8_IR", raising=False)
    assert ovr._find_prequantized_layout_ir(onnx_file) is None

    sibling_xml = tmp_path / "model_ov_int8.xml"
    sibling_bin = tmp_path / "model_ov_int8.bin"
    sibling_xml.write_text("<net/>")
    sibling_bin.write_bytes(b"bin")
    assert ovr._find_prequantized_layout_ir(onnx_file) == sibling_xml

    custom_xml = tmp_path / "custom.xml"
    custom_xml.write_text("<net/>")
    custom_xml.with_suffix(".bin").write_bytes(b"bin")
    monkeypatch.setenv("BIBR_LAYOUT_OV_INT8_IR", str(custom_xml))
    assert ovr._find_prequantized_layout_ir(onnx_file) == custom_xml


def test_explicit_cpu_layout_precision(monkeypatch):
    from bibr.exceptions import ConfigurationError
    from bibr.utils.onnx_providers import create_session

    monkeypatch.delenv("BIBR_OPENVINO_LAYOUT", raising=False)
    assert ovr.openvino_layout_precision("layout (ONNX)") is None
    monkeypatch.setenv("BIBR_OPENVINO_LAYOUT", "int8")
    assert ovr.openvino_layout_precision("NER reference parser (ONNX)") is None
    with pytest.raises(ConfigurationError, match="BIBR_OPENVINO_LAYOUT"):
        ovr.openvino_layout_precision("layout (ONNX)")

    monkeypatch.setenv("BIBR_OPENVINO_LAYOUT", "bf16")
    monkeypatch.setattr(ovr, "openvino_available", lambda: False)
    with pytest.raises(ConfigurationError, match="requires OpenVINO"):
        create_session("dummy", device="cpu", model_name="layout (ONNX)")
    monkeypatch.setattr(ovr, "openvino_available", lambda: True)
    monkeypatch.setattr(ovr, "_get_ov_core", lambda: SimpleNamespace(get_property=lambda *_: []))
    with pytest.raises(ConfigurationError, match="no BF16 support"):
        create_session("dummy", device="cpu", model_name="layout (ONNX)")

    monkeypatch.setenv("BIBR_OPENVINO_LAYOUT", "FP32")
    monkeypatch.setattr(
        ovr, "create_static_layout_session", lambda path, precision: (path, precision)
    )
    assert create_session("dummy", device="cpu", model_name="layout (ONNX)") == (
        ("dummy", "f32"),
        "cpu",
    )


def test_static_layout_session_preserves_page_and_output_order(monkeypatch):
    session = ovr._StaticLayoutSession(SimpleNamespace(inputs=[], outputs=[]))
    session._inputs = [SimpleNamespace(name="pixel_values")]

    def run(self, names, feed, options):
        assert names == ["b", "a"]
        page = feed["pixel_values"]
        assert len(page) == 1
        return [page + 10, page]

    monkeypatch.setattr(ovr.OpenVinoSession, "run", run)
    pages = np.arange(36).reshape(3, 3, 2, 2)
    b, a = session.run(["b", "a"], {"pixel_values": pages})
    np.testing.assert_array_equal(b, pages + 10)
    np.testing.assert_array_equal(a, pages)


def test_static_layout_compiles_dynamic_onnx_for_single_pages(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENVINO_TELEMETRY_OPTOUT", "1")
    pytest.importorskip("openvino")
    import onnx
    from onnx import TensorProto, helper

    from bibr.utils.onnx_providers import create_session

    monkeypatch.setenv("BIBR_OPENVINO_LAYOUT", "fp32")
    path = tmp_path / "layout.onnx"
    shape = ["batch", 3, 5, 7]
    graph = helper.make_graph(
        [helper.make_node("Relu", ["pixel_values"], ["scores"])],
        "layout",
        [helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, shape)],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)
    sess, device = create_session(path, device="cpu", model_name="layout (ONNX)")
    assert device == "cpu"
    assert sess.get_inputs()[0].shape == [1, 3, 5, 7]
    pages = np.arange(315, dtype=np.float32).reshape(3, 3, 5, 7) - 100
    (got,) = sess.run(["scores"], {"pixel_values": pages})
    np.testing.assert_array_equal(got, np.maximum(0, pages))
    sess.close()


def test_static_layout_initializes_requests_before_parallel_use(monkeypatch):
    from bibr.utils import onnx_providers

    events = []
    port = SimpleNamespace(
        get_any_name=lambda: "pixels",
        get_element_type=lambda: "f32",
        get_partial_shape=lambda: [SimpleNamespace(is_static=True, get_length=lambda: 1)] * 4,
    )

    def create_request():
        events.append("create")

        def infer(feed):
            events.append("infer")
            assert feed["pixels"].shape == (1, 1, 1, 1)
            return {}

        return SimpleNamespace(infer=infer)

    def compile_model(model, device, config):
        assert device == "CPU"
        assert config["NUM_STREAMS"] == "1"
        assert config["INFERENCE_NUM_THREADS"] == "4"
        events.append("compile")
        return SimpleNamespace(inputs=[port], outputs=[], create_infer_request=create_request)

    model = SimpleNamespace(input=lambda: port, reshape=lambda shape: None)
    core = SimpleNamespace(read_model=lambda path: model, compile_model=compile_model)
    monkeypatch.setattr(onnx_providers, "available_cpu_count", lambda: 8)
    monkeypatch.setattr(onnx_providers, "_onnx_thread_settings", lambda: (4, False))
    monkeypatch.setattr(ovr, "openvino_available", lambda: True)
    monkeypatch.setattr(ovr, "_get_ov_core", lambda: core)
    session = ovr.create_static_layout_session("layout.onnx", "f32")
    assert events == ["compile", "compile", "create", "infer", "create", "infer"]
    assert session._pool.qsize() == 2
    assert session._compiled is not session._additional_models[0]
    session.close()
    assert session._additional_models == ()
    assert session._pool.empty()


def test_ov_type_to_ort_str_distinguishes_bf16_from_f16():
    assert ovr._ov_type_to_ort_str("bf16") == "tensor(bfloat16)"
    assert ovr._ov_type_to_ort_str("bfloat16") == "tensor(bfloat16)"
    assert ovr._ov_type_to_ort_str("f16") == "tensor(float16)"
    assert ovr._ov_type_to_ort_str("float16") == "tensor(float16)"


def test_static_layout_session_passes_cache_dir(tmp_path, monkeypatch):
    from bibr.utils import onnx_providers

    seen_configs: list[dict] = []
    port = SimpleNamespace(
        get_any_name=lambda: "pixels",
        get_element_type=lambda: "f32",
        get_partial_shape=lambda: [SimpleNamespace(is_static=True, get_length=lambda: 1)] * 4,
    )

    def compile_model(model, device, config):
        seen_configs.append(dict(config))
        req = SimpleNamespace(infer=lambda feed: {})
        return SimpleNamespace(inputs=[port], outputs=[], create_infer_request=lambda: req)

    model = SimpleNamespace(input=lambda: port, reshape=lambda shape: None)
    core = SimpleNamespace(read_model=lambda path: model, compile_model=compile_model)
    monkeypatch.setattr(onnx_providers, "available_cpu_count", lambda: 4)
    monkeypatch.setattr(onnx_providers, "_onnx_thread_settings", lambda: (4, False))
    monkeypatch.setattr(ovr, "openvino_available", lambda: True)
    monkeypatch.setattr(ovr, "_get_ov_core", lambda: core)
    monkeypatch.setattr(ovr, "_ov_cache_root", lambda: tmp_path)
    session = ovr.create_static_layout_session("layout.onnx", "f32")
    assert seen_configs and seen_configs[0]["CACHE_DIR"] == str(
        tmp_path / "blobs" / "layout_static"
    )
    session.close()
