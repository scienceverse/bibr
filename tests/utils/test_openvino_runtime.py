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


def test_is_dp_model_keeps_sat_and_text_segmenter_off_throughput_streams():
    """FP16 wtpsplit-sat and sequential reference text segmenter must stay on LATENCY."""
    assert ovr._is_dp_model("wtpsplit-sat") is False
    assert ovr._is_dp_model("reference text segmenter") is False
    assert ovr._is_dp_model("layout (ONNX)") is True
    assert ovr._is_dp_model("NER reference parser (ONNX)") is True
    assert ovr._is_dp_model("section classifier (ONNX)") is False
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
