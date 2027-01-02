"""Local inference faults, simulated without CUDA or model files."""

import sys
import threading
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from bibr.exceptions import InputValidationError, UpstreamServiceError
from bibr.utils import gpu_fault, onnx_providers
from bibr.utils.gpu_oom import is_gpu_oom_error
from tests.test_gpu_oom_retries import ARENA_OOM, ILLEGAL_ADDRESS
from tests.test_onnx_providers import _ort_whose_sessions_fail


@pytest.fixture(autouse=True)
def _no_fault_yet(monkeypatch):
    monkeypatch.setattr(gpu_fault, "_fault", None)


@pytest.mark.parametrize("method", ["run", "run_with_iobinding", "run_with_ort_values"])
@pytest.mark.parametrize("cuda", [False, True])
def test_fault_tracking_follows_the_provider_independently_of_shrinkage(monkeypatch, cuda, method):
    monkeypatch.setenv("BIBR_CUDA_ARENA_SHRINK_INTERVAL", "off")
    raw = Mock()
    raw.get_providers.return_value = ["CUDAExecutionProvider" if cuda else "CPUExecutionProvider"]
    call = getattr(raw, method)
    call.side_effect = RuntimeError(ILLEGAL_ADDRESS)
    session = onnx_providers.shrink_arena_after_runs(raw, shrink_cpu_arena=not cuda)
    args = (object(),) if method == "run_with_iobinding" else (None, {})
    with pytest.raises(RuntimeError, match="CUDA failure"):
        getattr(session, method)(*args)
    assert gpu_fault.gpu_fault() is cuda
    if cuda:
        call.assert_called_once_with(*args)
        with pytest.raises(gpu_fault.GpuContextLostError):
            getattr(session, method)(*args)
        assert call.call_count == 1


@pytest.mark.parametrize("cuda", [False, True])
def test_session_setup_does_not_retry_a_lost_context(monkeypatch, tmp_path, cuda):
    from bibr.utils import onnx_graph_opt

    provider = "CUDAExecutionProvider" if cuda else "CPUExecutionProvider"
    ort, opened, _ = _ort_whose_sessions_fail(ILLEGAL_ADDRESS, fail_on=provider)
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setattr(onnx_providers, "get_ort_providers", lambda **kwargs: [provider])
    monkeypatch.setattr(onnx_providers, "cpu_clips_int8_sums", lambda ort: False)
    monkeypatch.setattr(onnx_providers, "_ort_graph_cache_dir", lambda: None)
    model = tmp_path / "model.onnx"
    optimized = tmp_path / "model_opt.onnx" if cuda else model
    monkeypatch.setattr(onnx_graph_opt, "get_optimized_model_path", lambda *a, **k: optimized)
    with pytest.raises(RuntimeError, match="CUDA failure"):
        onnx_providers.create_session(model, allow_mlx=False, allow_openvino=False)
    assert len(opened) == 1
    assert gpu_fault.gpu_fault() is cuda


@pytest.mark.parametrize(
    "error", [InputValidationError(ILLEGAL_ADDRESS), UpstreamServiceError("OCR", ILLEGAL_ADDRESS)]
)
def test_ordinary_errors_during_optional_inference_stay_ordinary(error):
    session = Mock()
    session.get_providers.return_value = ["CUDAExecutionProvider"]
    session.get_provider_options.return_value = {}
    session.run.side_effect = error
    with pytest.raises(type(error)):
        onnx_providers.shrink_arena_after_runs(session).run(None, {})
    assert not gpu_fault.gpu_fault()


def test_memory_pressure_and_context_loss_are_distinct():
    assert is_gpu_oom_error(RuntimeError(ARENA_OOM))
    assert not gpu_fault.note_gpu_fault(RuntimeError(ARENA_OOM))
    assert not is_gpu_oom_error(RuntimeError(f"{ARENA_OOM} {ILLEGAL_ADDRESS}"))
    allocation = RuntimeError(ARENA_OOM)
    allocation.__context__ = RuntimeError(ILLEGAL_ADDRESS)
    assert not gpu_fault.note_gpu_fault(allocation)


def test_optional_specialist_does_not_retry_a_lost_context():
    from bibr.pipeline.ocr_specialists import _SpecialistRun

    def failed_batch(items):
        gpu_fault.note_gpu_fault(RuntimeError(ILLEGAL_ADDRESS))
        raise RuntimeError("batch failed")

    recognizer = SimpleNamespace(recognize_batch=failed_batch)
    with pytest.raises(gpu_fault.GpuContextLostError):
        _SpecialistRun("formula").batch_predictions(recognizer, [1, 2])


def test_layout_preprocessor_cannot_fall_back_after_context_loss(monkeypatch):
    from bibr.layout_onnx import OnnxLayoutBackend

    model = object.__new__(OnnxLayoutBackend)
    model._gpu_pre_session = None
    model._gpu_pre_lock = threading.Lock()
    model._gpu_device_id = 0
    model.size = (4, 4)
    model.rescale_factor = 1.0
    ort = Mock()
    ort.InferenceSession.side_effect = RuntimeError(ILLEGAL_ADDRESS)
    monkeypatch.setattr(onnx_providers, "import_onnxruntime", lambda name: ort)
    monkeypatch.setattr(onnx_providers, "get_ort_providers", lambda **kw: ["CUDAExecutionProvider"])
    with pytest.raises(RuntimeError):
        model._get_gpu_preprocessor()
    assert gpu_fault.gpu_fault()


@pytest.mark.parametrize("model_name", ["layout", "formula"])
def test_binding_before_the_first_run_records_the_fault(model_name):
    session = Mock()
    session.io_binding.return_value.bind_output.side_effect = RuntimeError(ILLEGAL_ADDRESS)
    pixels = np.zeros((1, 2, 2, 3), dtype=np.uint8)
    if model_name == "layout":
        from bibr.layout_onnx import OnnxLayoutBackend

        model = object.__new__(OnnxLayoutBackend)
        model._gpu_pre_session = session
        model._gpu_device_id = 0
        with pytest.raises(RuntimeError):
            model._forward_gpu_u8(pixels)
    else:
        from bibr.ocr.formula_mfr import Pix2TextMfrRecognizer

        model = object.__new__(Pix2TextMfrRecognizer)
        model._enc = session
        model._gpu_device_id = 0
        model._enc_out_name = "hidden"
        with pytest.raises(RuntimeError):
            model._decode_chunk_split_cuda(pixels, 1, 1, defer_enc_shrink=False)
    session.run_with_iobinding.assert_not_called()
    assert gpu_fault.gpu_fault()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_torch_layout_tracks_only_local_cuda_inference(device):
    pytest.importorskip("torch")
    from bibr.layout_base import BaseLayoutDetector

    detector = object.__new__(BaseLayoutDetector)
    detector._runtime = "torch"
    detector._device = SimpleNamespace(type=device)
    detector._compiled = False
    message = "CUDA error: device-side assert triggered"
    detector._image_processor = Mock(side_effect=ValueError(message))
    with pytest.raises(ValueError):
        detector._detect_images([SimpleNamespace(height=1, width=1)])
    assert not gpu_fault.gpu_fault()
    pixels = Mock()
    pixels.to.side_effect = RuntimeError(message)
    detector._image_processor = Mock(return_value={"pixel_values": pixels})
    with pytest.raises(RuntimeError):
        detector._detect_images([SimpleNamespace(height=1, width=1)])
    assert gpu_fault.gpu_fault() is (device == "cuda")


@pytest.mark.parametrize("classifier", ["paper", "section"])
def test_optional_torch_classifier_distinguishes_tokenization_from_cuda(classifier):
    pytest.importorskip("torch")
    from bibr.structure.paper_classifier_model import PaperClassifierModel
    from bibr.structure.section_classifier_model import SectionClassifierModel

    model = object.__new__(
        PaperClassifierModel if classifier == "paper" else SectionClassifierModel
    )
    model.max_length = 32
    model.template_version = 2
    model.device = "cuda:1"
    message = "CUDA error: device-side assert triggered"
    model.tokenizer = Mock(side_effect=RuntimeError(message))
    with pytest.raises(RuntimeError, match="CUDA error"):
        model.classify_batch([("heading", "body")])
    assert not gpu_fault.gpu_fault()
    model.tokenizer = Mock()
    model.tokenizer.return_value.to.side_effect = RuntimeError(message)
    with pytest.raises(RuntimeError, match="CUDA error"):
        model.classify_batch([("heading", "body")])
    assert gpu_fault.gpu_fault()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("message", [ILLEGAL_ADDRESS, ARENA_OOM])
@pytest.mark.parametrize("runtime", ["onnx", "torch", "segmenter"])
def test_warmup_stops_only_on_a_local_terminal_fault(monkeypatch, device, message, runtime):
    from bibr.config import GlobalSettings
    from bibr.segmenter_base import BaseSentenceSegmenter
    from bibr.serve.deployments.layout import LayoutDetector

    failure = Mock(side_effect=RuntimeError(message))
    if runtime == "segmenter":
        model = object.__new__(BaseSentenceSegmenter)
        model._device = device
        model.model = SimpleNamespace(split=failure)
        model._threshold = None
    else:
        model = object.__new__(LayoutDetector)
        model._runtime = runtime
        model._settings = GlobalSettings()
        model._device = SimpleNamespace(type=device)
        model._model = SimpleNamespace(run=failure) if runtime == "onnx" else failure
        model._image_processor = Mock(return_value={})
        torch = SimpleNamespace(
            inference_mode=nullcontext, autocast=lambda **kw: nullcontext(), float16=object()
        )
        monkeypatch.setattr("bibr.serve.deployments.layout._torch_module", lambda: torch)
    lost = device == "cuda" and message == ILLEGAL_ADDRESS
    with pytest.raises(gpu_fault.GpuContextLostError) if lost else nullcontext():
        model._run_warmup()
    failure.assert_called_once()
    assert gpu_fault.gpu_fault() is lost


def test_segmenter_constructor_notes_a_cuda_session_fault(monkeypatch, tmp_path):
    from bibr.segmenter_base import _open_sat_with_cache

    (tmp_path / "model_optimized.onnx").touch()
    (tmp_path / "config.json").touch()
    ort = Mock()
    ort.InferenceSession.side_effect = RuntimeError(ILLEGAL_ADDRESS)
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    sat = type("SaT", (), {"__module__": "wtpsplit_lite"})
    with pytest.raises(RuntimeError, match="CUDA failure"):
        _open_sat_with_cache(sat, tmp_path, {}, ["CUDAExecutionProvider"])
    assert gpu_fault.gpu_fault()
