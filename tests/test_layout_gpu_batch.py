"""Test CUDA input layout and memory handling using real ORT bindings on the CPU."""

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import pytest

from bibr.layout_onnx import OnnxLayoutBackend, _build_v4_gpu_preprocessor_bytes
from bibr.serve.deployments.layout import LayoutDetector, _GpuU8Page


@pytest.mark.parametrize(
    ("sizes", "fixed"),
    [([(9, 7)] * 4, 4), ([(9, 7), (9, 7), (5, 6), (9, 7)], 5), ([(5, 6)], 4), ([(9, 7)] * 2, 0)],
)
def test_pages_write_one_detector_batch_in_order(monkeypatch, sizes, fixed):
    """Use CPU ORT bindings to exercise the actual resize graph and buffer offsets."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    resize = ort.InferenceSession(
        _build_v4_gpu_preprocessor_bytes(6, 8, 1 / 255),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    allocate = ort.OrtValue.ortvalue_from_shape_and_type
    bind = ort.IOBinding.bind_output

    def allocate_cpu(shape, dtype, device, device_id):
        assert (device, device_id) == ("cuda", 1)
        return allocate(shape, dtype, "cpu", 0)

    def bind_cpu(self, name, device, device_id, dtype, shape, ptr):
        assert (device, device_id) == ("cuda", 1)
        bind(self, name, "cpu", 0, dtype, shape, ptr)

    rng = np.random.default_rng(42)
    pages = [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for h, w in sizes]
    pages[0] = pages[0][:, ::-1]
    expected = np.concatenate([resize.run(None, {"img_u8": p[None]})[0] for p in pages])
    monkeypatch.setattr(ort.OrtValue, "ortvalue_from_shape_and_type", allocate_cpu)
    monkeypatch.setattr(ort.IOBinding, "bind_output", bind_cpu)

    def reject_stack(*args, **kwargs):
        pytest.fail("A full-resolution host batch should not be needed")

    monkeypatch.setattr(np, "stack", reject_stack)
    deferred = []

    @contextmanager
    def defer_shrink():
        deferred.append(len(resizes))
        yield

    resizes = []

    def resize_one(io):
        resizes.append(io)
        resize.run_with_iobinding(io)

    model = object.__new__(OnnxLayoutBackend)
    model._gpu_pre_session = SimpleNamespace(
        defer_shrink=defer_shrink, io_binding=resize.io_binding, run_with_iobinding=resize_one
    )
    model._gpu_device_id = 1
    model.size = (6, 8)
    calls = []

    def detect(pixels, actual, fixed):
        calls.append((actual, fixed))
        assert len(pixels.numpy()) == max(actual, fixed)
        np.testing.assert_array_equal(pixels.numpy()[:actual], expected)
        for padded in pixels.numpy()[actual:]:
            np.testing.assert_array_equal(padded, expected[-1])
        return ()

    model._detect_gpu_pixels = detect
    model._decode_v4 = lambda _, sizes: sizes
    assert model.run_u8_pages(pages, fixed_batch=fixed) == sizes
    assert calls == [(len(sizes), fixed)]
    padded_sizes = sizes + [sizes[-1]] * (fixed - len(sizes))
    assert len(resizes) == len(padded_sizes)
    assert deferred == [
        i for i, size in enumerate(padded_sizes[:-1]) if size == padded_sizes[i + 1]
    ]


def test_mixed_oom_retries_drop_padding_and_keep_order():
    calls = []

    def run(pages, *, fixed_batch):
        calls.append((len(pages), fixed_batch))
        if len(pages) > 2:
            raise RuntimeError("CUDA out of memory")
        return [page.shape[:2] for page in pages]

    detector = object.__new__(LayoutDetector)
    detector._batcher = SimpleNamespace(_max_batch_size=4)
    detector._model = SimpleNamespace(run_u8_pages=run)
    detector._runs_on_gpu = lambda: True
    sizes = [(2, 4), (5, 3), (5, 3)]
    items = [_GpuU8Page(None, np.zeros((h, w, 3), dtype=np.uint8)) for h, w in sizes]
    assert detector._run_u8_gpu(items) == sizes
    assert calls == [(3, 4), (1, 0), (2, 0)]


@pytest.mark.parametrize("separate_pages", [False, True])
def test_failed_gpu_resize_keeps_fixed_detector_batch(monkeypatch, separate_pages):
    """CPU resize fallback must preserve padding and emit just the real detections."""
    import threading

    from bibr.layout_onnx import PP_DOCLAYOUT_V4
    from bibr.utils import onnx_providers

    initializations = []

    def fail_resize(name):
        initializations.append(name)
        raise RuntimeError("CUDA preprocessor unavailable")

    monkeypatch.setattr(onnx_providers, "import_onnxruntime", fail_resize)
    model = object.__new__(OnnxLayoutBackend)
    model.architecture = PP_DOCLAYOUT_V4
    model.device = "cuda"
    model._gpu_pre_session = None
    model._gpu_pre_lock = threading.Lock()
    model.size = (6, 8)
    model.rescale_factor = 1 / 255
    model.image_mean = [0.0] * 3
    model.image_std = [1.0] * 3
    model.rescale_before_resize = True
    model.manifest = {}
    model.threshold = 0.5
    model.rescue_threshold = None
    model._input_name = "pixel_values"
    model.output_names = ("logits", "pred_boxes", "relative_order_logits", "successor_order_logits")

    def detect(names, feed):
        pixels = feed["pixel_values"]
        assert pixels.shape == (4, 3, 6, 8)
        np.testing.assert_array_equal(pixels[0], 0.0)
        np.testing.assert_array_equal(pixels[1:], 1.0)
        return [
            np.ones((4, 1, 1), dtype=np.float32),
            np.full((4, 1, 10), 0.5, dtype=np.float32),
            np.zeros((4, 1, 1), dtype=np.float32),
            np.zeros((4, 1, 1), dtype=np.float32),
        ]

    model.session = SimpleNamespace(run=detect)
    pages = [np.zeros((9, 7, 3), dtype=np.uint8), np.full((9, 7, 3), 255, dtype=np.uint8)]
    if separate_pages:
        pages[1] = pages[1][:5]
        results = model.run_u8_pages(pages, fixed_batch=4)
    else:
        results = model.run_u8_batch(np.stack(pages), [(9, 7)] * 2, fixed_batch=4)

    assert len(results) == 2
    for result, page in zip(results, pages, strict=True):
        height, width = page.shape[:2]
        np.testing.assert_array_equal(result["boxes"], [[width / 2, height / 2] * 2])
    assert not model._get_gpu_preprocessor()
    assert initializations == ["GPU layout preprocessor"]


@pytest.mark.parametrize(("in_hw", "out_hw"), [((120, 90), (64, 64)), ((1650, 1275), (800, 800))])
def test_v4_gpu_preprocessor_matches_cpu_single_round_u8(in_hw, out_hw) -> None:
    from bibr.layout_onnx import _resize_float_from_u8_hwc

    rng = np.random.default_rng(77)
    hwc = rng.integers(0, 256, size=(*in_hw, 3), dtype=np.uint8)
    cpu_u8 = _resize_float_from_u8_hwc(hwc, *out_hw)
    cpu_out = np.transpose(cpu_u8.astype(np.float32) * np.float32(1.0 / 255.0), (2, 0, 1))[None]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(
        _build_v4_gpu_preprocessor_bytes(*out_hw, 1.0 / 255.0),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    gpu_out = sess.run(None, {"img_u8": hwc[None]})[0]
    diff = np.abs(cpu_out - gpu_out)
    # GPU Resize matches CPU single-round uint8 quantization within <= 1/255 everywhere.
    assert float(diff.max()) <= (1.001 / 255.0)
    assert float((diff == 0).mean()) > 0.99
