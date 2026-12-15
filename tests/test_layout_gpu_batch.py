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
