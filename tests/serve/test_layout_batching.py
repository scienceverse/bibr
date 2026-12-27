"""The serve LayoutDetector routes pages through a GpuBatcher.

These tests exercise the wiring (per-page submission, order-preserving
results, batcher construction) without loading the PyTorch model — the
coalescing/serialization guarantees themselves are covered by
test_gpu_batcher.py.
"""

import asyncio
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from bibr.config import GlobalSettings
from bibr.serve.deployments.layout import _MAX_BATCH_SIZE, LayoutDetector


def _page(width: int) -> Image.Image:
    """A PIL page image tagged by its width (used as an identity marker)."""
    return Image.new("RGB", (width, 100))


class _FakeBatcher:
    """Records submitted items; echoes one region keyed by the page width."""

    def __init__(self):
        self.items: list = []

    async def submit(self, item):
        self.items.append(item)
        return [{"echo": item.width}]

    async def close(self):
        pass


def _detector_with(batcher) -> LayoutDetector:
    det = object.__new__(LayoutDetector)
    det._settings = GlobalSettings()
    det._batcher = batcher
    return det


async def test_detect_batch_empty_short_circuits():
    det = _detector_with(_FakeBatcher())
    assert await det.detect_batch([]) == []


async def test_detect_batch_submits_each_page_and_preserves_order():
    fake = _FakeBatcher()
    det = _detector_with(fake)
    pages = [_page(w) for w in (5, 6, 7)]
    out = await det.detect_batch(pages)
    assert fake.items == pages  # every page submitted individually, in order
    assert out == [[{"echo": 5}], [{"echo": 6}], [{"echo": 7}]]


def test_raw_onnx_detection_preserves_fixed_batch():
    det = object.__new__(LayoutDetector)
    det._runtime = "onnx"

    def run(images, *, fixed_batch):
        return [{"padded": fixed_batch} for _ in images]

    det._model = SimpleNamespace(run=run)
    det._postprocess = lambda result, w, h: [result]
    assert det._detect_images([_page(3)], fixed_batch=4) == [[{"padded": 4}]]


def test_preprocessed_onnx_detection_preserves_fixed_batch():
    det = object.__new__(LayoutDetector)
    det._runtime = "onnx"

    def run_preprocessed(batch, sizes, *, fixed_batch):
        return [{"padded": fixed_batch, "n": len(sizes)} for _ in sizes]

    det._model = SimpleNamespace(run_preprocessed=run_preprocessed)
    det._postprocess = lambda result, w, h: [result]
    pv = np.zeros((1, 3, 8, 8), dtype=np.float32)
    assert det._detect_images([_page(3)], pixel_values=pv, fixed_batch=4) == [
        [{"padded": 4, "n": 1}]
    ]


@pytest.mark.parametrize(
    ("providers", "optimal_requests", "expect_dp", "expect_cap"),
    [
        (["CPUExecutionProvider"], None, True, 6),
        (["CPUExecutionProvider"], 2, True, 2),
        (["CPUExecutionProvider"], 1, False, 1),
        (["MLXExecutionProvider"], None, False, 6),
    ],
)
async def test_serve_cpu_dp_disabled_for_mlx_and_single_stream(
    providers, optimal_requests, expect_dp, expect_cap
):
    det = object.__new__(LayoutDetector)
    det._runtime = "onnx"
    det._device = SimpleNamespace(type="cpu")
    det._settings = GlobalSettings()
    det._run_warmup = lambda: None
    fake_sess = SimpleNamespace(
        get_providers=lambda: providers,
        _optimal_requests=optimal_requests,
    )
    model = SimpleNamespace(session=fake_sess, run=lambda imgs: [{} for _ in imgs])
    det._install_model(model)
    try:
        assert det._cpu_dp is expect_dp
        assert det._cpu_dp_max_workers == expect_cap
    finally:
        await det.aclose()


@pytest.mark.parametrize("route", ["torch", "onnx", "preprocessed"])
async def test_installed_detector_runs_one_queue_off_loop_and_closes_it(route):
    det = object.__new__(LayoutDetector)
    det._runtime = "torch" if route == "torch" else "onnx"
    det._device = SimpleNamespace(type="cpu")
    det._settings = GlobalSettings()
    det._settings.layout.batch_size = 2
    loop_thread = threading.get_ident()

    def detect(images):
        assert threading.get_ident() != loop_thread
        return [{"width": img.width} for img in images]

    def preprocess(images):
        assert threading.get_ident() != loop_thread
        return np.zeros((len(images), 3, 8, 8))

    def run_preprocessed(batch, sizes):
        assert threading.get_ident() != loop_thread
        return [{"width": w} for h, w in sizes]

    model = SimpleNamespace()
    if route == "torch":
        det._detect_pytorch = lambda images, sizes: [[item] for item in detect(images)]
    elif route == "onnx":
        model.run = detect
    else:
        model.preprocess = preprocess
        model.run_preprocessed = run_preprocessed
    det._postprocess = lambda result, w, h: [result]
    det._install_model(model)
    try:
        assert await det.detect_batch([_page(7), _page(3)]) == [[{"width": 7}], [{"width": 3}]]
    finally:
        await det.aclose()
    assert det._batcher._collector is None
    with pytest.raises(RuntimeError, match="shutdown"):
        det._gpu_executor.submit(lambda: None)


async def test_gpu_preprocess_batches_rgb_pages_and_postprocesses_once():
    det = object.__new__(LayoutDetector)
    det._runtime = "onnx"
    det._device = SimpleNamespace(type="cuda")
    det._settings = GlobalSettings()
    det._settings.layout.batch_size = 4
    det._settings.layout.batch_timeout_ms = 0

    def run_u8_pages(pages, *, fixed_batch):
        assert fixed_batch == 4
        assert all(page.dtype == np.uint8 and page.shape[-1] == 3 for page in pages)
        return [{"width": page.shape[1]} for page in pages]

    model = SimpleNamespace(supports_gpu_preprocess=False, run_u8_pages=run_u8_pages)
    # Select the queue only once the detector has finished warming up.
    det._run_warmup = lambda: setattr(model, "supports_gpu_preprocess", True)
    det._postprocess = lambda result, w, h: [{**result, "size": (w, h)}]
    det._install_model(model)
    try:
        assert await det.detect_batch([_page(5), _page(8).convert("L")]) == [
            [{"width": 5, "size": (5, 100)}],
            [{"width": 8, "size": (8, 100)}],
        ]
    finally:
        await det.aclose()


async def test_later_preprocessing_failure_cancels_earlier_submissions(monkeypatch):
    from bibr.serve.deployments import layout

    monkeypatch.setattr(layout, "_PREPROCESS_STREAM_CHUNK", 1)
    started = threading.Event()
    cancelled = asyncio.Event()

    def preprocess(images):
        if images[0].width == 5:
            return np.zeros((1, 3, 8, 8))
        assert started.wait(timeout=10)
        raise ValueError("resize failed")

    async def submit(page):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    det = object.__new__(LayoutDetector)
    det._runtime = "onnx"
    det._settings = GlobalSettings()
    det._model = SimpleNamespace(preprocess=preprocess, run_preprocessed=pytest.fail)
    det._batcher = det._build_batcher()
    monkeypatch.setattr(det._batcher, "submit", submit)
    try:
        with pytest.raises(ValueError, match="resize failed"):
            await det.detect_batch([_page(5), _page(6)])
        assert cancelled.is_set()
    finally:
        await det.aclose()


async def test_build_batcher_wires_detect_fn_and_layout_batch_size():
    det = object.__new__(LayoutDetector)
    det._settings = GlobalSettings()
    det._gpu_executor = None
    det._detect_images = lambda batch: [["region"] for _ in batch]  # type: ignore[method-assign]
    batcher = det._build_batcher()
    try:
        assert batcher._fn is det._detect_images
        assert batcher._max_batch_size == _MAX_BATCH_SIZE
    finally:
        await batcher.close()


async def test_detect_batch_coalesces_concurrent_requests_through_real_batcher():
    """Two concurrent requests' pages may share a single fn batch."""
    batches: list[list] = []

    def fn(batch):
        batches.append(list(batch))
        return [[{"echo": img.width}] for img in batch]

    det = object.__new__(LayoutDetector)
    det._settings = GlobalSettings()
    det._gpu_executor = None
    det._detect_images = fn  # type: ignore[method-assign]
    det._batcher = det._build_batcher()
    try:
        req_a = [_page(i) for i in range(3)]
        req_b = [_page(10 + i) for i in range(3)]
        res_a, res_b = await asyncio.gather(det.detect_batch(req_a), det.detect_batch(req_b))
        assert [r[0]["echo"] for r in res_a] == [0, 1, 2]
        assert [r[0]["echo"] for r in res_b] == [10, 11, 12]
        assert all(len(b) <= _MAX_BATCH_SIZE for b in batches)
        assert sum(len(b) for b in batches) == 6
    finally:
        await det._batcher.close()


async def test_build_batcher_uses_effective_batch_for_cpu_and_cuda(monkeypatch):
    """The serve micro-batcher runs one page at a time on CPU (no arena
    growth) and keeps the configured batch on CUDA; explicit wins."""
    from bibr.layout_utils import effective_layout_batch_size

    async def _max_batch(device_type, env_batch=None):
        if env_batch is not None:
            monkeypatch.setenv("LAYOUT_BATCH_SIZE", env_batch)
        else:
            monkeypatch.delenv("LAYOUT_BATCH_SIZE", raising=False)
        det = object.__new__(LayoutDetector)
        det._settings = GlobalSettings()
        det._device = SimpleNamespace(type=device_type)
        det._gpu_executor = None
        det._detect_images = lambda batch: [[{}] for _ in batch]  # type: ignore[method-assign]
        batcher = det._build_batcher()
        try:
            assert batcher._max_batch_size == effective_layout_batch_size(
                det._settings, device_type
            )
            return batcher._max_batch_size
        finally:
            await batcher.close()

    assert await _max_batch("cpu") == 1
    assert await _max_batch("cuda") == 8
    assert await _max_batch("cpu", "4") == 4


def test_onnx_warmup_uses_effective_batch_on_cpu():
    """The ONNX warmup forwards the effective CPU batch (1), not raw 8."""
    det = object.__new__(LayoutDetector)
    det._settings = GlobalSettings()
    det._device = SimpleNamespace(type="cpu")
    det._runtime = "onnx"
    seen = {}

    class _FakeModel:
        def run(self, batch):
            seen["n"] = len(batch)
            return [[{}] for _ in batch]

    det._model = _FakeModel()
    det._run_warmup()

    assert seen["n"] == 1


def test_torch_warmup_uses_effective_batch_on_cpu(monkeypatch):
    """The torch warmup also forwards the effective CPU batch."""
    import types
    from unittest.mock import MagicMock

    det = object.__new__(LayoutDetector)
    det._settings = GlobalSettings()
    det._device = SimpleNamespace(type="cpu")
    det._runtime = "torch"
    det._model = MagicMock()
    seen = {}

    class _FakeProcessor:
        def __call__(self, images, return_tensors=None):
            seen["n"] = len(images)
            mock = MagicMock()
            mock.to.return_value = mock
            return {"x": mock}

    det._image_processor = _FakeProcessor()
    fake_torch = types.ModuleType("torch")
    fake_torch.inference_mode = lambda: __import__("contextlib").nullcontext()  # type: ignore[attr-defined]
    fake_torch.cuda = SimpleNamespace(empty_cache=lambda: None)  # type: ignore[attr-defined]
    monkeypatch.setattr("bibr.utils.device.torch", fake_torch)

    det._run_warmup()

    assert seen["n"] == 1


async def test_batcher_before_model_installation_uses_plain_images():
    det = object.__new__(LayoutDetector)
    det._runtime = "onnx"
    det._settings = GlobalSettings()
    batcher = det._build_batcher()
    try:
        assert batcher._fn == det._detect_images
    finally:
        await batcher.close()
