"""
LayoutDetector — serve variant of the shared PP-DocLayout core (default
PP-DocLayoutV4; :class:`bibr.layout_base.BaseLayoutDetector`).

On GPU, optionally wraps the model with ``torch.compile(mode="default")``
when ``LAYOUT_TORCH_COMPILE`` is set (otherwise eager), and routes all
forward passes through a shared :class:`bibr.serve.batching.GpuBatcher` so
pages from concurrent requests coalesce into fuller padded batches while a
single GPU thread bounds peak VRAM to one batch.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict

import numpy as np

from bibr.layout_base import BaseLayoutDetector
from bibr.layout_utils import (
    _CORRECT_ID2LABEL,
    _IMAGE_LABEL,
    _LABEL_TO_TASK,
    _LARGE_IMAGE_AREA_LANDSCAPE,
    _LARGE_IMAGE_AREA_PORTRAIT,
    _MAX_BATCH_SIZE,
    _MERGE_BBOXES_MODE,
    _NMS_IOU_DIFF,
    _NMS_IOU_SAME,
    _PRESERVE_LABELS,
    DEFAULT_THRESHOLD,
    LABEL_TASK_MAPPING,
    _compute_read_order,
    _filter_containment,
    _iou,
    _is_contained,
    _nms,
    effective_layout_batch_size,
)
from bibr.serve.batching import GpuBatcher
from bibr.utils.device import _torch_module
from bibr.utils.gpu_fault import local_cuda, raise_if_gpu_lost

if TYPE_CHECKING:
    from concurrent.futures import Executor

    from PIL import Image

    from bibr.layout_onnx import OnnxLayoutBackend

logger = logging.getLogger(__name__)

# Labels that should be treated as figure/table/chart captions
_CAPTION_LABELS = {"figure_title"}

__all__ = [
    "DEFAULT_THRESHOLD",
    "LABEL_TASK_MAPPING",
    "LayoutDetector",
    "_CAPTION_LABELS",
    "_CORRECT_ID2LABEL",
    "_IMAGE_LABEL",
    "_LABEL_TO_TASK",
    "_LARGE_IMAGE_AREA_LANDSCAPE",
    "_LARGE_IMAGE_AREA_PORTRAIT",
    "_MAX_BATCH_SIZE",
    "_MERGE_BBOXES_MODE",
    "_NMS_IOU_DIFF",
    "_NMS_IOU_SAME",
    "_PRESERVE_LABELS",
    "_compute_read_order",
    "_filter_containment",
    "_iou",
    "_is_contained",
    "_nms",
]


_PREPROCESS_STREAM_CHUNK = 8


@dataclass(slots=True)
class _PreprocessedPage:
    """One CPU-preprocessed page queued for the GPU layout batcher."""

    image: Image.Image
    pixel_values: np.ndarray
    orig_h: int
    orig_w: int


@dataclass(slots=True)
class _GpuU8Page:
    """One uint8 RGB page queued for zero-copy GPU ONNX resize + V4 forward."""

    image: Image.Image
    u8: np.ndarray


class _BatcherOptions(TypedDict):
    max_batch_size: int
    batch_timeout: float
    executor: Executor | None
    name: str


class _GpuU8Batcher(GpuBatcher[_GpuU8Page, dict]):
    """Queue RGB bytes for GPU preprocessing, leaving extraction off the GPU thread."""

    async def submit_images(self, images: list[Image.Image]) -> list[dict]:
        if not images:
            return []

        def _to_u8_chunk(chunk: list[Image.Image]) -> list[_GpuU8Page]:
            out: list[_GpuU8Page] = []
            for img in chunk:
                rgb = img if img.mode == "RGB" else img.convert("RGB")
                out.append(_GpuU8Page(img, np.asarray(rgb, dtype=np.uint8)))
            return out

        chunk_size = max(1, int(getattr(self, "_max_batch_size", _PREPROCESS_STREAM_CHUNK)))
        if len(images) <= chunk_size * 2:
            pages = await asyncio.to_thread(_to_u8_chunk, images)
            return await asyncio.gather(*(self.submit(page) for page in pages))

        # Bound concurrent uint8 copies to two batches in flight so a long paper
        # does not materialize 30+ full-resolution RGB arrays before GPU runs.
        chunks = [images[i : i + chunk_size] for i in range(0, len(images), chunk_size)]
        results: list[dict] = []
        prev_tasks: list[asyncio.Task[dict]] | None = None
        next_prep = asyncio.create_task(asyncio.to_thread(_to_u8_chunk, chunks[0]))
        try:
            for idx in range(len(chunks)):
                pages = await next_prep
                if idx + 1 < len(chunks):
                    next_prep = asyncio.create_task(
                        asyncio.to_thread(_to_u8_chunk, chunks[idx + 1])
                    )
                cur_tasks = [asyncio.create_task(self.submit(page)) for page in pages]
                if prev_tasks is not None:
                    results.extend(await asyncio.gather(*prev_tasks))
                prev_tasks = cur_tasks
            if prev_tasks is not None:
                results.extend(await asyncio.gather(*prev_tasks))
            return results
        except BaseException:
            if not next_prep.done():
                next_prep.cancel()
            if prev_tasks is not None:
                for task in prev_tasks:
                    task.cancel()
            await asyncio.gather(next_prep, *(prev_tasks or ()), return_exceptions=True)
            raise


class _PreprocessedBatcher(GpuBatcher[_PreprocessedPage, dict]):
    """Overlap bounded chunks of CPU resize with GPU inference."""

    async def submit_images(
        self, images: list[Image.Image], model: OnnxLayoutBackend
    ) -> list[dict]:
        loop = asyncio.get_running_loop()
        chunks = [
            images[start : start + _PREPROCESS_STREAM_CHUNK]
            for start in range(0, len(images), _PREPROCESS_STREAM_CHUNK)
        ]
        pending = loop.run_in_executor(None, model.preprocess, chunks[0])
        gpu_tasks: list[asyncio.Task[dict]] = []
        try:
            for idx, chunk in enumerate(chunks):
                pv = await pending
                if idx + 1 < len(chunks):
                    pending = loop.run_in_executor(None, model.preprocess, chunks[idx + 1])
                for i, img in enumerate(chunk):
                    page = _PreprocessedPage(img, pv[i], img.height, img.width)
                    gpu_tasks.append(asyncio.create_task(self.submit(page)))
            return await asyncio.gather(*gpu_tasks)
        except BaseException:
            # A later resize can fail after earlier chunks have entered the queue.
            pending.cancel()
            for task in gpu_tasks:
                task.cancel()
            await asyncio.gather(pending, *gpu_tasks, return_exceptions=True)
            raise


class LayoutDetector(BaseLayoutDetector):
    """PP-DocLayout layout detection model wrapper (serve variant; default PP-DocLayoutV4)."""

    _variant = "serve"

    def _install_model(self, model) -> None:
        if self._runtime == "onnx":
            # ORT owns graph optimisation; torch.compile does not apply. The
            # warmup still matters on CUDA (arena growth, cuDNN algorithm
            # search inside the EP).
            self._model = model
            if self._device.type == "cuda":
                self._run_warmup()
        else:
            if self._settings.layout.torch_compile and self._device.type == "cuda":
                model = self._compile_model(model)
            else:
                logger.info("torch.compile disabled for layout (LAYOUT_TORCH_COMPILE=false)")
            self._model = model
            # Warm up on GPU whether compiled or eager: the first real forward
            # otherwise pays cuDNN autotuning + CUDA allocator growth + GPU clock
            # ramp, which surfaces as an inflated layout time on the first paper(s)
            # after a (re)start. Running it here moves that cost into setup(), inside
            # the healthcheck start_period, so real requests hit a warm model.
            if self._device.type == "cuda":
                self._run_warmup()

        # Single GPU thread + a single batching collector serialize every layout
        # forward, so peak VRAM is bounded to one batch no matter how many
        # requests are in flight; the batcher also coalesces concurrent
        # requests' pages into fuller padded batches. See bibr/serve/batching.py.
        from concurrent.futures import ThreadPoolExecutor

        session = getattr(model, "session", None)
        is_mlx_session = bool(
            session is not None
            and hasattr(session, "get_providers")
            and "MLXExecutionProvider" in (session.get_providers() or ())
        )
        optimal_reqs = getattr(session, "_optimal_requests", None)
        self._cpu_dp = (
            self._runtime == "onnx"
            and self._device.type == "cpu"
            and not is_mlx_session
            and optimal_reqs != 1
        )
        self._cpu_dp_max_workers = (
            optimal_reqs if isinstance(optimal_reqs, int) and optimal_reqs > 0 else 6
        )
        self._gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="layout-gpu")
        self._batcher = self._build_batcher()

    def _build_batcher(
        self,
    ) -> _GpuU8Batcher | _PreprocessedBatcher | GpuBatcher[Image.Image, list[dict]]:
        """Choose one input format and result type for this detector's single queue."""
        options = _BatcherOptions(
            max_batch_size=effective_layout_batch_size(
                self._settings,
                getattr(getattr(self, "_device", None), "type", None),
                runtime=getattr(self, "_runtime", None),
            ),
            batch_timeout=max(0.0, self._settings.layout.batch_timeout_ms / 1000.0),
            executor=getattr(self, "_gpu_executor", None),
            name="layout",
        )
        if (
            getattr(self, "_runtime", None) == "onnx"
            and getattr(self._detect_images, "__func__", None) is BaseLayoutDetector._detect_images
        ):
            model = getattr(self, "_model", None)
            if getattr(model, "supports_gpu_preprocess", False) and hasattr(model, "run_u8_pages"):
                return _GpuU8Batcher(self._run_u8_gpu, **options)
            if callable(getattr(model, "preprocess", None)) and hasattr(model, "run_preprocessed"):
                return _PreprocessedBatcher(self._run_preprocessed_gpu, **options)
        return GpuBatcher(self._detect_images, **options)

    def _run_preprocessed_gpu(self, items: list[_PreprocessedPage]) -> list[dict]:
        """Run ONNX GPU forward + decode on pre-resized pages, with OOM split/CPU fallback."""
        from bibr.layout_base import _is_oom_error

        model: OnnxLayoutBackend = self._model
        batch_pv = np.stack([it.pixel_values for it in items], axis=0)
        orig_sizes = [(it.orig_h, it.orig_w) for it in items]
        try:
            return model.run_preprocessed(batch_pv, orig_sizes)
        except Exception as exc:
            on_gpu = self._runs_on_gpu()
            if not _is_oom_error(exc, on_gpu=on_gpu):
                raise
            if len(items) <= 1:
                if not (on_gpu and self._can_detect_on_cpu()):
                    raise
                logger.warning("Layout OOM on a single page; running it on the CPU")
                return model.run_on_cpu([items[0].image])
            half = max(1, len(items) // 2)
            logger.warning(
                "Layout OOM with batch size %d, retrying as %d + %d",
                len(items),
                half,
                len(items) - half,
            )
            return self._run_preprocessed_gpu(items[:half]) + self._run_preprocessed_gpu(
                items[half:]
            )

    def _run_u8_gpu(self, items: list[_GpuU8Page], *, pad: bool = True) -> list[dict]:
        """Resize uint8 pages directly into one CUDA batch and run the V4 detector."""
        from bibr.layout_base import _is_oom_error

        if not items:
            return []
        model: OnnxLayoutBackend = self._model
        fixed_b = getattr(self._batcher, "_max_batch_size", 0)
        fixed_b = fixed_b if pad and isinstance(fixed_b, int) and fixed_b > 1 else 0
        try:
            return model.run_u8_pages([it.u8 for it in items], fixed_batch=fixed_b)
        except Exception as exc:
            on_gpu = self._runs_on_gpu()
            if not _is_oom_error(exc, on_gpu=on_gpu):
                raise
            if len(items) <= 1:
                if not (on_gpu and self._can_detect_on_cpu()):
                    raise
                logger.warning("Layout OOM on a single page; running it on the CPU")
                return model.run_on_cpu([items[0].image])
            half = max(1, len(items) // 2)
            logger.warning(
                "Layout OOM with batch size %d, retrying as %d + %d",
                len(items),
                half,
                len(items) - half,
            )
            # Retrying with the old padding would allocate the same failed batch.
            return self._run_u8_gpu(items[:half], pad=False) + self._run_u8_gpu(
                items[half:], pad=False
            )

    async def aclose(self) -> None:
        """Release the batcher + GPU executor (best-effort worker teardown)."""
        await self._batcher.close()
        executor = getattr(self, "_gpu_executor", None)
        if executor is not None:
            executor.shutdown(wait=False)

    @property
    def loaded(self) -> bool:
        # Serve worker constructs eagerly and never unloads — duck-types
        # against the local LayoutDetector for ResourceManager checks.
        return True

    def _compile_model(self, model):
        """Wrap the model in ``torch.compile(mode="default")`` for Inductor fusion.

        Returns the eager model unchanged on failure.
        """
        torch = _torch_module()

        try:
            with local_cuda(self._device.type):
                model = torch.compile(model, mode="default")
            # Compiled graphs recompile on new input shapes, so enable fixed-size
            # batch padding (see BaseLayoutDetector._detect_pytorch).
            self._compiled = True
            logger.info("torch.compile(default) applied to layout model")
        except Exception:
            raise_if_gpu_lost()
            logger.warning("torch.compile not available, using eager mode", exc_info=True)
        return model

    def _run_warmup(self):
        """Run one forward pass to warm the GPU before real traffic.

        Primes cuDNN autotuning, grows the CUDA caching allocator, and ramps GPU
        clocks out of idle — costs the first real forward would otherwise pay.
        Runs for both the eager and torch.compile paths (compile additionally
        needs it to trigger Inductor autotuning). Best-effort unless the CUDA context is lost.
        """
        from PIL import Image

        if self._runtime == "onnx":
            try:
                batch_size = effective_layout_batch_size(
                    self._settings,
                    getattr(getattr(self, "_device", None), "type", None),
                    runtime=self._runtime,
                )
                with local_cuda(self._device.type):
                    self._model.run([Image.new("RGB", (640, 480))] * batch_size)
                logger.info("Layout model warmup complete (onnxruntime)")
            except Exception:
                raise_if_gpu_lost()
                logger.warning("Layout model warmup failed", exc_info=True)
            return

        torch = _torch_module()

        try:
            dummy = Image.new("RGB", (640, 480))
            processor = self._image_processor
            if processor is None:
                raise RuntimeError("Layout image processor unavailable for warmup")
            inputs = processor(
                images=[dummy]
                * effective_layout_batch_size(
                    self._settings,
                    getattr(getattr(self, "_device", None), "type", None),
                    runtime=self._runtime,
                ),
                return_tensors="pt",
            )
            import contextlib

            with local_cuda(self._device.type):
                inputs = {k: v.to(self._device) for k, v in inputs.items()}
                autocast_ctx = (
                    torch.autocast(device_type="cuda", dtype=torch.float16)
                    if self._device.type == "cuda"
                    else contextlib.nullcontext()
                )
                with torch.inference_mode(), autocast_ctx:
                    self._model(**inputs)
                if self._device.type == "cuda":
                    torch.cuda.empty_cache()
            logger.info("Layout model warmup complete (autotuning finished)")
        except Exception:
            raise_if_gpu_lost()
            logger.warning("Layout model warmup failed", exc_info=True)

    async def detect_batch(self, images: list[Image.Image]) -> list[list[dict]]:
        """Detect layout on a batch of PIL images via the shared GpuBatcher.

        Pages are submitted individually so that pages from *concurrent requests*
        coalesce into the same forward pass; the single collector + single-thread
        GPU executor serialize those passes, bounding peak VRAM to one batch.
        Under torch.compile each fn call pads to _MAX_BATCH_SIZE (see
        ``_detect_pytorch``) so the graph never recompiles. Result order matches
        ``images``.
        """
        if not images:
            return []

        if (
            getattr(self, "_cpu_dp", False)
            and effective_layout_batch_size(self._settings, "cpu") == 1
        ):
            from bibr.utils.onnx_providers import (
                cpu_data_parallel_workers,
                get_cpu_inference_pool,
            )

            workers = min(
                cpu_data_parallel_workers(cap=6),
                int(getattr(self, "_cpu_dp_max_workers", 6)),
            )
            if workers > 1:
                for img in images:
                    if hasattr(img, "load"):
                        img.load()
                pool = get_cpu_inference_pool()
                sem = getattr(self, "_cpu_dp_sem", None)
                if (
                    sem is None
                    or getattr(self, "_cpu_dp_loop", None) is not asyncio.get_running_loop()
                ):
                    sem = asyncio.Semaphore(workers)
                    self._cpu_dp_sem = sem
                    self._cpu_dp_loop = asyncio.get_running_loop()
                loop = asyncio.get_running_loop()

                async def _run_page(img: Image.Image) -> list[dict]:
                    async with sem:
                        return await loop.run_in_executor(pool, self._detect_single_cpu_dp, img)

                return await asyncio.gather(*(_run_page(img) for img in images))

        batcher = self._batcher
        if isinstance(batcher, _GpuU8Batcher):
            raw_results = await batcher.submit_images(images)
        elif isinstance(batcher, _PreprocessedBatcher):
            raw_results = await batcher.submit_images(images, self._model)
        else:
            return await asyncio.gather(*(batcher.submit(img) for img in images))

        # Keep postprocessing off the shared GPU thread.
        return [
            self._postprocess(res, img.width, img.height)
            for res, img in zip(raw_results, images, strict=True)
        ]
