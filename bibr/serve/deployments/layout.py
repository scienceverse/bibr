"""
LayoutDetector — serve variant of the shared PP-DocLayoutV3 core
(:class:`bibr.layout_base.BaseLayoutDetector`).

On GPU, optionally wraps the model with ``torch.compile(mode="default")``
when ``LAYOUT_TORCH_COMPILE`` is set (otherwise eager), and routes all
forward passes through a shared :class:`bibr.serve.batching.GpuBatcher` so
pages from concurrent requests coalesce into fuller padded batches while a
single GPU thread bounds peak VRAM to one batch.
"""

import logging
from dataclasses import dataclass
from typing import Any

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

    image: Any
    pixel_values: np.ndarray
    orig_h: int
    orig_w: int


@dataclass(slots=True)
class _GpuU8Page:
    """One uint8 RGB page queued for zero-copy GPU ONNX resize + V4 forward."""

    image: Any
    u8: np.ndarray
    orig_h: int
    orig_w: int


class LayoutDetector(BaseLayoutDetector):
    """PP-DocLayoutV3 layout detection model wrapper (serve variant)."""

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

        self._cpu_dp = self._runtime == "onnx" and self._device.type == "cpu"
        self._gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="layout-gpu")
        self._batcher = self._build_batcher()

    def _build_batcher(self):
        """Construct the per-detector micro-batcher over ``_detect_images``."""
        from bibr.serve.batching import GpuBatcher

        timeout = max(0.0, self._settings.layout.batch_timeout_ms / 1000.0)
        return GpuBatcher(
            self._detect_images,
            max_batch_size=effective_layout_batch_size(
                self._settings,
                getattr(getattr(self, "_device", None), "type", None),
                runtime=getattr(self, "_runtime", None),
            ),
            batch_timeout=timeout,
            executor=getattr(self, "_gpu_executor", None),
            name="layout",
        )

    def _run_preprocessed_gpu(self, items: list[_PreprocessedPage]) -> list[dict]:
        """Run ONNX GPU forward + decode on pre-resized pages, with OOM split/CPU fallback."""
        from bibr.layout_base import _is_oom_error

        batch_pv = np.stack([it.pixel_values for it in items], axis=0)
        orig_sizes = [(it.orig_h, it.orig_w) for it in items]
        try:
            return self._model.run_preprocessed(batch_pv, orig_sizes)
        except Exception as exc:
            on_gpu = self._runs_on_gpu()
            if not _is_oom_error(exc, on_gpu=on_gpu):
                raise
            if len(items) <= 1:
                if not (on_gpu and self._can_detect_on_cpu()):
                    raise
                logger.warning("Layout OOM on a single page; running it on the CPU")
                return self._model.run_on_cpu([items[0].image])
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

    def _run_u8_gpu(self, items: list[_GpuU8Page]) -> list[dict]:
        """Run zero-copy GPU ONNX resize + V4 forward on uint8 pages, grouping by size."""
        from bibr.layout_base import _is_oom_error

        if not items:
            return []
        fixed_b = getattr(self._batcher, "_max_batch_size", 0)
        fixed_b = fixed_b if isinstance(fixed_b, int) and fixed_b > 1 else 0
        try:
            first_sz = (items[0].orig_h, items[0].orig_w)
            if all((it.orig_h, it.orig_w) == first_sz for it in items):
                batch_u8 = (
                    items[0].u8[None, ...]
                    if len(items) == 1
                    else np.stack([it.u8 for it in items], axis=0)
                )
                return self._model.run_u8_batch(
                    batch_u8, [(it.orig_h, it.orig_w) for it in items], fixed_batch=fixed_b
                )
            # Rare mixed-size batch across concurrent requests: group by (H, W)
            out: list[dict | None] = [None] * len(items)
            groups: dict[tuple[int, int], list[int]] = {}
            for idx, it in enumerate(items):
                groups.setdefault((it.orig_h, it.orig_w), []).append(idx)
            for sz, idxs in groups.items():
                sub_u8 = (
                    items[idxs[0]].u8[None, ...]
                    if len(idxs) == 1
                    else np.stack([items[i].u8 for i in idxs], axis=0)
                )
                sub_res = self._model.run_u8_batch(sub_u8, [sz] * len(idxs), fixed_batch=fixed_b)
                for i, r in zip(idxs, sub_res, strict=True):
                    out[i] = r
            return [r for r in out if r is not None]
        except Exception as exc:
            on_gpu = self._runs_on_gpu()
            if not _is_oom_error(exc, on_gpu=on_gpu):
                raise
            if len(items) <= 1:
                if not (on_gpu and self._can_detect_on_cpu()):
                    raise
                logger.warning("Layout OOM on a single page; running it on the CPU")
                return self._model.run_on_cpu([items[0].image])
            half = max(1, len(items) // 2)
            logger.warning(
                "Layout OOM with batch size %d, retrying as %d + %d",
                len(items),
                half,
                len(items) - half,
            )
            return self._run_u8_gpu(items[:half]) + self._run_u8_gpu(items[half:])

    def _detect_images(self, images: list, *, pixel_values=None) -> list:
        """GpuBatcher callback: accepts GPU uint8 pages, pre-resized pages, or raw PIL images."""
        if images and all(isinstance(it, _GpuU8Page) for it in images):
            return self._run_u8_gpu(images)
        if images and all(isinstance(it, _PreprocessedPage) for it in images):
            return self._run_preprocessed_gpu(images)
        raw_imgs = [
            it.image if isinstance(it, (_PreprocessedPage, _GpuU8Page)) else it for it in images
        ]
        return super()._detect_images(raw_imgs, pixel_values=pixel_values)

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
        import torch

        try:
            model = torch.compile(model, mode="default")
            # Compiled graphs recompile on new input shapes, so enable fixed-size
            # batch padding (see BaseLayoutDetector._detect_pytorch).
            self._compiled = True
            logger.info("torch.compile(default) applied to layout model")
        except Exception:
            logger.warning("torch.compile not available, using eager mode", exc_info=True)
        return model

    def _run_warmup(self):
        """Run one forward pass to warm the GPU before real traffic.

        Primes cuDNN autotuning, grows the CUDA caching allocator, and ramps GPU
        clocks out of idle — costs the first real forward would otherwise pay.
        Runs for both the eager and torch.compile paths (compile additionally
        needs it to trigger Inductor autotuning). Best-effort: never fatal.
        """
        from PIL import Image

        if self._runtime == "onnx":
            try:
                batch_size = effective_layout_batch_size(
                    self._settings,
                    getattr(getattr(self, "_device", None), "type", None),
                    runtime=self._runtime,
                )
                self._model.run([Image.new("RGB", (640, 480))] * batch_size)
                logger.info("Layout model warmup complete (onnxruntime)")
            except Exception:
                logger.warning("Layout model warmup failed", exc_info=True)
            return

        import torch

        try:
            dummy = Image.new("RGB", (640, 480))
            inputs = self._image_processor(
                images=[dummy]
                * effective_layout_batch_size(
                    self._settings,
                    getattr(getattr(self, "_device", None), "type", None),
                    runtime=self._runtime,
                ),
                return_tensors="pt",
            )
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            import contextlib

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
            logger.warning("Layout model warmup failed", exc_info=True)

    async def detect_batch(self, images: list) -> list[list[dict]]:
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

        import asyncio

        if (
            getattr(self, "_cpu_dp", False)
            and effective_layout_batch_size(self._settings, "cpu") == 1
        ):
            from bibr.utils.onnx_providers import (
                cpu_data_parallel_workers,
                get_cpu_inference_pool,
            )

            workers = cpu_data_parallel_workers(cap=6)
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

                async def _run_page(img):
                    async with sem:
                        return await loop.run_in_executor(pool, self._detect_single_cpu_dp, img)

                return await asyncio.gather(*(_run_page(img) for img in images))

        model = getattr(self, "_model", None)
        preprocess_fn = getattr(model, "preprocess", None)
        batcher_fn = getattr(self._batcher, "_fn", None)
        if (
            getattr(self, "_runtime", "torch") == "onnx"
            and getattr(model, "supports_gpu_preprocess", False)
            and hasattr(model, "run_u8_batch")
            and getattr(batcher_fn, "__func__", None) is LayoutDetector._detect_images
        ):
            # Lightweight uint8 extraction outside the GPU thread; GPU ONNX
            # handles bicubic resize + normalize zero-copy via IOBinding.
            loop = asyncio.get_running_loop()

            def _to_u8(img):
                rgb = img if img.mode == "RGB" else img.convert("RGB")
                return _GpuU8Page(img, np.asarray(rgb, dtype=np.uint8), img.height, img.width)

            u8_pages = await loop.run_in_executor(None, lambda: [_to_u8(im) for im in images])
            raw_results = await asyncio.gather(*(self._batcher.submit(p) for p in u8_pages))
            return [
                self._postprocess(res, img.width, img.height)
                for res, img in zip(raw_results, images, strict=True)
            ]
        if (
            getattr(self, "_runtime", "torch") == "onnx"
            and callable(preprocess_fn)
            and hasattr(model, "run_preprocessed")
            and getattr(batcher_fn, "__func__", None) is LayoutDetector._detect_images
        ):
            # Decouple CPU bicubic resize and CPU postprocess from the single
            # layout-gpu thread so concurrent requests overlap CPU prep with
            # GPU inference and stream large documents in bounded chunks.
            loop = asyncio.get_running_loop()
            chunks = [
                images[start : start + _PREPROCESS_STREAM_CHUNK]
                for start in range(0, len(images), _PREPROCESS_STREAM_CHUNK)
            ]
            pre_tasks = [loop.run_in_executor(None, preprocess_fn, chunks[0])]
            gpu_tasks: list[asyncio.Task[dict]] = []
            for idx, chunk in enumerate(chunks):
                pv = await pre_tasks[idx]
                if idx + 1 < len(chunks):
                    pre_tasks.append(loop.run_in_executor(None, preprocess_fn, chunks[idx + 1]))
                for i, img in enumerate(chunk):
                    gpu_tasks.append(
                        asyncio.create_task(
                            self._batcher.submit(
                                _PreprocessedPage(img, pv[i], img.height, img.width)
                            )
                        )
                    )
            raw_results = await asyncio.gather(*gpu_tasks)
            return [
                self._postprocess(res, img.width, img.height)
                for res, img in zip(raw_results, images, strict=True)
            ]

        return await asyncio.gather(*(self._batcher.submit(img) for img in images))
