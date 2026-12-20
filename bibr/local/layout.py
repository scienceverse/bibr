"""Standalone layout detector for local pipeline.

Local-pipeline variant of the shared PP-DocLayoutV3 core
(:class:`bibr.layout_base.BaseLayoutDetector`): supports explicit
``unload()`` for sequential GPU model loading across pipeline phases and
runs inference in the default thread executor.
"""

import gc
import logging
from typing import Any

from bibr.layout.registry import register
from bibr.layout_base import BaseLayoutDetector
from bibr.layout_utils import _LABEL_TO_TASK, LABEL_TASK_MAPPING, effective_layout_batch_size

logger = logging.getLogger(__name__)

# Re-export for local pipeline use
__all__ = ["LayoutDetector", "LABEL_TASK_MAPPING", "_LABEL_TO_TASK"]


@register
class LayoutDetector(BaseLayoutDetector):
    """Standalone PP-DocLayoutV3 layout detector.

    Local-pipeline variant: supports explicit ``unload()`` for VRAM
    recovery and auto-detects device (cuda → mps → cpu).
    """

    _variant = "local"
    name = "local"

    def __init__(self, *args, settings=None, **kwargs):
        super().__init__(*args, settings=settings, **kwargs)

    def _install_model(self, model) -> None:
        self._model = model
        self._loaded = True

    @property
    def loaded(self) -> bool:
        return self._loaded

    def unload(self):
        """Release model and free GPU memory."""
        if not self._loaded:
            return

        if self._runtime == "onnx":
            # Dropping the session releases the ORT arena; nothing torch-side.
            self._model.close()
            self._model = None
            self._loaded = False
            gc.collect()
            logger.info("LayoutDetector unloaded (runtime=onnx, device=%s)", self._device.type)
            return

        import torch

        del self._model
        del self._image_processor
        self._model = None
        self._image_processor = None
        self._loaded = False

        gc.collect()
        if self._device.type == "cuda":
            torch.cuda.empty_cache()
        elif self._device.type == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
        logger.info("LayoutDetector unloaded (device=%s)", self._device)

    async def detect_batch(
        self,
        images: list,
        *,
        on_page_done=None,
    ) -> list[list[dict]]:
        """Detect layout regions in a batch of PIL page images.

        Runs sync inference in a thread executor to avoid blocking the event loop.
        *on_page_done*, when provided, is called with ``(done_pages, total_pages)``
        as pages finish.
        """
        import asyncio

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._detect_sync, images, on_page_done)

    def _detect_sync(self, images: list, on_page_done=None) -> list[list[dict]]:
        """Synchronous batch detection in model-sized chunks."""
        if not images:
            return []
        total_pages = len(images)

        def _notify(done: int) -> None:
            if on_page_done is None:
                return
            try:
                on_page_done(done, total_pages)
            except Exception:  # noqa: BLE001 — progress callback never fails layout
                logger.debug("Layout progress callback failed", exc_info=True)

        # On CPU the effective batch is 1 and on CUDA ONNX it is 2 unless
        # LAYOUT_BATCH_SIZE was set explicitly: larger ONNX batches add GBs of
        # arena/VRAM for worse per-page latency.
        batch_size = effective_layout_batch_size(
            self._settings,
            getattr(self._device, "type", None),
            runtime=getattr(self, "_runtime", None),
        )
        model = getattr(self, "_model", None)
        session = getattr(model, "session", None)
        is_mlx_session = bool(
            session is not None
            and hasattr(session, "get_providers")
            and "MLXExecutionProvider" in (session.get_providers() or ())
        )
        # On CPU ONNX with bs=1, ORT InferenceSession.run is thread-safe: running
        # independent pages across a bounded worker pool (~6w x 2t) delivers
        # 2.7x-3.0x faster layout with 1.8x lower CPU-seconds and bit-exact outputs.
        # Single-stream backends (MLX Metal GPU, single-stream OpenVINO) skip CPU DP.
        optimal_reqs = getattr(session, "_optimal_requests", None)
        if (
            batch_size == 1
            and len(images) > 1
            and getattr(self, "_runtime", "torch") == "onnx"
            and not self._runs_on_gpu()
            and not is_mlx_session
            and optimal_reqs != 1
        ):
            from bibr.utils.onnx_providers import (
                cpu_data_parallel_workers,
                run_cpu_dp_bounded,
            )

            workers = min(len(images), cpu_data_parallel_workers(cap=6))
            if isinstance(optimal_reqs, int) and optimal_reqs > 0:
                workers = min(workers, optimal_reqs)
            if workers > 1:
                for img in images:
                    if hasattr(img, "load"):
                        img.load()
                if on_page_done is None:
                    return run_cpu_dp_bounded(images, self._detect_single_cpu_dp, workers=workers)
                import threading

                done_lock = threading.Lock()
                done_count = 0

                def _run_with_progress(img):
                    nonlocal done_count
                    result = self._detect_single_cpu_dp(img)
                    with done_lock:
                        done_count += 1
                        current = done_count
                    _notify(current)
                    return result

                # Bound in-flight layout pages to ``workers`` with a sliding
                # window so peak activation RAM stays small even on 50-page
                # documents without idling workers on dense-page stragglers.
                return run_cpu_dp_bounded(images, _run_with_progress, workers=workers)

        chunks = [images[i : i + batch_size] for i in range(0, len(images), batch_size)]
        # On GPU ONNX (CUDA or Apple Metal MLX), double-buffer CPU bicubic
        # preprocessing for chunk k+1 while the GPU executes chunk k (~13.5 ms
        # CPU resize hidden under GPU forward, +7.7 MB peak RAM, bit-exact).
        # Skip CPU double-buffering when CUDA GPU ONNX resize is active (the
        # GPU resizes uint8 frames in ~0.25 ms/page via zero-copy IOBinding).
        preprocess_fn = getattr(model, "preprocess", None)
        if (
            len(chunks) > 1
            and getattr(self, "_runtime", "torch") == "onnx"
            and (self._runs_on_gpu() or is_mlx_session)
            and not getattr(model, "supports_gpu_preprocess", False)
            and callable(preprocess_fn)
            and hasattr(model, "run_preprocessed")
        ):
            from concurrent.futures import Future, ThreadPoolExecutor

            for img in images:
                if hasattr(img, "load"):
                    img.load()
            all_results = []
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="layout-pre") as pre_pool:
                next_fut: Future[Any] | None = pre_pool.submit(preprocess_fn, chunks[0])
                for idx, chunk in enumerate(chunks):
                    assert next_fut is not None
                    pv = next_fut.result()
                    next_fut = (
                        pre_pool.submit(preprocess_fn, chunks[idx + 1])
                        if idx + 1 < len(chunks)
                        else None
                    )
                    all_results.extend(self._detect_images(chunk, pixel_values=pv))
                    _notify(len(all_results))
            return all_results

        all_results = []
        pad_batch = (
            batch_size
            if (
                batch_size > 1
                and getattr(self, "_runtime", "torch") == "onnx"
                and self._runs_on_gpu()
            )
            else 0
        )
        for chunk in chunks:
            if pad_batch > 1:
                all_results.extend(self._detect_images(chunk, fixed_batch=pad_batch))
            else:
                all_results.extend(self._detect_images(chunk))
            _notify(len(all_results))
        return all_results
