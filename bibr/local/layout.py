"""Standalone layout detector for local pipeline.

Local-pipeline variant of the shared PP-DocLayoutV3 core
(:class:`bibr.layout_base.BaseLayoutDetector`): supports explicit
``unload()`` for sequential GPU model loading across pipeline phases and
runs inference in the default thread executor.
"""

import gc
import logging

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
        logger.info("LayoutDetector unloaded (device=%s)", self._device)

    async def detect_batch(self, images: list) -> list[list[dict]]:
        """Detect layout regions in a batch of PIL page images.

        Runs sync inference in a thread executor to avoid blocking the event loop.
        """
        import asyncio

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._detect_sync, images)

    def _detect_sync(self, images: list) -> list[list[dict]]:
        """Synchronous batch detection in model-sized chunks."""
        if not images:
            return []

        # On CPU the effective batch is 1 unless LAYOUT_BATCH_SIZE was set
        # explicitly: batch 8 costs GBs of ORT arena for no throughput gain.
        batch_size = effective_layout_batch_size(
            self._settings, getattr(self._device, "type", None)
        )
        # On CPU ONNX with bs=1, ORT InferenceSession.run is thread-safe: running
        # independent pages across a bounded worker pool (~6w x 2t) delivers
        # 2.7x-3.0x faster layout with 1.8x lower CPU-seconds and bit-exact outputs.
        if (
            batch_size == 1
            and len(images) > 1
            and getattr(self, "_runtime", "torch") == "onnx"
            and not self._runs_on_gpu()
        ):
            from bibr.utils.onnx_providers import (
                cpu_data_parallel_workers,
                get_cpu_inference_pool,
            )

            workers = min(len(images), cpu_data_parallel_workers(cap=6))
            if workers > 1:
                for img in images:
                    if hasattr(img, "load"):
                        img.load()
                pool = get_cpu_inference_pool()
                # Bound in-flight layout pages to ``workers`` so peak activation
                # RAM stays small even on 50-page documents.
                all_results: list[list[dict]] = []
                for start in range(0, len(images), workers):
                    wave = images[start : start + workers]
                    futs = [pool.submit(self._detect_single_cpu_dp, img) for img in wave]
                    all_results.extend(f.result() for f in futs)
                return all_results

        all_results = []
        for i in range(0, len(images), batch_size):
            chunk = images[i : i + batch_size]
            all_results.extend(self._detect_images(chunk))
        return all_results
