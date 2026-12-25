"""
SentenceSegmenter — serve variant of the shared wtpsplit-lite SaT core
(:class:`bibr.segmenter_base.BaseSentenceSegmenter`).

Dispatches to CUDAExecutionProvider when a GPU is available (the default),
or CPUExecutionProvider otherwise. ``use_gpu`` defaults to ``None``
(auto-detect); pass ``False`` to force CPU on VRAM-constrained boxes that
co-locate the OCR server. CPU inference is *not* cheap on large inputs —
segmenting a 137k-char paper took ~197s on CPU vs ~0.7s on GPU — so the
accelerator is used whenever present. Concurrent requests coalesce through
a shared :class:`bibr.serve.batching.GpuBatcher`.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from bibr.segmenter_base import BaseSentenceSegmenter, _is_trivial_single_sentence

if TYPE_CHECKING:
    from concurrent.futures import ThreadPoolExecutor

    from bibr.serve.batching import GpuBatcher

logger = logging.getLogger(__name__)


class SentenceSegmenter(BaseSentenceSegmenter):
    """Sentence segmentation via wtpsplit-lite ONNX (serve variant)."""

    _variant = "serve"

    def __init__(
        self,
        model_name: str | None = None,
        use_gpu: bool | None = None,
        threshold: float | None = None,
        settings=None,
    ):
        # Concurrent ``segment_batch`` callers route texts through a GpuBatcher
        # (lazily built in ``_get_batcher``): a single collector + single-thread
        # executor serialize access to the non-thread-safe wtpsplit/ONNX model
        # and coalesce concurrent requests' texts into one call.
        self._batcher: GpuBatcher[str, list[str]] | None = None
        self._gpu_executor: ThreadPoolExecutor | None = None
        super().__init__(
            model_name=model_name,
            use_gpu=use_gpu,
            threshold=threshold,
            settings=settings,
        )

    @property
    def loaded(self) -> bool:
        # Serve worker constructs eagerly and never unloads — duck-types
        # against the local SentenceSegmenter for ResourceManager checks.
        return True

    def _get_batcher(self) -> GpuBatcher[str, list[str]]:
        """Lazily build the micro-batcher over ``_split_many``.

        Built on first use (not in ``__init__``) so it binds nothing to a loop
        until a request submits; rebuilt only if absent. No ``await`` here, so
        it runs atomically on the single-threaded event loop.
        """
        batcher: GpuBatcher[str, list[str]] | None = getattr(self, "_batcher", None)
        if batcher is None:
            from concurrent.futures import ThreadPoolExecutor

            from bibr.serve.batching import GpuBatcher

            self._gpu_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="segmenter-gpu"
            )
            is_cpu = getattr(self, "_cpu_session", False)
            timeout = (
                0.0 if is_cpu else max(0.0, self._settings.SEGMENTER_BATCH_TIMEOUT_MS / 1000.0)
            )
            max_batch = (
                self._settings.SEGMENTER_CPU_SUB_BATCH_SIZE
                if is_cpu
                else self._settings.SEGMENTER_SUB_BATCH_SIZE
            )
            batcher = GpuBatcher(
                self._split_many,
                max_batch_size=max(1, int(max_batch)),
                batch_timeout=timeout,
                executor=self._gpu_executor,
                name="segmenter",
            )
            self._batcher = batcher
        return batcher

    async def segment_batch(self, texts: list[str]) -> list[list[str]]:
        """Segment a pre-collected batch of texts in one call.

        Each text is submitted to the shared GpuBatcher in length-sorted order
        so CUDA batches group similar-length paragraphs together instead of
        padding short headings to the longest paragraph in a document-order
        slice. Result order matches ``texts``.
        """
        if not texts:
            return []
        import asyncio

        # On a real CPU ORT session (no injected test batcher), run directly
        # across the shared data-parallel CPU inference pool instead of
        # funneling concurrent requests through a single-worker GPU thread.
        has_real_ort = (
            getattr(getattr(getattr(self, "model", None), "model", None), "ort_session", None)
            is not None
        )
        out: list[list[str]] = [[] for _ in texts]
        use_fast_path = has_real_ort and (self._threshold is None or self._threshold >= 0.15)
        if use_fast_path:
            pending_indices: list[int] = []
            for idx, txt in enumerate(texts):
                if _is_trivial_single_sentence(txt):
                    out[idx] = [txt] if txt else []
                else:
                    pending_indices.append(idx)
            if not pending_indices:
                return out
        else:
            pending_indices = list(range(len(texts)))

        if (
            getattr(self, "_cpu_session", False)
            and getattr(self, "_batcher", None) is None
            and has_real_ort
            and self._sub_batch_size() == 1
        ):
            from bibr.utils.onnx_providers import (
                cpu_data_parallel_workers,
                get_cpu_inference_pool,
            )

            workers = cpu_data_parallel_workers(cap=6)
            if workers > 1:
                loop = asyncio.get_running_loop()
                pool = get_cpu_inference_pool()
                sem = getattr(self, "_cpu_dp_sem", None)
                if sem is None or getattr(self, "_cpu_dp_loop", None) is not loop:
                    sem = asyncio.Semaphore(workers)
                    self._cpu_dp_sem = sem
                    self._cpu_dp_loop = loop
                order = sorted(pending_indices, key=lambda i: len(texts[i]))

                async def _run_one(text: str) -> list[str]:
                    async with sem:
                        return (await loop.run_in_executor(pool, self._split_many, [text]))[0]

                sorted_results = await asyncio.gather(*(_run_one(texts[i]) for i in order))
                for idx, res in zip(order, sorted_results, strict=True):
                    out[idx] = res
                return out

        batcher = self._get_batcher()
        if len(pending_indices) == 1:
            idx0 = pending_indices[0]
            out[idx0] = await batcher.submit(texts[idx0])
            return out
        order = sorted(pending_indices, key=lambda i: len(texts[i]))
        sorted_results = await asyncio.gather(*(batcher.submit(texts[i]) for i in order))
        for idx, res in zip(order, sorted_results, strict=True):
            out[idx] = res
        return out

    async def aclose(self) -> None:
        """Release the batcher + GPU executor (best-effort worker teardown)."""
        batcher = getattr(self, "_batcher", None)
        if batcher is not None:
            await batcher.close()
        executor = getattr(self, "_gpu_executor", None)
        if executor is not None:
            executor.shutdown(wait=False)
