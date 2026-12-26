"""Standalone sentence segmenter for local pipeline.

Local-pipeline variant of the shared wtpsplit-lite SaT core
(:class:`bibr.segmenter_base.BaseSentenceSegmenter`): adds an explicit
``unload()`` for memory recovery across sequential pipeline phases and
serializes concurrent callers through a per-loop asyncio lock. The fp16
weights are small (470 MB) but resident RSS is GB-scale: 0.9 GB after load
and 3.7 GB after one paper under ORT's default CPU memory arena
(audit-measured), which CPU-only sessions now opt out of. Aggressive mode
still unloads it between phases; balanced mode keeps it resident.
"""

import asyncio
import logging

from bibr.segmenter.registry import register
from bibr.segmenter_base import BaseSentenceSegmenter
from bibr.utils.async_tasks import await_owned

logger = logging.getLogger(__name__)


@register
class SentenceSegmenter(BaseSentenceSegmenter):
    """Standalone sentence segmenter using wtpsplit-lite SaT.

    Local-pipeline variant: supports explicit ``unload()`` for memory
    recovery and auto-detects GPU (CUDA) when available.
    """

    _variant = "local"
    name = "local"
    # Each instance binds its lock lazily to the running event loop.
    _infer_lock: asyncio.Lock | None = None
    _infer_lock_loop: asyncio.AbstractEventLoop | None = None

    def __init__(
        self,
        model_name: str | None = None,
        use_gpu: bool | None = None,
        threshold: float | None = None,
        settings=None,
    ):
        super().__init__(
            model_name=model_name,
            use_gpu=use_gpu,
            threshold=threshold,
            settings=settings,
        )
        self._loaded = True

    @property
    def loaded(self) -> bool:
        return self._loaded

    def unload(self):
        """Release model and free memory."""
        if not self._loaded:
            return
        import contextlib

        for mdl in (self.model, getattr(self, "_cpu_model", None)):
            sess = getattr(getattr(mdl, "model", None), "ort_session", None)
            if sess is not None and hasattr(sess, "close"):
                with contextlib.suppress(Exception):
                    sess.close()
        del self.model
        self.model = None
        self._cpu_model = None
        self._loaded = False
        # wtpsplit_lite caches XLMRobertaTokenizerFast.from_pretrained (~277 MB Anon
        # RAM for XLM-R's 250k Unigram trie) forever via @functools.cache. Clearing
        # the cache lets GC reclaim the tokenizer once no live segmenter references it.
        with contextlib.suppress(Exception):
            import sys

            from bibr.segmenter_base import clear_sat_tokenizer_cache

            clear_sat_tokenizer_cache()
            wtp_mod = sys.modules.get("wtpsplit_lite._sat") or sys.modules.get("wtpsplit_lite")
            tok_cls = getattr(wtp_mod, "XLMRobertaTokenizerFast", None)
            cache_clear = getattr(getattr(tok_cls, "from_pretrained", None), "cache_clear", None)
            if callable(cache_clear):
                cache_clear()
        logger.info("SentenceSegmenter unloaded")

    def _inference_lock(self) -> asyncio.Lock:
        """Return a per-event-loop ``asyncio.Lock`` serializing model access.

        Rebinds if the running loop changed (an ``asyncio.Lock`` binds to the
        loop that first awaits it), so reuse across loops — e.g. in tests — is
        safe. Construction is race-free: this method has no ``await``, so it
        runs atomically within the single-threaded event loop.
        """
        loop = asyncio.get_running_loop()
        if self._infer_lock is None or self._infer_lock_loop is not loop:
            self._infer_lock = asyncio.Lock()
            self._infer_lock_loop = loop
        return self._infer_lock

    async def segment_batch(self, texts: list[str]) -> list[list[str]]:
        """Segment a batch of texts into sentences.

        Runs the blocking ONNX inference in a thread executor so it does
        not stall the pipeline's event loop. GPU/torch sessions are serialized
        via ``_inference_lock``; real CPU ORT sessions are thread-safe and run
        without the per-instance lock so concurrent files can share the CPU
        pool.
        """
        if not texts:
            return []
        loop = asyncio.get_running_loop()
        has_real_ort = (
            getattr(getattr(getattr(self, "model", None), "model", None), "ort_session", None)
            is not None
        )
        if getattr(self, "_cpu_session", False) and has_real_ort:
            return await await_owned(loop.run_in_executor(None, self._split_many, texts))
        async with self._inference_lock():
            # Cancellation must not release the lock (or let the parse stage
            # unload the model) until the executor's inference actually ends.
            return await await_owned(loop.run_in_executor(None, self._split_many, texts))
