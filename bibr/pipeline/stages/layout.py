"""LayoutStage — PDF page render + PP-DocLayoutV3 detection.

Also decides whether to kick off OCR preload in a background thread so
the long SGLang engine startup (~30-90s) overlaps with layout detection.
Stores ``any_needs_ocr`` and ``preloading_ocr`` flags on ``ctx.signals``
(``OcrStage`` self-dispatches via ``await_ocr``; the flag is kept for
tests/observability).
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING

from bibr.ocr.image_utils import MIN_REDUCED_RENDER_DPI
from bibr.ocr.image_utils import iter_pdf_pages_with_index as _iter_pdf_pages
from bibr.pipeline.progress import files_detail
from bibr.processing_warnings import ProcessingWarning, WarningCode
from bibr.utils.async_tasks import await_owned

_DEFAULT_ITER_PDF_PAGES = _iter_pdf_pages

if TYPE_CHECKING:
    from PIL import Image

    from bibr.pipeline.context import PipelineContext
    from bibr.pipeline.state import FileState

logger = logging.getLogger(__name__)


def effective_render_dpi(ctx: PipelineContext) -> int:
    """Resolve the page rasterization DPI for *ctx*.

    In ``text-layer`` mode with figure crops disabled and no consensus OCR,
    layout detection resizes to 800x800, so ``settings.layout.text_layer_dpi``
    caps the render DPI. The table specialist reads its crops from the same images.
    """
    settings = ctx.settings
    base_dpi = int(settings.layout.dpi)
    tl_dpi = getattr(settings.layout, "text_layer_dpi", None)
    if not isinstance(tl_dpi, int) or isinstance(tl_dpi, bool) or tl_dpi <= 0:
        return base_dpi
    if tl_dpi >= base_dpi:
        return base_dpi
    from bibr.ocr.crop_render import should_use_lazy_crop_render
    from bibr.ocr.text_layer import is_text_layer_mode

    if not is_text_layer_mode(ctx):
        return tl_dpi if should_use_lazy_crop_render(ctx) else base_dpi
    cfg = ctx.config
    emit_figures = (
        cfg.include_figures if cfg.include_figures is not None else bool(settings.FIGURE_IMAGES)
    )
    if emit_figures:
        return base_dpi
    consensus = getattr(getattr(settings, "ocr", None), "consensus_backend", None)
    if isinstance(consensus, str) and consensus:
        return base_dpi
    scratch = getattr(ctx, "scratch", None)
    if isinstance(scratch, dict) and scratch.get("scan_recognizers"):
        return base_dpi
    return tl_dpi


class LayoutStage:
    name = "layout"
    # FileState fields consumed / populated (see validate_stage_contracts).
    requires = ("pdf_bytes",)
    produces = ("page_images", "page_indices", "layout_results")

    async def run(self, ctx: PipelineContext) -> None:
        cfg = ctx.config
        rm = ctx.resources
        settings = ctx.settings

        def _needs_ocr(fs: FileState) -> bool:
            return fs.contents is None

        any_needs_ocr = any(_needs_ocr(fs) for fs in ctx.alive())
        ctx.signals.any_needs_ocr = any_needs_ocr

        from bibr.ocr.text_layer import is_text_layer_mode

        preloading_ocr = False
        can_preload = (
            any_needs_ocr
            # The text-layer backend has no engine to start.
            and not is_text_layer_mode(ctx)
            and cfg.memory_mode != "aggressive"
            and cfg.ocr_backend not in ("glm-http", "gemini", "openai", "anthropic")
            and not cfg.ocr_url
            and (rm.ocr is None or not rm.ocr.loaded)
            # Don't re-submit the (slow, doomed) engine constructor once a prior
            # window in this chunk already hit a hard OCR-init failure.
            and not ctx.signals.ocr_init_error
        )
        if can_preload:
            try:
                rm.start_ocr_preload()
                preloading_ocr = True
            except Exception:  # preload is optional; OCR owns required startup
                logger.warning("OCR preload failed; deferring startup to OCR", exc_info=True)
        ctx.signals.preloading_ocr = preloading_ocr

        ctx.progress.stage_start(self.name, files_detail(ctx.alive()))
        t0 = time.monotonic()
        if any_needs_ocr:
            try:
                rm.ensure_layout()
            except Exception as exc:  # shared failure applies only to PDF files
                for fs in ctx.alive():
                    if _needs_ocr(fs):
                        fs.set_error(
                            f"Layout initialization failed: {exc}",
                            code="layout_failed",
                            stage=self.name,
                            exc=exc,
                            outage=True,
                        )
                ctx.signals.any_needs_ocr = False
                logger.warning("Layout initialization failed", exc_info=True)
                ctx.progress.stage_end(self.name)
                return
        loop = asyncio.get_running_loop()

        start_page = cfg.start_page
        end_page = cfg.end_page
        if settings.pipeline.max_pages > 0:
            effective_start = start_page or 0
            max_end = effective_start + settings.pipeline.max_pages - 1
            if end_page is None or end_page > max_end:
                end_page = max_end

        render_dpi = effective_render_dpi(ctx)

        async def _prepare(fs: FileState) -> list[Image.Image]:
            """Render pages to PIL images (executor-side CPU work)."""
            if fs.pdf_bytes is None:
                raise RuntimeError("PDF bytes missing — validate stage did not load file")
            pdf_bytes_local: bytes = fs.pdf_bytes
            # A page over the render budget at the configured DPI (a poster or
            # a scanned broadsheet) renders at the largest DPI that fits instead
            # of failing the paper; boxes are resolution-independent.
            reduced: list[tuple[int, int]] = []

            def _render_all() -> list[tuple[int, Image.Image]]:
                return list(
                    _iter_pdf_pages(
                        pdf_bytes_local,
                        render_dpi,
                        start_page,
                        end_page,
                        settings.layout.max_render_pixels,
                        settings.layout.max_render_dimension,
                        min_dpi=MIN_REDUCED_RENDER_DPI,
                        on_reduced_dpi=lambda page_idx, dpi: reduced.append((page_idx, dpi)),
                    )
                )

            page_tuples: list[tuple[int, Image.Image]] | None = None
            if _iter_pdf_pages is _DEFAULT_ITER_PDF_PAGES:
                from bibr.ocr.pdfium_pool import pdfium_pool_active, render_pdf_pages_in_pool

                if pdfium_pool_active():
                    pooled = await render_pdf_pages_in_pool(
                        pdf_bytes_local,
                        dpi=render_dpi,
                        start_page=start_page,
                        end_page=end_page,
                        max_render_pixels=settings.layout.max_render_pixels,
                        max_render_dimension=settings.layout.max_render_dimension,
                        min_dpi=MIN_REDUCED_RENDER_DPI,
                    )
                    if pooled is not None:
                        page_tuples, reduced = pooled
            if page_tuples is None:
                page_tuples = await loop.run_in_executor(None, _render_all)
            if reduced:
                fs.warnings.extend(
                    ProcessingWarning(
                        WarningCode.PAGE_DPI_REDUCED,
                        f"page {page_idx + 1} rendered at {dpi} DPI instead of "
                        f"{render_dpi} to fit the render budget",
                    )
                    for page_idx, dpi in reduced
                )
            images: list[Image.Image] = [img for _, img in page_tuples]
            fs.page_images = list(images)
            fs.page_indices = [idx for idx, _ in page_tuples]
            fs.layout_render_dpi = render_dpi
            return images

        def _start_prepare(fs: FileState) -> tuple[asyncio.Task[list[Image.Image]], float]:
            return asyncio.create_task(_prepare(fs)), time.monotonic()

        # Pipeline CPU-side render/encode with GPU-side detection: while file
        # N sits in detect_batch, file N+1's pages render in the executor.
        # One file of lookahead bounds the extra page images held in memory.
        todo = [fs for fs in ctx.alive() if _needs_ocr(fs)]
        pending: tuple[asyncio.Task[list[Image.Image]], float] | None = None
        try:
            for i, fs in enumerate(todo):
                prep_task, fs_t0 = pending or _start_prepare(fs)
                pending = _start_prepare(todo[i + 1]) if i + 1 < len(todo) else None
                try:
                    page_images = await prep_task
                    if not page_images:
                        fs.set_error(
                            "Could not render any pages from this PDF",
                            code="layout_failed",
                            stage=self.name,
                        )
                        continue

                    layout_progress = getattr(ctx.progress, "layout_progress", None)
                    if callable(layout_progress) and len(page_images) > 1:
                        import inspect

                        try:
                            accepts_cb = (
                                "on_page_done"
                                in inspect.signature(rm.layout.detect_batch).parameters
                            )
                        except (TypeError, ValueError):
                            accepts_cb = False
                        if accepts_cb:
                            fs.layout_results = await rm.layout.detect_batch(
                                page_images, on_page_done=layout_progress
                            )
                        else:
                            fs.layout_results = await rm.layout.detect_batch(page_images)
                    else:
                        fs.layout_results = await rm.layout.detect_batch(page_images)

                    fs.stage_times["layout"] = time.monotonic() - fs_t0
                except Exception as e:  # noqa: BLE001
                    fs.set_error(
                        f"Layout analysis failed: {e}",
                        code="layout_failed",
                        stage=self.name,
                        exc=e,
                    )
                    logger.warning("Layout failed for %s", fs.path.name, exc_info=True)
        finally:
            # On any interruption, stop the next render from publishing into
            # FileState after the caller has cleaned up the chunk.
            if pending is not None:
                pending[0].cancel()
                await await_owned(asyncio.gather(pending[0], return_exceptions=True))

        if cfg.memory_mode == "aggressive" and not ctx.signals.defer_layout_teardown:
            rm.unload_layout()

        logger.debug("Layout stage: %.1fs", time.monotonic() - t0)
        ctx.progress.stage_end(self.name)
