"""NativeTextStage — pre-fill text regions from embedded PDF text.

Runs between ``LayoutStage`` and ``OcrStage``. When a PDF has a reliable
embedded text layer (typical for born-digital academic PDFs), extracting
text directly via pypdfium2 is faster and more accurate than GLM-OCR.
Regions successfully filled here are marked with ``_native_text_used``
so the OCR stage can skip them.

The native-text FILL is guarded by ``Settings.ocr.native_text_enabled``. On
any failure the partial fills for that file are cleared so the subsequent OCR
stage can run over all regions — matching the "fall back to full OCR"
guarantee. The three read-only harvests this stage also performs (doc-info
metadata, PDF outline, geom reference-line geometry) need only ``pdf_bytes``,
not the fill, so they run regardless of that flag — each behind its own
best-effort guard.

With the text-layer OCR backend (``--ocr text-layer``, or the automatic
backend's ``OCR_FALLBACK_TO_TEXT_LAYER=auto`` fallback) this stage also reads
every other region OCR would read from the text layer, page-gated
(:mod:`bibr.ocr.text_layer`), so the OCR stage has nothing left to send to a
model.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING, TypedDict

from bibr.ocr.pdf_inspection import inspect_pdf
from bibr.ocr.types import InspectionOptions

_DEFAULT_INSPECT_PDF = inspect_pdf

if TYPE_CHECKING:
    from bibr.document.harvest import RenderBudget
    from bibr.ocr.text_layer import TextLayerStream
    from bibr.pipeline.context import PipelineContext

logger = logging.getLogger(__name__)


def _first_page_native_text(layout_results) -> str:
    """Join the first page's region contents as title-verification context."""
    if not layout_results:
        return ""
    return "\n".join(str(r.get("content") or "") for r in layout_results[0])


def _log_invisible_layer_errors(name: str, component_errors: dict[str, str]) -> None:
    """Report, once per document, pages whose invisible-layer check failed.

    Such a page keeps its text layer, as before the check existed; without the
    log an old PDFium build lacking the needed APIs disables the check unseen.
    """
    errors = [
        error for key, error in component_errors.items() if key.startswith("invisible_text_layer:")
    ]
    if errors:
        logger.info(
            "Invisible OCR-layer detection failed on %d page(s) of %s; they keep their "
            "text layer (%s)",
            len(errors),
            name,
            errors[0],
        )


class _LocalInspectionOptions(TypedDict, total=False):
    include_doc_layer: bool
    render_budget: RenderBudget
    text_layer: TextLayerStream


_TABLE_SPECIALIST_LABELS = frozenset({"table"})
_FORMULA_SPECIALIST_LABELS = frozenset({"display_formula", "formula"})


def _release_unneeded_page_images(
    fs,
    *,
    emit_figures: bool,
    consensus_enabled: bool,
    formula_specialist_enabled: bool = True,
    table_specialist_enabled: bool = True,
) -> int:
    """Drop rendered PIL page images that no downstream OCR, crop, or specialist will read.

    Replaces unneeded slots with ``None`` (preserving 1:1 alignment with
    ``fs.page_indices`` and ``fs.layout_results``) to reclaim ~3.7-15 MB per page
    immediately after ``NativeTextStage``.

    Pages whose regions were all read from the text layer only need their image
    when a downstream specialist will actually crop/inspect them: tables (when
    ``table_specialist_enabled``) or display formulas (``display_formula`` /
    ``formula``, never ``inline_formula``, when ``formula_specialist_enabled``).
    Unread regions (full-OCR mode) always keep their page image.
    """
    if consensus_enabled:
        return 0
    images = getattr(fs, "page_images", None)
    layouts = getattr(fs, "layout_results", None)
    if not images or not layouts or len(images) != len(layouts):
        return 0
    released = 0
    for idx, (img, regions) in enumerate(zip(images, layouts, strict=True)):
        if img is None:
            continue
        needs_image = False
        for region in regions:
            task = region.get("task_type", "text")
            if task == "skip":
                if emit_figures:
                    needs_image = True
                    break
                continue
            if task == "abandon":
                continue
            if not (region.get("_native_text_used") or region.get("_text_layer_unread")):
                needs_image = True
                break
            raw_label = region.get("label") or ""
            label = region.get("native_label") or raw_label
            if table_specialist_enabled and (task == "table" or label in _TABLE_SPECIALIST_LABELS):
                needs_image = True
                break
            if formula_specialist_enabled and raw_label in _FORMULA_SPECIALIST_LABELS:
                needs_image = True
                break
        if not needs_image:
            images[idx] = None
            released += 1
    return released


class NativeTextStage:
    name = "native_text"
    # FileState fields consumed / populated (see validate_stage_contracts).
    requires = ("pdf_bytes", "page_indices", "layout_results")
    produces = (
        "ref_line_geometry",
        "ref_page_lines",
        "pdf_uri_links",
        "native_metadata",
        "pdf_outline",
        "pdf_doi_evidence",
        "doc_layer",
    )

    async def run(self, ctx: PipelineContext) -> None:
        ctx.progress.stage_start(self.name)
        t0 = time.monotonic()
        settings = ctx.settings

        # Resolve conditional consumers once, then inspect each document under
        # one PDFium lock/open/page walk into detached Python data.
        from bibr.extract.ref_extractor import _resolve_ref_strategies
        from bibr.ocr.native_text import resolve_eligible_labels

        run_config = getattr(ctx, "config", None)
        effective_seg = _resolve_ref_strategies(
            getattr(run_config, "ref_seg_strategy", None),
            settings=settings,
        )[0]
        # "is True", not truthiness, for the formula-number setting: tests run
        # stages with Mock settings, whose attributes are all truthy.
        eligible_labels = resolve_eligible_labels(
            bool(settings.ocr.native_text_header_footer),
            getattr(settings.ocr, "native_text_formula_number", False) is True,
        )
        # The document layer's arguments are passed only when it is on, so the
        # default call is unchanged. "is True", not truthiness: tests run
        # stages with Mock settings, whose attributes are all truthy.
        layer_kwargs: _LocalInspectionOptions = {}
        if settings.pipeline.document_layer is True:
            from bibr.document.rebuild import render_budget
            from bibr.pipeline.stages.layout import effective_render_dpi

            layer_kwargs = {
                "include_doc_layer": True,
                "render_budget": render_budget(settings, dpi=effective_render_dpi(ctx)),
            }
        native_skip_total = 0
        invisible_layer_pages = 0
        from bibr.ocr.text_layer import (
            apply_captions,
            apply_hybrid_text_layer_read,
            caption_stream,
            is_text_layer_mode,
            text_layer_fallback_reason,
            text_layer_stream,
        )

        text_layer_mode = is_text_layer_mode(ctx)
        hybrid_mode = (
            not text_layer_mode
            and getattr(settings.ocr, "hybrid_text_layer", False) is True
            and settings.ocr.native_text_enabled is True
        )
        full_text_stream = text_layer_mode or hybrid_mode
        fallback_reason = text_layer_fallback_reason(getattr(ctx, "resources", None))
        need_ocr_grounding = not text_layer_mode and (
            getattr(settings.ocr, "project_pdf_text_on_tables", False) is True
            or getattr(settings.ocr, "ground_formulas", False) is True
        )
        for fs in ctx.alive():
            if not fs.pdf_bytes or fs.layout_results is None:
                continue
            if layer_kwargs:
                fs.doc_layer_attempted = True
            # The text-layer read rides on the inspection's page walk. With an OCR model
            # it reads the captions only (unless hybrid_text_layer is explicitly opted in).
            stream = (text_layer_stream if full_text_stream else caption_stream)(fs, settings)
            pooled_read = None
            used_pool = False
            try:
                page_indices = getattr(fs, "page_indices", None)
                # Bind the same inspection options for both routes. A worker
                # reconstructs its own stream from serializable settings.
                inspect_kwargs = InspectionOptions(
                    page_indices=page_indices,
                    first_page_text=_first_page_native_text(fs.layout_results),
                    fill_native_text=settings.ocr.native_text_enabled,
                    include_outline=settings.pipeline.outline_headings,
                    include_ref_geometry=effective_seg == "geom",
                    min_chars=settings.ocr.native_text_min_chars,
                    min_printable_ratio=settings.ocr.native_text_min_printable_ratio,
                    eligible_labels=eligible_labels,
                    reject_invisible_text_layer=settings.ocr.native_text_reject_invisible_layer,
                )
                if need_ocr_grounding:
                    inspect_kwargs["include_ocr_grounding"] = True
                if not layer_kwargs and inspect_pdf is _DEFAULT_INSPECT_PDF:
                    from bibr.ocr.pdfium_pool import inspect_pdf_in_pool, pdfium_pool_active

                    if pdfium_pool_active():
                        tl_cfg = (
                            (
                                list(page_indices) if page_indices is not None else None,
                                settings.ocr.native_text_min_printable_ratio,
                                settings.ocr.text_layer_read_ocr_layer is True,
                                not full_text_stream,
                            )
                            if stream is not None
                            else None
                        )
                        pooled = await inspect_pdf_in_pool(
                            fs.pdf_bytes,
                            fs.layout_results,
                            inspect_kwargs=inspect_kwargs,
                            text_layer_cfg=tl_cfg,
                        )
                        if pooled is not None:
                            inspection, pooled_read = pooled
                            used_pool = True
                if not used_pool:
                    local_kwargs = layer_kwargs.copy()
                    if stream is not None:
                        local_kwargs["text_layer"] = stream
                    inspection = await asyncio.to_thread(
                        inspect_pdf,
                        fs.pdf_bytes,
                        fs.layout_results,
                        **inspect_kwargs,
                        **local_kwargs,
                    )
            except Exception:  # noqa: BLE001 — complete open failure falls back to OCR
                for page in fs.layout_results or []:
                    for region in page:
                        if region.pop("_native_text_used", False):
                            region["content"] = ""
                logger.warning("PDF inspection failed for %s", fs.path.name, exc_info=True)
                if text_layer_mode:
                    await self._read_text_layer(fs, settings, fallback_reason)
                continue
            fs.pdf_inspection = inspection
            fs.layout_results = inspection.layout_results
            fs.native_metadata = inspection.metadata or None
            fs.pdf_outline = inspection.outline or None
            fs.ref_line_geometry = inspection.reference_lines or None
            fs.ref_page_lines = inspection.page_lines or None
            fs.pdf_uri_links = inspection.uri_links or None
            fs.pdf_doi_evidence = inspection.pdf_doi_evidence
            if layer_kwargs:
                fs.doc_layer = inspection.document
            if used_pool:
                read = pooled_read
            else:
                read = stream.finish(inspection.layout_results) if stream is not None else None
            if read is not None and hybrid_mode:
                apply_hybrid_text_layer_read(fs, read)
            elif read is not None and not text_layer_mode:
                apply_captions(inspection.layout_results, read)
            native_skip_total += sum(
                1
                for page in inspection.layout_results
                for region in page
                if region.get("_native_text_used")
            )
            invisible_layer_pages += sum(
                1 for page in inspection.pages if page.invisible_text_layer
            )
            watermark_pages = [page for page in inspection.pages if page.watermarks]
            if watermark_pages:
                logger.info(
                    "%s: removed diagonal watermark text on %d pages before reading the "
                    "text layer: %r",
                    fs.path.name,
                    len(watermark_pages),
                    sorted({text for page in watermark_pages for text in page.watermarks})[:5],
                )
            _log_invisible_layer_errors(fs.path.name, inspection.component_errors)
            if text_layer_mode:
                await self._read_text_layer(fs, settings, fallback_reason, read)
            emit_figures = (
                run_config.include_figures
                if (run_config is not None and run_config.include_figures is not None)
                else bool(settings.FIGURE_IMAGES)
            )
            consensus_on = bool(
                getattr(getattr(settings, "ocr", None), "consensus_backend", None)
                or (
                    isinstance(getattr(ctx, "scratch", None), dict)
                    and ctx.scratch.get("scan_recognizers")
                )
            )
            _release_unneeded_page_images(
                fs,
                emit_figures=bool(emit_figures),
                consensus_enabled=consensus_on,
                formula_specialist_enabled=getattr(settings.ocr, "formula_specialist", "auto")
                != "off",
                table_specialist_enabled=(
                    getattr(settings.ocr, "table_specialist", "auto") != "off" or hybrid_mode
                ),
            )

        if native_skip_total:
            logger.info(
                "Native text bypass: %d eligible text regions skipped OCR", native_skip_total
            )
        if invisible_layer_pages:
            logger.info(
                "Scanned pages with an invisible OCR text layer: %d, read with OCR",
                invisible_layer_pages,
            )

        logger.debug("Native-text stage: %.1fs", time.monotonic() - t0)
        ctx.progress.stage_end(self.name)

    @staticmethod
    async def _read_text_layer(fs, settings, fallback_reason: str | None, read=None) -> None:
        from bibr.ocr.text_layer import read_file_text_layer

        t0 = time.monotonic()
        await read_file_text_layer(fs, settings, fallback_reason=fallback_reason, read=read)
        fs.stage_times["text_layer"] = time.monotonic() - t0
