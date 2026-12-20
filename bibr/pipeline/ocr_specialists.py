"""Optional formula and table recognition for the text-layer OCR backend.

Each pass returns file IDs whose specialist work remains incomplete. An accepted
prediction and a deliberate quality rejection both complete a region. A missing
model or a crop or inference exception leaves its file eligible for a retry.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack, closing
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from bibr.ocr.layout import contained_formula_indices
from bibr.processing_warnings import ProcessingWarning, WarningCode

if TYPE_CHECKING:
    from PIL.Image import Image

    from bibr.config import LayoutOptions
    from bibr.pipeline.context import PipelineContext
    from bibr.pipeline.state import FileState

logger = logging.getLogger(__name__)


async def run_specialists(ctx: PipelineContext, pending: list[FileState]) -> None:
    """Apply enabled specialists and mark each incomplete file once for retry."""
    run_mfr = ctx.settings.ocr.formula_specialist == "auto"
    run_tsr = ctx.settings.ocr.table_specialist == "auto"
    if not pending or not (run_mfr or run_tsr):
        return

    start = time.monotonic()
    formulas: set[int] = set()
    tables: set[int] = set()
    if run_mfr and run_tsr:
        # Load lazy PIL images before two worker threads share them. If a
        # load fails, process sequentially so the usual per-crop handling can
        # isolate the failure without sharing an incompletely loaded image.
        try:
            for fs in pending:
                for image in fs.page_images or []:
                    if image is not None and hasattr(image, "load"):
                        image.load()
        except Exception:  # noqa: BLE001 — use the individual crop paths
            formulas = await run_formula_specialist(ctx, pending)
            tables = await run_table_specialist(ctx, pending)
        else:
            formulas, tables = await asyncio.gather(
                run_formula_specialist(ctx, pending),
                run_table_specialist(ctx, pending),
            )
    elif run_mfr:
        formulas = await run_formula_specialist(ctx, pending)
    else:
        tables = await run_table_specialist(ctx, pending)

    per_file = (time.monotonic() - start) / len(pending)
    ctx.scratch["text_layer_specialist_time"] = {id(fs): per_file for fs in pending}
    for fs in pending:
        failed = []
        if id(fs) in formulas:
            failed.append("formula")
        if id(fs) in tables:
            failed.append("table")
        if failed:
            fs.warnings.append(
                ProcessingWarning(
                    WarningCode.OCR_SPECIALIST_FAILED,
                    f"Could not complete {' and '.join(failed)} recognition for some regions. "
                    "The text-layer results were kept where available.",
                )
            )


def _eligible_pages(pending: list[FileState]) -> Iterator[tuple[FileState, int, list[dict], Image]]:
    """Yield usable pages with a rendered image and a one-based PDF page number."""
    for fs in pending:
        page_indices = getattr(fs, "page_indices", None)
        inspection = getattr(fs, "pdf_inspection", None)
        ok_pages = None
        if inspection is not None and getattr(inspection, "pages", None):
            ok_pages = {p.index for p in inspection.pages if p.text_layer_ok is True}
        for pos, (regions, image) in enumerate(
            zip(fs.layout_results or [], fs.page_images or [], strict=False)
        ):
            if image is None:
                continue
            index = page_indices[pos] if page_indices and pos < len(page_indices) else pos
            if ok_pages is not None:
                if index not in ok_pages:
                    continue
            elif not any(r.get("_native_text_used") for r in regions):
                continue
            yield fs, index + 1, regions, image


@dataclass
class _SpecialistRun:
    """One specialist's outcomes across all batches in a file window."""

    name: str
    touched: set[int] = field(default_factory=set)
    incomplete: set[int] = field(default_factory=set)
    accepted: int = 0
    rejected: int = 0
    errors: int = 0

    def error(self, fs: FileState, page_num: int, step: str, exc: Exception) -> None:
        self.incomplete.add(id(fs))
        self.errors += 1
        logger.debug(
            "%s specialist %s failed on %s page %d",
            self.name,
            step,
            getattr(getattr(fs, "path", None), "name", "pdf"),
            page_num,
            exc_info=exc,
        )

    def decision(self, fs: FileState, accepted: bool) -> None:
        if accepted:
            self.touched.add(id(fs))
            self.accepted += 1
        else:
            self.rejected += 1

    def batch_predictions(self, recognizer: Any, items: list) -> list[Any] | None:
        """Return None to retry individually. Only unresolved failures block caching."""
        recognize_batch = getattr(recognizer, "recognize_batch", None)
        if len(items) < 2 or not callable(recognize_batch):
            return None
        try:
            predictions = list(recognize_batch(items))
            if len(predictions) != len(items):
                raise ValueError(f"{len(predictions)} predictions for {len(items)} regions")
            return predictions
        except Exception:  # noqa: BLE001 — retry individually to isolate the failed regions
            logger.debug("%s batch failed, retrying individually", self.name, exc_info=True)
            return None

    def report(self) -> None:
        logger.info(
            "%s specialist: %d accepted, %d rejected, %d errors",
            self.name,
            self.accepted,
            self.rejected,
            self.errors,
        )


@dataclass
class _Formula:
    file: FileState
    page_num: int
    region: dict
    image: Image
    number_boxes: list
    was_unread: bool


async def run_formula_specialist(ctx: PipelineContext, pending: list[FileState]) -> set[int]:
    """Upgrade display formulas with Pix2Text MFR 1.5 and return IDs of incomplete files."""
    from bibr.ocr.formula_mfr import crop_excluding_formula_numbers, verify_mfr_output

    candidates: list[_Formula] = []
    for fs, page_num, regions, image in _eligible_pages(pending):
        dropped = contained_formula_indices(
            regions, ctx.settings.layout.containment_threshold, pre_ocr=True
        )
        number_boxes = [
            r["bbox_2d"]
            for r in regions
            if r.get("label") == "formula_number" and r.get("bbox_2d") and len(r["bbox_2d"]) >= 4
        ]
        for idx, region in enumerate(regions):
            if idx in dropped or region.get("task_type") in ("abandon", "skip"):
                continue
            if region.get("label") not in {"display_formula", "formula"}:
                continue
            bbox = region.get("bbox_2d")
            if not bbox or len(bbox) < 4 or region.get("_formula_source") == "mfr":
                continue
            was_unread = bool(region.get("_text_layer_unread")) and not region.get(
                "_native_text_used"
            )
            candidates.append(_Formula(fs, page_num, region, image, number_boxes, was_unread))

    if not candidates:
        return set()
    ensure_mfr = getattr(ctx.resources, "ensure_formula_mfr", None)
    recognizer = await asyncio.to_thread(ensure_mfr) if callable(ensure_mfr) else None
    if recognizer is None:
        return {id(c.file) for c in candidates}

    result = _SpecialistRun("Display formula")
    rescued_pages: set[tuple[int, int]] = set()

    def _run_all() -> None:
        prepared: list[tuple[_Formula, Image]] = []
        for candidate in candidates:
            try:
                candidate.image.load()
                crop = crop_excluding_formula_numbers(
                    candidate.image, candidate.region["bbox_2d"], candidate.number_boxes, pad_px=4
                )
                prepared.append((candidate, crop))
            except Exception as exc:  # noqa: BLE001 — retain the plain reading for this run
                candidate.region["_mfr_gate"] = "error"
                result.error(candidate.file, candidate.page_num, "crop", exc)

        preds = result.batch_predictions(recognizer, [crop for _, crop in prepared])
        for idx, (candidate, crop) in enumerate(prepared):
            fs, region = candidate.file, candidate.region
            try:
                pred = preds[idx] if preds is not None else recognizer.recognize(crop)
            except Exception as exc:  # noqa: BLE001 — retain the plain reading for this run
                region["_mfr_gate"] = "error"
                result.error(fs, candidate.page_num, "inference", exc)
                continue
            plain_text = region.get("_text_layer_formula_plain") or (
                region.get("content") if region.get("_formula_source") == "text_layer" else None
            )
            has_pua = (
                bool(region.get("_private_use_dropped"))
                or region.get("_native_gate") == "pua_math_glyph"
            )
            ok, reason = verify_mfr_output(
                pred.latex,
                hit_eos=pred.hit_eos and not pred.aborted_repeat,
                n_tokens=pred.n_tokens,
                plain_text=plain_text,
                has_pua_glyphs=has_pua,
            )
            region["_mfr_gate"] = reason
            result.decision(fs, ok)
            if ok:
                region["content"] = pred.latex
                region["_native_text_used"] = True
                region.pop("_text_layer_unread", None)
                region["_formula_source"] = "mfr"
                region["_text_layer_kind"] = "formula_latex"
                if candidate.was_unread:
                    rescued_pages.add((id(fs), candidate.page_num))

    await asyncio.to_thread(_run_all)
    result.report()
    for fs in pending:
        if id(fs) in result.touched:
            _refresh_formula_warnings(fs, rescued_pages)
    return result.incomplete


def _refresh_formula_warnings(fs: FileState, rescued_pages: set[tuple[int, int]]) -> None:
    """Recount formulas still plain and unread regions on pages with a rescue."""
    remaining_plain = sum(
        1
        for page in fs.layout_results or []
        for region in page
        if region.get("_formula_source") == "text_layer"
    )
    page_indices = getattr(fs, "page_indices", None)
    unread_by_page: dict[int, Counter] = {}
    for pos, page in enumerate(fs.layout_results or []):
        pnum = (page_indices[pos] if page_indices and pos < len(page_indices) else pos) + 1
        if (id(fs), pnum) not in rescued_pages:
            continue
        counts: Counter = Counter()
        for region in page:
            if region.get("task_type", "text") in ("abandon", "skip"):
                continue
            if region.get("_text_layer_unread") and not region.get("_native_text_used"):
                counts[str(region.get("label") or "")] += 1
        unread_by_page[pnum] = counts

    updated_warnings: list[ProcessingWarning] = []
    for warning in fs.warnings:
        if warning.code == WarningCode.TEXT_LAYER_FORMULA_TEXT:
            if remaining_plain > 0:
                updated_warnings.append(
                    ProcessingWarning(
                        WarningCode.TEXT_LAYER_FORMULA_TEXT,
                        f"{remaining_plain} formula region(s) were read from the PDF "
                        "text layer as plain text, not LaTeX",
                    )
                )
            continue
        if warning.code == WarningCode.TEXT_LAYER_REGION_UNREAD and unread_by_page:
            matched_pnum = next(
                (pnum for pnum in unread_by_page if warning.message.startswith(f"page {pnum}: ")),
                None,
            )
            if matched_pnum is not None:
                counts = unread_by_page[matched_pnum]
                if counts:
                    listed = ", ".join(f"{lbl} x{cnt}" for lbl, cnt in sorted(counts.items()))
                    updated_warnings.append(
                        ProcessingWarning(
                            WarningCode.TEXT_LAYER_REGION_UNREAD,
                            f"page {matched_pnum}: {sum(counts.values())} region(s) have "
                            "no usable text in the PDF text layer and are empty without "
                            f"OCR ({listed})",
                        )
                    )
                continue
        updated_warnings.append(warning)
    fs.warnings = updated_warnings


@dataclass
class _Table:
    file: FileState
    page_num: int
    region: dict
    image: Image
    meta: dict


def _prepare_tables(
    batch: list[_Table], layout: LayoutOptions, result: _SpecialistRun
) -> list[tuple[_Table, Image, list[tuple[str, float, float, float, float]]]]:
    """Crop tables and release every PDFium handle and lock before inference."""
    from bibr.ocr.table_tsr import (
        crop_table_image_with_norm_box,
        normalize_rules_to_crop,
        normalize_words_to_crop,
    )

    prepared: list[tuple[_Table, Image, list[tuple[str, float, float, float, float]]]] = []
    has_pdf_bytes = any(getattr(cand.file, "pdf_bytes", None) for cand in batch)
    with ExitStack() as stack:
        open_docs: dict[int, Any] = {}
        failed_docs: set[int] = set()
        if has_pdf_bytes:
            import pypdfium2

            from bibr.ocr.utils import pdfium_lock

            stack.enter_context(pdfium_lock)
        for cand in batch:
            fs, page_num, region, tsr_meta = cand.file, cand.page_num, cand.region, cand.meta
            try:
                cand.image.load()
                turn = int(tsr_meta.get("turn") or 0)
                pdf_bytes = getattr(fs, "pdf_bytes", None)
                pdf_doc = None
                if pdf_bytes and id(fs) not in failed_docs:
                    pdf_doc = open_docs.get(id(fs))
                    if pdf_doc is None:
                        try:
                            pdf_doc = stack.enter_context(closing(pypdfium2.PdfDocument(pdf_bytes)))
                            open_docs[id(fs)] = pdf_doc
                        except Exception:  # noqa: BLE001 — fall back to layout image
                            failed_docs.add(id(fs))
                            pdf_doc = None
                crop, exact_norm = crop_table_image_with_norm_box(
                    cand.image,
                    tsr_meta["crop_bbox"],
                    turn,
                    pad_px=4,
                    pdf_bytes=None,
                    pdf_doc=pdf_doc,
                    page_index=page_num - 1,
                    dpi=layout.dpi,
                    max_pixels=layout.max_render_pixels,
                    max_dimension=layout.max_render_dimension,
                )
                for axis in ("h_rules", "v_rules"):
                    tsr_meta[axis + "_rel"] = normalize_rules_to_crop(
                        tsr_meta.get(axis, ()), exact_norm, turn
                    )
                words_rel = normalize_words_to_crop(tsr_meta["words_turned"], exact_norm, turn)
                prepared.append((cand, crop, words_rel))
            except Exception as exc:  # noqa: BLE001 — retain the rebuilt table for this run
                region["_tsr_gate"] = "error"
                region.pop("_text_layer_table_tsr_meta", None)
                result.error(fs, page_num, "crop", exc)
    return prepared


async def run_table_specialist(ctx: PipelineContext, pending: list[FileState]) -> set[int]:
    """Refine text-layer tables with TATR v1.1 and return IDs of incomplete files."""
    from bibr.ocr.table_tsr import arbitrate_table_structure
    from bibr.ocr.text_layer_tables import RebuiltTable

    candidates: list[_Table] = []
    for fs, page_num, regions, image in _eligible_pages(pending):
        for region in regions:
            if not region.get("_text_layer_table") or region.get("_text_layer_kind") == "table_tsr":
                continue
            meta = region.get("_text_layer_table_tsr_meta")
            if (
                isinstance(meta, dict)
                and meta.get("words_turned")
                and meta.get("crop_bbox")
                and region.get("_text_layer_table_rows")
            ):
                candidates.append(_Table(fs, page_num, region, image, meta))

    if not candidates:
        return set()
    ensure_tsr = getattr(ctx.resources, "ensure_table_tsr", None)
    recognizer = await asyncio.to_thread(ensure_tsr) if callable(ensure_tsr) else None
    if recognizer is None:
        return {id(c.file) for c in candidates}

    result = _SpecialistRun("Table structure")

    def _run_batch(batch: list[_Table]) -> None:
        prepared = _prepare_tables(batch, ctx.settings.layout, result)
        batch_items = []
        for cand, crop, words_rel in prepared:
            item: tuple[Any, ...] = (crop, words_rel, cand.meta.get("words_html"))
            if cand.meta["h_rules_rel"] or cand.meta["v_rules_rel"]:
                item += (cand.meta["h_rules_rel"], cand.meta["v_rules_rel"])
            batch_items.append(item)
        preds = result.batch_predictions(recognizer, batch_items)
        for idx, (cand, crop, words_rel) in enumerate(prepared):
            fs, region, tsr_meta = cand.file, cand.region, cand.meta
            if preds is not None:
                pred = preds[idx]
            else:
                try:
                    extras = {
                        key: tsr_meta[key]
                        for key in ("words_html", "h_rules_rel", "v_rules_rel")
                        if tsr_meta.get(key)
                    }
                    pred = recognizer.recognize(crop, words_rel, **extras)
                except Exception as exc:  # noqa: BLE001 — single table failure keeps text-layer fallback
                    region["_tsr_gate"] = "error"
                    region.pop("_text_layer_table_tsr_meta", None)
                    result.error(fs, cand.page_num, "inference", exc)
                    continue

            tl_rebuilt = RebuiltTable(
                str(region.get("content") or ""),
                region["_text_layer_table_rows"],
                int(region.get("_text_layer_table_header_rows") or 0),
            )
            chosen, reason, used_tsr = arbitrate_table_structure(
                tl_rebuilt,
                pred,
                words_rel=words_rel,
                n_h_rules=int(tsr_meta.get("n_h_rules") or 0),
                tl_has_spans=bool(tsr_meta.get("tl_has_spans")),
                h_rules_rel=tsr_meta["h_rules_rel"],
                v_rules_rel=tsr_meta["v_rules_rel"],
            )
            region["_tsr_gate"] = reason
            region.pop("_text_layer_table_tsr_meta", None)
            result.decision(fs, used_tsr)
            if used_tsr:
                region["content"] = chosen.html
                region["_text_layer_table_rows"] = chosen.grid
                region["_text_layer_table_header_rows"] = chosen.header_rows
                region["_text_layer_kind"] = "table_tsr"

    # Up to two waves of four CPU workers. Release each batch's high-DPI
    # crops before preparing the next, even on a table-heavy document.
    for start in range(0, len(candidates), 8):
        await asyncio.to_thread(_run_batch, candidates[start : start + 8])
    result.report()
    for fs in pending:
        if id(fs) in result.touched:
            _refresh_table_warnings(fs)
    return result.incomplete


def _refresh_table_warnings(fs: FileState) -> None:
    """Recount the tables that still use the text-layer rebuild."""
    remaining_rebuilt = sum(
        1
        for page in fs.layout_results or []
        for region in page
        if region.get("_text_layer_table") and region.get("_text_layer_kind") == "table_rebuilt"
    )
    updated_warnings: list[ProcessingWarning] = []
    for warning in fs.warnings:
        if warning.code == WarningCode.TEXT_LAYER_TABLE_REBUILT:
            if remaining_rebuilt > 0:
                updated_warnings.append(
                    ProcessingWarning(
                        WarningCode.TEXT_LAYER_TABLE_REBUILT,
                        f"{remaining_rebuilt} table(s) were rebuilt from text-layer "
                        "glyph positions, not read by an OCR model",
                    )
                )
            continue
        updated_warnings.append(warning)
    fs.warnings = updated_warnings
