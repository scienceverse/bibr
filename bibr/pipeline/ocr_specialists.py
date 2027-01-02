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
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from bibr.ocr.layout import contained_formula_indices
from bibr.processing_warnings import ProcessingWarning, WarningCode
from bibr.utils.gpu_fault import raise_if_gpu_lost

if TYPE_CHECKING:
    from PIL.Image import Image

    from bibr.ocr.table_tsr import TableObject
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


def _is_table_rescue_candidate(region: dict[str, Any]) -> bool:
    """Whether *region* is a failed-baseline table with provisional words/crop for AE3-TL rescue."""
    if region.get("task_type") in ("abandon", "skip"):
        return False
    if region.get("_text_layer_table") or region.get("_native_text_used"):
        return False
    if region.get("_text_layer_kind") == "table_tsr" or region.get("_native_gate") == "usability":
        return False
    meta = region.get("_text_layer_table_tsr_meta")
    return (
        isinstance(meta, dict)
        and bool(meta.get("rescue_candidate"))
        and bool(meta.get("words_turned"))
        and bool(meta.get("crop_bbox"))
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
            elif not any(
                r.get("_native_text_used") or _is_table_rescue_candidate(r) for r in regions
            ):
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
        raise_if_gpu_lost()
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
            raise_if_gpu_lost()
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
    is_rescue: bool = False
    was_read_error: bool = False

    @property
    def turn(self) -> int:
        return int(self.meta.get("turn") or 0)


def _read_table(table: _Table, objects: list[TableObject]) -> str:
    """Build the table from what the model found on its page and say which reading was kept.

    On a failed-baseline rescue candidate (``table.is_rescue``), any rejection leaves
    the region completely untouched in its original ``"unread"`` state. On promotion,
    all standard table fields are populated atomically and unread flags are cleared.
    """
    from bibr.ocr.table_tsr import (
        crop_pixel_size,
        decode_table_objects,
        normalize_words_to_crop,
        objects_in_table,
        padded_table_box,
        reason_to_keep_text_layer,
    )

    region, meta, turn = table.region, table.meta, table.turn
    box = padded_table_box(meta["crop_bbox"], table.image.size)
    prediction = decode_table_objects(
        objects_in_table(objects, box, turn),
        normalize_words_to_crop(meta["words_turned"], box, turn),
        words_html=meta.get("words_html"),
        crop_size=crop_pixel_size(box, table.image.size, turn),
    )
    reason = reason_to_keep_text_layer(prediction, require_multi_col=table.is_rescue)
    if reason is not None or prediction.rebuilt is None:
        return f"reject:{reason or 'no_grid'}"
    rebuilt = prediction.rebuilt
    region["content"] = rebuilt.html
    region["_text_layer_table_rows"] = rebuilt.grid
    region["_text_layer_table_header_rows"] = rebuilt.header_rows
    region["_text_layer_table_doubtful"] = prediction.doubtful
    region["_text_layer_kind"] = "table_tsr"
    if table.is_rescue:
        region["_native_text_used"] = True
        region["_text_layer_table"] = True
        region["_text_layer_table_rescued"] = True
        region.pop("_text_layer_unread", None)
        region.pop("_text_layer_read_error", None)
        region.pop("_native_gate", None)
    return "accept"


async def run_table_specialist(ctx: PipelineContext, pending: list[FileState]) -> set[int]:
    """Refine text-layer tables (and rescue failed baselines) with AE3-TL."""
    # The model reads a whole page, so the tables of a page share one run.
    pages: dict[tuple[int, int, int], list[_Table]] = {}
    stats: dict[str, Any] = {
        "refined_attempted": 0,
        "refined_accepted": 0,
        "refined_rejected": 0,
        "refined_errors": 0,
        "rescue_attempted": 0,
        "rescue_promoted": 0,
        "rescue_rejected": 0,
        "rescue_errors": 0,
        "reject_reasons": Counter(),
    }
    for fs, page_num, regions, image in _eligible_pages(pending):
        for region in regions:
            if region.get("_text_layer_kind") == "table_tsr":
                continue
            meta = region.get("_text_layer_table_tsr_meta")
            if (
                region.get("_text_layer_table")
                and isinstance(meta, dict)
                and meta.get("words_turned")
                and meta.get("crop_bbox")
                and region.get("_text_layer_table_rows")
            ):
                table = _Table(fs, page_num, region, image, meta, is_rescue=False)
                pages.setdefault((id(fs), page_num, table.turn), []).append(table)
                stats["refined_attempted"] += 1
            elif _is_table_rescue_candidate(region):
                assert isinstance(meta, dict)
                table = _Table(
                    fs,
                    page_num,
                    region,
                    image,
                    meta,
                    is_rescue=True,
                    was_read_error=bool(region.get("_text_layer_read_error")),
                )
                pages.setdefault((id(fs), page_num, table.turn), []).append(table)
                stats["rescue_attempted"] += 1

    if not pages:
        return set()
    ensure_tsr = getattr(ctx.resources, "ensure_table_tsr", None)
    recognizer = await asyncio.to_thread(ensure_tsr) if callable(ensure_tsr) else None
    if recognizer is None:
        return {id(tables[0].file) for tables in pages.values()}

    result = _SpecialistRun("Table structure")
    rescued_pages: set[tuple[int, int]] = set()
    rescued_error_pages: set[tuple[int, int]] = set()

    def _failed(table: _Table, step: str, exc: Exception) -> None:
        table.region["_tsr_gate"] = "error"
        table.region.pop("_text_layer_table_tsr_meta", None)
        if table.is_rescue:
            stats["rescue_errors"] += 1
        else:
            stats["refined_errors"] += 1
        result.error(table.file, table.page_num, step, exc)

    def _run_batch(batch: list[list[_Table]]) -> None:
        readable = []
        for tables in batch:
            try:
                tables[0].image.load()
                readable.append(tables)
            except Exception as exc:  # noqa: BLE001 — retain the rebuilt tables for this run
                for table in tables:
                    _failed(table, "page image", exc)
        found = result.batch_predictions(recognizer, [(t[0].image, t[0].turn) for t in readable])
        for idx, tables in enumerate(readable):
            try:
                objects = (
                    found[idx]
                    if found is not None
                    else recognizer.recognize(tables[0].image, tables[0].turn)
                )
            except Exception as exc:  # noqa: BLE001 — a failure on one page keeps its text-layer tables
                for table in tables:
                    _failed(table, "inference", exc)
                continue
            for table in tables:
                try:
                    gate = _read_table(table, objects)
                except Exception as exc:  # noqa: BLE001 — a single table keeps its text-layer reading
                    _failed(table, "decoding", exc)
                    continue
                table.region["_tsr_gate"] = gate
                table.region.pop("_text_layer_table_tsr_meta", None)
                accepted = gate == "accept"
                if table.is_rescue:
                    if accepted:
                        stats["rescue_promoted"] += 1
                        rescued_pages.add((id(table.file), table.page_num))
                        if table.was_read_error:
                            rescued_error_pages.add((id(table.file), table.page_num))
                    else:
                        stats["rescue_rejected"] += 1
                        stats["reject_reasons"][gate] += 1
                else:
                    if accepted:
                        stats["refined_accepted"] += 1
                    else:
                        stats["refined_rejected"] += 1
                        stats["reject_reasons"][gate] += 1
                result.decision(table.file, accepted)

    # Pass all table pages to recognize_batch so CPU sliding-window DP and
    # CUDA fixed-size batching stream without wave barriers while preserving
    # bounded peak RAM and per-page failure isolation.
    groups = list(pages.values())
    await asyncio.to_thread(_run_batch, groups)
    stats["reject_reasons"] = dict(stats["reject_reasons"])
    if isinstance(getattr(ctx, "scratch", None), dict):
        ctx.scratch["table_specialist_stats"] = stats
    result.report()
    if stats["rescue_attempted"]:
        logger.info(
            "Table structure rescue: %d attempted, %d promoted, %d rejected, %d errors",
            stats["rescue_attempted"],
            stats["rescue_promoted"],
            stats["rescue_rejected"],
            stats["rescue_errors"],
        )
    for fs in pending:
        if id(fs) in result.touched:
            _refresh_table_warnings(fs, rescued_pages, rescued_error_pages)
    return result.incomplete


def _refresh_table_warnings(
    fs: FileState,
    rescued_pages: AbstractSet[tuple[int, int]] = frozenset(),
    rescued_error_pages: AbstractSet[tuple[int, int]] = frozenset(),
) -> None:
    """Recount tables still using the text-layer rebuild and unread/error regions after rescue."""
    remaining_rebuilt = sum(
        1
        for page in fs.layout_results or []
        for region in page
        if region.get("_text_layer_table") and region.get("_text_layer_kind") == "table_rebuilt"
    )
    page_indices = getattr(fs, "page_indices", None)
    unread_by_page: dict[int, Counter] = {}
    error_by_page: dict[int, Counter] = {}
    if rescued_pages or rescued_error_pages:
        for pos, page in enumerate(fs.layout_results or []):
            pnum = (page_indices[pos] if page_indices and pos < len(page_indices) else pos) + 1
            if (id(fs), pnum) in rescued_pages:
                counts: Counter = Counter()
                for region in page:
                    if region.get("task_type", "text") in ("abandon", "skip"):
                        continue
                    if (
                        region.get("_text_layer_unread")
                        and not region.get("_native_text_used")
                        and not region.get("_text_layer_read_error")
                    ):
                        counts[str(region.get("label") or "")] += 1
                unread_by_page[pnum] = counts
            if (id(fs), pnum) in rescued_error_pages:
                err_counts: Counter = Counter()
                for region in page:
                    if region.get("task_type", "text") in ("abandon", "skip"):
                        continue
                    if region.get("_text_layer_read_error") and not region.get("_native_text_used"):
                        err_counts[str(region.get("label") or "")] += 1
                error_by_page[pnum] = err_counts

    updated_warnings: list[ProcessingWarning] = []
    for warning in fs.warnings:
        if warning.code == WarningCode.TEXT_LAYER_TABLE_REBUILT:
            if remaining_rebuilt > 0:
                updated_warnings.append(
                    ProcessingWarning(
                        WarningCode.TEXT_LAYER_TABLE_REBUILT,
                        f"{remaining_rebuilt} table(s) were rebuilt from the positions of the "
                        "words on the page, not read by a table model",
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
        if warning.code == WarningCode.TEXT_LAYER_READ_ERROR and error_by_page:
            matched_pnum = next(
                (pnum for pnum in error_by_page if warning.message.startswith(f"page {pnum}: ")),
                None,
            )
            if matched_pnum is not None:
                err_counts = error_by_page[matched_pnum]
                if err_counts:
                    listed = ", ".join(f"{lbl} x{cnt}" for lbl, cnt in sorted(err_counts.items()))
                    updated_warnings.append(
                        ProcessingWarning(
                            WarningCode.TEXT_LAYER_READ_ERROR,
                            f"page {matched_pnum}: reading {sum(err_counts.values())} region(s) "
                            f"from the PDF text layer failed inside bibr and they are empty ({listed})",
                        )
                    )
                continue
        updated_warnings.append(warning)
    fs.warnings = updated_warnings
