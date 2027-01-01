"""Top-level JATS + PDF multimodal fusion orchestrator."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from bibr.fusion.align import AlignmentResult, PdfTokenIndex, align_jats_to_pdf
from bibr.fusion.discrepancies import audit_jats_pdf_discrepancies, check_document_compatibility
from bibr.fusion.floats import FloatFusionReport, fuse_floats_with_pdf
from bibr.fusion.pdf_index import build_pdf_fusion_index
from bibr.ocr.font_tables import repaired_font_tables
from bibr.processing_warnings import ProcessingWarning, WarningCode

if TYPE_CHECKING:
    from bibr.paper_contents import PaperContents

logger = logging.getLogger(__name__)


@dataclass
class FusionReport:
    """Outcome summary of fusing a parsed JATS paper with its companion PDF."""

    succeeded: bool = False
    aborted_mismatch: bool = False
    page_count: int = 0
    alignment: AlignmentResult = field(default_factory=AlignmentResult)
    floats: FloatFusionReport = field(default_factory=FloatFusionReport)
    warnings: list[ProcessingWarning] = field(default_factory=list)


def fuse_jats_with_pdf(
    contents: PaperContents,
    pdf_bytes: bytes,
    *,
    include_figures: bool = False,
    figure_dpi: int = 150,
    max_pixels: int = 25_000_000,
    max_dimension: int = 10_000,
) -> FusionReport:
    """Enrich JATS *contents* in place with geometry, figures, tables, and audit checks from *pdf_bytes*.

    Never raises: a corrupt or unreadable companion PDF records
    :data:`WarningCode.JATS_PDF_FUSION_FAILED` and leaves the JATS parse intact.
    """
    report = FusionReport()
    try:
        pdf_bytes = repaired_font_tables(pdf_bytes)
        pdf_index = build_pdf_fusion_index(pdf_bytes)
    except Exception as exc:  # noqa: BLE001 — never fail a clean JATS parse on bad companion PDF
        logger.warning("JATS+PDF fusion could not read companion PDF: %s", exc, exc_info=True)
        report.warnings.append(
            ProcessingWarning(
                WarningCode.JATS_PDF_FUSION_FAILED,
                f"Could not read companion PDF ({type(exc).__name__}: {exc}); "
                "kept JATS extraction without PDF grounding.",
            )
        )
        return report

    report.page_count = len(pdf_index.pages)
    if not pdf_index.pages:
        report.warnings.append(
            ProcessingWarning(
                WarningCode.JATS_PDF_FUSION_FAILED,
                "Companion PDF has 0 pages; kept JATS extraction without PDF grounding.",
            )
        )
        return report

    # Safety gate: never stamp bboxes/figures from an unrelated PDF.
    mismatch = check_document_compatibility(contents, pdf_index)
    if mismatch is not None:
        report.aborted_mismatch = True
        report.warnings.append(mismatch)
        return report

    # Snapshot mutable grounding fields so any downstream fusion failure rolls
    # back cleanly instead of leaving partial page numbers or cropped figures.
    saved_page_sizes = dict(contents.page_sizes)
    saved_sentences = [(s.page_number, s.region_meta) for s in contents.sentences]
    saved_figures = [(f.page_number, f.image_b64, list(f.parts)) for f in contents.figures]
    saved_tables = [(t.page_number, t.df, t.tbl_html, list(t.parts)) for t in contents.tables]

    try:
        token_index = PdfTokenIndex(pdf_index)
        report.alignment = align_jats_to_pdf(contents, pdf_index, token_index=token_index)
        report.floats = fuse_floats_with_pdf(
            contents,
            pdf_index,
            pdf_bytes,
            token_index=token_index,
            include_figures=include_figures,
            figure_dpi=figure_dpi,
            max_pixels=max_pixels,
            max_dimension=max_dimension,
        )
        audit_warnings = audit_jats_pdf_discrepancies(contents, pdf_index, report.alignment)
    except Exception as exc:  # noqa: BLE001 — roll back and preserve clean JATS parse
        contents.page_sizes = saved_page_sizes
        for s, (pno, rmeta) in zip(contents.sentences, saved_sentences, strict=True):
            s.page_number = pno
            s.region_meta = rmeta
        for f, (pno, img, parts) in zip(contents.figures, saved_figures, strict=True):
            f.page_number = pno
            f.image_b64 = img
            f.parts = parts
        for t, (pno, df, html, table_parts) in zip(contents.tables, saved_tables, strict=True):
            t.page_number = pno
            t.df = df
            t.tbl_html = html
            t.parts = table_parts
        logger.warning("JATS+PDF fusion failed mid-run; rolled back: %s", exc, exc_info=True)
        report.warnings.append(
            ProcessingWarning(
                WarningCode.JATS_PDF_FUSION_FAILED,
                f"JATS+PDF fusion failed ({type(exc).__name__}: {exc}); "
                "kept JATS extraction without PDF grounding.",
            )
        )
        return report

    # Deduplicate while preserving order.
    combined = [*report.floats.warnings, *audit_warnings]
    report.warnings = list(dict.fromkeys(combined))
    report.succeeded = True
    return report
