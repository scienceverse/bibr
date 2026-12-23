"""Top-level JATS + PDF multimodal fusion orchestrator."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from bibr.fusion.align import AlignmentResult, PdfTokenIndex, align_jats_to_pdf
from bibr.fusion.discrepancies import audit_jats_pdf_discrepancies, check_document_compatibility
from bibr.fusion.floats import FloatFusionReport, fuse_floats_with_pdf
from bibr.fusion.pdf_index import build_pdf_fusion_index
from bibr.ocr.math_font_tables import plain_math_letters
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
        pdf_bytes = plain_math_letters(pdf_bytes)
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

    # Deduplicate while preserving order.
    combined = [*report.floats.warnings, *audit_warnings]
    report.warnings = list(dict.fromkeys(combined))
    report.succeeded = True
    return report
