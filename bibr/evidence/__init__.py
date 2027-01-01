"""Post-extraction evidence tools over finished bibr exports.

This package reads saved v13 exports (JSON, ``.bibr`` archives, Parquet tables,
or in-memory :class:`~bibr.api.Result` / ``dict`` objects) and produces
auditable addresses, visual PDF crops, and compact verification views without
changing the export schema or importing ``bibr.pipeline`` or ``bibr.document``.
"""

from __future__ import annotations

from bibr.evidence.crop import (
    CROP_SCHEMA_VERSION,
    CropResult,
    GeometrySource,
    HashStatus,
    RenderedCrop,
    RenderedPageOverview,
    TargetType,
    render_crop,
)
from bibr.evidence.locate import (
    LOCATED_SCHEMA_VERSION,
    LocateBatchSummary,
    LocateMatch,
    LocatePieceResult,
    LocateResult,
    LocateStatus,
    PaperLocator,
    locate_findings,
    locate_quote,
    write_located_findings,
)
from bibr.evidence.view import (
    VIEW_SCHEMA_VERSION,
    BlockKind,
    ContentBlock,
    PaperChecks,
    compute_paper_checks,
    content_blocks,
    render_view,
)

__all__ = [
    "BlockKind",
    "CROP_SCHEMA_VERSION",
    "ContentBlock",
    "CropResult",
    "GeometrySource",
    "HashStatus",
    "LOCATED_SCHEMA_VERSION",
    "LocateBatchSummary",
    "LocateMatch",
    "LocatePieceResult",
    "LocateResult",
    "LocateStatus",
    "PaperChecks",
    "PaperLocator",
    "RenderedCrop",
    "RenderedPageOverview",
    "TargetType",
    "VIEW_SCHEMA_VERSION",
    "compute_paper_checks",
    "content_blocks",
    "locate_findings",
    "locate_quote",
    "render_crop",
    "render_view",
    "write_located_findings",
]
