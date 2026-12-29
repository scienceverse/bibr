"""Typed export models and JSON serialization for Paper objects.

The models come from :mod:`bibr.export.models` — the canonical home for the
paper schema types. :mod:`bibr.export.json_export` owns the *serialization*
(building a payload from a :class:`~bibr.paper.Paper`) and is imported lazily
via :func:`__getattr__` so callers that only need the schema models (such as
:class:`bibr.Result`) do not load the full serialization or dataframe stack.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from bibr.export.models import (
    AffiliationExport,
    AuthorExport,
    BibAuthorExport,
    BibExport,
    BibMatchExport,
    CaptionAssignmentExport,
    CaptionAssignmentReceiptExport,
    CaptionCandidateExport,
    ContributorExport,
    CoreExtractionExport,
    CorePaperExport,
    EqExport,
    EquationExport,
    FigureExport,
    FloatPartExport,
    MetadataExport,
    MetadataMatchExport,
    PaperExport,
    PaperExportReader,
    PersonNameExport,
    ReferenceSegmentationAttemptExport,
    ReferenceYieldExport,
    ReviewExport,
    ReviewTextExport,
    SectionExport,
    SourceExport,
    StatExport,
    SubjectExport,
    SupplementExport,
    TableExport,
    TextExport,
    UrlExport,
    ValidationExport,
    ValidationIssueExport,
    WarningExport,
    XrefExport,
)

if TYPE_CHECKING:
    from bibr.export.archive import (
        ArchiveInspection,
        ArchiveReport,
        ArchiveWriter,
        ShardedArchiveWriter,
        inspect_archive,
        is_bibr_archive,
        iter_archive,
        list_paper_ids_from_archive,
        read_archive,
        write_archive,
        write_archive_bytes,
    )
    from bibr.export.json_export import (
        build_paper_export,
        export_paper_to_json,
        validate_export,
    )
    from bibr.export.qualification_provenance import (
        DeploymentIdentity,
        build_qualification_provenance,
    )

_LAZY = {
    "ArchiveInspection": "bibr.export.archive",
    "ArchiveReport": "bibr.export.archive",
    "ArchiveWriter": "bibr.export.archive",
    "ShardedArchiveWriter": "bibr.export.archive",
    "inspect_archive": "bibr.export.archive",
    "is_bibr_archive": "bibr.export.archive",
    "iter_archive": "bibr.export.archive",
    "list_paper_ids_from_archive": "bibr.export.archive",
    "read_archive": "bibr.export.archive",
    "write_archive": "bibr.export.archive",
    "write_archive_bytes": "bibr.export.archive",
    "build_paper_export": "bibr.export.json_export",
    "export_paper_to_json": "bibr.export.json_export",
    "validate_export": "bibr.export.json_export",
    "DeploymentIdentity": "bibr.export.qualification_provenance",
    "build_qualification_provenance": "bibr.export.qualification_provenance",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        from importlib import import_module

        value = getattr(import_module(_LAZY[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ArchiveInspection",
    "ArchiveReport",
    "ArchiveWriter",
    "DeploymentIdentity",
    "AffiliationExport",
    "AuthorExport",
    "BibAuthorExport",
    "BibExport",
    "BibMatchExport",
    "ContributorExport",
    "CoreExtractionExport",
    "CorePaperExport",
    "EqExport",
    "EquationExport",
    "CaptionAssignmentExport",
    "CaptionAssignmentReceiptExport",
    "CaptionCandidateExport",
    "FigureExport",
    "FloatPartExport",
    "MetadataExport",
    "MetadataMatchExport",
    "PaperExport",
    "PaperExportReader",
    "PersonNameExport",
    "ReferenceSegmentationAttemptExport",
    "ReferenceYieldExport",
    "ReviewExport",
    "ReviewTextExport",
    "SectionExport",
    "ShardedArchiveWriter",
    "SourceExport",
    "StatExport",
    "SubjectExport",
    "SupplementExport",
    "TableExport",
    "TextExport",
    "UrlExport",
    "ValidationExport",
    "ValidationIssueExport",
    "WarningExport",
    "XrefExport",
    "build_paper_export",
    "build_qualification_provenance",
    "export_paper_to_json",
    "inspect_archive",
    "is_bibr_archive",
    "iter_archive",
    "list_paper_ids_from_archive",
    "read_archive",
    "validate_export",
    "write_archive",
    "write_archive_bytes",
]
