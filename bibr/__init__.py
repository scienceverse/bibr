"""bibr — Scientific paper metadata extraction pipeline.

Public API
----------

For one-off use, :func:`chew` processes a paper in a single call:

.. code-block:: python

    import bibr

    result = bibr.chew("paper.pdf")
    result.title
    result.references.df

(Inside Jupyter or other running event loops: ``await bibr.achew(...)``.)

Directories and lists of paths run as a batch on one pipeline (reusing
resources according to the active memory mode) and return a
:class:`BatchResults` list with one outcome per paper.
Use ``results.by_input`` for each path, including paired PDFs.

.. code-block:: python

    results = bibr.chew("papers/")
    good = [r for r in results if r.ok]
    bibr.write_tables(good, "tables/")   # one Parquet file per table, keyed by paper_id
    bibr.write_references(good, "refs.bib")  # reference lists: BibTeX, RIS or CSL-JSON

For repeated calls over time (notebooks, queue workers), :class:`Chewer`
keeps models warm across calls:

.. code-block:: python

    with bibr.Chewer() as chewer:
        r1 = chewer.chew("a.pdf")
        r2 = chewer.chew("b.pdf")

For full control, drive :class:`LocalPipeline` directly:

.. code-block:: python

    import asyncio
    from bibr import LocalPipeline

    async def main():
        pipeline = LocalPipeline(memory_mode="balanced")
        try:
            return await pipeline.process_file("paper.pdf")
        finally:
            await pipeline.aclose()

    data = asyncio.run(main())

The returned dict matches the bibr v13.0 JSON schema (:func:`chew` wraps it in
a :class:`Result` view). Imports are lazy so the pipeline stages and ML deps
don't load at ``import bibr`` time.
"""

import logging
import os
from typing import TYPE_CHECKING, Any

# ONNX Runtime, which runs the local models, reports its use to Microsoft unless this
# is set before its first import. Every way into bibr comes through this file. Its build
# for Windows does not read it: see ``_stop_usage_events`` in ``bibr/utils/onnx_providers.py``.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

# A library leaves logging to its application (the Python logging HOWTO). Without a
# handler of its own, a bibr WARNING record in a script or notebook that configured
# no logging fell through to logging.lastResort and printed bare on stderr — such
# as the reference-segmentation notes the export already lists in
# extraction.warnings. The CLI, ``bibr serve`` and anything else that configures
# logging still receive every record: they propagate to the root logger as before.
logging.getLogger(__name__).addHandler(logging.NullHandler())

if TYPE_CHECKING:
    from bibr.api import (
        BatchResults,
        Chewer,
        ChewFailure,
        Records,
        Result,
        achew,
        achew_file,
        achew_many,
        chew,
        chew_file,
        chew_many,
    )
    from bibr.config import GlobalSettings, Settings
    from bibr.evidence import (
        ContentBlock,
        CropResult,
        LocateResult,
        PaperChecks,
        PaperLocator,
        compute_paper_checks,
        content_blocks,
        locate_findings,
        locate_quote,
        render_crop,
        render_view,
    )
    from bibr.exceptions import (
        BibrError,
        ConfigurationError,
        InputFileNotFoundError,
        InputValidationError,
        InvalidOptionError,
        ProcessingError,
        UpstreamServiceError,
    )
    from bibr.export import PaperExport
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
    )
    from bibr.export.citations import write_references
    from bibr.export.corpus import ShardedJsonlZstWriter, iter_jsonl_zst
    from bibr.export.tables import (
        StreamingTablesWriter,
        iter_papers_from_tables,
        read_paper_from_tables,
        write_tables,
    )
    from bibr.local.pipeline import LocalPipeline
    from bibr.pipeline.pipeline import Pipeline

__all__ = [
    "ArchiveInspection",
    "ArchiveReport",
    "ArchiveWriter",
    "BatchResults",
    "BibrError",
    "ChewFailure",
    "Chewer",
    "ConfigurationError",
    "ContentBlock",
    "CropResult",
    "GlobalSettings",
    "InputFileNotFoundError",
    "InputValidationError",
    "InvalidOptionError",
    "LocalPipeline",
    "LocateResult",
    "PaperChecks",
    "PaperExport",
    "PaperLocator",
    "Pipeline",
    "ProcessingError",
    "Records",
    "Result",
    "Settings",
    "ShardedArchiveWriter",
    "ShardedJsonlZstWriter",
    "StreamingTablesWriter",
    "UpstreamServiceError",
    "__version__",
    "achew",
    "achew_file",
    "achew_many",
    "chew",
    "chew_file",
    "chew_many",
    "compute_paper_checks",
    "content_blocks",
    "inspect_archive",
    "is_bibr_archive",
    "iter_archive",
    "iter_jsonl_zst",
    "iter_papers_from_tables",
    "list_paper_ids_from_archive",
    "locate_findings",
    "locate_quote",
    "read_archive",
    "read_paper_from_tables",
    "render_crop",
    "render_view",
    "write_archive",
    "write_references",
    "write_tables",
]

# One table drives the lazy API: module path per public name. ``__getattr__``
# imports on first access (so ``import bibr`` stays free of stage/ML deps)
# and ``__dir__`` reads ``__all__`` (so completion sees every name up front).
_LAZY = {
    "BatchResults": "bibr.api",
    "chew": "bibr.api",
    "achew": "bibr.api",
    "chew_file": "bibr.api",
    "achew_file": "bibr.api",
    "chew_many": "bibr.api",
    "achew_many": "bibr.api",
    "Result": "bibr.api",
    "Records": "bibr.api",
    "ChewFailure": "bibr.api",
    "Chewer": "bibr.api",
    "write_tables": "bibr.export.tables",
    "read_paper_from_tables": "bibr.export.tables",
    "iter_papers_from_tables": "bibr.export.tables",
    "StreamingTablesWriter": "bibr.export.tables",
    "ShardedJsonlZstWriter": "bibr.export.corpus",
    "iter_jsonl_zst": "bibr.export.corpus",
    "ArchiveWriter": "bibr.export.archive",
    "ShardedArchiveWriter": "bibr.export.archive",
    "ArchiveReport": "bibr.export.archive",
    "ArchiveInspection": "bibr.export.archive",
    "write_archive": "bibr.export.archive",
    "read_archive": "bibr.export.archive",
    "iter_archive": "bibr.export.archive",
    "inspect_archive": "bibr.export.archive",
    "list_paper_ids_from_archive": "bibr.export.archive",
    "is_bibr_archive": "bibr.export.archive",
    "write_references": "bibr.export.citations",
    "LocateResult": "bibr.evidence.locate",
    "PaperLocator": "bibr.evidence.locate",
    "locate_quote": "bibr.evidence.locate",
    "locate_findings": "bibr.evidence.locate",
    "CropResult": "bibr.evidence.crop",
    "render_crop": "bibr.evidence.crop",
    "ContentBlock": "bibr.evidence.view",
    "PaperChecks": "bibr.evidence.view",
    "compute_paper_checks": "bibr.evidence.view",
    "content_blocks": "bibr.evidence.view",
    "render_view": "bibr.evidence.view",
    "LocalPipeline": "bibr.local.pipeline",
    "Pipeline": "bibr.pipeline.pipeline",
    "PaperExport": "bibr.export",
    "Settings": "bibr.config",
    "GlobalSettings": "bibr.config",
    "BibrError": "bibr.exceptions",
    "ProcessingError": "bibr.exceptions",
    "InputValidationError": "bibr.exceptions",
    "InputFileNotFoundError": "bibr.exceptions",
    "InvalidOptionError": "bibr.exceptions",
    "ConfigurationError": "bibr.exceptions",
    "UpstreamServiceError": "bibr.exceptions",
}


def __getattr__(name: str) -> Any:
    if name == "__version__":
        from importlib.metadata import PackageNotFoundError, version

        try:
            ver = version("bibr")
        except PackageNotFoundError:
            ver = "0.0.0-dev"
        globals()["__version__"] = ver
        return ver
    if name in _LAZY:
        from importlib import import_module

        value = getattr(import_module(_LAZY[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    # The public names only: not the helpers this module imports (Any, version, ...).
    return sorted(__all__)
