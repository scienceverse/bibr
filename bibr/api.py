"""One-call library API: ``bibr.chew()`` / ``bibr.achew()`` → :class:`Result`.

.. code-block:: python

    import bibr

    result = bibr.chew("paper.pdf")
    result.title             # from the metadata block
    result.references        # list of dicts (alias for the schema's "bib")
    result.references.df     # the same rows as a pandas DataFrame
    result.data              # the raw v13.0 export dict
    result.save("out.json")

Inside an already-running event loop (Jupyter, async apps) use the async
twin: ``result = await bibr.achew("paper.pdf")``.

Single paths return a :class:`Result`. Directories and lists of paths run as
a batch on one pipeline (reusing resources according to the active memory
mode). The :class:`BatchResults` list holds one outcome per paper. Iterate
over ``results.by_input`` for every input path, including PDFs paired with
JATS XML files.

For repeated calls over time (notebooks, queue workers), :class:`Chewer`
reuses a pipeline session across calls (model residency follows the configured
memory mode)::

    with bibr.Chewer() as chewer:
        r1 = chewer.chew("a.pdf")
        r2 = chewer.chew("b.pdf")
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict, TypeVar, Unpack, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    import pandas as pd

    from bibr.config import GlobalSettings
    from bibr.evidence import ContentBlock, CropResult, LocateResult
    from bibr.exceptions import ModelOverrideError
    from bibr.export import PaperExport
    from bibr.pipeline.progress import ProgressTracker
    from bibr.pipeline.state import FileState

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

__all__ = [
    "BatchResults",
    "ChewFailure",
    "ChewOptions",
    "Chewer",
    "Records",
    "Result",
    "achew",
    "achew_file",
    "achew_many",
    "chew",
    "chew_file",
    "chew_many",
]

# Table-shaped top-level keys of the v13.x export schema (always emitted as
# lists in v13; empty lists resolve as empty Records).
_TABLE_KEYS = (
    "author",
    "affiliation",
    "funding",
    "text",
    "section",
    "url",
    "bib",
    "bib_author",
    "xref",
    "figure",
    "table",
    "footnote",
    "supplement",
    "subject",
    "contributor",
    "review",
    "review_text",
    "equation",
    "stat",
    "metadata_match",
    "affiliation_match",
    "funding_match",
    "bib_match",
)

# Column names a Records repr lists before it counts the rest.
_REPR_COLUMNS = 8

# Optional metadata keys that may be absent in older exports (none are omitted in v13.0).
_OPTIONAL_METADATA_KEYS: frozenset[str] = frozenset()

# Friendly attribute → schema key.
_ALIASES = {
    "references": "bib",
    "bib_authors": "bib_author",
    "authors": "author",
    "affiliations": "affiliation",
    "sections": "section",
    "footnotes": "footnote",
    "supplements": "supplement",
    "subjects": "subject",
    "contributors": "contributor",
    "reviews": "review",
    "review_texts": "review_text",
    "figures": "figure",
    "tables": "table",
    "urls": "url",
    "equations": "equation",
    "stats": "stat",
}

# chew()/achew() option → LocalPipeline constructor argument. Identity
# mappings are accepted too, so both ``ocr=`` and ``ocr_backend=`` work.
_OPTION_TO_PIPELINE_ARG = {
    "ocr": "ocr_backend",
    "llm": "llm_backend",
    "memory": "memory_mode",
    "ocr_backend": "ocr_backend",
    "llm_backend": "llm_backend",
    "memory_mode": "memory_mode",
    "ocr_url": "ocr_url",
    "ocr_model": "ocr_model",
    "ocr_profile": "ocr_profile",
    "device": "device",
    "crossref": "crossref",
    "equations": "equations",
    "no_llm": "no_llm",
    "mode": "mode",
    "figure_images": "figure_images",
    "include_regions": "include_regions",
    "include_region_meta": "include_region_meta",
    "include_diagnostics": "include_diagnostics",
    "start_page": "start_page",
    "end_page": "end_page",
}


class ChewOptions(TypedDict, total=False):
    """Typed keyword options shared by the one-call and warm-pipeline APIs."""

    ocr: str | bool
    llm: str | bool
    memory: str
    ocr_backend: str | bool
    llm_backend: str | bool
    memory_mode: str
    ocr_url: str | None
    ocr_model: str | None
    ocr_profile: Literal["paddle", "glm"] | None
    device: str | None
    crossref: bool | None
    equations: bool
    no_llm: bool
    mode: Literal["standard", "xl", "auto"] | None
    figure_images: bool | None
    include_regions: bool
    include_region_meta: bool
    include_diagnostics: bool
    start_page: int | None
    end_page: int | None
    pages: str
    ref_seg: Literal["geom", "region", "llm", "crf"] | None
    ref_seg_strategy: Literal["geom", "region", "llm", "crf"] | None
    consolidate: bool | Literal["off", "fill", "replace"] | None


class Records(list):
    """The rows of one export table: a list of dicts with a ``.df`` pandas view.

    Index and iterate it like any list (``records[0]["title"]``,
    ``list(records)``). Its ``repr()`` is a one-line summary, the row count and
    the column names, so a notebook cell ending in ``result.references`` does not
    print every row; Jupyter shows the rows as a table instead.
    """

    @property
    def df(self) -> pd.DataFrame:
        """The rows as a pandas DataFrame: one row per dict, one column per key."""
        import pandas as pd

        return pd.DataFrame(list(self))

    def _columns(self) -> list[str]:
        columns: dict[str, None] = {}
        for row in self:
            if isinstance(row, Mapping):
                columns.update(dict.fromkeys(str(key) for key in row))
        return list(columns)

    def __repr__(self) -> str:
        n = len(self)
        rows = f"{n} row" if n == 1 else f"{n} rows"
        columns = self._columns()
        if not columns:
            return f"<bibr.Records: {rows}>"
        shown = ", ".join(columns[:_REPR_COLUMNS])
        if len(columns) > _REPR_COLUMNS:
            shown += f", … (+{len(columns) - _REPR_COLUMNS})"
        return f"<bibr.Records: {rows} × {len(columns)} columns: {shown}>"

    def _repr_html_(self) -> str | None:
        """Jupyter's table view of the rows (pandas' HTML)."""
        try:
            html = getattr(self.df, "_repr_html_")()  # noqa: B009 — not in the pandas stubs
        except ImportError:
            return None
        return None if html is None else str(html)


class ChewFailure:
    """A failed paper in a batch. For a JATS and PDF pair, ``path`` names the XML.

    ``[r for r in results if r.ok]`` filters a batch down to successes.
    ``outage`` is True when a service or model the pipeline needs was down,
    unreachable or could not start: the failure most likely says nothing
    about the file, which may well succeed on a later run.
    """

    ok = False

    def __init__(
        self,
        path: str | Path,
        error: str,
        error_code: str | None = None,
        failed_stage: str | None = None,
        outage: bool = False,
    ):
        self.path = Path(path)
        self.error = error
        self.error_code = error_code
        self.failed_stage = failed_stage
        self.outage = outage

    def __repr__(self) -> str:
        stage = f" at {self.failed_stage}" if self.failed_stage else ""
        return f"<bibr.ChewFailure {self.path.name!r}{stage}: {self.error}>"


class Result:
    """View over a bibr v13 export dict (intended for read-only use).

    Table keys (``bib``, ``author``, ``text``, ...) and their friendly
    aliases (``references``, ``authors``, ``sections``) come back as
    :class:`Records`; ``metadata`` fields (``title``, ``doi``, ...) and
    ``source`` fields (``file_name``, ``sha256``, ``input_format``) resolve
    as attributes, as do the remaining top-level keys (``paper_id``,
    ``extraction``, ...). The underlying dict stays available as :attr:`data`;
    copy it before mutating so :attr:`model` does not become stale.

    A dict is validated with the lenient
    :data:`~bibr.export.PaperExportReader`, so an export written by
    any 13.x bibr loads, including one from a newer 13.x release that adds
    fields or bumps the minor ``schema_version``. Unknown keys are kept:
    :attr:`data` is the dict exactly as given, unknown top-level, ``metadata``
    and ``source`` keys resolve as attributes like known ones, and
    :attr:`model` carries them as pydantic extras (``model_extra``). A
    different major ``schema_version`` (``12.x``, ``14.x``) raises
    :class:`pydantic.ValidationError`, as does a known field of the wrong type.
    """

    def __init__(self, data: dict[str, Any] | PaperExport):
        from bibr.export import PaperExport, PaperExportReader

        if isinstance(data, PaperExport):
            self._model = data
            self._data = data.model_dump(by_alias=True, exclude_unset=True)
        else:
            self._model = PaperExportReader.model_validate(data)
            self._data = data

    @property
    def model(self) -> PaperExport:
        """Validated v13 export model for statically typed consumers.

        Built from a dict, it is a :data:`~bibr.export.PaperExportReader`
        instance: a :class:`~bibr.export.PaperExport` subclass whose nested
        models keep unknown keys in ``model_extra``.
        """
        return self._model

    @property
    def data(self) -> dict[str, Any]:
        """The raw v13.0 export dict."""
        return self._data

    @property
    def ok(self) -> bool:
        """True — a successful extraction (its batch twin is ``ChewFailure``)."""
        return True

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
        data = self.__dict__["_data"]
        key = _ALIASES.get(name, name)
        if key in _TABLE_KEYS:
            return Records(data.get(key) or [])
        if key in data:
            return data[key]
        # ``source`` is searched alongside ``metadata`` so ``result.sha256``
        # resolves like ``result.title``, though v11 split file identity out of
        # the old ``info``.
        for container in ("metadata", "source"):
            block = data.get(container) or {}
            if key in block:
                return block[key]
        if key in _OPTIONAL_METADATA_KEYS:
            return None
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __dir__(self) -> list[str]:
        metadata = self._data.get("metadata") or {}
        source = self._data.get("source") or {}
        return sorted(
            set(super().__dir__())
            | set(_TABLE_KEYS)
            | set(_ALIASES)
            | _OPTIONAL_METADATA_KEYS
            | set(self._data)
            | set(metadata)
            | set(source)
        )

    def __repr__(self) -> str:
        metadata = self._data.get("metadata") or {}
        title = metadata.get("title") or "untitled"
        if len(title) > 60:
            title = title[:57] + "..."
        n_refs = len(self._data.get("bib") or [])
        n_sections = len(self._data.get("section") or [])
        return (
            f"<bibr.Result {self._data.get('paper_id')!r}: {title!r} — "
            f"{n_refs} refs, {n_sections} sections>"
        )

    @classmethod
    def from_tables(cls, tables_dir: str | Path, paper_id: str) -> Result:
        """Load one paper from a flat or partitioned Parquet tables directory.

        Exact round-trip reconstruction covers all supported v13.0 schema
        fields; keep the original JSON export if you need to preserve unknown
        fields added by a newer 13.x minor version.
        """
        from bibr.export.tables import read_paper_from_tables

        return cls(read_paper_from_tables(tables_dir, paper_id))

    @classmethod
    def load(
        cls,
        path: str | Path,
        paper_id: str | None = None,
        *,
        verify: bool = True,
    ) -> Result:
        """Load one paper from a ``.bibr`` archive (single or multi-paper) or a ``.json`` file."""
        target = Path(path)
        if target.suffix.lower() == ".bibr" or target.is_dir():
            from bibr.export.archive import read_archive

            return cls(read_archive(target, paper_id=paper_id, verify=verify))
        from bibr.export.archive import is_bibr_archive, read_archive

        if is_bibr_archive(target):
            return cls(read_archive(target, paper_id=paper_id, verify=verify))
        if paper_id is not None:
            raise ValueError("paper_id is only valid when loading from a .bibr archive")
        return cls(json.loads(target.read_text(encoding="utf-8")))

    def save(
        self,
        path: str | Path,
        *,
        compact: bool = False,
        profile: Literal["full", "core"] = "full",
        compression_level: int = 19,
        drop_table_html: bool = False,
    ) -> Path:
        """Write the export to *path* (``.bibr`` archive when suffixed ``.bibr``, else JSON)."""
        target = Path(path)
        if target.suffix.lower() == ".bibr":
            from bibr.export.archive import write_archive

            write_archive(
                [self._data],
                target,
                profile=profile,
                compression_level=compression_level,
                drop_table_html=drop_table_html,
                validate=False,
            )
            return target
        if compact:
            from bibr.utils.json_fast import dumps_bytes

            target.write_bytes(dumps_bytes(self._data))
        else:
            target.write_text(
                json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return target

    def consolidate(self, mode: Literal["fill", "replace"] = "fill") -> Result:
        """Return a new Result with ``bib_match`` data merged into ``bib``.

        ``mode="fill"`` only fills empty fields; ``mode="replace"`` also
        overwrites disagreeing ones, but only from a match carrying the
        reference's printed DOI. The original Result keeps the PDF-verbatim
        data untouched.
        """
        import copy

        from bibr.enrich.consolidate import consolidate_bibs

        data = copy.deepcopy(self._data)
        consolidate_bibs(data, mode=mode)
        return Result(data)

    def to_csl_json(
        self, *, prefer: Literal["printed", "record"] = "printed", check_note: bool = True
    ) -> list[dict[str, Any]]:
        """The references as CSL-JSON items, for Zotero, Mendeley or Pandoc.

        By default (``prefer="printed"``), values are read from the export's
        stored ``bib`` fields: on an unconsolidated export those are the
        printed values and absent fields stay empty, while after
        :meth:`consolidate` (or ``consolidate=True``) registry-filled fields
        stored in ``bib`` are emitted too — keep an unconsolidated export when
        strictly printed values are required. ``prefer="record"`` (opt-in) takes
        a matched record's values over the stored ones and fills gaps from it,
        noting which values came from the record. ``check_note=True`` adds both
        discrepancy check notes (when a reference clearly disagrees with its
        matched record; one small difference gets no note) and
        ``prefer="record"`` record-source notes; ``check_note=False`` omits
        both. bibr does not independently check for retractions, though it can
        report notices present on a matched record. See
        :mod:`bibr.export.citations`; ``bibr.write_references()`` writes a file.
        """
        from bibr.export.citations import to_csl_json

        return to_csl_json(self._data, prefer=prefer, check_note=check_note)

    def to_bibtex(
        self, *, prefer: Literal["printed", "record"] = "printed", check_note: bool = True
    ) -> str:
        """The references as BibTeX text; options as for :meth:`to_csl_json`."""
        from bibr.export.citations import to_bibtex

        return to_bibtex(self._data, prefer=prefer, check_note=check_note)

    def to_ris(
        self, *, prefer: Literal["printed", "record"] = "printed", check_note: bool = True
    ) -> str:
        """The references as RIS text (CRLF line endings); options as for
        :meth:`to_csl_json`."""
        from bibr.export.citations import to_ris

        return to_ris(self._data, prefer=prefer, check_note=check_note)

    def locate_quote(
        self,
        quote: str,
        *,
        include_reviews: bool = False,
        max_matches: int = 20,
        min_piece_alnum: int = 12,
    ) -> LocateResult:
        """Locate *quote* deterministically inside this paper export."""
        from bibr.evidence.locate import locate_quote

        return locate_quote(
            self._data,
            quote,
            include_reviews=include_reviews,
            max_matches=max_matches,
            min_piece_alnum=min_piece_alnum,
        )

    def render_crop(
        self,
        pdf: str | Path | bytes,
        *,
        table_id: int | None = None,
        figure_id: int | None = None,
        text_id: int | None = None,
        page: int | None = None,
        dpi: int = 200,
        margin_pt: float = 12.0,
        include_page_overview: bool = True,
        overview_dpi: int = 120,
    ) -> CropResult:
        """Render visual PDF crop(s) and framed page overview(s) for one object."""
        from bibr.evidence.crop import render_crop

        return render_crop(
            pdf,
            self._data,
            table_id=table_id,
            figure_id=figure_id,
            text_id=text_id,
            page=page,
            dpi=dpi,
            margin_pt=margin_pt,
            include_page_overview=include_page_overview,
            overview_dpi=overview_dpi,
        )

    def content_blocks(
        self,
        *,
        include: Sequence[str] | None = None,
        include_checks: bool = True,
        include_reviews: bool = False,
    ) -> list[ContentBlock]:
        """Return ordered, anchored content blocks for LLM or audit workflows."""
        from bibr.evidence.view import content_blocks

        return content_blocks(
            self._data,
            include=include,
            include_checks=include_checks,
            include_reviews=include_reviews,
        )

    def render_view(
        self,
        *,
        include: Sequence[str] | None = None,
        include_checks: bool = True,
        include_reviews: bool = False,
    ) -> str:
        """Render a compact, ID-anchored text view of this paper export."""
        from bibr.evidence.view import render_view

        return render_view(
            self._data,
            include=include,
            include_checks=include_checks,
            include_reviews=include_reviews,
        )


class BatchResults(list[Result | ChewFailure]):
    """A list of outcomes in primary-file order, with a snapshot of every input.

    A paired PDF shares the outcome of its JATS XML file. The paper appears
    once in the list, so the list can go straight to :func:`bibr.write_tables`.
    """

    _by_input: tuple[tuple[Path, Result | ChewFailure], ...] = ()

    @classmethod
    def _from_states(
        cls, inputs: Sequence[Path], states: Sequence[FileState], *, library_wording: bool
    ) -> BatchResults:
        batch = cls(_batch_outcome(fs, library_wording=library_wording) for fs in states)
        if len(inputs) == len(batch):
            # Also covers the CLI, which already paired its inputs.
            batch._by_input = tuple(zip(inputs, batch, strict=True))
            return batch

        # A companion can precede its XML. Only companions are unique by
        # path. Consume the other outcomes in order to keep repeated inputs.
        paired = {
            fs.companion_pdf_path: result
            for fs, result in zip(states, batch, strict=True)
            if fs.companion_pdf_path is not None
        }
        primary = iter(batch)
        batch._by_input = tuple(
            (path, paired[path] if path in paired else next(primary)) for path in inputs
        )
        return batch

    @property
    def by_input(self) -> tuple[tuple[Path, Result | ChewFailure], ...]:
        """Original (path, outcome) pairs in input order, including duplicates.

        For a directory, the input order is its sorted supported files.
        Editing the results list leaves this snapshot unchanged.
        """
        return self._by_input


def _pipeline_kwargs(options: Mapping[str, Any]) -> dict[str, Any]:
    """Translate friendly chew() options into LocalPipeline kwargs."""
    # Both name the same range, and whichever came later used to win silently
    # (an unset index too, so pages="2-3", start_page=None read every page).
    if "pages" in options:
        if any(options.get(name) is not None for name in ("start_page", "end_page")):
            raise TypeError("pass pages or start_page/end_page, not both")
        options = {k: v for k, v in options.items() if k not in ("start_page", "end_page")}
    kwargs: dict[str, Any] = {}
    for name, value in options.items():
        if name == "pages":
            from bibr.utils.pages import parse_pages

            kwargs["start_page"], kwargs["end_page"] = parse_pages(str(value))
            continue
        if name in ("ref_seg", "ref_seg_strategy"):
            # Mirrors CLI --ref-seg; rides RunConfig like refs= (never mutates
            # the process-global Settings). None defers to REF_SEG_STRATEGY.
            if value is None:
                continue
            if value not in ("geom", "region", "llm", "crf"):
                raise _invalid_option(
                    f"ref_seg must be 'geom', 'region', 'llm', or 'crf', got {value!r}"
                )
            kwargs["ref_seg_strategy"] = value
            continue
        if name == "consolidate":
            # True → "fill"; False → "off" (forces off even when the
            # CROSSREF_CONSOLIDATE env setting enables it); None → defer.
            if value is True:
                value = "fill"
            elif value is False:
                value = "off"
            elif value is None:
                continue
            if value not in ("off", "fill", "replace"):
                raise _invalid_option(
                    f"consolidate must be a bool, 'fill' or 'replace', got {value!r}"
                )
            kwargs["consolidate"] = value
            continue
        if name == "mode":
            # "standard" (default) makes no LLM call and needs no key, "xl" uses the
            # configured LLM and OCR backend, "auto" runs xl when an LLM is configured
            # and standard otherwise. Legacy "lite"/"fast" → "standard", "full" → "xl".
            from bibr.run_mode import normalize_mode

            norm = normalize_mode(value) if isinstance(value, str) else value
            if norm not in (None, "standard", "xl", "auto"):
                raise _invalid_option(f"mode must be 'standard', 'xl' or 'auto', got {value!r}")
            if norm is not None:
                kwargs["mode"] = norm
            continue
        arg = _OPTION_TO_PIPELINE_ARG.get(name)
        if arg is None:
            valid = ", ".join(
                sorted(
                    {*_OPTION_TO_PIPELINE_ARG, "pages", "refs", "ref_seg", "batch_size"}
                    | {"consolidate"}
                )
            )
            raise TypeError(f"unknown chew() option {name!r}; valid options: {valid}")
        if arg in {"ocr_backend", "llm_backend"}:
            if arg in kwargs:
                raise TypeError(f"pass {arg.removesuffix('_backend')} or {arg}, not both")
            if value is not None and not isinstance(value, (str, bool)):
                raise _invalid_option(f"{name} must be a bool or backend name, got {value!r}")
        if arg == "ocr_backend" and isinstance(value, str):
            # A misspelt backend used to fail only when the OCR stage started,
            # after the layout models had loaded, with a logged traceback.
            from bibr.ocr.registry import check_backend_request

            check_backend_request(value, option=name)
        kwargs[arg] = value
    return kwargs


def _invalid_option(message: str) -> Exception:
    from bibr.exceptions import InvalidOptionError

    return InvalidOptionError(message)


def _collect_batch(path: Any) -> list[Path] | None:
    """Return the file list for batch inputs, or None for single-file input.

    Lists/tuples pass through in order. A directory yields its sorted
    supported files (non-recursive), matching the CLI; an unsupported-only
    directory is a loud error rather than a silent [].
    """
    if isinstance(path, (list, tuple)):
        return [Path(p) for p in path]
    p = Path(path)
    if not p.is_dir():
        return None
    from bibr.input.jats_bundle import filter_declared_supplements
    from bibr.input.supported_files import (
        SUPPORTED_EXTENSIONS,
        SupportedFileType,
        file_extension_of,
    )

    files = [
        child
        for child in sorted(p.iterdir())
        if child.is_file() and file_extension_of(child) in SUPPORTED_EXTENSIONS
    ]
    files = filter_declared_supplements(files)
    if not files:
        formats = "/".join(file_type.value for file_type in SupportedFileType)
        raise ValueError(f"no supported files ({formats}) in directory: {p}")
    return files


# ``error_code`` of a file the pipeline crashed on (raised instead of recording
# a per-file failure) — the code ``bibr batch`` records too.
_CRASH_ERROR_CODE = "chunk_error"


def _crash(fs: Any, exc: BaseException) -> None:
    # Classified now rather than kept as ``original_error``: the exception's
    # traceback holds the crashed call's frames, and with them its pages.
    from bibr.utils.transient import is_service_outage

    fs.set_error(
        f"{type(exc).__name__}: {exc}", code=_CRASH_ERROR_CODE, outage=is_service_outage(exc)
    )


def _override_failure(chunk: list[Any]) -> ModelOverrideError | None:
    """A model override failure a file of *chunk* recorded (the pipeline raises it itself)."""
    from bibr.utils.model_overrides import pending_override_failure

    failure = pending_override_failure([], chunk)
    if failure is not None:
        for fs in chunk:
            fs.free_all()
    return failure


def _settled(fs: Any) -> bool:
    return bool(fs.error) or fs.result_json is not None


async def _release_heap_after_chunk(pipeline: Any) -> None:
    # Collect cyclic garbage from the chunk *before* handing freed pages back
    # to the OS (PIPELINE_HEAP_TRIM, see bibr.utils.heap). A single-file chew
    # never comes through here: Pipeline.process_file trims, without collecting.
    import gc

    from bibr.utils.heap import trim_after_chunk

    gc.collect()
    await trim_after_chunk(getattr(pipeline, "settings", None))


def _prepare_inputs(
    path: str | Path | list[str | Path] | tuple[str | Path, ...],
    paper_id: str | None,
    pdf: str | Path | None,
) -> str | Path | list[Path]:
    """Capture a single snapshot of the input paths before loading models."""
    batch = _collect_batch(path)
    if batch is None:
        return cast(str | Path, path)
    if paper_id is not None:
        raise TypeError("paper_id only applies to single-file calls")
    if pdf is not None:
        raise TypeError("pdf only applies to single-file JATS XML calls")
    return batch


def _validate_single(single: str | Path, pdf: str | Path | None) -> Path | None:
    """Check a single input and return its optional companion PDF."""
    from bibr.exceptions import InputFileNotFoundError

    if not Path(single).exists():
        raise InputFileNotFoundError(single)
    if pdf is None:
        return None
    from bibr.input.supported_files import file_extension_of, is_jats_extension

    if not (is_jats_extension(single) or file_extension_of(single) == ".zip"):
        raise ValueError(
            f"pdf companion can only be paired with a JATS .xml/.nxml/.jats input, "
            f"got {Path(single).name!r}"
        )
    pdf_path = Path(pdf)
    if not pdf_path.exists():
        raise InputFileNotFoundError(pdf_path)
    if pdf_path.is_dir():
        raise IsADirectoryError(f"pdf companion must be a file, got directory: {pdf_path}")
    return pdf_path


def _library_wording(message: str, error_code: str | None) -> str:
    """A scanned-PDF refusal with the library's option names in place of CLI flags."""
    if error_code != "scan_needs_ocr":
        return message
    from bibr.ocr.registry import SCAN_NEEDS_OCR_ROUTES, SCAN_NEEDS_OCR_ROUTES_LIBRARY

    return message.replace(SCAN_NEEDS_OCR_ROUTES, SCAN_NEEDS_OCR_ROUTES_LIBRARY)


def _batch_outcome(fs: FileState, *, library_wording: bool) -> Result | ChewFailure:
    """Convert one settled primary file, including an exhausted retry."""
    from bibr.utils.transient import is_service_outage

    message = fs.error
    if not message:
        if fs.result_json is not None:
            return Result(fs.result_json)
        message = "pipeline completed without an export result"
        fs.set_error(message, code=_CRASH_ERROR_CODE)
    return ChewFailure(
        path=fs.path,
        error=_library_wording(message, fs.error_code) if library_wording else message,
        error_code=fs.error_code,
        failed_stage=fs.failed_stage,
        outage=fs.error_outage or is_service_outage(fs.original_error),
    )


async def _process_batch(
    pipeline: Any,
    files: list[Path],
    batch_size: int | None,
    progress: ProgressTracker | None = None,
    *,
    library_wording: bool = True,
    pair_pdf: bool = True,
    companion_pdfs: Mapping[Path, Path] | None = None,
) -> BatchResults:
    """Run *files* in chunks and return one outcome per primary file.

    Stem collisions get ``bibr batch``'s ``<stem>-<sha8>`` ids, so the
    results can be joined (and passed to :func:`bibr.write_tables`). A chunk
    that crashes does not take its neighbours with it: every file it left
    unfinished runs again on its own, and only a file that crashes the
    pipeline by itself fails, with ``error_code="chunk_error"``. A model
    override that does not load or keeps raising
    (:class:`~bibr.exceptions.ModelOverrideError`, raised or recorded on a file)
    is the run's failure, not a file's: it is raised, and no file gets a result.
    """
    from bibr.batch.manifest import assign_paper_ids
    from bibr.fusion.pairing import pair_companion_pdfs
    from bibr.local.pipeline import _auto_batch_size
    from bibr.pipeline.state import FileState
    from bibr.utils.heap import limit_arenas_for_batch
    from bibr.utils.model_overrides import find_model_override_error

    # PIPELINE_MALLOC_ARENAS; a no-op when `bibr batch` already applied it.
    limit_arenas_for_batch(getattr(pipeline, "settings", None))
    if not batch_size or batch_size < 1:
        batch_size = _auto_batch_size(getattr(pipeline, "memory_mode", "balanced"))
    inputs = files
    if companion_pdfs is not None:
        companion_map = dict(companion_pdfs)
    elif pair_pdf:
        files, companion_map = pair_companion_pdfs(files, auto_pair=True)
    else:
        companion_map = {}
    states = [
        FileState(
            path=item.path,
            paper_id=item.paper_id if item.disambiguated else None,
            companion_pdf_path=companion_map.get(item.path),
        )
        for item in assign_paper_ids(files)
    ]
    for start in range(0, len(states), batch_size):
        chunk = states[start : start + batch_size]
        try:
            await pipeline.process_chunk(chunk, progress=progress)
        except Exception as exc:  # noqa: BLE001 — a crashed chunk is per-file failures
            if (override := find_model_override_error(exc)) is not None:
                # A model setting names a model that does not load, or keeps raising:
                # the run's fault, so no file of it gets a verdict, and running the
                # files again one by one would only fail them for the same reason
                # (bibr.utils.model_overrides).
                for fs in chunk:
                    fs.free_all()
                raise override from override.__cause__
            logger.warning("chunk of %d file(s) crashed", len(chunk), exc_info=True)
            if len(chunk) == 1 and not _settled(chunk[0]):
                _crash(chunk[0], exc)  # it crashed on its own already
        else:
            if (override := _override_failure(chunk)) is not None:
                raise override
            await _release_heap_after_chunk(pipeline)
            continue
        # Out of the except block, so the crash's traceback, and the frames
        # holding the chunk's pages, are released before its files run again;
        # a file that runs again starts over, so its pages go too.
        for fs in chunk:
            fs.free_all()
        for offset, fs in enumerate(chunk):
            if _settled(fs):
                continue
            alone = FileState(
                path=fs.path,
                paper_id=fs.paper_id,
                companion_pdf_path=fs.companion_pdf_path,
            )
            states[start + offset] = alone
            try:
                await pipeline.process_chunk([alone], progress=progress)
            except Exception as solo_exc:  # noqa: BLE001
                if (override := find_model_override_error(solo_exc)) is not None:
                    alone.free_all()
                    raise override from override.__cause__
                _crash(alone, solo_exc)
                alone.free_all()
            else:
                if (override := _override_failure([alone])) is not None:
                    raise override
        await _release_heap_after_chunk(pipeline)
    return BatchResults._from_states(inputs, states, library_wording=library_wording)


async def _chew_on(
    pipeline: Any,
    path: str | Path | list[Path],
    *,
    paper_id: str | None = None,
    pdf: Path | None = None,
    pair_pdf: bool = True,
    batch_size: int | None = None,
    progress: ProgressTracker | None = None,
    library_wording: bool = True,
) -> Result | BatchResults:
    """Process the single file or batch resolved by :func:`_prepare_inputs`.

    ``library_wording`` puts the library's option names (``ocr="..."``) in place
    of the command-line flags in a scanned PDF's refusal; ``bibr batch`` turns it off.
    """
    if not isinstance(path, list):
        from bibr.exceptions import ProcessingError

        try:
            call_kwargs: dict[str, Any] = {"paper_id": paper_id, "progress": progress}
            if pdf is not None:
                call_kwargs["companion_pdf"] = pdf
            data = await pipeline.process_file(path, **call_kwargs)
        except ProcessingError as exc:
            if library_wording and exc.args:
                exc.args = (_library_wording(str(exc.args[0]), exc.error_code), *exc.args[1:])
            raise
        return Result(data)
    if not path:
        return BatchResults()
    return await _process_batch(
        pipeline,
        path,
        batch_size,
        progress,
        library_wording=library_wording,
        pair_pdf=pair_pdf,
    )


def _llm_only_options(pipeline_kwargs: Mapping[str, Any]) -> list[str]:
    """The options given that only make sense with an LLM, as the caller spelled them."""
    given: list[str] = []
    if pipeline_kwargs.get("llm_backend"):
        given.append(f"llm={pipeline_kwargs['llm_backend']!r}")
    if pipeline_kwargs.get("ref_parse_strategy") in ("llm", "llm-chunked", "ref-llm"):
        given.append(f"refs={pipeline_kwargs['ref_parse_strategy']!r}")
    if pipeline_kwargs.get("ref_seg_strategy") == "llm":
        given.append("ref_seg='llm'")
    return given


def _prepare_pipeline(settings: GlobalSettings | None, kwargs: dict[str, Any]) -> None:
    """Freeze both routes before replacing the original preset with its LLM policy."""
    from bibr.config import snapshot_settings
    from bibr.run_mode import resolve_ocr_request
    from bibr.utils.hf_cache import hide_token_advice

    hide_token_advice()
    mode = _preflight_llm(settings, kwargs)
    if mode == kwargs.get("mode"):
        # The original preset reaches LocalPipeline unchanged. It can
        # resolve the PDF reader itself, including any explicit override.
        return
    effective = settings if settings is not None else snapshot_settings()
    kwargs["ocr_backend"], _ = resolve_ocr_request(
        effective,
        explicit=kwargs.get("mode"),
        ocr=kwargs.get("ocr_backend"),
        llm_requested=kwargs.get("llm_backend") is not None or bool(_llm_only_options(kwargs)),
        url=kwargs.get("ocr_url"),
        model=kwargs.get("ocr_model"),
        profile=kwargs.get("ocr_profile"),
        no_llm=bool(kwargs.get("no_llm")),
    )
    kwargs["mode"] = mode


def _preflight_llm(settings: GlobalSettings | None, pipeline_kwargs: Mapping[str, Any]) -> str:
    """Resolve the run mode and fail before any model loads when its LLM cannot run.

    Returns the mode the pipeline is built with: ``mode=`` (else ``PIPELINE_MODE``,
    which defaults to ``standard``). A standard run calls no LLM, so it checks
    nothing. An XL run mirrors ``bibr chew --xl``: a missing cloud credential, or
    a managed local backend with no launcher or unsupported hardware, used to
    surface only on the first LLM call — after the caller had already paid for
    layout and OCR. Raises the provider's ``ValueError`` for credentials (with
    the way out) and :class:`~bibr.exceptions.ConfigurationError` for a local
    backend. ``mode='standard'`` together with ``llm=`` or ``refs='llm'`` raises
    ``ValueError``: they would make the call standard mode never makes.
    """
    from bibr.config import snapshot_settings
    from bibr.run_mode import resolve_run_mode

    effective = settings if settings is not None else snapshot_settings()
    no_llm = bool(pipeline_kwargs.get("no_llm"))
    mode = resolve_run_mode(
        effective,
        explicit=pipeline_kwargs.get("mode"),
        llm_backend=pipeline_kwargs.get("llm_backend"),
        llm_flags=_llm_only_options(pipeline_kwargs),
        no_llm=no_llm,
        standard_label="mode='standard'",
    )
    if no_llm or mode == "standard":
        return mode
    from bibr.local.pipeline import LOCAL_LLM_BACKENDS, resolve_llm_backend

    requested = pipeline_kwargs.get("llm_backend")
    backend = resolve_llm_backend(
        requested if isinstance(requested, str) else effective.llm.backend, settings=effective
    )
    if backend == "cloud":
        from bibr.clients.llm import preflight_credentials

        try:
            preflight_credentials(settings)
        except ValueError as exc:
            raise ValueError(
                f"{exc} To run on the local models without an LLM, pass mode='standard' "
                "(no_llm=True keeps the document structure only)."
            ) from exc
    elif backend in LOCAL_LLM_BACKENDS:
        from bibr.local.cli.run_config import _preflight_local_backend

        problem = _preflight_local_backend(backend)
        if problem:
            from bibr.exceptions import ConfigurationError

            raise ConfigurationError(problem)
    from bibr.clients.ref_llm import preflight_key

    preflight_key(effective, pipeline_kwargs.get("ref_parse_strategy"))
    return mode


def _refs_kwargs(refs: str | bool | None) -> dict[str, Any]:
    """Translate the ``refs`` option into per-run pipeline kwargs.

    ``refs`` selects the parse strategy ("ner" = local NER parser, "llm" =
    full-precision LLM parsing, "llm-chunked" = chunk-tolerant LLM parse over
    region-aligned chunks, "ref-llm" = dedicated fine-tuned reference endpoint,
    "off" / ``False`` = skip reference extraction
    entirely); segmentation keeps its configured default. Carried on the
    pipeline's ``RunConfig`` — never mutates the process-global ``Settings``,
    so concurrent Chewers with different ``refs`` can't clobber each other.
    """
    if refs is None:
        return {}
    if refs is False:
        refs = "off"
    if refs not in ("ner", "llm", "llm-chunked", "ref-llm", "off"):
        raise _invalid_option(
            f"refs must be 'ner', 'llm', 'llm-chunked', 'ref-llm', or 'off', got {refs!r}"
        )
    return {"ref_parse_strategy": refs}


async def achew(
    path: str | Path | list[str | Path] | tuple[str | Path, ...],
    *,
    paper_id: str | None = None,
    pdf: str | Path | None = None,
    pair_pdf: bool = True,
    refs: str | bool | None = None,
    batch_size: int | None = None,
    settings: GlobalSettings | None = None,
    **options: Unpack[ChewOptions],
) -> Result | BatchResults:
    """Async :func:`chew` — for Jupyter and other running-loop contexts."""
    inputs = _prepare_inputs(path, paper_id, pdf)
    if isinstance(inputs, list) and not inputs:
        return BatchResults()
    kwargs = {**_pipeline_kwargs(options), **_refs_kwargs(refs)}
    companion = None if isinstance(inputs, list) else _validate_single(inputs, pdf)

    from bibr.local.pipeline import LocalPipeline

    _prepare_pipeline(settings, kwargs)
    pipeline = LocalPipeline(settings=settings, **kwargs)
    try:
        return await _chew_on(
            pipeline,
            inputs,
            paper_id=paper_id,
            pdf=companion,
            pair_pdf=pair_pdf,
            batch_size=batch_size,
        )
    finally:
        await pipeline.aclose()


def _private_runner() -> asyncio.Runner:
    # A loop factory keeps the Runner from installing its loop as the thread's
    # current loop, and from unsetting the caller's when it closes.
    return asyncio.Runner(loop_factory=asyncio.new_event_loop)


class Chewer:
    """Reusable pipeline session across multiple :meth:`chew` calls.

    Model residency between calls follows the configured memory mode
    (``keep_all`` keeps models resident; ``balanced`` and ``aggressive`` may
    unload heavy stages to bound RAM/VRAM).

    .. code-block:: python

        with bibr.Chewer() as chewer:
            r1 = chewer.chew("a.pdf")
            r2 = chewer.chew("b.pdf")

    Takes the same options as :func:`chew`, except per-call ``paper_id``,
    ``pdf``, ``pair_pdf`` and ``batch_size``, which move to :meth:`chew`. The pipeline
    is built lazily on the first call and released on :meth:`close` / context
    exit. Inside a running event loop (Jupyter, async apps) use the async form:
    ``async with bibr.Chewer() as chewer: await chewer.achew(...)``.
    Use one mode per instance — sync calls drive a private event loop that
    async calls don't share.
    """

    def __init__(
        self,
        *,
        refs: str | bool | None = None,
        settings: GlobalSettings | None = None,
        **options: Unpack[ChewOptions],
    ) -> None:
        # Validate eagerly, fail fast.
        from bibr.config import snapshot_settings

        self._settings = snapshot_settings(settings)
        self._kwargs = {
            **_pipeline_kwargs(options),
            **_refs_kwargs(refs),
            "settings": self._settings,
        }
        _prepare_pipeline(self._settings, self._kwargs)
        self._pipeline: Any = None
        self._runner: asyncio.Runner | None = None
        self._loop_lock = threading.Lock()
        self._closed = False
        # ``bibr batch`` sets False: its failures are read on the command line.
        self._library_wording = True

    def _ensure_pipeline(self) -> Any:
        if self._closed:
            raise RuntimeError("this Chewer is closed — create a new one")
        if self._pipeline is None:
            from bibr.local.pipeline import LocalPipeline

            self._pipeline = LocalPipeline(**self._kwargs)
        return self._pipeline

    async def achew(
        self,
        path: str | Path | list[str | Path] | tuple[str | Path, ...],
        *,
        paper_id: str | None = None,
        pdf: str | Path | None = None,
        pair_pdf: bool = True,
        batch_size: int | None = None,
        progress: ProgressTracker | None = None,
    ) -> Result | BatchResults:
        """Async :meth:`chew` — same warm pipeline, running-loop friendly.

        ``progress`` takes any :class:`bibr.pipeline.progress.ProgressTracker`
        (e.g. ``RichProgress``) to observe stage transitions and per-region
        OCR progress; default is silent.
        """
        inputs = _prepare_inputs(path, paper_id, pdf)
        companion = None if isinstance(inputs, list) else _validate_single(inputs, pdf)
        pipeline = self._ensure_pipeline()
        return await _chew_on(
            pipeline,
            inputs,
            paper_id=paper_id,
            pdf=companion,
            pair_pdf=pair_pdf,
            batch_size=batch_size,
            progress=progress,
            library_wording=self._library_wording,
        )

    async def _achew_batch_with_companions(
        self,
        paths: list[Path],
        *,
        batch_size: int | None = None,
        progress: ProgressTracker | None = None,
        companion_pdfs: Mapping[Path, Path] | None = None,
    ) -> BatchResults:
        """Internal hook for ``bibr batch`` carrying pre-paired JATS+PDF companions."""
        pipeline = self._ensure_pipeline()
        return await _process_batch(
            pipeline,
            paths,
            batch_size,
            progress,
            library_wording=self._library_wording,
            pair_pdf=False,
            companion_pdfs=companion_pdfs,
        )

    async def achew_file(
        self,
        path: str | Path,
        *,
        paper_id: str | None = None,
        pdf: str | Path | None = None,
        progress: ProgressTracker | None = None,
    ) -> Result:
        """Process exactly one file and return one typed result."""
        _require_file_path(path, api_name="Chewer.achew_file")
        result = await self.achew(path, paper_id=paper_id, pdf=pdf, progress=progress)
        if not isinstance(result, Result):
            raise RuntimeError("single-file processing returned a batch result")
        return result

    async def achew_many(
        self,
        paths: Sequence[str | Path],
        *,
        pair_pdf: bool = True,
        batch_size: int | None = None,
    ) -> BatchResults:
        """Process a sequence as in :func:`chew_many`, reusing the warm pipeline."""
        result = await self.achew(list(paths), pair_pdf=pair_pdf, batch_size=batch_size)
        if isinstance(result, Result):
            raise RuntimeError("batch processing returned a single-file result")
        return result

    def chew(
        self,
        path: str | Path | list[str | Path] | tuple[str | Path, ...],
        *,
        paper_id: str | None = None,
        pdf: str | Path | None = None,
        pair_pdf: bool = True,
        batch_size: int | None = None,
        progress: ProgressTracker | None = None,
    ) -> Result | BatchResults:
        """Process paper(s) on the warm pipeline; semantics match :func:`chew`."""
        return self._run_sync(
            lambda: self.achew(
                path,
                paper_id=paper_id,
                pdf=pdf,
                pair_pdf=pair_pdf,
                batch_size=batch_size,
                progress=progress,
            )
        )

    def _run_sync(self, make: Callable[[], Coroutine[Any, Any, _T]]) -> _T:
        """Run ``make()`` on the session's private loop (what :meth:`chew` does).

        ``make`` is called only once the loop is ready, so a refused call leaves
        no coroutine unawaited. ``bibr batch`` drives its overlapped chunks
        through here (:mod:`bibr.batch.runner`).
        """
        if self._closed:
            raise RuntimeError("this Chewer is closed — create a new one")
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "Chewer.chew() cannot run inside an active event loop "
                "(e.g. Jupyter) — use 'await chewer.achew(...)' instead."
            )
        # The loop runs in one thread at a time. Without the lock a second
        # thread's Runner.run schedules its chew on the loop the first thread
        # is running, then raises: the file is processed anyway, alongside the
        # other, and its result thrown away.
        with self._loop_lock:
            if self._closed:
                raise RuntimeError("this Chewer is closed — create a new one")
            if self._runner is None:
                # One loop for the session's lifetime, so loop-bound resources
                # (HTTP clients etc.) stay valid across calls. A Runner, not a bare
                # loop: Ctrl-C cancels the call's task and waits for it to unwind,
                # where run_until_complete left it pending, to resume inside the
                # teardown that close() runs on the same loop.
                self._runner = _private_runner()
            return self._runner.run(make())

    def chew_file(
        self,
        path: str | Path,
        *,
        paper_id: str | None = None,
        pdf: str | Path | None = None,
    ) -> Result:
        """Synchronous :meth:`achew_file`."""
        _require_file_path(path, api_name="Chewer.chew_file")
        result = self.chew(path, paper_id=paper_id, pdf=pdf)
        if not isinstance(result, Result):
            raise RuntimeError("single-file processing returned a batch result")
        return result

    def chew_many(
        self,
        paths: Sequence[str | Path],
        *,
        pair_pdf: bool = True,
        batch_size: int | None = None,
    ) -> BatchResults:
        """Synchronous :meth:`achew_many`."""
        result = self.chew(list(paths), pair_pdf=pair_pdf, batch_size=batch_size)
        if isinstance(result, Result):
            raise RuntimeError("batch processing returned a single-file result")
        return result

    async def aclose(self) -> None:
        """Release the pipeline (models, clients). Idempotent."""
        if self._closed:
            return
        self._closed = True
        if self._pipeline is not None:
            pipeline, self._pipeline = self._pipeline, None
            await pipeline.aclose()

    def close(self) -> None:
        """Sync :meth:`aclose`; also closes the private event loop. Idempotent."""
        if self._closed:
            return
        if self._pipeline is None and self._runner is None:
            self._closed = True
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            # Before touching any state, so 'await chewer.aclose()' still works.
            raise RuntimeError(
                "Chewer.close() cannot run inside an active event loop "
                "(e.g. Jupyter) — use 'await chewer.aclose()' instead."
            )
        # Waits for a chew running in another thread instead of closing the
        # pipeline under it.
        with self._loop_lock:
            if self._closed:
                return
            runner, self._runner = self._runner or _private_runner(), None
            try:
                runner.run(self.aclose())
            finally:
                runner.close()  # cancels and drains anything still pending

    def __enter__(self) -> Chewer:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    async def __aenter__(self) -> Chewer:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def __repr__(self) -> str:
        state = "closed" if self._closed else ("warm" if self._pipeline else "cold")
        return f"<bibr.Chewer {state}>"


def chew(
    path: str | Path | list[str | Path] | tuple[str | Path, ...],
    *,
    paper_id: str | None = None,
    pdf: str | Path | None = None,
    pair_pdf: bool = True,
    refs: str | bool | None = None,
    batch_size: int | None = None,
    settings: GlobalSettings | None = None,
    **options: Unpack[ChewOptions],
) -> Result | BatchResults:
    """Process paper(s); a single path returns a :class:`Result`.

    Directories and lists of paths run on one pipeline and return
    :class:`BatchResults`. By default (``pair_pdf=True``), a JATS XML file
    and its same-stem sibling PDF count as one paper in the XML's position.
    Use ``results.by_input`` for (path, outcome) pairs in original input
    order, or ``pair_pdf=False`` to process every path independently.
    For a single JATS XML file, ``pdf=`` supplies a companion PDF explicitly.

    Options mirror the ``bibr chew`` CLI flags / ``LocalPipeline`` arguments:
    ``ocr`` (True for configured OCR or paddle, False or ``"text-layer"`` for
    the embedded text, or a backend name), ``ocr_profile``, ``llm`` (True for
    the configured backend, False for local extraction, or a backend name),
    ``memory`` (mode), ``refs``
    (``"llm"``/``"ner"``/``"llm-chunked"``/``"ref-llm"``, or ``"off"``/``False`` to skip
    reference extraction entirely), ``ref_seg`` (segmentation strategy:
    ``"geom"``/``"region"``/``"llm"``/``"crf"``), ``no_llm`` (structure only),
    ``mode`` (``"standard"``: local metadata extraction with no LLM call — the
    default; unlike ``bibr chew --standard``, which resets a saved OCR backend
    to text-layer, ``mode="standard"`` keeps an explicitly saved OCR backend
    unless you also pass ``ocr=False``; both interfaces honor saved
    ``CROSSREF_ENRICH=true`` unless you pass ``--no-crossref`` /
    ``crossref=False``; ``"xl"``: also enables the configured LLM and OCR
    backend; ``"auto"``: ``"xl"`` when an LLM is configured, else
    ``"standard"``; omitted follows ``PIPELINE_MODE``), ``device``,
    ``crossref`` (tri-state: ``True`` runs Crossref/resolver reference
    enrichment for this call, ``False`` skips it, ``None``/omitted follows
    the ``CROSSREF_ENRICH`` setting, which is off by default),
    ``equations``, ``pages`` (1-based, e.g. ``"1-5"``), ``figure_images``,
    ``include_regions``, ``include_region_meta``, ``ocr_url``, ``ocr_model``,
    ``paper_id`` (single-file only), ``batch_size`` (files per chunk, batch only),
    ``consolidate`` (``True``/``"fill"``/``"replace"`` — merge Crossref
    enrichment into bib rows before export; ``False`` forces it off even
    when the ``CROSSREF_CONSOLIDATE`` setting enables it).

    A single path that does not exist raises
    :class:`~bibr.exceptions.InputFileNotFoundError` (also a ``FileNotFoundError``);
    a file bibr cannot process raises :class:`~bibr.exceptions.ProcessingError`
    or :class:`~bibr.exceptions.InputValidationError`, each with an
    ``error_code``. In a batch the same failures become :class:`ChewFailure` slots.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise RuntimeError(
            "bibr.chew() cannot run inside an active event loop "
            "(e.g. Jupyter) — use 'await bibr.achew(...)' instead."
        )
    return asyncio.run(
        achew(
            path,
            paper_id=paper_id,
            pdf=pdf,
            pair_pdf=pair_pdf,
            refs=refs,
            batch_size=batch_size,
            settings=settings,
            **options,
        )
    )


def _require_file_path(path: str | Path, *, api_name: str) -> None:
    candidate = Path(path)
    if candidate.is_dir():
        raise IsADirectoryError(f"{api_name} requires a file, got directory: {candidate}")


async def achew_file(
    path: str | Path,
    *,
    paper_id: str | None = None,
    pdf: str | Path | None = None,
    refs: str | bool | None = None,
    settings: GlobalSettings | None = None,
    **options: Unpack[ChewOptions],
) -> Result:
    """Process exactly one file asynchronously."""
    _require_file_path(path, api_name="achew_file")
    result = await achew(path, paper_id=paper_id, pdf=pdf, refs=refs, settings=settings, **options)
    if not isinstance(result, Result):
        raise RuntimeError("single-file processing returned a batch result")
    return result


def chew_file(
    path: str | Path,
    *,
    paper_id: str | None = None,
    pdf: str | Path | None = None,
    refs: str | bool | None = None,
    settings: GlobalSettings | None = None,
    **options: Unpack[ChewOptions],
) -> Result:
    """Process exactly one file synchronously."""
    _require_file_path(path, api_name="chew_file")
    result = chew(path, paper_id=paper_id, pdf=pdf, refs=refs, settings=settings, **options)
    if not isinstance(result, Result):
        raise RuntimeError("single-file processing returned a batch result")
    return result


async def achew_many(
    paths: Sequence[str | Path],
    *,
    pair_pdf: bool = True,
    refs: str | bool | None = None,
    batch_size: int | None = None,
    settings: GlobalSettings | None = None,
    **options: Unpack[ChewOptions],
) -> BatchResults:
    """Async :func:`chew_many` with the same pairing and input mapping."""
    result = await achew(
        list(paths),
        pair_pdf=pair_pdf,
        refs=refs,
        batch_size=batch_size,
        settings=settings,
        **options,
    )
    if isinstance(result, Result):
        raise RuntimeError("batch processing returned a single-file result")
    return result


def chew_many(
    paths: Sequence[str | Path],
    *,
    pair_pdf: bool = True,
    refs: str | bool | None = None,
    batch_size: int | None = None,
    settings: GlobalSettings | None = None,
    **options: Unpack[ChewOptions],
) -> BatchResults:
    """Process a sequence and return one outcome per paper in primary-file order.

    Iterate over ``results.by_input`` for one (path, outcome) pair per input.
    By default a paired PDF shares its XML's outcome. Pass ``pair_pdf=False``
    to process every input independently.
    """
    result = chew(
        list(paths),
        pair_pdf=pair_pdf,
        refs=refs,
        batch_size=batch_size,
        settings=settings,
        **options,
    )
    if isinstance(result, Result):
        raise RuntimeError("batch processing returned a single-file result")
    return result
