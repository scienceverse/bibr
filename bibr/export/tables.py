"""Corpus tables: bibr exports as one Parquet file per table.

The JSON export is one paper per file. For a corpus, :func:`write_tables`
turns any number of exports into one Parquet file per table, each row
prefixed with ``paper_id``, so a table covers the whole corpus and joins on
``(paper_id, <table>_id)``:

- ``paper.parquet``: one row per paper — ``paper_id``, ``schema_version``,
  the ``source`` fields, the ``metadata`` fields, and ``producer`` /
  ``producer_version`` / ``completed_at`` from ``extraction``;
- one file per record table (``author``, ``affiliation``, ``funding``,
  ``text``, ``section``, ``url``, ``bib``, ``xref``, ``figure``, ``table``,
  ``footnote``, ``supplement``, ``subject``, ``contributor``, ``review``,
  ``review_text``, ``eq`` and the ``*_match`` tables), with the export's
  columns;
- ``extraction_*`` files for the tidy processing lists (page sizes, float
  parts, text regions, section classification, xref tiers, consolidation,
  validation issues, warnings).

Column types come from the export models, not from the data, so every file
has the same schema however many papers it holds, and a table with no rows
is still written with its columns. List and nested fields stay Arrow lists
and structs; free-form objects are JSON strings. Readers: ``pandas`` /
``polars`` / ``duckdb`` in Python, ``arrow::read_parquet()`` in R.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import UnionType
from typing import TYPE_CHECKING, Annotated, Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel

from bibr.export import models as m
from bibr.export.schema_artifact import SCHEMA_MAJOR

if TYPE_CHECKING:
    import pyarrow as pa

logger = logging.getLogger(__name__)

PAPER_TABLE = "paper"

# name -> (path of the row list inside the export, row model)
TABLES: dict[str, tuple[tuple[str, ...], type[BaseModel]]] = {
    "author": (("author",), m.AuthorExport),
    "affiliation": (("affiliation",), m.AffiliationExport),
    "funding": (("funding",), m.FundingExport),
    "text": (("text",), m.TextExport),
    "section": (("section",), m.SectionExport),
    "url": (("url",), m.UrlExport),
    "bib": (("bib",), m.BibExport),
    "xref": (("xref",), m.XrefExport),
    "figure": (("figure",), m.FigureExport),
    "table": (("table",), m.TableExport),
    "footnote": (("footnote",), m.FootnoteExport),
    "supplement": (("supplement",), m.SupplementExport),
    "subject": (("subject",), m.SubjectExport),
    "contributor": (("contributor",), m.ContributorExport),
    "review": (("review",), m.ReviewExport),
    "review_text": (("review_text",), m.ReviewTextExport),
    "eq": (("eq",), m.EqExport),
    "metadata_match": (("metadata_match",), m.MetadataMatchExport),
    "affiliation_match": (("affiliation_match",), m.AffiliationMatchExport),
    "funding_match": (("funding_match",), m.FundingMatchExport),
    "bib_match": (("bib_match",), m.BibMatchExport),
    "extraction_pages": (("extraction", "pages"), m.PageExport),
    "extraction_float_parts": (("extraction", "float_parts"), m.FloatPartExport),
    "extraction_text_regions": (("extraction", "text_regions"), m.TextRegionExport),
    "extraction_section_classification": (
        ("extraction", "diagnostics", "section_classification"),
        m.SectionClassificationExport,
    ),
    "extraction_xref_tier": (("extraction", "diagnostics", "xref_tier"), m.XrefTierExport),
    "extraction_consolidation": (
        ("extraction", "diagnostics", "consolidation"),
        m.ConsolidationExport,
    ),
    "extraction_validation_issues": (
        ("extraction", "validation", "issues"),
        m.ValidationIssueExport,
    ),
    "extraction_warnings": (("extraction", "warnings"), m.WarningExport),
}

# The ``paper`` table: (column, path inside the export, annotation).
_PAPER_COLUMNS: list[tuple[str, tuple[str, ...], Any]] = [
    ("paper_id", ("paper_id",), str),
    ("schema_version", ("schema_version",), str),
    *(
        (name, ("source", name), info.annotation)
        for name, info in m.SourceExport.model_fields.items()
    ),
    *(
        (name, ("metadata", name), info.annotation)
        for name, info in m.MetadataExport.model_fields.items()
    ),
    ("producer", ("extraction", "producer", "name"), str),
    ("producer_version", ("extraction", "producer", "version"), str),
    ("completed_at", ("extraction", "completed_at"), str),
]

# Papers buffered per Parquet row group.
_PAPERS_PER_ROW_GROUP = 200

Converter = Callable[[Any], Any]


def _column(annotation: Any) -> tuple[pa.DataType, Converter]:
    """Arrow type of a model field and the converter of its JSON value."""
    import pyarrow as pa

    origin = get_origin(annotation)
    if origin is Annotated:  # a constrained type (1-based id, 4-item box)
        return _column(get_args(annotation)[0])
    if origin in (Union, UnionType):
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return _column(args[0])
        return pa.string(), _json
    if origin is Literal:
        return pa.string(), _as_str
    if origin is list:
        (item,) = get_args(annotation) or (Any,)
        item_type, convert = _column(item)
        return pa.list_(item_type), lambda v: None if v is None else [convert(x) for x in v]
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        fields = [
            (name, _column(info.annotation)) for name, info in annotation.model_fields.items()
        ]
        struct = pa.struct([pa.field(name, dtype) for name, (dtype, _) in fields])

        def convert_model(value: Any) -> Any:
            if not isinstance(value, Mapping):
                return None
            return {name: conv(value.get(name)) for name, (_, conv) in fields}

        return struct, convert_model
    scalar = {str: pa.string(), int: pa.int64(), float: pa.float64(), bool: pa.bool_()}
    if annotation in scalar:
        return scalar[annotation], _identity if annotation is not float else _as_float
    return pa.string(), _json


def _identity(value: Any) -> Any:
    return value


def _as_str(value: Any) -> Any:
    return None if value is None else str(value)


def _as_float(value: Any) -> Any:
    return None if value is None else float(value)


def _json(value: Any) -> Any:
    return None if value is None else json.dumps(value, ensure_ascii=False, sort_keys=True)


def _dig(payload: Mapping[str, Any], path: tuple[str, ...]) -> Any:
    value: Any = payload
    for key in path:
        if not isinstance(value, Mapping):
            return None
        value = value.get(key)
    return value


@dataclass
class _Table:
    name: str
    path: Path
    columns: list[tuple[str, Converter]]
    schema: pa.Schema
    col_names: list[str] = field(default_factory=list)
    col_data: dict[str, list[Any]] = field(default_factory=dict)
    writer: Any = None
    n_rows: int = 0

    def __post_init__(self) -> None:
        self.col_names = list(self.schema.names)
        self.col_data = {col: [] for col in self.col_names}

    def flush(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        if self.writer is None:
            self.writer = pq.ParquetWriter(self.path, self.schema)
        batch_len = len(self.col_data[self.col_names[0]]) if self.col_names else 0
        if batch_len:
            self.writer.write_table(pa.Table.from_pydict(self.col_data, schema=self.schema))
            self.n_rows += batch_len
            for col in self.col_names:
                self.col_data[col] = []

    def close(self) -> None:
        self.flush()
        self.writer.close()


def _row_table(name: str, model: type[BaseModel], out_dir: Path) -> _Table:
    import pyarrow as pa

    fields = [
        (field_name, _column(info.annotation)) for field_name, info in model.model_fields.items()
    ]
    schema = pa.schema(
        [pa.field("paper_id", pa.string(), nullable=False)]
        + [pa.field(field_name, dtype) for field_name, (dtype, _) in fields]
    )
    return _Table(
        name=name,
        path=out_dir / f"{name}.parquet",
        columns=[(field_name, conv) for field_name, (_, conv) in fields],
        schema=schema,
    )


def _paper_table(out_dir: Path) -> _Table:
    import pyarrow as pa

    columns = [(name, _column(annotation)) for name, _, annotation in _PAPER_COLUMNS]
    schema = pa.schema(
        [pa.field(name, dtype, nullable=name != "paper_id") for name, (dtype, _) in columns]
    )
    return _Table(
        name=PAPER_TABLE,
        path=out_dir / f"{PAPER_TABLE}.parquet",
        columns=[(name, conv) for name, (_, conv) in columns],
        schema=schema,
    )


@dataclass(frozen=True)
class TablesReport:
    """What :func:`write_tables` wrote."""

    out_dir: Path
    files: dict[str, Path]
    rows: dict[str, int]
    papers: int
    skipped: tuple[tuple[str, str], ...] = ()  # (source, reason)


@dataclass(frozen=True)
class ExportFile:
    """An export JSON file its caller has parsed already: *path* names it in
    the report and in errors, as a path source would, without a second read."""

    path: Path
    data: Mapping[str, Any]


class NoExportsError(ValueError):
    """None of the sources was a bibr export, so nothing was written.

    Raised by :func:`write_tables` and :func:`~bibr.export.citations.write_references`
    when called with ``require_exports=True`` (as ``bibr tables`` and
    ``bibr references`` do). ``skipped`` lists each source with the reason.
    """

    def __init__(self, skipped: tuple[tuple[str, str], ...]):
        self.skipped = skipped
        super().__init__(
            f"none of the {len(skipped)} inputs is a bibr export" if skipped else "no inputs"
        )


def _not_an_export(payload: Any) -> str | None:
    """Why JSON read from a file is not an export these tables read, or None.

    A directory of exports holds other JSON too (``bibr chew``'s receipts,
    ``bibr batch``'s ``run_info.json``) and may hold exports an older bibr
    wrote: each is skipped rather than failing the whole corpus.
    """
    if not isinstance(payload, Mapping) or "schema_version" not in payload:
        return "not a bibr export (no root schema_version)"
    version = payload["schema_version"]
    if not isinstance(version, str) or version.split(".")[0] != SCHEMA_MAJOR:
        return f"not a bibr {SCHEMA_MAJOR}.x export (schema_version {version!r})"
    if not isinstance(payload.get("paper_id"), str) or not payload["paper_id"]:
        return "not a bibr export (no paper_id)"
    return None


def _payloads(sources: Iterable[Any]) -> Iterator[tuple[str, Mapping[str, Any] | None, str | None]]:
    """``(label, payload, skip_reason)`` for each source: a dict, a
    :class:`bibr.Result`, an :class:`ExportFile`, or a path to an export JSON
    file."""
    for source in sources:
        if isinstance(source, ExportFile):
            reason = _not_an_export(source.data)
            yield str(source.path), None if reason else source.data, reason
            continue
        if isinstance(source, Mapping):
            yield "<dict>", source, None
            continue
        if getattr(source, "ok", True) is False:  # a ChewFailure slot of a batch
            yield str(getattr(source, "path", "<failure>")), None, "failed extraction"
            continue
        data = getattr(source, "data", None)
        if isinstance(data, Mapping):
            # Name the input file: two results sharing a paper_id share it as
            # a label too, and the duplicate error must say which files clash.
            origin = data.get("source")
            file_name = origin.get("file_name") if isinstance(origin, Mapping) else None
            label = str(getattr(source, "paper_id", "<result>"))
            yield f"{label} ({file_name})" if file_name else label, data, None
            continue
        path = Path(source)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            yield str(path), None, f"not readable as JSON: {exc}"
            continue
        reason = _not_an_export(payload)
        yield str(path), None if reason else payload, reason


def _flush_tables(tables: list[_Table], labels: list[str]) -> None:
    """Flush every table, naming the table and its buffered papers on failure.

    *labels* are the sources buffered since the last flush — the papers an
    Arrow type error at flush time can come from.
    """
    for table in tables:
        try:
            table.flush()
        except Exception as exc:  # noqa: BLE001 — re-raised naming table and papers
            papers = ", ".join(labels[:5])
            if len(labels) > 5:
                papers += f", … ({len(labels)} papers)"
            raise ValueError(f"table {table.name} (papers {papers}): {exc}") from exc


def write_tables(
    sources: Iterable[Any], out_dir: str | Path, *, require_exports: bool = False
) -> TablesReport:
    """Write the exports in *sources* as one Parquet file per table in *out_dir*.

    *sources* are export dicts, :class:`bibr.Result` objects, or paths to
    export JSON files (or :class:`ExportFile`, a path with its parsed data);
    files that are not bibr exports of this major version (no ``paper_id``,
    another root ``schema_version``), and the :class:`bibr.ChewFailure` slots
    of a batch, are skipped and listed in the report. Every export is
    validated with the lenient 12.x reader, and rows are converted from that
    validated model, so a dict or result from another major version raises
    :class:`pydantic.ValidationError`.
    A ``paper_id`` seen twice raises :class:`ValueError`: it is the key that
    joins the tables. The files are written to a temporary directory and
    moved into *out_dir* only when every source was read, replacing earlier
    table files; a failure leaves *out_dir* as it was (one this call created
    is removed again). With ``require_exports=True``, sources that hold no
    export at all raise :class:`NoExportsError` instead of writing empty tables.
    """
    try:
        import pyarrow  # noqa: F401
    except ImportError as exc:  # pragma: no cover - pyarrow is a core dependency
        raise ImportError("Parquet tables need pyarrow: pip install pyarrow") from exc
    from bibr.export.models import PaperExportReader

    out = Path(out_dir)
    created = not out.exists()
    out.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".bibr-tables-", dir=out))
    paper = _paper_table(staging)
    tables = [paper] + [_row_table(name, model, staging) for name, (_, model) in TABLES.items()]
    paths = {name: path for name, (path, _) in TABLES.items()}
    seen: dict[str, str] = {}
    skipped: list[tuple[str, str]] = []
    papers = 0
    pending: list[str] = []
    completed = False
    try:
        for label, payload, reason in _payloads(sources):
            if payload is None:
                skipped.append((label, reason or "skipped"))
                continue
            data = PaperExportReader.model_validate(payload).model_dump(mode="json")
            paper_id = str(data["paper_id"])
            if paper_id in seen:
                raise ValueError(
                    f"paper_id {paper_id!r} appears in both {seen[paper_id]} and {label}; "
                    "paper_id joins the tables, so it must be unique across the corpus"
                )
            seen[paper_id] = label
            try:
                paper_cols = paper.col_data
                for (name, conv), (_, path, _) in zip(paper.columns, _PAPER_COLUMNS, strict=True):
                    paper_cols[name].append(conv(_dig(data, path)))
                for table in tables[1:]:
                    rows_in = _dig(data, paths[table.name])
                    if not rows_in:
                        continue
                    t_cols = table.col_data
                    pid_col = t_cols["paper_id"]
                    t_fields = table.columns
                    for row in rows_in:
                        if isinstance(row, Mapping):
                            pid_col.append(paper_id)
                            for name, conv in t_fields:
                                t_cols[name].append(conv(row.get(name)))
            except Exception as exc:  # noqa: BLE001 — re-raised naming the paper
                raise ValueError(f"{label} (paper_id {paper_id}): {exc}") from exc
            papers += 1
            # An in-memory dict has no file name; its paper_id says which paper it was.
            pending.append(f"{label} (paper_id {paper_id})" if label == "<dict>" else label)
            if papers % _PAPERS_PER_ROW_GROUP == 0:
                _flush_tables(tables, pending)
                pending = []
        if require_exports and not papers:
            raise NoExportsError(tuple(skipped))
        try:
            for table in tables:
                table.close()
        except Exception as exc:  # noqa: BLE001 — re-raised naming table and papers
            names = ", ".join(pending[:5])
            if len(pending) > 5:
                names += f", … ({len(pending)} papers)"
            raise ValueError(f"table {table.name} (papers {names}): {exc}") from exc
        files = {}
        for table in tables:
            files[table.name] = out / table.path.name
            os.replace(table.path, files[table.name])
        completed = True
    finally:
        if not completed:
            for table in tables:
                if table.writer is not None:
                    try:
                        table.writer.close()
                    except Exception:  # noqa: BLE001 - the original error is the one to raise
                        logger.debug("closing %s failed", table.path, exc_info=True)
        shutil.rmtree(staging, ignore_errors=True)
        if not completed and created:
            try:
                out.rmdir()  # only when nothing else was put there meanwhile
            except OSError:
                pass
    return TablesReport(
        out_dir=out,
        files=files,
        rows={table.name: table.n_rows for table in tables},
        papers=papers,
        skipped=tuple(skipped),
    )
