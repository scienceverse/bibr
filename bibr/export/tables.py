"""Corpus tables: lossless Zstd-compressed Parquet tables for bibr v13.0 exports.

Every paper export decomposes into one Parquet table per entity, each row keyed
by ``paper_id`` so the whole corpus joins cleanly on ``(paper_id, <table>_id)``:

- ``paper``: one row per paper — ``paper_id``, ``schema_version``, all
  ``source`` and ``metadata`` fields, flat ``extraction`` scalars (producer,
  converter, engines, settings, timings total, enrichment summary, diagnostics
  scalars, validation summary), plus ``extraction_extra_json`` for lossless
  reconstruction of nested/opt-in extraction blocks (usage, model provenance,
  stage timings, opt-in receipts, regions, trace).
- One table per content record array (``author``, ``affiliation``, ``funding``,
  ``text``, ``section``, ``url``, ``bib``, ``bib_author``, ``xref``, ``figure``,
  ``figure_image`` for raw binary image bytes without base64 bloat, ``table``,
  ``footnote``, ``supplement``, ``subject``, ``contributor``, ``review``,
  ``review_text``, ``equation``, ``stat``, and the ``*_match`` tables).
- Tidy ``extraction_*`` tables for structured extraction lists (pages, float
  parts, text regions, section classification, xref tiers, consolidation,
  verification, field states, validation issues, warnings).

Two write layouts are supported:

- **Flat** (:func:`write_tables`): one ``<table>.parquet`` file per table,
  staged and replaced individually.
- **Partitioned streaming** (:class:`StreamingTablesWriter`): chunk-sharded
  ``<table>/part-00001.parquet``, ``<table>/part-00002.parquet``, … written
  incrementally with O(1) append cost and resumable shard numbering (default
  for ``bibr batch``).

Both layouts are readable by DuckDB, Polars, PyArrow Dataset and R
``arrow::open_dataset()``. Raw scans of partitioned tables include history.
:func:`read_paper_from_tables` and :func:`iter_papers_from_tables` reconstruct
each paper using only the latest committed paper part and its matching children.
"""

from __future__ import annotations

import base64
import datetime as _dt
import json
import logging
import os
import re
import shutil
import tempfile
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import UnionType
from typing import TYPE_CHECKING, Annotated, Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel, Field

from bibr.export import models as m
from bibr.export.schema_artifact import SCHEMA_MAJOR
from bibr.utils.json_fast import dumps_bytes

if TYPE_CHECKING:
    import pyarrow as pa

logger = logging.getLogger(__name__)

PAPER_TABLE = "paper"
DEFAULT_COMPRESSION = "zstd"
DEFAULT_COMPRESSION_LEVEL = 3

# Flush individual tables once they buffer this many rows (sized for fast scans
# and high Zstd compression ratio without blowing RAM on large text/xref tables).
_ROWS_PER_ROW_GROUP = 65_536

_DATA_URI_RE = re.compile(r"^data:([^;]+);base64,(.+)$", re.DOTALL)
_PART_FILE_RE = re.compile(r"^part-(\d+)\.parquet$")


class FigureImageRow(BaseModel):
    """Binary figure image extracted from ``figure[].image`` data URIs.

    Stored in ``figure_image.parquet`` as raw bytes (avoiding base64's +33%
    overhead and keeping ``figure.parquet`` lightweight for metadata queries).
    """

    figure_id: m.Id = Field(description="figure[].figure_id.")
    media_type: str = Field(description="MIME media type, e.g. 'image/jpeg'.")
    image_bytes: bytes = Field(description="Raw decoded image bytes.")


class ExtractionFieldRow(BaseModel):
    """One row of ``extraction.fields`` flattened to tidy relational form."""

    field: str = Field(description="Tracked field name, e.g. 'title', 'bib'.")
    state: m.FieldStateLiteral = Field(description="Extraction outcome state.")
    source: str | None = Field(default=None, description="Producing step or source.")
    issues: list[str] = Field(default_factory=list, description="Explaining issue codes.")
    rule: str | None = Field(default=None, description="Field decision rule, if any.")


# name -> (path of the row list inside the export, row model)
# ``figure_image`` and ``extraction_fields`` use custom extractors (empty path).
TABLES: dict[str, tuple[tuple[str, ...], type[BaseModel]]] = {
    "author": (("author",), m.AuthorExport),
    "affiliation": (("affiliation",), m.AffiliationExport),
    "funding": (("funding",), m.FundingExport),
    "text": (("text",), m.TextExport),
    "section": (("section",), m.SectionExport),
    "url": (("url",), m.UrlExport),
    "bib": (("bib",), m.BibExport),
    "bib_author": (("bib_author",), m.BibAuthorExport),
    "xref": (("xref",), m.XrefExport),
    "figure": (("figure",), m.FigureExport),
    "figure_image": ((), FigureImageRow),
    "table": (("table",), m.TableExport),
    "footnote": (("footnote",), m.FootnoteExport),
    "supplement": (("supplement",), m.SupplementExport),
    "subject": (("subject",), m.SubjectExport),
    "contributor": (("contributor",), m.ContributorExport),
    "review": (("review",), m.ReviewExport),
    "review_text": (("review_text",), m.ReviewTextExport),
    "equation": (("equation",), m.EquationExport),
    "stat": (("stat",), m.StatExport),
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
    "extraction_verification": (
        ("extraction", "diagnostics", "verification"),
        m.VerificationExport,
    ),
    "extraction_fields": ((), ExtractionFieldRow),
    "extraction_validation_issues": (
        ("extraction", "validation", "issues"),
        m.ValidationIssueExport,
    ),
    "extraction_warnings": (("extraction", "warnings"), m.WarningExport),
}

# Content root array tables (in v13, always emitted as lists).
_CONTENT_ARRAY_TABLES: tuple[str, ...] = (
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
    ("producer_build_sha", ("extraction", "producer", "build_sha"), str | None),
    ("completed_at", ("extraction", "completed_at"), _dt.datetime | None),
    ("converter", ("extraction", "converter", "name"), str | None),
    ("converter_version", ("extraction", "converter", "version"), str | None),
    ("converter_build_sha", ("extraction", "converter", "build_sha"), str | None),
    ("ocr_backend", ("extraction", "ocr", "backend"), str | None),
    ("ocr_model", ("extraction", "ocr", "model"), str | None),
    ("ocr_profile", ("extraction", "ocr", "profile"), str | None),
    ("llm_provider", ("extraction", "llm", "provider"), str | None),
    ("llm_model", ("extraction", "llm", "model"), str | None),
    ("llm_backend", ("extraction", "llm", "backend"), str | None),
    ("ref_seg", ("extraction", "settings", "ref_seg"), str | None),
    ("ref_parse", ("extraction", "settings", "ref_parse"), str | None),
    ("crossref_enrich", ("extraction", "settings", "crossref_enrich"), bool | None),
    ("consolidate", ("extraction", "settings", "consolidate"), str | None),
    (
        "native_text_header_footer",
        ("extraction", "settings", "native_text_header_footer"),
        bool | None,
    ),
    (
        "native_text_formula_number",
        ("extraction", "settings", "native_text_formula_number"),
        bool | None,
    ),
    ("mode", ("extraction", "settings", "mode"), str | None),
    ("total_seconds", ("extraction", "timings", "total_seconds"), float | None),
    ("enrichment_complete", ("extraction", "enrichment", "complete"), bool | None),
    ("refs_enriched", ("extraction", "enrichment", "refs_enriched"), int | None),
    ("refs_total", ("extraction", "enrichment", "refs_total"), int | None),
    ("text_quality", ("extraction", "diagnostics", "text_quality"), float | None),
    ("references_complete", ("extraction", "diagnostics", "references_complete"), bool | None),
    ("ref_seg_fallback_used", ("extraction", "diagnostics", "ref_seg_fallback_used"), bool | None),
    (
        "paper_type_confidence",
        ("extraction", "diagnostics", "paper_classification", "paper_type_confidence"),
        float | None,
    ),
    (
        "oecd_confidence",
        ("extraction", "diagnostics", "paper_classification", "oecd_confidence"),
        float | None,
    ),
    ("validation_errors", ("extraction", "validation", "errors"), int | None),
    ("validation_warnings", ("extraction", "validation", "warnings"), int | None),
    ("validation_blocking", ("extraction", "validation", "blocking"), int | None),
    ("validation_promotable", ("extraction", "validation", "promotable"), bool | None),
    ("extraction_extra_json", (), str | None),
]

# Diagnostics keys stored in ``extraction_extra_json`` rather than dedicated columns/tables.
_EXTRA_DIAGNOSTICS_KEYS = (
    "citation_linking",
    "caption_assignment",
    "reference_yield",
    "reference_review",
    "self_citation",
)
# Top-level ``extraction`` keys stored in ``extraction_extra_json``.
_EXTRA_EXTRACTION_KEYS = (
    "usage",
    "identity",
    "qualification",
    "regions",
    "trace",
)
# Known top-level ``extraction`` keys represented across columns/tables/extra.
_KNOWN_EXTRACTION_KEYS = frozenset(
    {
        "producer",
        "converter",
        "completed_at",
        "ocr",
        "llm",
        "settings",
        "timings",
        "enrichment",
        "diagnostics",
        "fields",
        "validation",
        "warnings",
        "pages",
        "float_parts",
        "text_regions",
        *_EXTRA_EXTRACTION_KEYS,
    }
)
_KNOWN_DIAGNOSTICS_KEYS = frozenset(
    {
        "text_quality",
        "references_complete",
        "ref_seg_fallback_used",
        "section_classification",
        "paper_classification",
        "xref_tier",
        "consolidation",
        "verification",
        *_EXTRA_DIAGNOSTICS_KEYS,
    }
)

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
    if annotation is _dt.datetime:
        return pa.timestamp("us", tz="UTC"), _as_timestamp
    if annotation is bytes:
        return pa.binary(), _as_bytes
    scalar = {str: pa.string(), int: pa.int32(), float: pa.float64(), bool: pa.bool_()}
    if annotation in scalar:
        return scalar[annotation], _identity if annotation is not float else _as_float
    return pa.string(), _json


def _identity(value: Any) -> Any:
    return value


def _as_str(value: Any) -> Any:
    return None if value is None else str(value)


def _as_float(value: Any) -> Any:
    return None if value is None else float(value)


def _as_bytes(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    return bytes(value)


def _as_timestamp(value: Any) -> _dt.datetime | None:
    if value is None:
        return None
    if isinstance(value, _dt.datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=_dt.UTC)
    if isinstance(value, str):
        parsed = _dt.datetime.fromisoformat(value)
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=_dt.UTC)
    raise TypeError(f"Expected ISO timestamp string or datetime, got {type(value).__name__}")


def _format_timestamp(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, _dt.datetime):
        dt = (
            value.astimezone(_dt.UTC) if value.tzinfo is not None else value.replace(tzinfo=_dt.UTC)
        )
        return dt.isoformat().replace("+00:00", "Z")
    return str(value)


def _json(value: Any) -> Any:
    return None if value is None else json.dumps(value, ensure_ascii=False, sort_keys=True)


def _dig(payload: Mapping[str, Any], path: tuple[str, ...]) -> Any:
    value: Any = payload
    for key in path:
        if not isinstance(value, Mapping):
            return None
        value = value.get(key)
    return value


def _unwrap_model_annotation(annotation: Any) -> tuple[bool, type[BaseModel] | None]:
    """Return ``(is_list, model_cls)`` if *annotation* references a Pydantic model."""
    origin = get_origin(annotation)
    if origin is Annotated:
        return _unwrap_model_annotation(get_args(annotation)[0])
    if origin in (Union, UnionType):
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return _unwrap_model_annotation(args[0])
        return False, None
    if origin is list:
        (item,) = get_args(annotation) or (Any,)
        is_inner_list, inner_model = _unwrap_model_annotation(item)
        if not is_inner_list and inner_model is not None:
            return True, inner_model
        return False, None
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return False, annotation
    return False, None


def _collect_model_extras(obj: Mapping[str, Any], model: type[BaseModel]) -> dict[str, Any] | None:
    """Recursively collect unknown 13.x keys on *obj* and any nested Pydantic models."""
    known = model.model_fields
    unknown = {k: v for k, v in obj.items() if k not in known}
    nested: dict[str, Any] = {}
    for field_name, info in known.items():
        val = obj.get(field_name)
        if val is None:
            continue
        is_list, sub_model = _unwrap_model_annotation(info.annotation)
        if sub_model is None:
            continue
        if is_list and isinstance(val, list):
            item_extras: dict[str, Any] = {}
            for idx, item in enumerate(val):
                if isinstance(item, Mapping):
                    sub = _collect_model_extras(item, sub_model)
                    if sub:
                        item_extras[str(idx)] = sub
            if item_extras:
                nested[field_name] = item_extras
        elif not is_list and isinstance(val, Mapping):
            sub = _collect_model_extras(val, sub_model)
            if sub:
                nested[field_name] = sub
    out: dict[str, Any] = {}
    if unknown:
        out["u"] = unknown
    if nested:
        out["n"] = nested
    return out or None


def _apply_model_extras(obj: dict[str, Any], extra: Mapping[str, Any]) -> None:
    """Restore unknown 13.x keys collected by :func:`_collect_model_extras` onto *obj*."""
    unknown = extra.get("u")
    if isinstance(unknown, Mapping):
        obj.update(unknown)
    nested = extra.get("n")
    if isinstance(nested, Mapping):
        for field_name, sub_extra in nested.items():
            target = obj.get(field_name)
            if isinstance(target, list) and isinstance(sub_extra, Mapping):
                for idx_str, item_extra in sub_extra.items():
                    idx = int(idx_str)
                    if 0 <= idx < len(target) and isinstance(target[idx], dict):
                        _apply_model_extras(target[idx], item_extra)
            elif isinstance(target, dict) and isinstance(sub_extra, Mapping):
                _apply_model_extras(target, sub_extra)


_EXTRACTION_NESTED_MODELS: tuple[tuple[str, type[BaseModel]], ...] = (
    ("producer", m.ProducerExport),
    ("converter", m.ProducerExport),
    ("ocr", m.OcrEngineExport),
    ("llm", m.LlmEngineExport),
    ("settings", m.ExtractionSettingsExport),
    ("timings", m.TimingsExport),
    ("enrichment", m.EnrichmentExport),
    ("validation", m.ValidationExport),
)

_EXTRACTION_CHILD_TABLE_NAMES: tuple[str, ...] = (
    "extraction_pages",
    "extraction_float_parts",
    "extraction_text_regions",
    "extraction_section_classification",
    "extraction_xref_tier",
    "extraction_consolidation",
    "extraction_verification",
    "extraction_validation_issues",
    "extraction_warnings",
)


def _collect_paper_extras(
    payload: Mapping[str, Any], *, include_extraction: bool = True
) -> dict[str, Any] | None:
    """Collect all forward-compatible 13.x unknown keys across a paper export.

    Returns ``None`` for standard 13.0 payloads (zero storage overhead).
    """
    extras: dict[str, Any] = {}

    root_unknown = {k: v for k, v in payload.items() if k not in m.PaperExport.model_fields}
    if root_unknown:
        extras["root"] = root_unknown

    src = payload.get("source")
    if isinstance(src, Mapping):
        src_extra = _collect_model_extras(src, m.SourceExport)
        if src_extra:
            extras["source"] = src_extra

    meta = payload.get("metadata")
    if isinstance(meta, Mapping):
        meta_extra = _collect_model_extras(meta, m.MetadataExport)
        if meta_extra:
            extras["metadata"] = meta_extra

    table_extras: dict[str, dict[str, Any]] = {}
    for tname in _CONTENT_ARRAY_TABLES:
        rows = payload.get(tname)
        if not isinstance(rows, list):
            continue
        _, model = TABLES[tname]
        row_map: dict[str, Any] = {}
        for idx, row in enumerate(rows):
            if isinstance(row, Mapping):
                row_extra = _collect_model_extras(row, model)
                if row_extra:
                    row_map[str(idx)] = row_extra
        if row_map:
            table_extras[tname] = row_map
    if table_extras:
        extras["tables"] = table_extras

    if include_extraction:
        extraction = payload.get("extraction")
        if isinstance(extraction, Mapping):
            ext_nested: dict[str, Any] = {}
            for key, model in _EXTRACTION_NESTED_MODELS:
                sub = extraction.get(key)
                if isinstance(sub, Mapping):
                    unknown = {k: v for k, v in sub.items() if k not in model.model_fields}
                    if unknown:
                        ext_nested[key] = unknown
            diag = extraction.get("diagnostics")
            if isinstance(diag, Mapping):
                pcls = diag.get("paper_classification")
                if isinstance(pcls, Mapping):
                    unknown = {
                        k: v
                        for k, v in pcls.items()
                        if k not in m.PaperClassificationExport.model_fields
                    }
                    if unknown:
                        ext_nested["diagnostics.paper_classification"] = unknown
            if ext_nested:
                extras["ext_nested"] = ext_nested

            fields = extraction.get("fields")
            if isinstance(fields, Mapping):
                field_extras: dict[str, Any] = {}
                for fname, rec in fields.items():
                    if isinstance(rec, Mapping):
                        f_extra = _collect_model_extras(rec, m.FieldRecordExport)
                        if f_extra:
                            field_extras[str(fname)] = f_extra
                if field_extras:
                    extras["ext_fields"] = field_extras

            ext_tables: dict[str, dict[str, Any]] = {}
            for tname in _EXTRACTION_CHILD_TABLE_NAMES:
                path, model = TABLES[tname]
                rows = _dig(payload, path)
                if not isinstance(rows, list):
                    continue
                row_map = {}
                for idx, row in enumerate(rows):
                    if isinstance(row, Mapping):
                        row_extra = _collect_model_extras(row, model)
                        if row_extra:
                            row_map[str(idx)] = row_extra
                if row_map:
                    ext_tables[tname] = row_map
            if ext_tables:
                extras["ext_tables"] = ext_tables

    return extras or None


def _apply_paper_extras(payload: dict[str, Any], extras: Mapping[str, Any]) -> None:
    """Restore forward-compatible 13.x unknown keys onto a reconstructed export dict."""
    root_unknown = extras.get("root")
    if isinstance(root_unknown, Mapping):
        payload.update(root_unknown)

    src_extra = extras.get("source")
    if isinstance(src_extra, Mapping) and isinstance(payload.get("source"), dict):
        _apply_model_extras(payload["source"], src_extra)

    meta_extra = extras.get("metadata")
    if isinstance(meta_extra, Mapping) and isinstance(payload.get("metadata"), dict):
        _apply_model_extras(payload["metadata"], meta_extra)

    table_extras = extras.get("tables")
    if isinstance(table_extras, Mapping):
        for tname, row_map in table_extras.items():
            rows = payload.get(tname)
            if isinstance(rows, list) and isinstance(row_map, Mapping):
                for idx_str, row_extra in row_map.items():
                    idx = int(idx_str)
                    if 0 <= idx < len(rows) and isinstance(rows[idx], dict):
                        _apply_model_extras(rows[idx], row_extra)

    extraction = payload.get("extraction")
    if not isinstance(extraction, dict):
        return

    ext_nested = extras.get("ext_nested")
    if isinstance(ext_nested, Mapping):
        for key, unknown in ext_nested.items():
            if not isinstance(unknown, Mapping):
                continue
            if key == "diagnostics.paper_classification":
                diag = extraction.get("diagnostics")
                if isinstance(diag, dict) and isinstance(diag.get("paper_classification"), dict):
                    diag["paper_classification"].update(unknown)
            elif isinstance(extraction.get(key), dict):
                extraction[key].update(unknown)

    ext_fields = extras.get("ext_fields")
    if isinstance(ext_fields, Mapping) and isinstance(extraction.get("fields"), dict):
        for fname, f_extra in ext_fields.items():
            rec = extraction["fields"].get(fname)
            if isinstance(rec, dict) and isinstance(f_extra, Mapping):
                _apply_model_extras(rec, f_extra)

    ext_tables = extras.get("ext_tables")
    if isinstance(ext_tables, Mapping):
        for tname, row_map in ext_tables.items():
            if tname not in TABLES or not isinstance(row_map, Mapping):
                continue
            path, _ = TABLES[tname]
            rows = _dig(payload, path)
            if isinstance(rows, list):
                for idx_str, row_extra in row_map.items():
                    idx = int(idx_str)
                    if 0 <= idx < len(rows) and isinstance(rows[idx], dict):
                        _apply_model_extras(rows[idx], row_extra)


def _pack_extraction_extra(
    extraction: Mapping[str, Any] | None,
    *,
    payload: Mapping[str, Any] | None = None,
) -> str | None:
    """Serialize remaining non-column ``extraction`` subtrees, presence metadata and 13.x extras."""
    extra: dict[str, Any] = {}
    if isinstance(extraction, Mapping):
        for key in _EXTRA_EXTRACTION_KEYS:
            val = extraction.get(key)
            if val is not None:
                extra[key] = val

        completed_at = extraction.get("completed_at")
        if isinstance(completed_at, str):
            try:
                roundtripped = _format_timestamp(_as_timestamp(completed_at))
            except (TypeError, ValueError):
                roundtripped = None
            if roundtripped != completed_at:
                extra["_completed_at_raw"] = completed_at

        settings = extraction.get("settings")
        if isinstance(settings, Mapping) and settings.get("models") is not None:
            extra["settings_models"] = settings["models"]

        timings = extraction.get("timings")
        if isinstance(timings, Mapping) and timings.get("stages") is not None:
            extra["timings_stages"] = timings["stages"]

        diagnostics = extraction.get("diagnostics")
        if isinstance(diagnostics, Mapping):
            diag_extra = {
                k: diagnostics[k]
                for k in _EXTRA_DIAGNOSTICS_KEYS
                if k in diagnostics and diagnostics[k] is not None
            }
            # Preserve any forward-compatible 13.x keys on diagnostics.
            for k, v in diagnostics.items():
                if k not in _KNOWN_DIAGNOSTICS_KEYS:
                    diag_extra[k] = v
            if diag_extra:
                extra["diagnostics_extra"] = diag_extra

        # Preserve forward-compatible 13.x keys on extraction itself.
        unknown = {k: v for k, v in extraction.items() if k not in _KNOWN_EXTRACTION_KEYS}
        if unknown:
            extra["unknown"] = unknown

        # Record which optional sub-blocks were explicitly present (even if null/empty)
        # so reconstruction distinguishes absent blocks from present empty/null ones.
        present: list[str] = []
        for key in (
            "converter",
            "ocr",
            "llm",
            "settings",
            "timings",
            "enrichment",
            "diagnostics",
            "fields",
            "validation",
            "pages",
            "float_parts",
            "text_regions",
        ):
            if key in extraction:
                present.append(key)
        if isinstance(diagnostics, Mapping):
            for key in (
                "section_classification",
                "paper_classification",
                "xref_tier",
                "consolidation",
                "verification",
            ):
                if key in diagnostics and diagnostics[key] is not None:
                    present.append(f"diagnostics.{key}")
        if present:
            extra["_present"] = present

    if payload is not None:
        paper_extras = _collect_paper_extras(payload, include_extraction=True)
        if paper_extras:
            extra["_paper_extras"] = paper_extras

    if not extra:
        return None
    return dumps_bytes(extra).decode("utf-8")


def _extract_figure_and_images(
    figures: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split canonical data-URI images out of ``figure[]`` rows into binary ``figure_image`` rows.

    Non-canonical base64 URIs (e.g., containing whitespace or non-standard padding)
    stay verbatim on ``figure.parquet`` so round-trip reconstruction stays exact.
    """
    if not figures:
        return [], []
    fig_rows: list[dict[str, Any]] = []
    img_rows: list[dict[str, Any]] = []
    for row in figures:
        if not isinstance(row, Mapping):
            continue
        image_uri = row.get("image")
        if isinstance(image_uri, str):
            match = _DATA_URI_RE.match(image_uri)
            if match:
                media_type, b64_data = match.group(1), match.group(2)
                try:
                    raw_bytes = base64.b64decode(b64_data, validate=True)
                except Exception:  # noqa: BLE001 - fall back to leaving string on figure
                    fig_rows.append(dict(row))
                    continue
                reencoded = base64.b64encode(raw_bytes).decode("ascii")
                if f"data:{media_type};base64,{reencoded}" != image_uri:
                    fig_rows.append(dict(row))
                    continue
                img_rows.append(
                    {
                        "figure_id": row.get("figure_id"),
                        "media_type": media_type,
                        "image_bytes": raw_bytes,
                    }
                )
                stripped = dict(row)
                stripped["image"] = None
                fig_rows.append(stripped)
                continue
        fig_rows.append(dict(row))
    return fig_rows, img_rows


def _extract_field_rows(extraction: Any) -> list[dict[str, Any]]:
    if not isinstance(extraction, Mapping):
        return []
    fields = extraction.get("fields")
    if not isinstance(fields, Mapping):
        return []
    rows: list[dict[str, Any]] = []
    for field_name, rec in fields.items():
        if not isinstance(rec, Mapping):
            continue
        rows.append(
            {
                "field": str(field_name),
                "state": rec.get("state"),
                "source": rec.get("source"),
                "issues": list(rec.get("issues") or []),
                "rule": rec.get("rule"),
            }
        )
    return rows


@dataclass
class _Table:
    name: str
    path: Path
    columns: list[tuple[str, Converter]]
    schema: pa.Schema
    compression: str = DEFAULT_COMPRESSION
    compression_level: int | None = DEFAULT_COMPRESSION_LEVEL
    col_names: list[str] = field(default_factory=list)
    col_data: dict[str, list[Any]] = field(default_factory=dict)
    writer: Any = None
    n_rows: int = 0

    def __post_init__(self) -> None:
        self.col_names = list(self.schema.names)
        self.col_data = {col: [] for col in self.col_names}

    @property
    def buffered_rows(self) -> int:
        return len(self.col_data[self.col_names[0]]) if self.col_names else 0

    def flush(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        if self.writer is None:
            writer_kwargs: dict[str, Any] = {"compression": self.compression}
            if self.compression_level is not None and self.compression in (
                "zstd",
                "gzip",
                "brotli",
            ):
                writer_kwargs["compression_level"] = self.compression_level
            self.writer = pq.ParquetWriter(self.path, self.schema, **writer_kwargs)
        batch_len = self.buffered_rows
        if batch_len:
            self.writer.write_table(pa.Table.from_pydict(self.col_data, schema=self.schema))
            self.n_rows += batch_len
            for col in self.col_names:
                self.col_data[col] = []

    def close(self) -> None:
        self.flush()
        self.writer.close()


def _row_table(
    name: str,
    model: type[BaseModel],
    out_dir: Path,
    *,
    compression: str = DEFAULT_COMPRESSION,
    compression_level: int | None = DEFAULT_COMPRESSION_LEVEL,
) -> _Table:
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
        compression=compression,
        compression_level=compression_level,
    )


def _paper_table(
    out_dir: Path,
    *,
    compression: str = DEFAULT_COMPRESSION,
    compression_level: int | None = DEFAULT_COMPRESSION_LEVEL,
) -> _Table:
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
        compression=compression,
        compression_level=compression_level,
    )


def _append_paper(
    data: Mapping[str, Any],
    paper_id: str,
    paper_table: _Table,
    row_tables: dict[str, _Table],
    paths: Mapping[str, tuple[str, ...]],
) -> None:
    """Append one export dict into the columnar buffers of all tables."""
    paper_cols = paper_table.col_data
    for (name, conv), (_, path, _) in zip(paper_table.columns, _PAPER_COLUMNS, strict=True):
        if name == "extraction_extra_json":
            paper_cols[name].append(_pack_extraction_extra(data.get("extraction"), payload=data))
        else:
            paper_cols[name].append(conv(_dig(data, path)))

    # Split figure images once for both ``figure`` and ``figure_image`` tables.
    fig_rows, img_rows = _extract_figure_and_images(data.get("figure"))
    field_rows = _extract_field_rows(data.get("extraction"))

    for tname, table in row_tables.items():
        if tname == "figure":
            rows_in: Any = fig_rows
        elif tname == "figure_image":
            rows_in = img_rows
        elif tname == "extraction_fields":
            rows_in = field_rows
        else:
            rows_in = _dig(data, paths[tname])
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


@dataclass(frozen=True)
class TablesReport:
    """What :func:`write_tables` or :class:`StreamingTablesWriter` wrote."""

    out_dir: Path
    files: dict[str, Path]
    rows: dict[str, int]
    papers: int
    skipped: tuple[tuple[str, str], ...] = ()  # (source, reason)
    shards: int = 0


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

    def __init__(self, skipped: tuple[tuple[str, str], ...], *, message: str | None = None):
        self.skipped = skipped
        if message is not None:
            super().__init__(message)
        else:
            super().__init__(
                f"none of the {len(skipped)} inputs is a bibr export" if skipped else "no inputs"
            )


def _not_an_export(payload: Any) -> str | None:
    """Why JSON read from a file is not an export these tables read, or None."""
    if not isinstance(payload, Mapping) or "schema_version" not in payload:
        return "not a bibr export (no root schema_version)"
    version = payload["schema_version"]
    if not isinstance(version, str) or version.split(".")[0] != SCHEMA_MAJOR:
        return f"not a bibr {SCHEMA_MAJOR}.x export (schema_version {version!r})"
    if not isinstance(payload.get("paper_id"), str) or not payload["paper_id"]:
        return "not a bibr export (no paper_id)"
    return None


def _one_or_many(sources: Any) -> Iterable[Any]:
    """*sources*, or a list of one: a path is a file or a folder, never its letters."""
    if (
        isinstance(sources, (Mapping, str, os.PathLike))
        or hasattr(sources, "data")
        or getattr(sources, "ok", True) is False
    ):
        return [sources]
    many: Iterable[Any] = sources
    return many


def _payloads(sources: Any) -> Iterator[tuple[str, Mapping[str, Any] | None, str | None]]:
    """``(label, payload, skip_reason)`` for each source, or for the only one: a dict, a
    :class:`bibr.Result`, an :class:`ExportFile`, a path to an export JSON file,
    a ``.jsonl.zst`` / ``.jsonl`` / ``.bibr`` file, or a directory of results, tables or
    shards."""
    from bibr.export.corpus import _BATCH_LOG_JSONL, iter_jsonl_zst

    for source in _one_or_many(sources):
        if isinstance(source, ExportFile):
            reason = _not_an_export(source.data)
            yield str(source.path), None if reason else source.data, reason
            continue
        if isinstance(source, Mapping):
            has_paper_id = isinstance(source.get("paper_id"), str) and bool(source["paper_id"])
            has_schema = isinstance(source.get("schema_version"), str) and bool(
                source["schema_version"]
            )
            if not has_paper_id and not has_schema:
                yield "<dict>", None, "not a bibr export (no paper_id or schema_version)"
                continue
            yield "<dict>", source, None
            continue
        if getattr(source, "ok", True) is False:  # a ChewFailure slot of a batch
            yield str(getattr(source, "path", "<failure>")), None, "failed extraction"
            continue
        data = getattr(source, "data", None)
        if isinstance(data, Mapping):
            origin = data.get("source")
            file_name = origin.get("file_name") if isinstance(origin, Mapping) else None
            label = str(getattr(source, "paper_id", "<result>"))
            yield f"{label} ({file_name})" if file_name else label, data, None
            continue
        path = Path(source)
        if path.is_dir() and _table_source_path(path, PAPER_TABLE) is not None:
            try:
                for item in iter_papers_from_tables(path):
                    reason = _not_an_export(item)
                    label = f"{path}:{item.get('paper_id', '?')}"
                    yield label, None if reason else item, reason
            except (OSError, ValueError) as exc:
                yield str(path), None, f"not readable as Parquet tables: {exc}"
            continue
        if path.is_dir():
            from bibr.export.archive import archive_files, iter_archive
            from bibr.export.corpus import iter_latest_jsonl_zst, jsonl_files

            if archive_files(path):
                if any(p.name not in _BATCH_LOG_JSONL for p in jsonl_files(path)):
                    yield str(path), None, "holds both .bibr archives and JSONL exports"
                    continue
                try:
                    for item in iter_archive(path, latest_only=True):
                        reason = _not_an_export(item)
                        label = f"{path}:{item.get('paper_id', '?')}"
                        yield label, None if reason else item, reason
                except (OSError, ValueError) as exc:
                    yield str(path), None, f"not readable as .bibr archives: {exc}"
                continue
            if any(p.name not in _BATCH_LOG_JSONL for p in jsonl_files(path)):
                try:
                    for label, item in iter_latest_jsonl_zst(path):
                        reason = _not_an_export(item)
                        yield label, None if reason else item, reason
                except (OSError, ValueError) as exc:
                    yield str(path), None, f"not readable as JSONL: {exc}"
                continue
            from bibr.local.cli.tables import export_files

            try:
                files, _ = export_files([str(path)], allow_tables_dir=True)
            except ValueError as exc:  # two corpora in one folder
                yield str(path), None, str(exc)
                continue
            resolved_dir = path.resolve()
            files = [f for f in files if f.resolve() != resolved_dir]
            if files:
                yield from _payloads(files)
            else:
                yield str(path), None, "no bibr results in this folder"
            continue
        if path.suffix.lower() == ".bibr":
            from bibr.export.archive import iter_archive

            try:
                for item in iter_archive(path, latest_only=True):
                    reason = _not_an_export(item)
                    label = f"{path}:{item.get('paper_id', '?')}"
                    yield label, None if reason else item, reason
            except (OSError, ValueError) as exc:
                yield str(path), None, f"not readable as .bibr archive: {exc}"
            continue
        if path.name.endswith(".jsonl.zst") or path.name.endswith(".jsonl"):
            try:
                for label, item in iter_jsonl_zst(path):
                    reason = _not_an_export(item)
                    yield label, None if reason else item, reason
            except (OSError, ValueError) as exc:
                yield str(path), None, f"not readable as JSONL: {exc}"
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            yield str(path), None, f"not readable as JSON: {exc}"
            continue
        reason = _not_an_export(payload)
        yield str(path), None if reason else payload, reason


def _flush_tables(tables: Iterable[_Table], labels: list[str], *, close: bool = False) -> None:
    """Flush every table in *tables*, naming the table and its buffered papers on failure."""
    for table in tables:
        try:
            if close:
                table.close()
            else:
                table.flush()
        except Exception as exc:  # noqa: BLE001 — re-raised naming table and papers
            papers = ", ".join(labels[:5])
            if len(labels) > 5:
                papers += f", … ({len(labels)} papers)"
            raise ValueError(f"table {table.name} (papers {papers}): {exc}") from exc


def _discard_writers(tables: Iterable[_Table]) -> None:
    """Release staging files without flushing buffers or masking the original failure."""
    for table in tables:
        if table.writer is not None:
            try:
                table.writer.close()
            except Exception:  # noqa: BLE001
                logger.debug("closing %s failed", table.path, exc_info=True)


def _table_layout(root: Path) -> Literal["flat", "partitioned"] | None:
    """Choose one layout for the whole corpus, including partial directories."""
    if not root.is_dir():
        return None
    names = (PAPER_TABLE, *TABLES)
    flat = any((root / f"{name}.parquet").is_file() for name in names)
    partitioned = (root / PAPER_TABLE).is_dir() or any(
        (root / name).is_dir() and any((root / name).glob("part-*.parquet")) for name in TABLES
    )
    if flat and partitioned:
        raise ValueError(f"{root} contains both flat and partitioned Parquet tables")
    if flat:
        return "flat"
    return "partitioned" if partitioned else None


def write_tables(
    sources: Any,
    out_dir: str | Path,
    *,
    require_exports: bool | None = None,
    validate: bool = True,
    compression: str = DEFAULT_COMPRESSION,
    compression_level: int | None = DEFAULT_COMPRESSION_LEVEL,
) -> TablesReport:
    """Write the exports in *sources* as one Zstd Parquet file per table in *out_dir*.

    *sources* is one export or many: dicts, :class:`bibr.Result` objects, :class:`ExportFile`,
    or paths to ``.json`` / ``.jsonl.zst`` / ``.jsonl`` / ``.bibr`` files or to folders of them
    (including ``bibr batch`` output directories). By default (``require_exports=None``), empty
    inputs raise :class:`NoExportsError` when *out_dir* already holds Parquet tables so existing
    tables are never overwritten with empty ones, while still allowing fresh empty tables in a
    new directory; pass ``require_exports=True`` or ``False`` to force either behavior. By
    default (``validate=True``), every export is validated with the lenient 13.x reader;
    trusted freshly exported pipeline dicts can pass ``validate=False`` to avoid
    redundant Pydantic round-tripping at scale.
    """
    try:
        import pyarrow  # noqa: F401
    except ImportError as exc:  # pragma: no cover - pyarrow is a core dependency
        raise ImportError("Parquet tables need pyarrow: pip install pyarrow") from exc
    from bibr.export.models import PaperExportReader

    out = Path(out_dir)
    layout = _table_layout(out)
    if layout == "partitioned":
        raise ValueError(f"Cannot write flat tables into partitioned Parquet directory {out}")
    if require_exports is None:
        require_exports = layout is not None
    created = not out.exists()
    out.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".bibr-tables-", dir=out))
    paper = _paper_table(staging, compression=compression, compression_level=compression_level)
    row_tables = {
        name: _row_table(
            name, model, staging, compression=compression, compression_level=compression_level
        )
        for name, (_, model) in TABLES.items()
    }
    all_tables = [*row_tables.values(), paper]
    paths = {name: path for name, (path, _) in TABLES.items()}
    seen: dict[str, str] = {}
    skipped: list[tuple[str, str]] = []
    papers = 0
    pending_by_table: dict[str, list[str]] = {t.name: [] for t in all_tables}
    completed = False
    try:
        for label, payload, reason in _payloads(sources):
            if payload is None:
                skipped.append((label, reason or "skipped"))
                continue
            data = (
                PaperExportReader.model_validate(payload).model_dump(mode="json")
                if validate
                else payload
            )
            paper_id = str(data["paper_id"])
            if paper_id in seen:
                raise ValueError(
                    f"paper_id {paper_id!r} appears in both {seen[paper_id]} and {label}; "
                    "paper_id joins the tables, so it must be unique across the corpus"
                )
            seen[paper_id] = label
            try:
                _append_paper(data, paper_id, paper, row_tables, paths)
            except Exception as exc:  # noqa: BLE001 — re-raised naming the paper
                raise ValueError(f"{label} (paper_id {paper_id}): {exc}") from exc
            papers += 1
            paper_label = f"{label} (paper_id {paper_id})" if label == "<dict>" else label
            for t in all_tables:
                pending_by_table[t.name].append(paper_label)
                if t.buffered_rows >= _ROWS_PER_ROW_GROUP:
                    _flush_tables([t], pending_by_table[t.name])
                    pending_by_table[t.name] = []
        if require_exports and not papers:
            raise NoExportsError(tuple(skipped))
        from bibr.local.artifacts import _fsync_directory

        for table in all_tables:
            _flush_tables([table], pending_by_table[table.name], close=True)
            with table.path.open("rb+") as handle:
                os.fsync(handle.fileno())
        files = {}
        for table in all_tables:
            files[table.name] = out / table.path.name
            os.replace(table.path, files[table.name])
        _fsync_directory(out)
        completed = True
    finally:
        if not completed:
            _discard_writers(all_tables)
        shutil.rmtree(staging, ignore_errors=True)
        if not completed and created:
            try:
                out.rmdir()
            except OSError:
                pass
    return TablesReport(
        out_dir=out,
        files=files,
        rows={table.name: table.n_rows for table in all_tables},
        papers=papers,
        skipped=tuple(skipped),
    )


# ── Streaming partitioned Parquet writer (O(1) batch appends) ───────────


@dataclass(frozen=True)
class _Part:
    """One paper file and its corresponding child files. Flat tables use index 0."""

    root: Path
    index: int
    filename: str | None = None

    def path(self, table: str) -> Path:
        if self.filename is None:
            return self.root / f"{table}.parquet"
        return self.root / table / self.filename


def _partitioned_parts(root: Path) -> list[_Part]:
    """Only a paper part commits a shard. Ignore orphaned children and staging."""
    paper_dir = root / PAPER_TABLE
    if not paper_dir.is_dir():
        return []
    parts: dict[int, _Part] = {}
    for path in paper_dir.iterdir():
        if path.name.startswith(".") or path.suffix != ".parquet" or not path.is_file():
            continue
        match = _PART_FILE_RE.fullmatch(path.name)
        if not match:
            raise ValueError(f"Expected a part-NNNNN.parquet file, got {path}")
        index = int(match.group(1))
        if index in parts:
            raise ValueError(f"Ambiguous Parquet part number {index} in {paper_dir}")
        parts[index] = _Part(root, index, path.name)
    return [parts[i] for i in sorted(parts)]


def _discard_unpublished_children(parent: Path, moved: list[Path]) -> None:
    """Best-effort cleanup of this writer's files if the commit marker is absent."""
    try:
        parent.stat()
    except FileNotFoundError:
        for path in moved:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logger.warning("could not remove unpublished %s", path, exc_info=True)
    except OSError:
        # If publication is uncertain, keep every file for recovery.
        logger.warning("could not check publication of %s", parent, exc_info=True)


class StreamingTablesWriter:
    """Incrementally write chunk-sharded Parquet tables: ``<table>/part-00001.parquet``.

    Designed for high-throughput ``bibr batch`` runs: each shard buffers up to
    ``papers_per_shard`` papers, writes one Zstd-3 Parquet file per table into a
    staging directory, and atomically moves them into ``<out_dir>/<table>/part-NNNNN.parquet``
    (committing ``paper`` last so readers never see partial shards). Resuming
    into an existing directory automatically continues from the next shard index.
    A writer accepts duplicate IDs across shards when ``allow_duplicate_ids=True``.
    Call ``commit_shard()`` before adding another version of a buffered ID.
    """

    def __init__(
        self,
        out_dir: str | Path,
        *,
        papers_per_shard: int = 1000,
        validate: bool = False,
        compression: str = DEFAULT_COMPRESSION,
        compression_level: int | None = DEFAULT_COMPRESSION_LEVEL,
        allow_duplicate_ids: bool = False,
    ) -> None:
        if papers_per_shard < 1:
            raise ValueError(f"papers_per_shard must be >= 1, got {papers_per_shard}")
        self.out_dir = Path(out_dir)
        if _table_layout(self.out_dir) == "flat":
            raise ValueError(
                f"Cannot write partitioned tables into flat Parquet directory {self.out_dir}"
            )
        self.papers_per_shard = papers_per_shard
        self.validate = validate
        self.compression = compression
        self.compression_level = compression_level
        self.allow_duplicate_ids = allow_duplicate_ids

        parts = _partitioned_parts(self.out_dir)
        self._shard_index = parts[-1].index + 1 if parts else 1
        self._paths = {name: path for name, (path, _) in TABLES.items()}
        self._total_rows: dict[str, int] = dict.fromkeys((PAPER_TABLE, *TABLES), 0)
        self._seen: dict[str, str] = {}
        self._pending: dict[str, str] = {}
        self._shards_written = 0
        self._closed = False

        self._staging: Path | None = None
        self._paper_table: _Table | None = None
        self._row_tables: dict[str, _Table] = {}
        self._pending_by_table: dict[str, list[str]] = {}

    def __enter__(self) -> StreamingTablesWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def shard_index(self) -> int:
        """Number of the current or next shard."""
        return self._shard_index

    @property
    def pending_count(self) -> int:
        """Number of papers buffered for publication in the current shard."""
        return len(self._pending)

    def _open_shard(self) -> None:
        if self._staging is not None:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        staging = self.out_dir / f".bibr-shard-{uuid.uuid4().hex[:12]}"
        self._paper_table = _paper_table(
            staging,
            compression=self.compression,
            compression_level=self.compression_level,
        )
        self._row_tables = {
            name: _row_table(
                name,
                model,
                staging,
                compression=self.compression,
                compression_level=self.compression_level,
            )
            for name, (_, model) in TABLES.items()
        }
        self._pending_by_table = {
            PAPER_TABLE: [],
            **{name: [] for name in self._row_tables},
        }
        staging.mkdir()
        self._staging = staging

    def _reset_shard(self, *, discard: bool) -> None:
        """Remove staging after publication or a failed row-group flush or commit."""
        assert self._staging is not None and self._paper_table is not None
        if discard:
            _discard_writers((self._paper_table, *self._row_tables.values()))
        shutil.rmtree(self._staging, ignore_errors=True)
        self._staging = None
        self._paper_table = None
        self._row_tables = {}
        self._pending_by_table = {}
        self._pending.clear()
        self._shard_index += 1

    def add(self, payload: Mapping[str, Any], *, label: str = "<dict>") -> bool:
        """Buffer one paper export; commits a shard when ``papers_per_shard`` is reached.

        Returns ``True`` if a shard was committed by this call.
        A conversion failure rolls back only this paper. A failed row-group
        flush or publication discards the whole shard and resets ``pending_count``.
        """
        if self._closed:
            raise RuntimeError("StreamingTablesWriter is closed")
        problem = _not_an_export(payload)
        if problem is not None:
            raise ValueError(f"{label}: {problem}")
        if self.validate:
            from bibr.export.models import PaperExportReader

            data: Mapping[str, Any] = PaperExportReader.model_validate(payload).model_dump(
                mode="json"
            )
        else:
            data = payload
        paper_id = str(data["paper_id"])
        if paper_id in self._pending:
            raise ValueError(
                f"paper_id {paper_id!r} appears twice in the same shard "
                f"({self._pending[paper_id]} and {label})"
            )
        if paper_id in self._seen:
            raise ValueError(
                f"paper_id {paper_id!r} appears in both {self._seen[paper_id]} and {label}; "
                "paper_id joins the tables, so it must be unique across the corpus"
            )

        self._open_shard()
        assert self._paper_table is not None
        tables = (self._paper_table, *self._row_tables.values())
        # Converters can fail midway through a row. No buffers flush until
        # the whole paper has converted, so one checkpoint per table suffices.
        checkpoints = [table.buffered_rows for table in tables]
        try:
            _append_paper(data, paper_id, self._paper_table, self._row_tables, self._paths)
        except BaseException as exc:
            for table, count in zip(tables, checkpoints, strict=True):
                for values in table.col_data.values():
                    del values[count:]
            if not isinstance(exc, Exception):
                raise
            raise ValueError(f"{label} (paper_id {paper_id}): {exc}") from exc

        self._pending[paper_id] = label
        try:
            paper_label = f"{label} (paper_id {paper_id})" if label == "<dict>" else label
            for t in tables:
                self._pending_by_table[t.name].append(paper_label)
                if t.buffered_rows >= _ROWS_PER_ROW_GROUP:
                    _flush_tables([t], self._pending_by_table[t.name])
                    self._pending_by_table[t.name] = []
        except BaseException:
            # Some row groups may already have reached the staging files.
            self._reset_shard(discard=True)
            raise

        if self.pending_count >= self.papers_per_shard:
            self.commit_shard()
            return True
        return False

    def commit_shard(self) -> int | None:
        """Atomically finalize and publish the currently buffered shard."""
        if not self._pending:
            return None
        assert self._paper_table is not None
        all_tables = [*self._row_tables.values(), self._paper_table]  # paper committed last
        shard_num = self._shard_index
        part_name = f"part-{shard_num:05d}.parquet"
        moved: list[Path] = []
        completed = False
        try:
            for table in all_tables:
                _flush_tables([table], self._pending_by_table[table.name], close=True)
                # A power cut soon after the rename could otherwise leave an empty
                # file. A resumed batch stops at an empty `paper` file, and only
                # reading the results shows one of another table.
                with table.path.open("rb+") as handle:
                    os.fsync(handle.fileno())
            from bibr.export.corpus import PublishedFileSyncError
            from bibr.local.artifacts import _fsync_directory

            for table in all_tables:
                table_dir = self.out_dir / table.name
                table_dir.mkdir(parents=True, exist_ok=True)
                target = table_dir / part_name
                os.replace(table.path, target)
                moved.append(target)
                # Sync child directories before committing paper/ so a power
                # cut cannot leave paper/part-N visible over an unpersisted child.
                # Once paper/ itself is renamed into place, a directory-sync
                # failure must surface as PublishedFileSyncError so callers keep
                # the recovery journal instead of marking the visible shard failed.
                if table is self._paper_table:
                    try:
                        _fsync_directory(table_dir)
                    except OSError as exc:
                        raise PublishedFileSyncError(
                            f"Published {target} but directory sync failed: {exc}"
                        ) from exc
                else:
                    _fsync_directory(table_dir)
            for table in all_tables:
                self._total_rows[table.name] += table.n_rows
            if not self.allow_duplicate_ids:
                self._seen.update(self._pending)
            self._shards_written += 1
            completed = True
            return shard_num
        finally:
            if not completed and moved:
                _discard_unpublished_children(self.out_dir / PAPER_TABLE / part_name, moved)
            self._reset_shard(discard=not completed)

    def close(self) -> TablesReport:
        """Commit any remaining buffered papers and return a :class:`TablesReport`."""
        if not self._closed:
            if self._pending:
                self.commit_shard()
            elif self._staging is not None:  # the first conversion failed
                self._reset_shard(discard=True)
            self._closed = True
        files = {
            name: self.out_dir / name
            for name in (PAPER_TABLE, *TABLES)
            if (self.out_dir / name).exists()
        }
        return TablesReport(
            out_dir=self.out_dir,
            files=files,
            rows=dict(self._total_rows),
            papers=self._total_rows[PAPER_TABLE],
            shards=self._shards_written,
        )


# ── Lossless v13.0 JSON reconstruction from Parquet tables ──────────────


def _table_source_path(tables_dir: Path, table_name: str) -> Path | None:
    """Return the Parquet file or partitioned directory for *table_name*, if present."""
    flat = tables_dir / f"{table_name}.parquet"
    if flat.is_file():
        return flat
    part_dir = tables_dir / table_name
    if part_dir.is_dir():
        return part_dir
    return None


def _latest_parts(
    root: Path,
    *,
    paper_id: str | None = None,
    skip_incomplete: bool = False,
) -> dict[str, _Part]:
    """Resolve versions once, using only the paper_id column of committed parents."""
    import pyarrow.dataset as ds

    if _table_layout(root) == "flat":
        parts = [_Part(root, 0)] if (root / f"{PAPER_TABLE}.parquet").is_file() else []
    else:
        parts = _partitioned_parts(root)

    # Single-paper requests can stop at the first hit in reverse commit order.
    # Bulk requests preserve first appearance of each ID for list_paper_ids.
    filt = ds.field("paper_id") == paper_id if paper_id is not None else None
    if paper_id is not None:
        parts.reverse()
    latest: dict[str, _Part] = {}
    ambiguous: set[str] = set()
    for part in parts:
        dataset = ds.dataset(part.path(PAPER_TABLE), format="parquet")
        ids = dataset.to_table(columns=["paper_id"], filter=filt).column("paper_id")
        for pid in ids.to_pylist():
            if latest.get(pid) is part:
                ambiguous.add(pid)
            else:
                ambiguous.discard(pid)
                latest[pid] = part
        if paper_id is not None and latest:
            break

    # An older broken version can have been repaired by a later write. Check
    # only the winning versions, and never fall back to a superseded part.
    for pid in ambiguous:
        if not skip_incomplete:
            raise ValueError(f"duplicate paper_id {pid!r} in {latest[pid].path(PAPER_TABLE)}")
        del latest[pid]
    incomplete: set[_Part] = set()
    for part in set(latest.values()):
        for name in TABLES:
            path = part.path(name)
            if not path.is_file():
                if not skip_incomplete:
                    raise FileNotFoundError(f"Missing Parquet child table: {path}")
                incomplete.add(part)
                break
    if incomplete:
        return {pid: part for pid, part in latest.items() if part not in incomplete}
    return latest


def latest_paper_shards(tables_dir: str | Path, *, skip_incomplete: bool = False) -> dict[str, int]:
    """Map each paper to its latest committed shard number (flat tables use zero).

    Resume uses ``skip_incomplete=True`` to retry papers with missing child
    files or duplicate parent rows in their latest part.
    """
    latest = _latest_parts(Path(tables_dir), skip_incomplete=skip_incomplete)
    return {pid: part.index for pid, part in latest.items()}


def _strip_omitted_row(row: dict[str, Any], model: type[BaseModel]) -> dict[str, Any]:
    """Apply ``OMITTED_WHEN_ABSENT`` rules so reconstructed rows match exact JSON exports."""
    omitted = getattr(model, "OMITTED_WHEN_ABSENT", ())
    if omitted:
        for key in omitted:
            val = row.get(key)
            if val is None or (model is m.SectionClassificationExport and not val):
                row.pop(key, None)
    # Match rows hold nested CSL-JSON ``PersonNameExport`` structs (author/editor)
    # whose None parts are omitted on serialization.
    if model in (m.BibMatchExport, m.MetadataMatchExport):
        for list_key in ("author", "editor"):
            people = row.get(list_key)
            if isinstance(people, list):
                row[list_key] = [
                    {k: v for k, v in person.items() if v is not None}
                    for person in people
                    if isinstance(person, Mapping)
                ]
        funders = row.get("funder")
        if isinstance(funders, list):
            row["funder"] = [dict(f) for f in funders if isinstance(f, Mapping)]
    return row


def _reconstruct_paper(
    paper_row: dict[str, Any],
    table_rows: Mapping[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Reassemble one complete lossless v13.0 export dict from its Parquet rows."""
    extra_raw = paper_row.get("extraction_extra_json")
    extra: dict[str, Any] = json.loads(extra_raw) if isinstance(extra_raw, str) else {}
    present = set(extra.get("_present") or ())

    source = {name: paper_row.get(name) for name in m.SourceExport.model_fields}
    metadata = {name: paper_row.get(name) for name in m.MetadataExport.model_fields}
    if metadata.get("keywords") is None:
        metadata["keywords"] = []

    # Re-attach binary figure images to figure[].image as data URIs.
    img_by_fig_id: dict[int, str] = {}
    for img in table_rows.get("figure_image", ()):
        fid = img.get("figure_id")
        media = img.get("media_type")
        raw_bytes = img.get("image_bytes")
        if fid is not None and media and isinstance(raw_bytes, (bytes, bytearray)):
            b64 = base64.b64encode(bytes(raw_bytes)).decode("ascii")
            img_by_fig_id[int(fid)] = f"data:{media};base64,{b64}"

    payload: dict[str, Any] = {
        "paper_id": paper_row["paper_id"],
        "schema_version": paper_row["schema_version"],
        "source": source,
        "metadata": metadata,
    }

    for tname in _CONTENT_ARRAY_TABLES:
        _, model = TABLES[tname]
        rows = []
        for raw_row in table_rows.get(tname, ()):
            clean = {k: v for k, v in raw_row.items() if k != "paper_id"}
            if tname == "figure" and clean.get("image") is None:
                fid = clean.get("figure_id")
                if fid is not None and int(fid) in img_by_fig_id:
                    clean["image"] = img_by_fig_id[int(fid)]
            rows.append(_strip_omitted_row(clean, model))
        payload[tname] = rows

    # Reassemble ``extraction``.
    extraction: dict[str, Any] = {}
    extraction["producer"] = {
        "name": paper_row.get("producer") or "bibr",
        "version": paper_row.get("producer_version") or "0.0.0",
        "build_sha": paper_row.get("producer_build_sha"),
    }

    if "converter" in present or paper_row.get("converter") is not None:
        if paper_row.get("converter") is not None:
            extraction["converter"] = {
                "name": paper_row["converter"],
                "version": paper_row.get("converter_version") or "",
                "build_sha": paper_row.get("converter_build_sha"),
            }
        else:
            extraction["converter"] = None

    completed_at = extra.get("_completed_at_raw")
    if not isinstance(completed_at, str):
        completed_at = _format_timestamp(paper_row.get("completed_at"))
    if completed_at is not None:
        extraction["completed_at"] = completed_at

    if any(paper_row.get(k) is not None for k in ("ocr_backend", "ocr_model", "ocr_profile")):
        extraction["ocr"] = {
            "backend": paper_row.get("ocr_backend"),
            "model": paper_row.get("ocr_model"),
            "profile": paper_row.get("ocr_profile"),
        }
    elif "ocr" in present:
        extraction["ocr"] = None

    if any(paper_row.get(k) is not None for k in ("llm_provider", "llm_model", "llm_backend")):
        extraction["llm"] = {
            "provider": paper_row.get("llm_provider"),
            "model": paper_row.get("llm_model"),
            "backend": paper_row.get("llm_backend"),
        }
    elif "llm" in present:
        extraction["llm"] = None

    if paper_row.get("ref_seg") is not None:
        settings: dict[str, Any] = {
            "ref_seg": paper_row.get("ref_seg"),
            "ref_parse": paper_row.get("ref_parse"),
            "crossref_enrich": paper_row.get("crossref_enrich"),
            "consolidate": paper_row.get("consolidate"),
        }
        for opt_key in ("native_text_header_footer", "native_text_formula_number", "mode"):
            if paper_row.get(opt_key) is not None:
                settings[opt_key] = paper_row[opt_key]
        if "settings_models" in extra:
            settings["models"] = extra["settings_models"]
        extraction["settings"] = settings

    if paper_row.get("total_seconds") is not None or "timings_stages" in extra:
        extraction["timings"] = {
            "stages": extra.get("timings_stages"),
            "total_seconds": paper_row.get("total_seconds"),
        }

    if "usage" in extra:
        extraction["usage"] = extra["usage"]

    if paper_row.get("enrichment_complete") is not None:
        extraction["enrichment"] = {
            "complete": paper_row["enrichment_complete"],
            "refs_enriched": paper_row.get("refs_enriched") or 0,
            "refs_total": paper_row.get("refs_total") or 0,
        }

    if "identity" in extra:
        extraction["identity"] = extra["identity"]

    # Diagnostics
    diag: dict[str, Any] = {}
    has_diag = (
        "diagnostics" in present
        or paper_row.get("references_complete") is not None
        or paper_row.get("text_quality") is not None
        or "diagnostics_extra" in extra
    )
    if has_diag:
        diag["text_quality"] = paper_row.get("text_quality")
        diag["references_complete"] = (
            bool(paper_row["references_complete"])
            if paper_row.get("references_complete") is not None
            else True
        )
        diag["ref_seg_fallback_used"] = bool(paper_row.get("ref_seg_fallback_used") or False)
        for sub_key, tname, model in (
            (
                "section_classification",
                "extraction_section_classification",
                m.SectionClassificationExport,
            ),
            ("xref_tier", "extraction_xref_tier", m.XrefTierExport),
            ("consolidation", "extraction_consolidation", m.ConsolidationExport),
            ("verification", "extraction_verification", m.VerificationExport),
        ):
            raw_sub = table_rows.get(tname, ())
            if raw_sub or f"diagnostics.{sub_key}" in present:
                diag[sub_key] = [
                    _strip_omitted_row({k: v for k, v in r.items() if k != "paper_id"}, model)
                    for r in raw_sub
                ]
        if (
            "diagnostics.paper_classification" in present
            or paper_row.get("paper_type_confidence") is not None
            or paper_row.get("oecd_confidence") is not None
        ):
            diag["paper_classification"] = {
                "paper_type_confidence": paper_row.get("paper_type_confidence"),
                "oecd_confidence": paper_row.get("oecd_confidence"),
            }
        if "diagnostics_extra" in extra:
            diag.update(extra["diagnostics_extra"])
        extraction["diagnostics"] = diag

    # Fields
    raw_fields = table_rows.get("extraction_fields", ())
    if raw_fields:
        fields_dict: dict[str, Any] = {}
        for row in raw_fields:
            rec: dict[str, Any] = {
                "state": row["state"],
                "source": row.get("source"),
                "issues": list(row.get("issues") or []),
            }
            if row.get("rule") is not None:
                rec["rule"] = row["rule"]
            fields_dict[str(row["field"])] = rec
        extraction["fields"] = fields_dict

    if "qualification" in extra:
        extraction["qualification"] = extra["qualification"]

    # Validation
    if paper_row.get("validation_errors") is not None:
        issues = [
            _strip_omitted_row(
                {k: v for k, v in r.items() if k != "paper_id"}, m.ValidationIssueExport
            )
            for r in table_rows.get("extraction_validation_issues", ())
        ]
        # Remove None optional keys on ValidationIssueExport cleanly
        clean_issues = []
        for iss in issues:
            for opt in ("count", "origin_stage", "evidence_ids", "blocking"):
                if iss.get(opt) is None:
                    iss.pop(opt, None)
            clean_issues.append(iss)
        extraction["validation"] = {
            "errors": paper_row["validation_errors"],
            "warnings": paper_row.get("validation_warnings") or 0,
            "blocking": paper_row.get("validation_blocking") or 0,
            "promotable": bool(paper_row.get("validation_promotable")),
            "issues": clean_issues,
        }

    extraction["warnings"] = [
        {k: v for k, v in r.items() if k != "paper_id"}
        for r in table_rows.get("extraction_warnings", ())
    ]

    for ext_key, tname, model in (
        ("pages", "extraction_pages", m.PageExport),
        ("float_parts", "extraction_float_parts", m.FloatPartExport),
        ("text_regions", "extraction_text_regions", m.TextRegionExport),
    ):
        raw_ext = table_rows.get(tname, ())
        if raw_ext or ext_key in present:
            extraction[ext_key] = [
                _strip_omitted_row({k: v for k, v in r.items() if k != "paper_id"}, model)
                for r in raw_ext
            ]

    if "regions" in extra:
        extraction["regions"] = extra["regions"]
    if "trace" in extra:
        extraction["trace"] = extra["trace"]
    if "unknown" in extra and isinstance(extra["unknown"], Mapping):
        extraction.update(extra["unknown"])

    payload["extraction"] = extraction

    paper_extras = extra.get("_paper_extras")
    if isinstance(paper_extras, Mapping):
        _apply_paper_extras(payload, paper_extras)
    return payload


def list_paper_ids_from_tables(tables_dir: str | Path) -> list[str]:
    """Return distinct paper IDs in first-appearance order, reading only the ID column."""
    return list(_latest_parts(Path(tables_dir)))


def _iter_latest_papers(root: Path, paper_id: str | None = None) -> Iterator[dict[str, Any]]:
    import pyarrow.dataset as ds

    latest = _latest_parts(root, paper_id=paper_id)
    filt = ds.field("paper_id") == paper_id if paper_id is not None else None
    for part in sorted(set(latest.values()), key=lambda p: p.index):
        # Read exactly the files committed with this parent. A child table
        # without rows for this ID means the new version has no such children.
        parent = ds.dataset(part.path(PAPER_TABLE), format="parquet")
        papers = [
            row
            for row in parent.to_table(filter=filt).to_pylist()
            if latest.get(row["paper_id"]) is part
        ]
        grouped: dict[str, dict[str, list[dict[str, Any]]]] = {
            row["paper_id"]: {} for row in papers
        }
        for name in TABLES:
            child = ds.dataset(part.path(name), format="parquet")
            for row in child.to_table(filter=filt).to_pylist():
                bucket = grouped.get(row["paper_id"])
                if bucket is not None:
                    bucket.setdefault(name, []).append(row)
        for row in papers:
            yield _reconstruct_paper(row, grouped[row["paper_id"]])


def read_paper_from_tables(tables_dir: str | Path, paper_id: str) -> dict[str, Any]:
    """Reconstruct one lossless v13.0 export dict for *paper_id* from *tables_dir*.

    Works on both flat (``<table>.parquet``) and partitioned
    (``<table>/part-*.parquet``) layouts using predicate pushdown on ``paper_id``.
    Raises :class:`KeyError` when *paper_id* is not present.
    """
    root = Path(tables_dir)
    try:
        return next(_iter_latest_papers(root, paper_id))
    except StopIteration:
        raise KeyError(f"paper_id {paper_id!r} not found in {root}") from None


def iter_papers_from_tables(tables_dir: str | Path) -> Iterator[dict[str, Any]]:
    """Yield the latest version of each paper, one committed part at a time."""
    yield from _iter_latest_papers(Path(tables_dir))
