"""Shared export helpers for :mod:`bibr.evidence`.

Reads finished bibr export dicts (or :class:`~bibr.api.Result` /
:class:`~bibr.export.PaperExport` instances) without importing
``bibr.pipeline`` or ``bibr.document``.
"""

from __future__ import annotations

import html
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

# The exact inline-markup vocabulary allowed in v13 ``formatted`` fields.
_ALLOWED_TAG_RE = re.compile(r"(</?(?:i|b|sub|sup)>)")
_SCRIPT_TAGS = frozenset({"<sub>", "</sub>", "<sup>", "</sup>"})


@dataclass(frozen=True)
class ExportProvenance:
    """Identity and producer metadata carried on every evidence output."""

    paper_id: str | None = None
    source_sha256: str | None = None
    input_format: str | None = None
    producer_name: str | None = None
    producer_version: str | None = None
    build_sha: str | None = None
    schema_version: str | None = None

    @property
    def bibr_version(self) -> str | None:
        return self.producer_version if self.producer_name == "bibr" else None

    def to_dict(self) -> dict[str, str | None]:
        return {
            "paper_id": self.paper_id,
            "source_sha256": self.source_sha256,
            "input_format": self.input_format,
            "producer_name": self.producer_name,
            "producer_version": self.producer_version,
            "build_sha": self.build_sha,
            "bibr_version": self.bibr_version,
            "export_schema_version": self.schema_version,
        }


@dataclass(frozen=True)
class Evidence:
    """Provenance shared by located spans and PDF crops."""

    provenance: ExportProvenance

    @property
    def paper_id(self) -> str | None:
        return self.provenance.paper_id

    @property
    def source_sha256(self) -> str | None:
        return self.provenance.source_sha256

    @property
    def bibr_version(self) -> str | None:
        return self.provenance.bibr_version

    @property
    def build_sha(self) -> str | None:
        return self.provenance.build_sha


def as_export_dict(paper: Any) -> Mapping[str, Any]:
    """Accept a raw export dict, a :class:`bibr.api.Result`, or a Pydantic export model."""
    if isinstance(paper, Mapping):
        return paper
    # Avoid importing bibr.api or bibr.export at runtime unless needed.
    raw = getattr(paper, "data", None)
    if isinstance(raw, Mapping):
        return raw
    dump = getattr(paper, "model_dump", None)
    if callable(dump):
        dumped = dump(by_alias=True, exclude_unset=True)
        if isinstance(dumped, Mapping):
            return dumped
    raise TypeError(
        f"expected a bibr export dict, Result, or PaperExport, got {type(paper).__name__}"
    )


def export_provenance(data: Mapping[str, Any]) -> ExportProvenance:
    """Extract paper identity, file hash, and producer version from an export."""
    paper_id = data.get("paper_id")
    paper_id_str = str(paper_id) if isinstance(paper_id, str) and paper_id else None

    source = data.get("source")
    source_dict = source if isinstance(source, Mapping) else {}
    sha = source_dict.get("sha256")
    source_sha256 = str(sha).lower() if isinstance(sha, str) and sha else None
    fmt = source_dict.get("input_format")
    input_format = str(fmt) if isinstance(fmt, str) and fmt else None

    schema = data.get("schema_version")
    schema_version = str(schema) if isinstance(schema, str) and schema else None

    extraction = data.get("extraction")
    extraction_dict = extraction if isinstance(extraction, Mapping) else {}
    producer = extraction_dict.get("producer")
    producer_name: str | None = None
    producer_version: str | None = None
    build = extraction_dict.get("build_sha")
    if isinstance(producer, Mapping):
        name = producer.get("name")
        version = producer.get("version")
        build = producer.get("build_sha")
        producer_name = str(name) if isinstance(name, str) and name else None
        producer_version = str(version) if isinstance(version, str) and version else None
    if producer_version is None:
        legacy_ver = extraction_dict.get("bibr_version")
        if isinstance(legacy_ver, str) and legacy_ver:
            producer_name = producer_name or "bibr"
            producer_version = legacy_ver

    return ExportProvenance(
        paper_id=paper_id_str,
        source_sha256=source_sha256,
        input_format=input_format,
        producer_name=producer_name,
        producer_version=producer_version,
        build_sha=build if isinstance(build, str) and build else None,
        schema_version=schema_version,
    )


def rows_of(data: Mapping[str, Any], key: str) -> list[Mapping[str, Any]]:
    """Return the dict rows of top-level array *key* (empty list if absent)."""
    val = data.get(key)
    if not isinstance(val, list):
        return []
    return [row for row in val if isinstance(row, Mapping)]


def positive_int(value: Any) -> int | None:
    """Return a positive int, rejecting booleans and non-positive values."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def table_page_ranges(data: Mapping[str, Any]) -> dict[int, tuple[int, int]]:
    """The extent of each merged table. No individual row-to-page map exists."""
    ranges: dict[int, tuple[int, int]] = {}
    extraction = data.get("extraction")
    if not isinstance(extraction, Mapping):
        return ranges
    for part in rows_of(extraction, "float_parts"):
        if part.get("object_type") != "table":
            continue
        tid = positive_int(part.get("object_id"))
        page = positive_int(part.get("page_number"))
        if tid is not None and page is not None:
            first, last = ranges.get(tid, (page, page))
            ranges[tid] = min(first, page), max(last, page)
    return ranges


def script_runs(plain: str, formatted: str | None) -> list[tuple[str, str]]:
    """Return (script tag, text) runs only for balanced, round-tripping markup."""
    fallback = [("", plain)]
    if not isinstance(formatted, str) or not formatted:
        return fallback
    stack: list[str] = []
    runs: list[tuple[str, str]] = []
    for idx, part in enumerate(_ALLOWED_TAG_RE.split(formatted)):
        if idx % 2 == 0:
            if part:
                tag = next((t for t in reversed(stack) if t in _SCRIPT_TAGS), "")
                runs.append((tag, html.unescape(part)))
        elif part.startswith("</"):
            if not stack or stack.pop() != part.replace("/", ""):
                return fallback
        else:
            stack.append(part)
    if stack or "".join(run for _, run in runs) != plain:
        return fallback
    return runs


def formatted_with_scripts(plain: str, formatted: str | None) -> str:
    """Return *plain* with validated ``<sub>``/``<sup>`` markup from *formatted*.

    Drops ``<i>`` and ``<b>`` tags (which add token noise without changing
    meaning), keeps ``<sub>`` and ``<sup>`` tags (so scientific notation like
    ``p < 10<sup>−10</sup>`` never flattens to ``p < 10−10``), and unescapes
    HTML entities in text runs.

    Before trusting *formatted*, verifies the v13 schema round-trip invariant:
    stripping all allowed tags and unescaping entities must reproduce *plain*
    verbatim. If *formatted* is absent or fails that check, returns *plain*.
    """
    out: list[str] = []
    previous = ""
    for tag, text in script_runs(plain, formatted):
        if previous != tag:
            if previous:
                out.append(previous.replace("<", "</"))
            out.append(tag)
            previous = tag
        out.append(text)
    if previous:
        out.append(previous.replace("<", "</"))
    return "".join(out)
