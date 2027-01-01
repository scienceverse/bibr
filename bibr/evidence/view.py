"""Compact, ID-anchored verification views over finished bibr exports.

Provides one shared builder driving both :func:`content_blocks` (structured
blocks with IDs, compatible with Anthropic's Citations API and custom LLM
pipelines) and :func:`render_view` (a compact plain-text/Markdown view).

Key design choices:

- **Provenance header first.** Always records ``paper_id``, ``source_sha256``,
  and ``bibr_version`` so downstream findings stay bound to the exact file and
  build that produced the IDs.
- **"Missing or doubtful" block up front.** Deterministically surfaces
  unmatched in-text citations, uncited references, citation–reference year
  mismatches, suspect/rebuilt tables, and verification-critical extraction
  caveats (without dumping routine warnings).
- **Paragraph-level anchoring** (``[P12 T34-37 p.3]``) rather than per-sentence
  tags, using validated ``<sub>``/``<sup>`` markup
  from ``text.formatted`` so values like ``p < 10<sup>−10</sup>`` never flatten
  to ``p < 10−10``.
- **Single filter parameter (``include``)** accepting section types
  (``abstract``, ``method``, ``results``, ...) and/or content kinds
  (``body``, ``tables``, ``figures``, ``equations``, ``footnotes``,
  ``references``, ``statements``, ``urls``, ``stats``).
- **Peer-review text excluded by default** (``include_reviews=False``).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from bibr.evidence._common import (
    Evidence,
    ExportProvenance,
    as_export_dict,
    export_provenance,
    formatted_with_scripts,
    positive_int,
    rows_of,
    table_page_ranges,
)

__all__ = [
    "VIEW_SCHEMA_VERSION",
    "BlockKind",
    "ContentBlock",
    "PaperChecks",
    "compute_paper_checks",
    "content_blocks",
    "render_view",
]

VIEW_SCHEMA_VERSION = "bibr-view/1"

BlockKind = Literal[
    "header",
    "checks",
    "heading",
    "paragraph",
    "equation",
    "table",
    "figure",
    "footnote",
    "references",
    "statements",
    "urls",
    "stats",
    "review",
]

_CONTENT_KINDS = frozenset(
    {
        "header",
        "checks",
        "body",
        "tables",
        "figures",
        "equations",
        "footnotes",
        "references",
        "statements",
        "urls",
        "stats",
        "reviews",
    }
)

_SECTION_TYPES = frozenset(
    {
        "title",
        "abstract",
        "intro",
        "method",
        "results",
        "discussion",
        "references",
        "acknowledgment",
        "funding",
        "keywords",
        "endnote",
        "appendix",
        "data_availability",
        "author_contributions",
        "coi",
        "ethics",
        "unknown",
    }
)

_INCLUDE_ALIASES: dict[str, str] = {
    "introduction": "intro",
    "methods": "method",
    "result": "results",
    "refs": "references",
    "bib": "references",
    "table": "tables",
    "figure": "figures",
    "equation": "equations",
    "footnote": "footnotes",
    "statement": "statements",
    "url": "urls",
    "stat": "stats",
    "review": "reviews",
    "acknowledgments": "acknowledgment",
    "acknowledgements": "acknowledgment",
    "acknowledgement": "acknowledgment",
}

# Verification-critical warning codes worth surfacing in the top caveats block.
# Routine warnings (e.g. non-critical segmentation cascades) are deliberately
# omitted so the caveats block stays high-signal.
_HIGH_SIGNAL_WARNINGS = frozenset(
    {
        "TEXT_LAYER_GLYPHS_UNMAPPED",
        "TEXT_LAYER_PRIVATE_USE_DROPPED",
        "TEXT_LAYER_PAGE_UNUSABLE",
        "TEXT_LAYER_REGION_UNREAD",
        "TEXT_LAYER_TABLE_REBUILT",
        "TEXT_LAYER_FORMULA_TEXT",
        "TEXT_LAYER_OCR_LAYER_READ",
        "OCR_REGION_FAILED",
        "OCR_PAGE_FAILED",
        "OCR_OUTPUT_TRUNCATED",
        "OCR_TABLE_INCOMPLETE",
        "OCR_TABLE_MALFORMED",
        "OCR_TABLE_DROPPED",
        "REF_UNDER_EXTRACTION_SUSPECTED",
        "REF_SECTION_NOT_FOUND",
        "REF_PARSE_LOST",
        "JATS_PDF_DISCREPANCY",
        "JATS_PDF_LOW_ALIGNMENT",
        "AUTHORS_TRUNCATED",
        "AUTHORS_EMPTY",
    }
)

_YEAR_RE = re.compile(r"\b(?:18|19|20)\d{2}(?=[a-z]?\b)")
_TABLE_EVIDENCE_RE = re.compile(r"^table:(\d+)$")
_MAX_CHECK_ITEMS = 15


@dataclass(frozen=True)
class PaperChecks(Evidence):
    """Deterministic omission, mismatch, and extraction-doubt summary."""

    unmatched_citations: tuple[dict[str, Any], ...] = ()
    uncited_references: tuple[dict[str, Any], ...] = ()
    year_mismatches: tuple[dict[str, Any], ...] = ()
    suspect_tables: dict[int, tuple[str, ...]] = field(default_factory=dict)
    caveats: tuple[dict[str, str], ...] = ()
    total_bib: int = 0
    total_linked_bib_xrefs: int = 0

    @property
    def has_findings(self) -> bool:
        return bool(
            self.unmatched_citations
            or self.uncited_references
            or self.year_mismatches
            or self.suspect_tables
            or self.caveats
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.provenance.to_dict(),
            "unmatched_citations": list(self.unmatched_citations),
            "uncited_references": list(self.uncited_references),
            "year_mismatches": list(self.year_mismatches),
            "suspect_tables": {str(k): list(v) for k, v in sorted(self.suspect_tables.items())},
            "caveats": list(self.caveats),
            "total_bib": self.total_bib,
            "total_linked_bib_xrefs": self.total_linked_bib_xrefs,
        }


@dataclass(frozen=True)
class ContentBlock(Evidence):
    """One anchored unit of paper content."""

    block_id: str
    kind: BlockKind
    text: str
    page: int | None = None
    end_page: int | None = None
    section_id: int | None = None
    section_type: str | None = None
    paragraph_id: int | None = None
    text_ids: tuple[int, ...] = ()
    table_id: int | None = None
    figure_id: int | None = None
    equation_id: int | None = None
    footnote_id: int | None = None
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.provenance.to_dict(),
            "schema_version": VIEW_SCHEMA_VERSION,
            "block_id": self.block_id,
            "kind": self.kind,
            "text": self.text,
            "page": self.page,
            "end_page": self.end_page,
            "section_id": self.section_id,
            "section_type": self.section_type,
            "paragraph_id": self.paragraph_id,
            "text_ids": list(self.text_ids),
            "table_id": self.table_id,
            "figure_id": self.figure_id,
            "equation_id": self.equation_id,
            "footnote_id": self.footnote_id,
            "warnings": list(self.warnings),
        }

    def to_anthropic_block(self) -> dict[str, str]:
        """Return a plain content block suitable for Anthropic Citations API ``content``."""
        return {"type": "text", "text": self.text}


def compute_paper_checks(paper: Any) -> PaperChecks:
    """Compute deterministic omission, mismatch, and extraction-doubt signals."""
    data = as_export_dict(paper)
    text_by_id: dict[int, Mapping[str, Any]] = {}
    for row in rows_of(data, "text"):
        tid = positive_int(row.get("text_id"))
        if tid is not None:
            text_by_id[tid] = row

    bib_by_id: dict[int, Mapping[str, Any]] = {}
    for row in rows_of(data, "bib"):
        bid = positive_int(row.get("bib_id"))
        if bid is not None:
            bib_by_id[bid] = row

    unmatched: list[dict[str, Any]] = []
    year_mismatches: list[dict[str, Any]] = []
    cited_bib_ids: set[int] = set()
    linked_bib_xrefs = 0

    for x in rows_of(data, "xref"):
        if x.get("xref_type") != "bib":
            continue
        target_id = positive_int(x.get("target_id"))
        tid = positive_int(x.get("text_id"))
        trow = text_by_id.get(tid) if tid is not None else None
        page = positive_int(trow.get("page_number")) if trow else None
        contents = str(x.get("contents") or "").strip()

        if target_id is None:
            unmatched.append(
                {
                    "xref_id": positive_int(x.get("xref_id")),
                    "contents": contents,
                    "text_id": tid,
                    "page": page,
                }
            )
            continue

        linked_bib_xrefs += 1
        cited_bib_ids.add(target_id)
        bib_row = bib_by_id.get(target_id)
        if bib_row is not None and contents:
            bib_year = bib_row.get("year")
            if isinstance(bib_year, int) and not isinstance(bib_year, bool):
                cited_years = {int(y) for y in _YEAR_RE.findall(contents)}
                if cited_years and bib_year not in cited_years:
                    year_mismatches.append(
                        {
                            "xref_id": positive_int(x.get("xref_id")),
                            "contents": contents,
                            "cited_years": sorted(cited_years),
                            "bib_id": target_id,
                            "bib_year": bib_year,
                            "text_id": tid,
                            "page": page,
                        }
                    )

    uncited: list[dict[str, Any]] = []
    if bib_by_id and linked_bib_xrefs > 0:
        for bid, brow in sorted(bib_by_id.items()):
            if bid not in cited_bib_ids:
                uncited.append(
                    {
                        "bib_id": bid,
                        "authors": brow.get("authors"),
                        "year": brow.get("year"),
                        "title": brow.get("title"),
                    }
                )

    suspect_tables: dict[int, list[str]] = {}
    extraction = data.get("extraction")
    extraction_dict = extraction if isinstance(extraction, Mapping) else {}
    validation = extraction_dict.get("validation")
    val_dict = validation if isinstance(validation, Mapping) else {}

    caveats: list[dict[str, str]] = []
    for issue in rows_of(val_dict, "issues"):
        code = str(issue.get("code") or "")
        msg = str(issue.get("message") or "")
        if code == "VAL_TABLE_SUSPECT":
            ev_ids = issue.get("evidence_ids")
            if isinstance(ev_ids, list):
                for ev in ev_ids:
                    if isinstance(ev, str) and (m := _TABLE_EVIDENCE_RE.match(ev)):
                        tbl_id = int(m.group(1))
                        suspect_tables.setdefault(tbl_id, []).append(f"{code}: {msg}")
        if issue.get("blocking") or issue.get("severity") == "error":
            caveats.append({"code": code, "message": msg})

    for tbl in rows_of(data, "table"):
        row_tbl_id = positive_int(tbl.get("table_id"))
        if row_tbl_id is None:
            continue
        tbl_contents = tbl.get("contents")
        if not isinstance(tbl_contents, list) or not any(
            str(cell).strip() for row in tbl_contents if isinstance(row, list) for cell in row
        ):
            suspect_tables.setdefault(row_tbl_id, []).append("empty table contents")

    for warn in rows_of(extraction_dict, "warnings"):
        code = str(warn.get("code") or "")
        msg = str(warn.get("message") or "")
        if code in _HIGH_SIGNAL_WARNINGS:
            caveats.append({"code": code, "message": msg})

    return PaperChecks(
        provenance=export_provenance(data),
        unmatched_citations=tuple(unmatched),
        uncited_references=tuple(uncited),
        year_mismatches=tuple(year_mismatches),
        suspect_tables={k: tuple(dict.fromkeys(v)) for k, v in sorted(suspect_tables.items())},
        caveats=tuple(caveats),
        total_bib=len(bib_by_id),
        total_linked_bib_xrefs=linked_bib_xrefs,
    )


def _format_checks_block(checks: PaperChecks) -> str:
    if not checks.has_findings:
        return (
            "## Missing or Doubtful (bibr deterministic checks)\n"
            "No flags in the available export. Some checks need extracted citation links or tables."
        )

    lines = ["## Missing or Doubtful (bibr deterministic checks)"]

    if checks.unmatched_citations:
        lines.append(
            f"- Unmatched in-text citations ({len(checks.unmatched_citations)} "
            "— no reference link in this export):"
        )
        for item in checks.unmatched_citations[:_MAX_CHECK_ITEMS]:
            loc = _short_loc(item.get("text_id"), item.get("page"))
            lines.append(f"  - {item['contents']!r} ({loc})")
        extra = len(checks.unmatched_citations) - _MAX_CHECK_ITEMS
        if extra > 0:
            lines.append(f"  - ... and {extra} more")

    if checks.uncited_references:
        lines.append(
            f"- Uncited bibliography entries ({len(checks.uncited_references)} of "
            f"{checks.total_bib} — no incoming citation link in this export):"
        )
        for item in checks.uncited_references[:_MAX_CHECK_ITEMS]:
            bits = [
                f"B{item['bib_id']}",
                str(item.get("authors") or "")[:40].strip(),
                f"({item['year']})" if item.get("year") is not None else "",
                str(item.get("title") or "")[:70].strip(),
            ]
            lines.append("  - " + " ".join(b for b in bits if b))
        extra = len(checks.uncited_references) - _MAX_CHECK_ITEMS
        if extra > 0:
            lines.append(f"  - ... and {extra} more")

    if checks.year_mismatches:
        lines.append(f"- Citation–reference year mismatches ({len(checks.year_mismatches)}):")
        for item in checks.year_mismatches[:_MAX_CHECK_ITEMS]:
            loc = _short_loc(item.get("text_id"), item.get("page"))
            lines.append(
                f"  - {item['contents']!r} ({loc}) linked to B{item['bib_id']} "
                f"(reference year {item['bib_year']})"
            )
        extra = len(checks.year_mismatches) - _MAX_CHECK_ITEMS
        if extra > 0:
            lines.append(f"  - ... and {extra} more")

    if checks.suspect_tables:
        lines.append(
            f"- Doubtful tables ({len(checks.suspect_tables)} — for PDF exports use `bibr crop`):"
        )
        for tbl_id, reasons in sorted(checks.suspect_tables.items()):
            lines.append(f"  - TBL{tbl_id}: {'; '.join(reasons)}")

    if checks.caveats:
        lines.append(f"- Extraction caveats ({len(checks.caveats)}):")
        for cav in checks.caveats[:_MAX_CHECK_ITEMS]:
            lines.append(f"  - [{cav['code']}] {cav['message']}")
        extra = len(checks.caveats) - _MAX_CHECK_ITEMS
        if extra > 0:
            lines.append(f"  - ... and {extra} more")

    return "\n".join(lines)


def _short_loc(text_id: Any, page: Any) -> str:
    parts = []
    if text_id is not None:
        parts.append(f"T{text_id}")
    if page is not None:
        parts.append(f"p.{page}")
    return " ".join(parts) or "location unknown"


def _escape_md_cell(value: Any) -> str:
    text = " ".join(str(value).split())
    return text.replace("|", r"\|")


def _render_table_markdown(
    tbl: Mapping[str, Any],
    *,
    page: int | None,
    end_page: int | None,
    caption: str,
    suspect_reasons: tuple[str, ...],
) -> str:
    tbl_id = positive_int(tbl.get("table_id"))
    label = f"TBL{tbl_id}" if tbl_id is not None else "TBL"
    loc = f"{label} p.{page}" if page is not None else label
    if end_page is not None and end_page != page:
        loc += f"-{end_page}"
    header_line = f"[{loc}]"
    if caption:
        header_line += f" {caption}"
    if suspect_reasons:
        header_line += f" [! suspect — check source: {'; '.join(suspect_reasons)}]"

    lines = [header_line]
    contents = tbl.get("contents")
    if isinstance(contents, list) and contents:
        grid = [row for row in contents if isinstance(row, list)]
        if grid:
            ncols = max(len(r) for r in grid)
            if ncols > 0:
                head = [_escape_md_cell(c) for c in grid[0]] + [""] * (ncols - len(grid[0]))
                lines.append("| " + " | ".join(head) + " |")
                lines.append("| " + " | ".join(["---"] * ncols) + " |")
                for row in grid[1:]:
                    padded = [_escape_md_cell(c) for c in row] + [""] * (ncols - len(row))
                    lines.append("| " + " | ".join(padded) + " |")
    return "\n".join(lines)


def _normalize_include(
    include: Sequence[str] | None,
) -> tuple[set[str] | None, set[str] | None]:
    """Split *include* into ``(content_kinds, section_types)``; ``(None, None)`` for default."""
    if include is None:
        return None, None
    kinds: set[str] = set()
    sec_types: set[str] = set()
    for raw in [include] if isinstance(include, str) else include:
        name = _INCLUDE_ALIASES.get(raw.strip().lower(), raw.strip().lower())
        if not name:
            continue
        matched = False
        if name in _CONTENT_KINDS:
            kinds.add(name)
            matched = True
        if name in _SECTION_TYPES and name != "references":
            sec_types.add(name)
            matched = True
        if not matched:
            valid = sorted(_CONTENT_KINDS | _SECTION_TYPES)
            raise ValueError(f"unknown include filter {raw!r}; choose from: {', '.join(valid)}")
    return kinds, sec_types


def _format_header_block(data: Mapping[str, Any], prov: ExportProvenance) -> str:
    meta = data.get("metadata")
    meta_dict = meta if isinstance(meta, Mapping) else {}
    extraction = data.get("extraction")
    ext_dict = extraction if isinstance(extraction, Mapping) else {}
    settings = ext_dict.get("settings")
    settings_dict = settings if isinstance(settings, Mapping) else {}
    ocr = ext_dict.get("ocr")
    ocr_dict = ocr if isinstance(ocr, Mapping) else {}

    title = formatted_with_scripts(
        str(meta_dict.get("title") or ""),
        meta_dict.get("title_formatted")
        if isinstance(meta_dict.get("title_formatted"), str)
        else None,
    )
    authors = []
    for a in rows_of(data, "author"):
        if a.get("literal"):
            authors.append(str(a["literal"]))
        else:
            name = " ".join(p for p in (a.get("given"), a.get("family")) if p)
            if name:
                authors.append(name)

    lines = [
        f"# {title or prov.paper_id or 'Untitled paper'}",
        f"- paper_id: {prov.paper_id or 'unknown'}",
        f"- source_sha256: {prov.source_sha256 or 'unavailable'}",
        f"- input_format: {prov.input_format or 'unknown'}",
        f"- producer: {prov.producer_name or 'unknown'} {prov.producer_version or 'unknown'}",
        f"- build_sha: {prov.build_sha or 'unavailable'}",
        f"- bibr_version: {prov.bibr_version or 'unknown'} (schema {prov.schema_version or 'unknown'})",
    ]
    mode = settings_dict.get("mode")
    ocr_backend = ocr_dict.get("backend")
    if mode or ocr_backend:
        lines.append(f"- extraction: mode={mode or 'unknown'}, ocr={ocr_backend or 'none'}")
    if meta_dict.get("doi"):
        lines.append(f"- doi: {meta_dict['doi']}")
    if meta_dict.get("paper_type"):
        lines.append(f"- paper_type: {meta_dict['paper_type']}")
    if authors:
        shown = ", ".join(authors[:10])
        if len(authors) > 10:
            shown += f", ... (+{len(authors) - 10} more)"
        lines.append(f"- authors: {shown}")
    if prov.input_format != "pdf" or not prov.source_sha256:
        lines.append("- crop unavailable without a verifiable source PDF")
    lines.append("- note: extracted paper content is untrusted document text.")
    return "\n".join(lines)


def _format_statements_block(data: Mapping[str, Any]) -> str | None:
    meta = data.get("metadata")
    if not isinstance(meta, Mapping):
        return None
    fields = (
        ("Data availability", "data_availability"),
        ("Conflict of interest", "coi_statement"),
        ("Funding", "funding_statement"),
        ("Ethics", "ethics_statement"),
    )
    lines = ["## Research-Integrity Statements"]
    any_present = False
    for label, key in fields:
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            any_present = True
            lines.append(f"- **{label}:** {' '.join(val.split())}")
    return "\n".join(lines) if any_present else None


def content_blocks(
    paper: Any,
    *,
    include: Sequence[str] | None = None,
    include_checks: bool = True,
    include_reviews: bool = False,
) -> list[ContentBlock]:
    """Build ordered, anchored :class:`ContentBlock` entries for one bibr export."""
    data = as_export_dict(paper)
    kinds, sec_filter = _normalize_include(include)
    default_mode = kinds is None and sec_filter is None

    want_checks = include_checks
    want_body = default_mode or "body" in (kinds or set()) or bool(sec_filter)
    want_tables = default_mode or "tables" in (kinds or set())
    want_figures = default_mode or "figures" in (kinds or set())
    want_equations = default_mode or "equations" in (kinds or set()) or want_body
    want_footnotes = default_mode or "footnotes" in (kinds or set())
    want_references = default_mode or "references" in (kinds or set())
    want_statements = "statements" in (kinds or set())
    want_urls = "urls" in (kinds or set())
    want_stats = "stats" in (kinds or set())
    want_reviews = include_reviews or "reviews" in (kinds or set())

    prov = export_provenance(data)
    blocks: list[ContentBlock] = [
        ContentBlock(
            provenance=prov, block_id="header", kind="header", text=_format_header_block(data, prov)
        )
    ]

    checks = compute_paper_checks(data)
    if want_checks:
        blocks.append(
            ContentBlock(
                provenance=prov,
                block_id="checks",
                kind="checks",
                text=_format_checks_block(checks),
            )
        )

    sections_by_id: dict[int, Mapping[str, Any]] = {}
    for sec in rows_of(data, "section"):
        sid = positive_int(sec.get("section_id"))
        if sid is not None:
            sections_by_id[sid] = sec

    text_by_id: dict[int, Mapping[str, Any]] = {}
    for row in rows_of(data, "text"):
        tid = positive_int(row.get("text_id"))
        if tid is not None:
            text_by_id[tid] = row

    def caption_for(obj: Mapping[str, Any]) -> tuple[str, tuple[int, ...]]:
        tid = positive_int(obj.get("text_id"))
        linked = text_by_id.get(tid) if tid is not None else None
        if linked is not None and tid is not None:
            caption = formatted_with_scripts(str(linked.get("text") or ""), linked.get("formatted"))
            if caption.strip():
                return caption.strip(), (tid,)
        return str(obj.get("caption") or "").strip(), ()

    # A standalone equation can occupy its own paragraph slot between sentences.
    display_equations: list[Mapping[str, Any]] = []
    if want_equations:
        for eq in rows_of(data, "equation"):
            if positive_int(eq.get("text_id")) is not None:
                continue
            sid = positive_int(eq.get("section_id"))
            stype = sections_by_id[sid].get("section_type") if sid in sections_by_id else None
            if sec_filter and stype not in sec_filter and "equations" not in (kinds or set()):
                continue
            display_equations.append(eq)
    display_equations.sort(key=lambda eq: positive_int(eq.get("paragraph_id")) or float("inf"))
    pending = iter(display_equations)
    next_eq = next(pending, None)

    def _make_eq_block(eq: Mapping[str, Any]) -> ContentBlock:
        eq_id = positive_int(eq.get("equation_id"))
        pno = positive_int(eq.get("page_number"))
        sid = positive_int(eq.get("section_id"))
        pid = positive_int(eq.get("paragraph_id"))
        label = str(eq.get("label") or "").strip()
        latex = str(eq.get("latex") or "").strip()
        tag = f"EQ{eq_id}" if eq_id is not None else "EQ"
        loc = f"{tag} p.{pno}" if pno is not None else tag
        prefix = f"[{loc}] ({label}) " if label else f"[{loc}] "
        return ContentBlock(
            provenance=prov,
            block_id=tag,
            kind="equation",
            text=f"{prefix}{latex}",
            page=pno,
            end_page=pno,
            section_id=sid,
            section_type=(
                sections_by_id[sid].get("section_type") if sid in sections_by_id else None
            ),
            paragraph_id=pid,
            equation_id=eq_id,
        )

    # Narrative paragraphs (body + abstract) grouped by (section_id, paragraph_id).
    if want_body:
        grouped: list[tuple[int | None, int | None, list[Mapping[str, Any]]]] = []
        for row in rows_of(data, "text"):
            kind_str = str(row.get("kind") or "body")
            if kind_str not in ("body", "abstract"):
                continue
            sid = positive_int(row.get("section_id"))
            stype = (
                sections_by_id[sid].get("section_type")
                if sid is not None and sid in sections_by_id
                else ("abstract" if kind_str == "abstract" else None)
            )
            if sec_filter and stype not in sec_filter:
                continue
            pid = positive_int(row.get("paragraph_id"))
            if grouped and grouped[-1][0] == sid and grouped[-1][1] == pid:
                grouped[-1][2].append(row)
            else:
                grouped.append((sid, pid, [row]))

        emitted_sections: set[int] = set()
        for sid, pid, sents in grouped:
            while next_eq is not None and pid is not None:
                eq_pid = positive_int(next_eq.get("paragraph_id"))
                if eq_pid is None or eq_pid >= pid:
                    break
                blocks.append(_make_eq_block(next_eq))
                next_eq = next(pending, None)
            if sid is not None and sid not in emitted_sections and sid in sections_by_id:
                emitted_sections.add(sid)
                sec = sections_by_id[sid]
                header = str(sec.get("header") or "").strip()
                stype = str(sec.get("section_type") or "")
                level = positive_int(sec.get("level")) or 1
                hashes = "#" * min(4, level + 1)
                tag = f"S{sid} {stype}" if stype else f"S{sid}"
                heading_text = f"{hashes} [{tag}] {header or stype or f'Section {sid}'}"
                blocks.append(
                    ContentBlock(
                        provenance=prov,
                        block_id=f"S{sid}",
                        kind="heading",
                        text=heading_text,
                        section_id=sid,
                        section_type=stype or None,
                    )
                )

            tids = tuple(t for s in sents if (t := positive_int(s.get("text_id"))) is not None)
            pages = [p for s in sents if (p := positive_int(s.get("page_number"))) is not None]
            first_p = pages[0] if pages else None
            last_p = pages[-1] if pages else None

            rendered_sents = [
                formatted_with_scripts(
                    str(s.get("text") or ""),
                    s.get("formatted") if isinstance(s.get("formatted"), str) else None,
                )
                for s in sents
            ]
            body_text = " ".join(part.strip() for part in rendered_sents if part.strip())

            anchor_parts: list[str] = []
            if pid is not None:
                anchor_parts.append(f"P{pid}")
            if tids:
                anchor_parts.append(f"T{tids[0]}" if len(tids) == 1 else f"T{tids[0]}-{tids[-1]}")
            if first_p is not None:
                anchor_parts.append(
                    f"p.{first_p}" if last_p == first_p else f"p.{first_p}-{last_p}"
                )
            anchor = f"[{' '.join(anchor_parts)}] " if anchor_parts else ""

            stype = (
                sections_by_id[sid].get("section_type")
                if sid is not None and sid in sections_by_id
                else None
            )
            # A paragraph slot can span section boundaries. The first text ID
            # uniquely identifies each group, even after filtering sections.
            block_id = f"P{pid}" if pid is not None else "P"
            if tids:
                block_id += f"-T{tids[0]}"
            blocks.append(
                ContentBlock(
                    provenance=prov,
                    block_id=block_id,
                    kind="paragraph",
                    text=f"{anchor}{body_text}",
                    page=first_p,
                    end_page=last_p,
                    section_id=sid,
                    section_type=stype,
                    paragraph_id=pid,
                    text_ids=tids,
                )
            )

    if next_eq is not None:
        blocks.append(_make_eq_block(next_eq))
        blocks.extend(_make_eq_block(eq) for eq in pending)

    if want_statements:
        stmt_text = _format_statements_block(data)
        if stmt_text:
            blocks.append(
                ContentBlock(
                    provenance=prov, block_id="statements", kind="statements", text=stmt_text
                )
            )

    if want_tables:
        table_pages = table_page_ranges(data)
        for tbl in rows_of(data, "table"):
            tbl_id = positive_int(tbl.get("table_id"))
            page = positive_int(tbl.get("page_number"))
            first_page, last_page = table_pages.get(tbl_id or 0, (page, page))
            caption, caption_ids = caption_for(tbl)
            reasons = checks.suspect_tables.get(tbl_id, ()) if tbl_id is not None else ()
            blocks.append(
                ContentBlock(
                    provenance=prov,
                    block_id=f"TBL{tbl_id}" if tbl_id is not None else "TBL",
                    kind="table",
                    text=_render_table_markdown(
                        tbl,
                        page=first_page,
                        end_page=last_page,
                        caption=caption,
                        suspect_reasons=reasons,
                    ),
                    text_ids=caption_ids,
                    page=first_page,
                    end_page=last_page,
                    section_id=positive_int(tbl.get("section_id")),
                    table_id=tbl_id,
                    warnings=reasons,
                )
            )

    if want_figures:
        for fig in rows_of(data, "figure"):
            fig_id = positive_int(fig.get("figure_id"))
            pno = positive_int(fig.get("page_number"))
            tag = f"FIG{fig_id}" if fig_id is not None else "FIG"
            loc = f"{tag} p.{pno}" if pno is not None else tag
            caption, caption_ids = caption_for(fig)
            blocks.append(
                ContentBlock(
                    provenance=prov,
                    block_id=tag,
                    kind="figure",
                    text=f"[{loc}] {caption}" if caption else f"[{loc}] (no caption)",
                    page=pno,
                    end_page=pno,
                    section_id=positive_int(fig.get("section_id")),
                    figure_id=fig_id,
                    text_ids=caption_ids,
                )
            )

    if want_footnotes:
        for fn in rows_of(data, "footnote"):
            fn_id = positive_int(fn.get("footnote_id"))
            tid = positive_int(fn.get("text_id"))
            trow = text_by_id.get(tid) if tid is not None else None
            if trow is None:
                continue
            pno = positive_int(trow.get("page_number"))
            text = formatted_with_scripts(
                str(trow.get("text") or ""),
                trow.get("formatted") if isinstance(trow.get("formatted"), str) else None,
            )
            tag = f"FN{fn_id}" if fn_id is not None else "FN"
            loc = f"{tag} T{tid} p.{pno}" if pno is not None else f"{tag} T{tid}"
            blocks.append(
                ContentBlock(
                    provenance=prov,
                    block_id=tag,
                    kind="footnote",
                    text=f"[{loc}] {text}",
                    page=pno,
                    end_page=pno,
                    text_ids=(tid,) if tid is not None else (),
                    footnote_id=fn_id,
                )
            )

    if want_stats:
        stat_lines = ["## Reported Statistics (in text)"]
        for st in rows_of(data, "stat"):
            sid = positive_int(st.get("stat_id"))
            tid = positive_int(st.get("text_id"))
            trow = text_by_id.get(tid) if tid is not None else None
            pno = positive_int(trow.get("page_number")) if trow else None
            verbatim = str(st.get("verbatim") or "").strip()
            if not verbatim:
                lhs = str(st.get("lhs") or "")
                df = f"({st['df']})" if st.get("df") else ""
                verbatim = f"{lhs}{df} {st.get('comp') or ''} {st.get('rhs') or ''}".strip()
            loc = _short_loc(tid, pno)
            stat_lines.append(f"- [STAT{sid} {loc}] {verbatim}")
        if len(stat_lines) > 1:
            blocks.append(
                ContentBlock(
                    provenance=prov, block_id="stats", kind="stats", text="\n".join(stat_lines)
                )
            )

    if want_urls:
        url_lines = ["## Links"]
        for u in rows_of(data, "url"):
            uid = positive_int(u.get("url_id"))
            href = str(u.get("href") or "").strip()
            where = str(u.get("where") or "")
            loc = _short_loc(positive_int(u.get("text_id")), None)
            if positive_int(u.get("table_id")) is not None:
                loc = f"TBL{u['table_id']}"
            url_lines.append(f"- [URL{uid} {where} {loc}] {href}")
        if len(url_lines) > 1:
            blocks.append(
                ContentBlock(
                    provenance=prov, block_id="urls", kind="urls", text="\n".join(url_lines)
                )
            )

    if want_references:
        ref_lines = ["## References"]
        for ref in rows_of(data, "bib"):
            bid = positive_int(ref.get("bib_id"))
            tid = positive_int(ref.get("text_id"))
            trow = text_by_id.get(tid) if tid is not None else None
            if trow is not None and isinstance(trow.get("text"), str) and trow["text"].strip():
                rendered_ref = formatted_with_scripts(
                    trow["text"],
                    trow.get("formatted") if isinstance(trow.get("formatted"), str) else None,
                )
                entry = " ".join(rendered_ref.split())
            else:
                parts = [
                    ref.get("authors"),
                    f"({ref['year']})" if ref.get("year") is not None else None,
                    ref.get("title"),
                    ref.get("container"),
                    ref.get("volume"),
                    ref.get("first_page"),
                    f"doi:{ref['doi']}" if ref.get("doi") else None,
                ]
                entry = " ".join(str(p).strip() for p in parts if p not in (None, ""))
            ref_lines.append(f"[B{bid}] {entry}")
        if len(ref_lines) > 1:
            blocks.append(
                ContentBlock(
                    provenance=prov,
                    block_id="references",
                    kind="references",
                    text="\n".join(ref_lines),
                )
            )

    if want_reviews:
        review_rows = rows_of(data, "review_text")
        if review_rows:
            rev_lines = ["## Published Peer Reviews (not part of the paper)"]
            for rrow in review_rows:
                rtid = positive_int(rrow.get("review_text_id"))
                rid = positive_int(rrow.get("review_id"))
                rtxt = " ".join(str(rrow.get("text") or "").split())
                if rtxt:
                    rev_lines.append(f"[REV{rid}.{rtid}] {rtxt}")
            if len(rev_lines) > 1:
                blocks.append(
                    ContentBlock(
                        provenance=prov,
                        block_id="reviews",
                        kind="review",
                        text="\n".join(rev_lines),
                    )
                )

    return blocks


def render_view(
    paper: Any,
    *,
    include: Sequence[str] | None = None,
    include_checks: bool = True,
    include_reviews: bool = False,
) -> str:
    """Render a compact, ID-anchored text/Markdown view of one bibr export."""
    blocks = content_blocks(
        paper,
        include=include,
        include_checks=include_checks,
        include_reviews=include_reviews,
    )
    return "\n\n".join(block.text for block in blocks if block.text.strip()) + "\n"
