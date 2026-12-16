"""Export ids for the paper's structure (v13.0).

The pipeline gives each figure caption, table caption and footnote a synthetic
section of its own (``PaperSection.synthetic_kind``), and keeps display
equations as sentences flagged ``is_display_formula``. In the v13 export:

- Captions and footnotes have no synthetic sections: their sentences stay in
  ``text[]`` with ``section_id: null`` and ``kind: "caption"`` / ``"footnote"``.
- Display equations leave ``text[]`` entirely and become ``equation[]`` rows
  (preserving ``section_id`` and ``paragraph_id`` for reading-order alignment),
  and remaining ``text[]`` rows are renumbered contiguously from 1.
- Every structural id (``section_id``, ``text_id``, ``figure_id``, ``table_id``,
  ``footnote_id``, ``equation_id``, ``supplement_id``) is a 1-based position in
  document order, and ``xref[].target_id`` resolves across all seven target
  tables whenever a matching row exists.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar

from bibr.export.models import EquationExport, FootnoteExport

if TYPE_CHECKING:
    from collections.abc import Sequence

    from bibr.paper_contents import (
        PaperContents,
        PaperFigure,
        PaperSection,
        PaperSentence,
        PaperTable,
        PaperXref,
    )

_Float = TypeVar("_Float", bound="PaperFigure | PaperTable")

# Trailing LaTeX \tag{1} or printed equation number "(1)", "(2a)", "(A.1)".
_TAG_RE = re.compile(r"\\tag\{([^}]+)\}\s*$")
_EQ_NUM_RE = re.compile(r"(?:^|\s)\(\s*([0-9]+[a-zA-Z]?|[A-Z]\.[0-9]+[a-zA-Z]?)\s*\)\s*$")
# Leading section number on a heading, e.g. "2. Methods", "2.1 Participants", "A.1 Proofs".
_SEC_NUM_RE = re.compile(
    r"^\s*(?:Section\s+|Appendix\s+)?([0-9]+(?:\.[0-9]+)*|[A-Z](?:\.[0-9]+)+)\b",
    re.IGNORECASE,
)
# Reference number/label inside an xref's printed text ("Eq. (3)", "Section 2.1", "Data S1").
_XREF_SEC_NUM_RE = re.compile(r"\b([0-9]+(?:\.[0-9]+)*|[A-Z](?:\.[0-9]+)+)\b")
_XREF_EQ_LABEL_RE = re.compile(r"\(?\s*([0-9]+[a-zA-Z]?|[A-Z]\.[0-9]+[a-zA-Z]?)\s*\)?")
_XREF_SUPP_LABEL_RE = re.compile(r"\b(S[0-9]+[a-zA-Z]?|[0-9]+[a-zA-Z]?)\b", re.IGNORECASE)


def _extract_equation_label(latex: str) -> str | None:
    """Extract a printed equation label (e.g. '1', '2a', 'A.1') if present."""
    if not latex:
        return None
    m = _TAG_RE.search(latex)
    if m:
        cleaned = m.group(1).strip().strip("()")
        return cleaned or None
    m = _EQ_NUM_RE.search(latex)
    if m:
        return m.group(1).strip()
    return None


def _norm_label(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = re.sub(r"\s+", " ", raw).strip().lower()
    return cleaned or None


@dataclass(frozen=True)
class ExportIds:
    """Maps the pipeline's ids to the export's, and holds the rows in export order."""

    sections: list[PaperSection]
    sentences: list[PaperSentence]
    figures: list[PaperFigure]
    tables: list[PaperTable]
    footnotes: list[FootnoteExport]
    equations: list[EquationExport]
    _section: dict[int, int]
    _text: dict[int, int]
    _figure: dict[int, int]
    _table: dict[int, int]
    _synthetic: frozenset[int]
    _first_text_id: dict[int, int]
    _footnote_by_text_id: dict[int, int]
    _footnote_internal_text_ids: frozenset[int]
    _caption_internal_text_ids: frozenset[int]
    _equation_by_label: dict[str, int]
    _section_by_number: dict[str, int]
    _supplement_by_label: dict[str, int]
    _supplement_count: int

    def section_id(self, internal: int | None) -> int | None:
        """Exported id of a section; None for the root, a synthetic or an unknown one."""
        return None if internal is None else self._section.get(internal)

    def text_id(self, internal: int | None) -> int | None:
        """Exported 1-based text_id for an internal sentence id; None if dropped/unknown."""
        return None if internal is None else self._text.get(internal)

    def figure_id(self, internal: int) -> int | None:
        return self._figure.get(internal)

    def table_id(self, internal: int) -> int | None:
        return self._table.get(internal)

    def float_section_id(self, item: PaperFigure | PaperTable) -> int | None:
        """The section a figure or table is printed in."""
        if item.section_id in self._synthetic:
            return self.section_id(item._body_section_id)
        return self.section_id(item.section_id)

    def caption_text_id(self, item: PaperFigure | PaperTable) -> int | None:
        """The exported text row holding a figure's or table's caption."""
        if item.section_id in self._synthetic:
            return self._first_text_id.get(item.section_id)
        return None

    def is_footnote_text(self, internal_text_id: int) -> bool:
        return internal_text_id in self._footnote_internal_text_ids

    def is_caption_text(self, internal_text_id: int) -> bool:
        return internal_text_id in self._caption_internal_text_ids

    def target_id(self, xref: PaperXref) -> int | None:
        """The exported row an in-text reference points at, if any."""
        xtype = xref.xref_type
        if xtype == "bib":
            return xref.xref_id or None
        if xtype == "figure":
            return self._figure.get(xref.xref_id)
        if xtype == "table":
            return self._table.get(xref.xref_id)
        if xtype in ("foot", "footnote"):
            return self._footnote_by_text_id.get(xref.xref_id)
        if xtype == "equation":
            return self._resolve_equation(xref)
        if xtype == "section":
            return self._resolve_section(xref)
        if xtype in ("supplementary", "supplement"):
            return self._resolve_supplement(xref)
        return None

    def _resolve_equation(self, xref: PaperXref) -> int | None:
        if not self.equations:
            return None
        # First match explicit label extracted from contents ("Eq. (2a)", "Equation 1").
        contents = xref.contents or ""
        for m in _XREF_EQ_LABEL_RE.finditer(contents):
            key = _norm_label(m.group(1))
            if key and key in self._equation_by_label:
                return self._equation_by_label[key]
        if xref.xref_id > 0:
            key = str(xref.xref_id)
            if key in self._equation_by_label:
                return self._equation_by_label[key]
            # Positional fallback only when no equation carries an explicit label.
            if not self._equation_by_label and 1 <= xref.xref_id <= len(self.equations):
                return xref.xref_id
        return None

    def _resolve_section(self, xref: PaperXref) -> int | None:
        if not self._section_by_number:
            return None
        contents = xref.contents or ""
        m = _XREF_SEC_NUM_RE.search(contents)
        if m:
            key = m.group(1).lower()
            if key in self._section_by_number:
                return self._section_by_number[key]
        if xref.xref_id > 0:
            key = str(xref.xref_id)
            if key in self._section_by_number:
                return self._section_by_number[key]
        return None

    def _resolve_supplement(self, xref: PaperXref) -> int | None:
        if self._supplement_count == 0:
            return None
        contents = xref.contents or ""
        norm_full = _norm_label(contents)
        if norm_full and norm_full in self._supplement_by_label:
            return self._supplement_by_label[norm_full]
        for m in _XREF_SUPP_LABEL_RE.finditer(contents):
            tok = m.group(1).lower()
            for candidate in (tok, f"s{tok}" if not tok.startswith("s") else tok[1:]):
                if candidate in self._supplement_by_label:
                    return self._supplement_by_label[candidate]
        if xref.xref_id > 0:
            for candidate in (str(xref.xref_id), f"s{xref.xref_id}"):
                if candidate in self._supplement_by_label:
                    return self._supplement_by_label[candidate]
            if not self._supplement_by_label and 1 <= xref.xref_id <= self._supplement_count:
                return xref.xref_id
        return None


def export_ids(contents: PaperContents) -> ExportIds:
    """Work out every structural id the export publishes for ``contents``."""
    synthetic = {s.section_id: s for s in contents.sections if s.synthetic_kind}

    # Separate display equations from text sentences; remap text_ids contiguously 1..N.
    text_sentences = [s for s in contents.sentences if not s.is_display_formula]
    formula_sentences = [s for s in contents.sentences if s.is_display_formula]
    text_map = {s.text_id: pos for pos, s in enumerate(text_sentences, start=1)}

    # Track internal text_ids per section for document ordering and caption/footnote ownership.
    held_internal: dict[int, list[int]] = {}
    held_exported: dict[int, list[int]] = {}
    for sentence in text_sentences:
        held_internal.setdefault(sentence.section_id, []).append(sentence.text_id)
        held_exported.setdefault(sentence.section_id, []).append(text_map[sentence.text_id])
    first_internal_text_id = {
        section_id: min(text_ids) for section_id, text_ids in held_internal.items()
    }
    first_exported_text_id = {
        section_id: min(text_ids) for section_id, text_ids in held_exported.items()
    }

    body = [s for s in contents.sections if s.section_id != 0 and s.section_id not in synthetic]
    sections = _document_order(body, first_internal_text_id)
    section_map = {s.section_id: position for position, s in enumerate(sections, start=1)}
    figures = _float_order(contents.figures)
    tables = _float_order(contents.tables)

    footnotes: list[FootnoteExport] = []
    footnote_by_text_id: dict[int, int] = {}
    footnote_internal_text_ids: set[int] = set()
    caption_internal_text_ids: set[int] = set()

    for section in synthetic.values():
        if section.section_id not in held_internal:
            continue
        if section.synthetic_kind == "footnote":
            footnote_id = len(footnotes) + 1
            footnotes.append(
                FootnoteExport(
                    footnote_id=footnote_id,
                    label=(section.footnote_label or "").strip() or None,
                    text_id=first_exported_text_id[section.section_id],
                )
            )
            for internal_tid in held_internal[section.section_id]:
                footnote_by_text_id[internal_tid] = footnote_id
                footnote_internal_text_ids.add(internal_tid)
        else:
            # Synthetic figure/table caption sections.
            caption_internal_text_ids.update(held_internal[section.section_id])

    # Supplement captions also sit in text[].
    for supp in getattr(contents, "supplements", ()) or ():
        if supp.text_id is not None and supp.text_id in text_map:
            caption_internal_text_ids.add(supp.text_id)

    # Display equations become first-class equation[] rows.
    equations: list[EquationExport] = []
    equation_by_label: dict[str, int] = {}
    for pos, sent in enumerate(formula_sentences, start=1):
        label = _extract_equation_label(sent.text)
        equations.append(
            EquationExport(
                equation_id=pos,
                label=label,
                latex=sent.text,
                section_id=section_map.get(sent.section_id),
                paragraph_id=sent.paragraph_id if sent.paragraph_id >= 1 else None,
                text_id=None,
                page_number=sent.page_number
                if (sent.page_number and sent.page_number >= 1)
                else None,
            )
        )
        norm = _norm_label(label)
        if norm and norm not in equation_by_label:
            equation_by_label[norm] = pos

    # Section lookup by leading heading number ("2", "2.1", "A.1").
    section_by_number: dict[str, int] = {}
    for pos, sec in enumerate(sections, start=1):
        if not sec.header:
            continue
        m = _SEC_NUM_RE.match(sec.header)
        if m:
            num = m.group(1).lower()
            if num not in section_by_number:
                section_by_number[num] = pos

    # Supplement lookup by printed label ("Data S1", "S1", "1").
    supplements = getattr(contents, "supplements", ()) or ()
    supplement_by_label: dict[str, int] = {}
    for pos, supp in enumerate(supplements, start=1):
        norm = _norm_label(supp.label)
        if norm:
            supplement_by_label.setdefault(norm, pos)
            m = _XREF_SUPP_LABEL_RE.search(supp.label or "")
            if m:
                supplement_by_label.setdefault(m.group(1).lower(), pos)

    return ExportIds(
        sections=sections,
        sentences=text_sentences,
        figures=figures,
        tables=tables,
        footnotes=footnotes,
        equations=equations,
        _section=section_map,
        _text=text_map,
        _figure={f.figure_id: position for position, f in enumerate(figures, start=1)},
        _table={t.table_id: position for position, t in enumerate(tables, start=1)},
        _synthetic=frozenset(synthetic),
        _first_text_id=first_exported_text_id,
        _footnote_by_text_id=footnote_by_text_id,
        _footnote_internal_text_ids=frozenset(footnote_internal_text_ids),
        _caption_internal_text_ids=frozenset(caption_internal_text_ids),
        _equation_by_label=equation_by_label,
        _section_by_number=section_by_number,
        _supplement_by_label=supplement_by_label,
        _supplement_count=len(supplements),
    )


def _float_order(items: Sequence[_Float]) -> list[_Float]:
    """Figures or tables in document order: by page, then in the order listed.

    Label-less figure and table references fall back to this order
    (``xref_utils``), so a reference resolved by position lands on the row with
    that position.
    """
    return [
        item
        for _, item in sorted(
            enumerate(items), key=lambda pair: (pair[1].page_number or 0, pair[0])
        )
    ]


def _document_order(
    sections: list[PaperSection], first_text_id: dict[int, int]
) -> list[PaperSection]:
    """Sort sections by where their text starts; ties keep the list order.

    A section's text starts at its own first sentence or its first
    descendant's, whichever comes first. A section with no text anywhere below
    it (a heading whose paragraphs went to its subsections, or the title once
    its sentences moved into a synthesized Abstract) stays right after the
    section listed before it. The list is in reading order, with each section
    ``implicit_sections`` synthesizes inserted where its text is, so an empty
    heading keeps its place behind those; a section a stage appended (the
    positional Abstract, added after the body) is put back by its text.
    """
    children: dict[int, list[PaperSection]] = {}
    for section in sections:
        children.setdefault(section.parent_section_id or 0, []).append(section)

    starts: dict[int, int | None] = {}

    def start(section: PaperSection, seen: set[int]) -> int | None:
        if section.section_id in starts:
            return starts[section.section_id]
        if section.section_id in seen:  # a cycle in the parent links
            return None
        seen.add(section.section_id)
        found = [first_text_id[section.section_id]] if section.section_id in first_text_id else []
        found += [
            child_start
            for child in children.get(section.section_id, [])
            if (child_start := start(child, seen)) is not None
        ]
        starts[section.section_id] = min(found, default=None)
        return starts[section.section_id]

    keys: dict[int, tuple[int, int]] = {}
    previous = 0
    for index, section in enumerate(sections):
        section_start = start(section, set())
        previous = previous if section_start is None else section_start
        keys[section.section_id] = (previous, index)
    return sorted(sections, key=lambda s: keys[s.section_id])
