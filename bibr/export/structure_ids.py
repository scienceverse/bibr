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
from bibr.structure.equation_labels import EQUATION_LABEL, display_label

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

# Leading section number on a heading, e.g. "2. Methods", "2.1 Participants", "A.1 Proofs".
_SEC_NUM_RE = re.compile(
    r"^\s*(?:Section\s+|Appendix\s+)?([0-9]+(?:\.[0-9]+)*|[A-Z](?:\.[0-9]+)+)\b",
    re.IGNORECASE,
)
# Reference number/label inside an xref's printed text ("Eq. (3)", "Section 2.1", "Data S1").
_XREF_SEC_NUM_RE = re.compile(r"\b([0-9]+(?:\.[0-9]+)*|[A-Z](?:\.[0-9]+)+)\b")
_XREF_EQ_LABEL_RE = re.compile(EQUATION_LABEL)
_XREF_SUPP_LABEL_RE = re.compile(r"\b(S[0-9]+[a-zA-Z]?|[0-9]+[a-zA-Z]?)\b", re.IGNORECASE)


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
    _equation_by_text_id: dict[int, int]
    _equation_by_label: dict[str, int | None]
    _section_by_number: dict[str, int | None]
    _supplement: dict[int, int]
    _supplement_by_label: dict[str, int]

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
        # A supplied XML ID takes precedence even if its row is missing.
        # Only unanchored mentions can fall back to printed labels.
        native = xref.native_target_id
        if native == 0:
            return None
        if xtype == "equation":
            if native is not None:
                return self._equation_by_text_id.get(native)
            return self._resolve_equation(xref)
        if xtype == "section":
            if native is not None:
                return self.section_id(native)
            return self._resolve_section(xref)
        if xtype in ("supplementary", "supplement"):
            if native is not None:
                return self._supplement.get(native)
            return self._resolve_supplement(xref)
        return None

    def _resolve_equation(self, xref: PaperXref) -> int | None:
        if not self.equations:
            return None
        # Detected lists have one label per member, all sharing a span.
        # A native mention without a target can supply a single label.
        label = xref.equation_label
        if label is None:
            labels = _XREF_EQ_LABEL_RE.finditer(xref.contents or "")
            first = next(labels, None)
            if first is not None and next(labels, None) is None:
                label = first.group()
        label = (label or str(xref.xref_id)).lower()
        if self._equation_by_label or not label.isdecimal():
            return self._equation_by_label.get(label)
        if 1 <= xref.xref_id <= len(self.equations):
            return xref.xref_id
        return None

    def _resolve_section(self, xref: PaperXref) -> int | None:
        # A missing subsection 2.1 must not turn into a link to section 2.
        match = _XREF_SEC_NUM_RE.search(xref.contents or "")
        key = match.group(1).lower() if match else str(xref.xref_id)
        return self._section_by_number.get(key)

    def _resolve_supplement(self, xref: PaperXref) -> int | None:
        if not self._supplement:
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
            if not self._supplement_by_label and 1 <= xref.xref_id <= len(self._supplement):
                return xref.xref_id
        return None


def export_ids(contents: PaperContents) -> ExportIds:
    """Work out every structural id the export publishes for ``contents``."""
    synthetic = {s.section_id: s for s in contents.sections if s.synthetic_kind}

    # Separate display equations from text sentences; remap text_ids contiguously 1..N.
    text_sentences = [s for s in contents.sentences if not s.is_display_formula]
    formula_sentences = [s for s in contents.sentences if s.is_display_formula]
    text_map = {s.text_id: pos for pos, s in enumerate(text_sentences, start=1)}

    # A display equation can be a section's first or only content, but
    # only text[] rows can own a caption or a footnote.
    held_internal: dict[int, list[int]] = {}
    first_internal_text_id: dict[int, int] = {}
    first_exported_text_id: dict[int, int] = {}
    for sentence in contents.sentences:
        sid = sentence.section_id
        tid = sentence.text_id
        first_internal_text_id.setdefault(sid, tid)
        if not sentence.is_display_formula:
            held_internal.setdefault(sid, []).append(tid)
            first_exported_text_id.setdefault(sid, text_map[tid])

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
    equation_by_label: dict[str, int | None] = {}
    for pos, sent in enumerate(formula_sentences, start=1):
        label = sent.formula_label or display_label(sent.text)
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
        if norm:
            # Numbering can restart in appendices. An ambiguous label is
            # still a label, so it must also disable positional guessing.
            equation_by_label[norm] = pos if norm not in equation_by_label else None

    # A separately printed JATS label leaves the title used for classification intact.
    section_by_number: dict[str, int | None] = {}
    for pos, sec in enumerate(sections, start=1):
        m = _SEC_NUM_RE.match(sec.section_label or sec.header or "")
        if m:
            num = m.group(1).lower()
            section_by_number[num] = pos if num not in section_by_number else None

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
        _equation_by_text_id={s.text_id: pos for pos, s in enumerate(formula_sentences, 1)},
        _equation_by_label=equation_by_label,
        _section_by_number=section_by_number,
        _supplement_by_label=supplement_by_label,
        _supplement={s.supplement_id: pos for pos, s in enumerate(supplements, 1)},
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
    section listed before it, but never ahead of its parent. The list is in
    reading order, with each section ``implicit_sections`` synthesizes inserted
    where its text is, so an empty heading keeps its place behind those; a
    section a stage appended (the positional Abstract, added after the body) is
    put back by its text.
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
        if section_start is None:
            previous = max(previous, keys.get(section.parent_section_id or 0, (0, 0))[0])
        else:
            previous = section_start
        keys[section.section_id] = (previous, index)
    return sorted(sections, key=lambda s: keys[s.section_id])
