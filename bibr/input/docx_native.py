"""Native DOCX parser: python-docx Document → PaperContents.

Heading levels come directly from Word styles (``Title``,
``Heading 1``-``Heading 6``) and outline levels, giving a faithful multi-level
hierarchy at parse time. A manuscript whose headings were bolded by hand has
neither: there a short paragraph bold throughout is a level-1 heading, and in
any document a paragraph reading "References" heads the reference list, as
does a reference manager's generated list under no heading (#215,
:mod:`bibr.input.heading_cues`). This depth is intentionally **not** preserved
in the final output: the shared post-parse stage runs ``assign_hierarchy_from_top_level``
(``pipeline/stages/post_parse.py``), which canonicalizes every *unnumbered*
heading to the IMRaD 1-2 level shape — the same structure the PDF path
produces — so DOCX and PDF outputs stay uniform. Only numbered headings
("2.3.1 …") keep deeper levels. See
docs/superpowers/specs/2026-06-15-docx-hierarchy-flattening-issue.md.

Mirrors :class:`bibr.structure.pdf_parser.PDFParser`'s public surface
(``parse``, ``_deferred_texts``, ``apply_segmentation``,
``create_content_sections``) so the existing pipeline orchestrator can
dispatch on file type without further branching.
"""

from __future__ import annotations

import base64
import io
import logging
import re
from bisect import bisect_left
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pandas as pd

from bibr.input.docx_footnotes import (
    load_endnote_styles as _load_endnote_styles,
)
from bibr.input.docx_footnotes import (
    load_endnotes as _load_endnotes,
)
from bibr.input.docx_footnotes import (
    load_footnote_styles as _load_footnote_styles,
)
from bibr.input.docx_footnotes import (
    load_footnotes as _load_footnotes,
)
from bibr.input.docx_front import MAX_HEADING_CHARS, OpeningPages, OpeningRow
from bibr.input.docx_omml import omml_to_text as _omml_to_text
from bibr.input.docx_references import (
    ReferenceParagraph,
    is_reference_list_heading,
    reference_entries,
)
from bibr.input.heading_cues import (
    REFERENCES_HEADER,
    labels_a_title_page_part,
    names_reference_list,
    opens_the_body,
    reads_as_bold_heading,
    reads_as_float_label,
    reads_as_outline_heading,
    reads_as_reference_heading,
    starts_as_caption,
)
from bibr.input.sentence_offsets import SentenceIndex
from bibr.paper_contents import (
    CanonicalSection,
    PaperContents,
    PaperFigure,
    PaperFigurePart,
    PaperSection,
    PaperSentence,
    PaperTable,
    PaperTablePart,
    PaperURLLink,
    PaperXref,
)
from bibr.processing_warnings import ProcessingWarning, WarningCode
from bibr.structure.assembler import DeferredText, DocumentAssembler
from bibr.structure.equation_labels import PARENTHESIZED_LABEL
from bibr.structure.float_labels import FIGURE_WORD, SUPPLEMENT_WORD, TABLE_WORD, caption_label
from bibr.structure.html_table import rendered_size as _rendered_size
from bibr.structure.section_tree import infer_level_from_numbering
from bibr.structure.xref_utils import detect_caption_xrefs, detect_xrefs
from bibr.utils.frame_html import frame_html
from bibr.utils.inline_markup import BOLD, ITALIC, SUB, SUP, StyledText
from bibr.utils.text import YEARISH_RE, CollapsedLength, normalize_unicode

if TYPE_CHECKING:
    from docx.document import Document as WordDocument
    from docx.opc.part import Part
    from docx.oxml.table import CT_Tbl, CT_Tc
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    from lxml.etree import _Element

    from bibr.extract.front_role_features import FrontRegion

logger = logging.getLogger(__name__)

# A caption paragraph that opens with a figure or table word, labelled or not.
_FIGURE_CAPTION_START_RE = re.compile(
    rf"{SUPPLEMENT_WORD}?{FIGURE_WORD}(?![A-Za-z])", re.IGNORECASE
)
_TABLE_CAPTION_START_RE = re.compile(rf"{SUPPLEMENT_WORD}?{TABLE_WORD}(?![A-Za-z])", re.IGNORECASE)

# OOXML namespaces — used for XPath into paragraph trees.
_NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
}

# Run-level children that end the run of text they sit in without carrying any
# text of their own: an explicit line/page/column break, a tab, and the legacy
# carriage return. Concatenating around them fuses the words on either side.
_RUN_SEPARATORS: frozenset[str] = frozenset(
    {
        f"{{{_NS['w']}}}br",
        f"{{{_NS['w']}}}tab",
        f"{{{_NS['w']}}}cr",
    }
)

# Inline containers whose content is paragraph text: hyperlinks, tracked
# insertions and moves, content controls (Word's citation tool and Mendeley
# Cite put each citation in one; its runs sit under w:sdtContent), simple
# fields, smart tags, custom XML and bidi embeddings. Their text was dropped,
# so "(Smith, 2020)" vanished from the sentence citing it. Deleted text
# (w:del, w:moveFrom) stays out.
_INLINE_WRAPPERS: frozenset[str] = frozenset(
    f"{{{_NS['w']}}}{tag}"
    for tag in (
        "hyperlink",
        "ins",
        "moveTo",
        "sdt",
        "sdtContent",
        "fldSimple",
        "smartTag",
        "customXml",
        "dir",
        "bdo",
    )
)
_W_R = f"{{{_NS['w']}}}r"
_DELETED_RUNS = frozenset(f"{{{_NS['w']}}}{tag}" for tag in ("del", "moveFrom"))
_W_DRAWING = f"{{{_NS['w']}}}drawing"
_A_BLIP = f"{{{_NS['a']}}}blip"
_M_OMATH = f"{{{_NS['m']}}}oMath"
_W_TXBX_CONTENT = f"{{{_NS['w']}}}txbxContent"
_W_PICT = f"{{{_NS['w']}}}pict"
_MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"
_MC_ALTERNATE_CONTENT = f"{{{_MC}}}AlternateContent"
_MC_CHOICE = f"{{{_MC}}}Choice"
_MC_FALLBACK = f"{{{_MC}}}Fallback"
_W_T = f"{{{_NS['w']}}}t"
_W_BR = f"{{{_NS['w']}}}br"
_W_CR = f"{{{_NS['w']}}}cr"
_W_TAB = f"{{{_NS['w']}}}tab"
_W_STYLE = f"{{{_NS['w']}}}style"
_W_STYLE_ID = f"{{{_NS['w']}}}styleId"
_W_TYPE = f"{{{_NS['w']}}}type"
_W_DEFAULT = f"{{{_NS['w']}}}default"
_W_NAME = f"{{{_NS['w']}}}name"
_W_BASED_ON = f"{{{_NS['w']}}}basedOn"
_ON = frozenset({"1", "true", "on"})  # true ST_OnOff values

# Table grid limits. gridSpan is a free integer that python-docx's row.cells
# repeated a cell for, one copy per column, so a 36 KB file spanning 2e9
# columns ran for days; it is read as at most this wide, as the HTML table
# reader caps colspan.
_MAX_GRID_SPAN = 1000
# A table over the per-table limit, or one taking the document past a
# per-document one, is dropped with a warning. Clamped spans still multiply: a
# 50-byte cell fills 1,000 columns, and a few-byte vMerge continuation repeats
# the merged cell, text included, across its full width. A table's grid cells
# are rows x widest row plus _COLUMN_CELLS per column: pandas pays per column
# what it pays for some 20 cells, and a 36 KB one-row table 1,000,000 columns
# wide took three minutes. The document limit bounds table work to a minute or
# two. The table HTML is limited by its rendered size: every grid cell that
# repeats a merged cell's text writes it again, escaped (pandas turns "&" into
# "&amp;"), with some _CELL_MARKUP_CHARS of markup, and one character past
# U+00FF or U+FFFF makes the whole string 2 or 4 bytes a character (PEP 393).
# Counting raw characters let ten kilobytes of "&" and emoji merged across a
# table render to over a gigabyte.
_MAX_TABLE_CELLS = 1_000_000
_MAX_DOCUMENT_TABLE_CELLS = 4_000_000
_COLUMN_CELLS = 100
_CELL_MARKUP_CHARS = 16
_MAX_DOCUMENT_TABLE_BYTES = 64 * 1024 * 1024
_W_VAL = f"{{{_NS['w']}}}val"
_GRID_BEFORE = f"{{{_NS['w']}}}trPr/{{{_NS['w']}}}gridBefore"
_TBL_HEADER = f"{{{_NS['w']}}}trPr/{{{_NS['w']}}}tblHeader"
_GRID_SPAN = f"{{{_NS['w']}}}tcPr/{{{_NS['w']}}}gridSpan"
_V_MERGE = f"{{{_NS['w']}}}tcPr/{{{_NS['w']}}}vMerge"

# Figure limits. Every picture showing one image part got its own base64 copy,
# though the package stores the image once: a 1 MB file gave 300 figures and
# 412 MiB of image data. The copy is now shared, but the export still writes it
# once per figure, so image data is counted per figure. Past the validator's
# 128 MiB ceiling on the whole package, which distinct images cannot pass,
# figures keep their caption without an image. Pictures past the first
# _MAX_FIGURES are dropped.
_MAX_FIGURES = 1000
_MAX_FIGURE_IMAGE_BYTES = 128 * 1024 * 1024

_HEADING_STYLE_LEVELS: dict[str, int] = {
    "Title": 1,
    "Heading 1": 1,
    "Heading 2": 2,
    "Heading 3": 3,
    "Heading 4": 4,
    "Heading 5": 5,
    "Heading 6": 6,
    # python-docx normalises some style names — accept both spellings
    "heading 1": 1,
    "heading 2": 2,
    "heading 3": 3,
    "heading 4": 4,
    "heading 5": 5,
    "heading 6": 6,
    # The heading reference managers insert above the list they generate.
    "EndNote Bibliography Title": 1,
    "Citavi Bibliography Heading": 1,
}

# Paragraph styles reference managers give each entry of the list they
# generate: Word's own and the one Zotero and Mendeley use, EndNote's and
# Citavi's. A style based on one of them counts too.
_BIBLIOGRAPHY_STYLES: frozenset[str] = frozenset(
    {"Bibliography", "EndNote Bibliography", "Citavi Bibliography Entry"}
)

# The field instruction of a generated reference list: EndNote's
# "ADDIN EN.REFLIST", Zotero's "ADDIN ZOTERO_BIBL", Mendeley's "ADDIN Mendeley
# Bibliography CSL_BIBLIOGRAPHY", Citavi's, Papers' and Word's own BIBLIOGRAPHY
# field. Only the first words are read: a citation field's instruction carries
# the cited works' titles, which can hold any word.
_BIBLIOGRAPHY_FIELD_RE = re.compile(
    r"\s*(?:ADDIN\s+(?:EN\.REFLIST|ZOTERO_BIBL|Mendeley\s+Bibliography|CSL_BIBLIOGRAPHY"
    r"|CITAVI\.BIBLIOGRAPHY|PAPERS2_BIBLIOGRAPHY)|BIBLIOGRAPHY)\b",
    re.IGNORECASE,
)

# Heading styles that do not show the author used heading styles for the
# sections: the paper's title, and the heading a reference manager inserts.
_TITLE_STYLES = frozenset({"Title", "Subtitle"})

_NON_SECTION_HEADING_STYLES = frozenset(
    {"Title", "Subtitle", "EndNote Bibliography Title", "Citavi Bibliography Heading"}
)

# Fewer styled headings than this leave the hand-bolded ones to find the
# sections: in a PsyArXiv sample, a lone "Heading 1" Abstract or appendix
# heading otherwise left a whole manuscript with one or two sections.
_MIN_STYLED_HEADINGS = 3

_W_OUTLINE_LVL = f"{{{_NS['w']}}}pPr/{{{_NS['w']}}}outlineLvl"
_W_JC = f"{{{_NS['w']}}}pPr/{{{_NS['w']}}}jc"
_W_PAGE_BREAK_BEFORE = f"{{{_NS['w']}}}pPr/{{{_NS['w']}}}pageBreakBefore"
_W_PPR_SECT_PR = f"{{{_NS['w']}}}pPr/{{{_NS['w']}}}sectPr"
# Where a page ended when Word last laid the document out.
_W_RENDERED_BREAK = f"{{{_NS['w']}}}lastRenderedPageBreak"
_W_NO_BREAK_HYPHEN = f"{{{_NS['w']}}}noBreakHyphen"
_W_RPR_SZ = f"{{{_NS['w']}}}rPr/{{{_NS['w']}}}sz"
_W_RPR_VANISH = f"{{{_NS['w']}}}rPr/{{{_NS['w']}}}vanish"
_W_DEFAULT_RPR = "/".join(f"{{{_NS['w']}}}{tag}" for tag in ("docDefaults", "rPrDefault"))
_W_RPR_B = f"{{{_NS['w']}}}rPr/{{{_NS['w']}}}b"
_W_R_STYLE = f"{{{_NS['w']}}}rPr/{{{_NS['w']}}}rStyle"
_W_RPR_I = f"{{{_NS['w']}}}rPr/{{{_NS['w']}}}i"
_W_RPR_VERT_ALIGN = f"{{{_NS['w']}}}rPr/{{{_NS['w']}}}vertAlign"
_W_T = f"{{{_NS['w']}}}t"
_W_P = f"{{{_NS['w']}}}p"
_W_FLD_CHAR = f"{{{_NS['w']}}}fldChar"
_W_FLD_CHAR_TYPE = f"{{{_NS['w']}}}fldCharType"
_W_INSTR_TEXT = f"{{{_NS['w']}}}instrText"
_W_FLD_SIMPLE = f"{{{_NS['w']}}}fldSimple"
_W_INSTR = f"{{{_NS['w']}}}instr"


@dataclass(slots=True)
class _ParagraphBlock:
    paragraph: Paragraph
    # None means no picture. An empty list marks a linked or dropped
    # picture that participates in caption placement but emits no figure.
    images: list[Part] | None = None


@dataclass(slots=True)
class _TableBlock:
    table: Table


@dataclass(slots=True)
class _MathBlock:
    element: _Element


_Block = _ParagraphBlock | _TableBlock | _MathBlock


def _iter_blocks(doc: WordDocument) -> list[_Block]:
    """Yield body paragraphs, tables, and block-level OMML in document order."""
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    out: list[_Block] = []

    def walk(parent) -> None:
        for child in parent.iterchildren():
            if isinstance(child, CT_P):
                out.append(_ParagraphBlock(Paragraph(child, doc)))
            elif isinstance(child, CT_Tbl):
                out.append(_TableBlock(Table(child, doc)))
            elif child.tag == f"{{{_NS['m']}}}oMathPara":
                out.append(_MathBlock(child))
            elif child.tag == f"{{{_NS['w']}}}sdt":
                # Structured document tag (content control). Word wraps whole
                # blocks in these — cover pages, abstract boxes, citation
                # fields, entire bibliographies generated by its reference
                # manager. Only the body's direct children were walked, so
                # every paragraph inside one was invisible to the parse. The
                # payload lives under ``w:sdtContent``; the surrounding
                # ``w:sdtPr`` properties carry no document text.
                for sdt_child in child.iterchildren():
                    if sdt_child.tag == f"{{{_NS['w']}}}sdtContent":
                        walk(sdt_child)

    walk(doc.element.body)
    return out


def _heading_level_from_style(style_name: str | None) -> int | None:
    """Return depth from Word style name, or ``None`` if not a heading."""
    if not style_name:
        return None
    return _HEADING_STYLE_LEVELS.get(style_name)


def _run_children(run_el):
    """A run's children, with each ``mc:AlternateContent`` (how Word 2010+
    stores a text box or shape) replaced by what its ``mc:Choice`` holds; its
    ``mc:Fallback`` is the same content again, in the VML older readers use."""
    for child in run_el.iterchildren():
        if child.tag != _MC_ALTERNATE_CONTENT:
            yield child
            continue
        chosen = next(child.iterchildren(_MC_CHOICE), None)
        if chosen is None:
            chosen = next(child.iterchildren(_MC_FALLBACK), None)
        if chosen is not None:
            yield from chosen.iterchildren()


def _decimal(el, default: int) -> int:
    """The ``w:val`` number of a decimal-number element, or *default* when it
    is absent or not a number."""
    if el is None:
        return default
    try:
        return int(el.get(_W_VAL))
    except (TypeError, ValueError):
        return default


def _is_tbl_header(tr) -> bool:
    """Whether ``w:tr`` carries an active ``<w:tblHeader/>`` row property."""
    el = tr.find(_TBL_HEADER)
    if el is None:
        return False
    val = el.get(_W_VAL)
    return val is None or val.lower() in _ON


def _table_header_row_count(tbl: CT_Tbl) -> int:
    """Count leading consecutive ``<w:tblHeader/>`` rows in *tbl*."""
    count = 0
    for tr in tbl.tr_lst:
        if not _is_tbl_header(tr):
            break
        count += 1
    return count


def _table_rows(tbl: CT_Tbl) -> list[list[tuple[CT_Tc | None, int]]]:
    """Each ``w:tr`` of a table as ``(w:tc | None, columns)`` pairs: the cell
    whose text fills that many grid columns of the row (``None`` represents
    leading blank grid columns declared by ``<w:gridBefore>``).

    Mirrors horizontal ``gridSpan`` and vertical ``vMerge`` continuations in
    linear time without recursion, inserting leading empty cells for
    ``<w:gridBefore>`` so cells remain aligned to their true grid columns and
    recording every spanned grid column for ``vMerge`` continuation lookup.
    """
    rows: list[list[tuple[CT_Tc | None, int]]] = []
    above: dict[int, tuple[CT_Tc, int]] = {}
    for tr in tbl.tr_lst:
        row: list[tuple[CT_Tc | None, int]] = []
        here: dict[int, tuple[CT_Tc, int]] = {}
        grid_before = min(max(_decimal(tr.find(_GRID_BEFORE), 0), 0), _MAX_GRID_SPAN)
        if grid_before:
            row.append((None, grid_before))
        offset = grid_before
        for tc in tr.tc_lst:
            span = min(max(_decimal(tc.find(_GRID_SPAN), 1), 1), _MAX_GRID_SPAN)
            v_merge = tc.find(_V_MERGE)
            if v_merge is not None and v_merge.get(_W_VAL, "continue") == "continue":
                prev = above.get(offset)
                cell: tuple[CT_Tc, int] = (prev[0], span) if prev is not None else (tc, span)
            else:
                cell = (tc, span)
            for col in range(offset, offset + span):
                here[col] = cell
            row.append(cell)
            offset += span
        rows.append(row)
        above = here
    return rows


class _Styles:
    """A document's paragraph styles, each looked up once.

    python-docx searches the whole styles part on every ``paragraph.style`` and
    every ``base_style`` step, so the parse cost paragraphs x styles: a 56 KB
    file of 10,000 paragraphs and 10,000 styles took 52 s. A paragraph's style
    is found as python-docx finds it: the first style with the id its
    ``w:pStyle`` names if that is a paragraph style, else the last default
    paragraph style.
    """

    def __init__(self, doc) -> None:
        self._by_id: dict[str, Any] = {}  # w:style elements
        self._default: Any = None
        for style in doc.styles.element.iterchildren(_W_STYLE):
            style_id = style.get(_W_STYLE_ID)
            if style_id is not None:
                self._by_id.setdefault(style_id, style)
            if style.get(_W_TYPE) == "paragraph" and style.get(_W_DEFAULT) in _ON:
                self._default = style
        defaults = doc.styles.element.find(_W_DEFAULT_RPR)
        # The type size of text that no style sizes; Word's own is 10 points.
        self.default_size = (defaults is not None and _size_value(defaults)) or 10.0
        self._resolved: dict[str | None, _StyleTraits] = {}
        self._bold: dict[str | None, bool | None] = {}
        self._italic: dict[str | None, bool | None] = {}
        self._values: dict[tuple[Any, str | None], Any] = {}

    def of(self, paragraph) -> tuple[str | None, bool]:
        """A paragraph's style name, and whether that is Word's Caption style
        or one based on it (pandoc's "Table Caption" and "Image Caption")."""
        traits = self.traits(paragraph)
        return traits.name, traits.caption

    def traits(self, paragraph) -> _StyleTraits:
        """What a paragraph's style says about it (see :class:`_StyleTraits`)."""
        style_id = paragraph._p.style
        resolved = self._resolved.get(style_id)
        if resolved is None:
            style = self._by_id.get(style_id) if style_id else None
            if style is None or style.get(_W_TYPE) != "paragraph":
                style = self._default
            resolved = self._resolved[style_id] = _StyleTraits(
                name=_style_name(style),
                caption=self._based_on_any(style, frozenset({"Caption"})),
                bibliography=self._based_on_any(style, _BIBLIOGRAPHY_STYLES),
                outline_level=self._inherited(style, _outline_level) or None,
                bold=bool(self._inherited(style, _bold_value)),
            )
        return resolved

    def bold(self, style_id: str | None) -> bool | None:
        """Whether the style with *style_id* (and the styles it is based on)
        sets bold: ``None`` when none of them says."""
        if style_id not in self._bold:
            style = self._by_id.get(style_id) if style_id else None
            self._bold[style_id] = self._inherited(style, _bold_value)
        return self._bold[style_id]

    def italic(self, style_id: str | None) -> bool | None:
        """Whether the style with *style_id* (and the styles it is based on)
        sets italic: ``None`` when none of them says."""
        if style_id not in self._italic:
            style = self._by_id.get(style_id) if style_id else None
            self._italic[style_id] = self._inherited(style, _italic_value)
        return self._italic[style_id]

    def value(self, style_id: str | None, read) -> Any:
        """What *read* finds on the style with *style_id* or, that being silent,
        on the styles it is based on. No such style reads as the default
        paragraph style."""
        key = (read, style_id)
        if key not in self._values:
            style = self._by_id.get(style_id) if style_id else None
            self._values[key] = self._inherited(self._default if style is None else style, read)
        return self._values[key]

    def _chain(self, style):
        """*style* and the styles it is based on, nearest first."""
        for _ in range(8):  # base-style chains are short; a malformed cycle must end
            if style is None:
                return
            yield style
            based_on = style.find(_W_BASED_ON)
            style = None if based_on is None else self._by_id.get(based_on.get(_W_VAL))

    def _based_on_any(self, style, names: frozenset[str]) -> bool:
        return any(_style_name(link) in names for link in self._chain(style))

    def _inherited(self, style, read):
        """The first value *read* finds along *style*'s base-style chain."""
        for link in self._chain(style):
            value = read(link)
            if value is not None:
                return value
        return None


@dataclass(frozen=True)
class _StyleTraits:
    """What a paragraph style says about the paragraphs that use it."""

    name: str | None
    # Word's Caption style or one based on it.
    caption: bool
    # A reference manager's bibliography entry style or one based on it.
    bibliography: bool
    # The heading level its outline level gives (1-based), or None for body text.
    outline_level: int | None
    # Whether its text is bold.
    bold: bool


def _on(el) -> bool:
    """An ST_OnOff toggle element's value: present without ``w:val`` is on."""
    value = el.get(_W_VAL)
    return value is None or value.lower() in _ON


def _bold_value(el) -> bool | None:
    """Whether a style or run's own properties set bold (``None`` when silent)."""
    b = el.find(_W_RPR_B)
    return None if b is None else _on(b)


def _italic_value(el) -> bool | None:
    """Whether a style or run's own properties set italic (``None`` when silent)."""
    i = el.find(_W_RPR_I)
    return None if i is None else _on(i)


def _size_value(el) -> float | None:
    """The type size a style or run sets, in points (``w:sz`` counts halves).
    Word sets type in 1 to 1638 points; another value sets nothing."""
    sz = el.find(_W_RPR_SZ)
    try:
        size = 0.0 if sz is None else float(sz.get(_W_VAL)) / 2
    except (TypeError, ValueError):
        return None
    return size if 1 <= size <= 1638 else None


def _hidden_value(el) -> bool | None:
    """Whether a style or run's own properties set hidden text (``None`` when silent)."""
    vanish = el.find(_W_RPR_VANISH)
    return None if vanish is None else _on(vanish)


def _is_hidden(run, style_id: str | None, styles: _Styles) -> bool:
    """Whether a run is hidden text, which Word does not print: set on the run,
    else by its character style, else by the style of its paragraph."""
    hidden = _hidden_value(run)
    if hidden is None and (r_style := run.find(_W_R_STYLE)) is not None:
        hidden = styles.value(r_style.get(_W_VAL), _hidden_value)
    if hidden is None:
        hidden = styles.value(style_id, _hidden_value)
    return bool(hidden)


def _alignment(el) -> str | None:
    """The alignment a paragraph or style sets ("center", "both", ...)."""
    jc = el.find(_W_JC)
    return None if jc is None else jc.get(_W_VAL)


def _starts_a_page(el) -> bool | None:
    """Whether a paragraph or style sets a page break before the paragraph."""
    toggle = el.find(_W_PAGE_BREAK_BEFORE)
    return None if toggle is None else _on(toggle)


def _run_style(run, styles: _Styles) -> int:
    """A run's inline formatting (bibr.utils.inline_markup bits): italic and
    bold set on the run, else by its character style; super- and subscript
    from its vertical alignment. A paragraph style's own italic or bold is
    the paragraph's typeface, not inline formatting, and is not read."""
    r_style = run.find(_W_R_STYLE)
    style_id = r_style.get(_W_VAL) if r_style is not None else None
    style = 0
    bold = _bold_value(run)
    if bold is None and style_id is not None:
        bold = styles.bold(style_id)
    if bold:
        style |= BOLD
    italic = _italic_value(run)
    if italic is None and style_id is not None:
        italic = styles.italic(style_id)
    if italic:
        style |= ITALIC
    vert = run.find(_W_RPR_VERT_ALIGN)
    if vert is not None:
        value = (vert.get(_W_VAL) or "").lower()
        if value == "superscript":
            style |= SUP
        elif value == "subscript":
            style |= SUB
    return style


def _outline_level(el) -> int | None:
    """The heading level a paragraph or style's ``w:outlineLvl`` gives, 1-based:
    outline levels 0-8 are headings (deeper than 6, the deepest heading style,
    read as 6), and 9 is body text, read as 0. ``None`` when it sets none."""
    lvl = el.find(_W_OUTLINE_LVL)
    if lvl is None:
        return None
    try:
        value = int(lvl.get(_W_VAL))
    except (TypeError, ValueError):
        return None
    if 0 <= value <= 8:
        return min(value + 1, 6)
    return 0 if value == 9 else None


def _heading_level(
    paragraph,
    traits: _StyleTraits,
    text: str | None = None,
    *,
    title_page: bool = False,
    text_getter=None,
) -> int | None:
    """A paragraph's heading level from its style name or its outline level
    (its own, else its style's), or ``None`` for body text.

    A caption set in the Title or Subtitle style ("Table S1: ...") is body
    text. An outline level alone makes a heading only of text that reads as
    one, and none on the title page: templates and pasted text leave outline
    levels on reference entries and bylines.
    """
    level = _heading_level_from_style(traits.name)
    if level is not None:
        if traits.name in _TITLE_STYLES:
            resolved_text = (
                text_getter() if text is None and text_getter is not None else (text or "")
            )
            if starts_as_caption(resolved_text):
                return None
        return level
    own = _outline_level(paragraph._p)
    level = (own if own is not None else traits.outline_level) or None
    if level is None:
        return None
    if title_page:
        return None
    resolved_text = text_getter() if text is None and text_getter is not None else (text or "")
    if not reads_as_outline_heading(resolved_text):
        return None
    return level


def _is_bold_throughout(p, styles: _Styles, traits: _StyleTraits) -> bool:
    """Whether every run of a paragraph's text is bold: set on the run, else by
    its character style, else by the paragraph style."""
    seen = False
    for run in _wrapped_runs(p):
        if not any(t.text and t.text.strip() for t in run.iterchildren(_W_T)):
            continue
        seen = True
        bold = _bold_value(run)
        if bold is None:
            r_style = run.find(_W_R_STYLE)
            if r_style is not None:
                bold = styles.bold(r_style.get(_W_VAL))
        if not (traits.bold if bold is None else bold):
            return False
    return seen


def _field_bibliography_paragraphs(body) -> set:
    """The ``w:p`` elements holding the text of a reference manager's generated
    reference list field (``_BIBLIOGRAPHY_FIELD_RE``).

    A complex field runs from a ``begin`` to an ``end`` field character, often
    across paragraphs: EndNote opens "ADDIN EN.REFLIST" in the first entry's
    paragraph and closes it in the last. Its instruction comes before the
    ``separate`` character and its displayed result after it. Fields nest
    (citations inside a list), so the open fields are kept as a stack.
    """
    out: set = set()
    # Per open field: its instruction so far, and once separated whether it
    # is a reference list.
    stack: list[tuple[list[str], list[bool]]] = []
    open_lists = 0  # separated reference-list fields on the stack
    for el in body.iter(_W_FLD_CHAR, _W_INSTR_TEXT, _W_FLD_SIMPLE, _W_T):
        tag = el.tag
        if tag == _W_FLD_CHAR:
            kind = el.get(_W_FLD_CHAR_TYPE)
            if kind == "begin":
                stack.append(([], []))
            elif kind == "separate" and stack and not stack[-1][1]:
                is_list = bool(_BIBLIOGRAPHY_FIELD_RE.match("".join(stack[-1][0])))
                stack[-1][1].append(is_list)
                open_lists += is_list
            elif kind == "end" and stack:
                _, separated = stack.pop()
                open_lists -= bool(separated and separated[0])
        elif tag == _W_INSTR_TEXT:
            # Only the first words name the field; a citation's instruction
            # holds whole records, so stop collecting once there are enough.
            if stack and not stack[-1][1] and sum(map(len, stack[-1][0])) < 200:
                stack[-1][0].append(el.text or "")
        elif tag == _W_FLD_SIMPLE:
            if _BIBLIOGRAPHY_FIELD_RE.match(el.get(_W_INSTR) or ""):
                paragraph = next(el.iterancestors(_W_P), None)
                if paragraph is not None:
                    out.add(paragraph)
        elif open_lists and el.text and el.text.strip():
            paragraph = next(el.iterancestors(_W_P), None)
            if paragraph is not None:
                out.add(paragraph)
    return out


def _style_name(style) -> str | None:
    """A ``w:style``'s name as python-docx shows it ("heading 1" as "Heading 1")."""
    from docx.styles import BabelFish

    name = None if style is None else style.find(_W_NAME)
    value = None if name is None else name.get(_W_VAL)
    return None if value is None else BabelFish.internal2ui(value)


def _visible_picture_blips(p: CT_P) -> Iterator[_Element]:
    """Visit visible pictures once, including raster fallbacks for native charts."""
    if next(p.iter(_A_BLIP), None) is None:
        return

    def walk(el: _Element, in_drawing: bool) -> Iterator[_Element]:
        for child in el.iterchildren():
            tag = child.tag
            if tag in _DELETED_RUNS:
                continue
            if tag == _MC_ALTERNATE_CONTENT:
                # A chart or 3D model can have its only image in the fallback.
                # If both branches have a picture, emit just the preferred one.
                choice = next(child.iterchildren(_MC_CHOICE), None)
                if choice is not None:
                    pictures = walk(choice, in_drawing)
                    first = next(pictures, None)
                    if first is not None:
                        yield first
                        yield from pictures
                        continue
                fallback = next(child.iterchildren(_MC_FALLBACK), None)
                if fallback is not None:
                    yield from walk(fallback, in_drawing)
            elif tag == _A_BLIP and in_drawing:
                yield child
            elif in_drawing or tag == _W_DRAWING:
                yield from walk(child, True)

    for run in _wrapped_runs(p):
        yield from walk(run, False)


def _display_math_text(omath_para_el) -> str:
    """A display equation's text: each ``m:oMath`` in the ``m:oMathPara``, read
    once. An equation nested in another is read as part of the outer one: read
    again on its own, a nest 250 deep turned 1 MB of math into 250 MB."""
    return " ".join(
        _omml_to_text(om)
        for om in omath_para_el.iter(_M_OMATH)
        if next(om.iterancestors(_M_OMATH), None) is None
    ).strip()


def _paragraph_text(p: CT_P) -> str:
    """A ``w:p``'s text as python-docx's ``CT_P.text`` reads it, but with the
    runs inside inline wrappers: that read only direct runs and hyperlinks, so
    a title in a content control lost the heading, and a caption numbered by a
    simple field lost its number."""
    return "".join(run.text for run in _wrapped_runs(p))


def _cell_paragraph_text(p: CT_P) -> str:
    """Paragraph text inside a table cell, preserving ``m:oMath`` and ``w:noBreakHyphen``
    while keeping python-docx's ``run.text`` newline/tab conventions."""
    parts: list[str] = []
    w_nbh = f"{{{_NS['w']}}}noBreakHyphen"
    m_omath_para = f"{{{_NS['m']}}}oMathPara"

    def walk(el) -> None:
        for child in el.iterchildren():
            tag = child.tag
            if tag == _W_R:
                for sub in child:
                    stag = sub.tag
                    if stag == _W_T:
                        if sub.text:
                            parts.append(sub.text)
                    elif stag == w_nbh:
                        parts.append("-")
                    elif stag in (_W_BR, _W_CR):
                        parts.append("\n")
                    elif stag == _W_TAB:
                        parts.append("\t")
                    elif stag == _M_OMATH and (math := _omml_to_text(sub)):
                        parts.append(math)
            elif tag == _M_OMATH:
                if math := _omml_to_text(child):
                    parts.append(math)
            elif tag == m_omath_para:
                if math := _display_math_text(child):
                    parts.append(math)
            elif tag in _INLINE_WRAPPERS:
                walk(child)

    walk(p)
    return "".join(parts)


def _line_texts(p) -> tuple[str, ...]:
    """A paragraph's text split at its explicit line breaks (Shift+Enter, a
    legacy carriage return); tabs read as spaces, page breaks are ignored."""
    lines: list[list[str]] = [[]]
    for node in p.iter(_W_T, _W_BR, _W_CR, _W_TAB):
        if node.tag == _W_T:
            lines[-1].append(node.text or "")
        elif node.tag == _W_TAB:
            lines[-1].append(" ")
        elif node.tag == _W_CR or node.get(_W_TYPE) in (None, "textWrapping"):
            lines.append([])
    return tuple(line for line in (" ".join("".join(parts).split()) for parts in lines) if line)


def _wrapped_runs(el):
    """The ``w:r`` children of *el* and of the inline wrappers in it, in order."""
    for child in el.iterchildren():
        if child.tag == _W_R:
            yield child
        elif child.tag in _INLINE_WRAPPERS:
            yield from _wrapped_runs(child)


def _runs_and_math(el):
    """The ``w:r`` runs and inline equations of *el* and of the inline wrappers
    in it, in order."""
    for child in el.iterchildren():
        if child.tag in (_W_R, _M_OMATH):
            yield child
        elif child.tag in _INLINE_WRAPPERS:
            yield from _runs_and_math(child)


def _run_child_text(el) -> str:
    """The text one child of a run prints, breaks aside."""
    if el.tag == _W_T:
        return normalize_unicode(el.text or "")
    if el.tag == _W_NO_BREAK_HYPHEN:
        return "-"
    if el.tag == _W_TAB:
        return " "
    return _omml_to_text(el) if el.tag == _M_OMATH else ""


def _section_ends_a_page(p) -> bool:
    """Whether a section ends with a paragraph and the next one opens a page.
    How a section starts is said in its own properties, which come at its end."""
    own = p.find(_W_PPR_SECT_PR)
    if own is None:
        return False
    following = next(iter(own.xpath("following::w:sectPr[1]")), None)
    kind = None if following is None else following.find(_W_TYPE)
    return kind is None or kind.get(_W_VAL) not in ("continuous", "nextColumn")


def _opening_label(paragraph, traits: _StyleTraits, row: OpeningRow) -> str:
    """The layout model's label for a row: a title or heading by its style, or
    by bold type throughout, unless it is as long as a paragraph of text."""
    text = row.text
    if len(text) > MAX_HEADING_CHARS:
        return "text"
    if traits.name == "Title":
        return "doc_title"
    if _heading_level(paragraph, traits, text) is not None:
        return "paragraph_title"
    return "paragraph_title" if row.bold and reads_as_bold_heading(text) else "text"


def _nearest_block(blocks: list[_Block], index: int, step: int) -> int | None:
    """Index of the nearest block in the given direction, skipping empty paragraphs."""
    index += step
    while 0 <= index < len(blocks):
        block = blocks[index]
        if not (
            isinstance(block, _ParagraphBlock)
            and not _paragraph_text(block.paragraph._p).strip()
            and block.images is None
        ):
            return index
        index += step
    return None


def _caption_candidate(
    blocks: list[_Block], index: int, styles: _Styles, *, for_table: bool
) -> CT_P | None:
    """A Caption-styled paragraph beside a float, without a picture of its own."""
    block = blocks[index]
    if not isinstance(block, _ParagraphBlock):
        return None
    paragraph = block.paragraph
    if not styles.of(paragraph)[1] or block.images is not None:
        return None
    text = _paragraph_text(paragraph._p).strip()
    if not text:
        return None
    if not for_table:
        return None if _TABLE_CAPTION_START_RE.match(text) else paragraph._p
    if _FIGURE_CAPTION_START_RE.match(text):
        return None
    if not _TABLE_CAPTION_START_RE.match(text):
        # An unlabelled caption directly under a picture belongs to the picture.
        previous = _nearest_block(blocks, index, -1)
        if previous is not None:
            prior = blocks[previous]
            if isinstance(prior, _ParagraphBlock) and prior.images:
                return None
    return paragraph._p


def _pair_captions(
    blocks: list[_Block],
    indices: Iterable[int],
    styles: _Styles,
    *,
    for_table: bool,
    taken: set[CT_P],
) -> dict[int, CT_P]:
    """Pair each table or picture block with a neighbouring caption paragraph.

    A caption between two floats could belong to either. Try the side most of
    the unambiguous captions sit on first. Ties prefer above for tables and
    below for figures. Each paragraph can caption only one float.
    """
    above: dict[int, CT_P] = {}
    below: dict[int, CT_P] = {}
    for index in indices:
        for side, step in ((above, -1), (below, 1)):
            neighbour = _nearest_block(blocks, index, step)
            if neighbour is None:
                continue
            candidate = _caption_candidate(blocks, neighbour, styles, for_table=for_table)
            if candidate is not None and candidate not in taken:
                side[index] = candidate
    # A shared candidate contributes one vote on each side, cancelling out.
    prefer_above = len(above) > len(below) or (for_table and len(above) == len(below))
    captions: dict[int, CT_P] = {}
    for side in (above, below) if prefer_above else (below, above):
        for index, caption in side.items():
            if index not in captions and caption not in taken:
                captions[index] = caption
                taken.add(caption)
    return captions


class DocxParser:
    """Parses DOCX bytes directly into a :class:`PaperContents`.

    Sentence segmentation is deferred — call :meth:`apply_segmentation`
    after :meth:`parse` with externally-produced segments, identical to
    :class:`PDFParser`.
    """

    def __init__(self, docx_bytes: bytes) -> None:
        self.docx_bytes = docx_bytes
        # Deferred-text buffer + sentence-emission driver shared with PDFParser.
        # page_number is None for DOCX — pages are a render-time concept.
        self.assembler = DocumentAssembler()

        self.sections: list[PaperSection] = []
        self.sentences: list[PaperSentence] = []
        self.links: list[PaperURLLink] = []
        self.tables: list[PaperTable] = []
        self.figures: list[PaperFigure] = []
        self.detected_headers: list[str] = []
        self.detected_footers: list[str] = []
        self.layout_hints: list[tuple[str, int]] = []

        self._section_counter = 0
        self._sentence_counter = 1
        self._paragraph_counter = 0
        self._table_counter = 1
        self._figure_counter = 1
        self._current_section_id = 0
        self._detected_title: str | None = None
        # Styled sources (bibr.utils.inline_markup) of the title and of
        # captions, by caption text, when they print formatting.
        self._title_styled: str | None = None
        self._caption_styles: dict[str, str] = {}
        # The w:p being handled, for the title's styled source.
        self._current_paragraph: CT_P | None = None
        # Whether the latest heading is a references heading, the section
        # open before it, and whether a reference manager's list is running.
        self._in_references = False
        self._section_before_references = 0
        self._in_generated_list = False
        # Paragraphs of reference-manager list fields, and whether bold
        # paragraphs are headings; both set when parse() reads the document.
        self._field_bibliography: set = set()
        self._bold_headings = False
        self._title_page: set = set()
        # The text of the last paragraph that had any, for the bold title an
        # APA table or figure label ("Table S1") sets above its float.
        self._previous_text = ""
        # Headings that can still parent the next one, levels increasing.
        self._open_headings: list[PaperSection] = []
        # The paragraphs read under a heading that is a reference list's name,
        # for ``native_ref_strings`` (:mod:`bibr.input.docx_references`).
        self._reference_paragraphs: list[ReferenceParagraph] = []
        self._under_reference_list_name = False

        # Notes: text maps from footnotes.xml / endnotes.xml + deferred
        # references for xref linking. The two id spaces are independent (both
        # start at 1), so the maps stay separate and every pending entry
        # records which kind it came from.
        self._footnotes_map: dict[str, str] = {}
        self._endnotes_map: dict[str, str] = {}
        # Each referenced note once, in first-reference order: (note_text, kind).
        # A note referenced again was queued again, text and all, so one note
        # referenced 20,000 times in a 34 KB file made 1 GB of sentences.
        self._pending_footnotes: list[tuple[str, str, str | None]] = []
        self._note_index: dict[tuple[str, str], int] = {}  # (kind, id) -> queue index
        # A note can be cited by several sentences in the same paragraph.
        # Record each (queue index, character offset) by deferred entry until
        # segmentation supplies the source text_ids. A mark with no text of
        # its own has no offset and follows the preceding entry.
        self._note_marks: dict[int, list[tuple[int, int | None]]] = {}
        self._note_refs: list[tuple[int, int]] = []  # (queue index, source text_id)
        # Notes referenced inside paired/styled figure or table captions; linked
        # directly to the caption sentence's text_id in create_content_sections.
        self._figure_caption_notes: dict[int, list[int]] = {}
        self._table_caption_notes: dict[int, list[int]] = {}
        # Hyperlink captures awaiting text_id resolution at segmentation time.
        # Each entry: (url, link_text, section_id, deferred_text_index, offset)
        self._pending_url_links: list[tuple[str, str, int, int, int]] = []
        # Figures still awaiting captions in the latest picture group.
        self._unfilled_caption_figures: deque[PaperFigure] = deque()
        self._adjacent_to_picture = False

        # Resource limits: each image part is encoded once and shared by the
        # figures showing it; the counters feed the warnings parse() records.
        self.processing_warnings: list[ProcessingWarning] = []
        self._image_b64: dict[object, str] = {}
        self._figure_image_bytes = 0
        self._figures_dropped = 0
        self._figure_images_omitted = 0
        self._table_cells = 0
        self._table_bytes = 0
        self._tables_dropped = 0
        self._plain_cache: dict[CT_P, str] = {}

    def _cached_plain(self, p: CT_P) -> str:
        cached = self._plain_cache.get(p)
        if cached is None:
            cached = self._plain_cache[p] = _paragraph_text(p)
        return cached

    # ------------------------------------------------------------------
    # Public API (mirrors PDFParser)
    # ------------------------------------------------------------------

    @property
    def _deferred_texts(self) -> list[tuple[str, int | None, int, bool, bool]]:
        """Legacy 5-tuple view of the deferred-text buffer (read-only).

        The source of truth is :attr:`assembler`; this projection keeps the
        historical ``(text, page, section_id, needs_seg, is_formula)`` contract
        that tests and analysis scripts unpack.
        """
        return [
            (e.text, e.page_number, e.section_id, e.needs_segmentation, e.is_formula)
            for e in self.assembler.entries
        ]

    def parse(self) -> PaperContents:
        """Walk the DOCX body and populate sections/tables/deferred texts."""
        from docx import Document  # lazy import — keeps load cost off bibr import

        # Root section (section_id=0)
        self.sections.append(
            PaperSection(
                section_id=0,
                header="Root",
                level=0,
                parent_section_id=None,
            )
        )

        try:
            doc = Document(io.BytesIO(self.docx_bytes))
        except Exception as exc:
            from bibr.exceptions import ProcessingError

            raise ProcessingError(f"Failed to open DOCX: {exc}") from exc

        self._doc = doc  # needed by image/footnote helpers
        self._styles = _Styles(doc)
        self._footnotes_map = _load_footnotes(doc)
        self._endnotes_map = _load_endnotes(doc)
        self._footnote_styles_map = _load_footnote_styles(doc)
        self._endnote_styles_map = _load_endnote_styles(doc)

        blocks = _iter_blocks(doc)
        self._field_bibliography = _field_bibliography_paragraphs(doc.element.body)
        # The paragraphs above the first "Abstract" or "Introduction" are the
        # title page, when the document has one: its title lines, byline and
        # affiliations are no sections, however bold or outlined.
        paragraphs = [block.paragraph for block in blocks if isinstance(block, _ParagraphBlock)]
        opener = next(
            (
                index
                for index, paragraph in enumerate(paragraphs)
                if opens_the_body(self._cached_plain(paragraph._p).strip())
            ),
            None,
        )
        self._title_page = {paragraph._p for paragraph in paragraphs[: opener or 0]}
        # A document whose author made headings by hand, bold and without a
        # heading style or outline level, has no other sign of its sections.
        # One or two styled headings (an "Abstract" in Heading 1, an appendix
        # heading style) do not mean the sections are styled.
        styled_headings = 0
        for paragraph in paragraphs:
            traits = self._styles.traits(paragraph)
            if traits.name in _NON_SECTION_HEADING_STYLES:
                continue
            if (
                _heading_level(
                    paragraph,
                    traits,
                    None,
                    title_page=paragraph._p in self._title_page,
                    text_getter=lambda p=paragraph._p: self._cached_plain(p),
                )
                is not None
            ):
                styled_headings += 1
        self._bold_headings = styled_headings < _MIN_STYLED_HEADINGS
        # Read every table's cells first: which tables are kept decides which
        # paragraphs are table captions.
        table_cells = {
            index: self._table_cells_of(block.table)
            for index, block in enumerate(blocks)
            if isinstance(block, _TableBlock)
        }
        pictures = self._prepare_pictures(blocks)
        # A dropped table (no cells or too large) leaves its caption in the body.
        caption_paragraphs: set[CT_P] = set()
        table_captions = _pair_captions(
            blocks,
            (index for index, cells in table_cells.items() if cells is not None),
            self._styles,
            for_table=True,
            taken=caption_paragraphs,
        )
        figure_captions = _pair_captions(
            blocks, pictures, self._styles, for_table=False, taken=caption_paragraphs
        )
        # Missing or over-limit images still vote for the side of the
        # caption, but their text must remain in the document body.
        orphaned = {cap for i, cap in figure_captions.items() if not pictures[i].images}
        caption_paragraphs.difference_update(orphaned)
        paragraph_positions = {
            block.paragraph._p: idx
            for idx, block in enumerate(blocks)
            if isinstance(block, _ParagraphBlock)
        }
        for index, block in enumerate(blocks):
            if isinstance(block, _ParagraphBlock):
                if block.paragraph._p not in caption_paragraphs:
                    self._handle_paragraph(
                        block.paragraph,
                        images=block.images,
                        paired_figure_caption_p=figure_captions.get(index)
                        if block.images
                        else None,
                        orphaned_caption=block.paragraph._p in orphaned,
                    )
            elif isinstance(block, _TableBlock):
                self._adjacent_to_picture = False
                table_data = table_cells[index]
                if table_data is None:
                    self._unfilled_caption_figures.clear()
                    continue
                # Word can place a table between a picture and its explicitly
                # labelled figure caption. The table owns its own paired caption.
                self._end_generated_list()
                caption_p = table_captions.get(index)
                caption = None
                caption_note_indices: list[int] = []
                caption_after_table = (
                    caption_p is not None and paragraph_positions.get(caption_p, -1) > index
                )
                if caption_p is not None:
                    caption = _paragraph_text(caption_p).strip()
                    self._remember_paragraph_style(caption, caption_p)
                    if not caption_after_table:
                        caption_note_indices = self._queue_notes_in_element(caption_p)
                cell_rows, header_row_count = table_data
                tbl_id = self._table_counter
                self._handle_table(cell_rows, caption=caption, header_row_count=header_row_count)
                # Preserve footnotes/endnotes in document order (caption above ->
                # table cells; table cells -> caption below).
                self._queue_notes_in_element(block.table._tbl)
                if caption_p is not None and caption_after_table:
                    caption_note_indices = self._queue_notes_in_element(caption_p)
                if caption and caption_note_indices:
                    self._table_caption_notes.setdefault(tbl_id, []).extend(caption_note_indices)
            else:
                self._unfilled_caption_figures.clear()
                self._handle_math_para(block.element)
        self._record_limit_warnings()
        native_refs, reason = reference_entries(self._reference_paragraphs)
        if self._reference_paragraphs:
            logger.debug(
                "DOCX reference paragraphs: %d, %s",
                len(self._reference_paragraphs),
                f"{len(native_refs)} entries used as segmentation"
                if native_refs
                else f"left to the reference segmenter ({reason})",
            )

        return PaperContents(
            sentences=[],
            sections=self.sections,
            tables=self.tables,
            links=self.links,
            sections_text={},
            figures=self.figures,
            xrefs=[],
            detected_title=self._detected_title,
            title_styled=self._title_styled,
            detected_headers=self.detected_headers,
            detected_footers=self.detected_footers,
            layout_hints=self.layout_hints,
            processing_warnings=self.processing_warnings,
            native_ref_strings=native_refs,
        )

    def _prepare_pictures(self, blocks: list[_Block]) -> dict[int, _ParagraphBlock]:
        """Resolve drawings once so pairing and rendering use the same image budget."""
        pictures: dict[int, _ParagraphBlock] = {}
        remaining = _MAX_FIGURES
        for index, block in enumerate(blocks):
            if not isinstance(block, _ParagraphBlock):
                continue
            paragraph = block.paragraph
            p = paragraph._p
            for blip in _visible_picture_blips(p):
                if block.images is None:
                    if (
                        _heading_level(
                            paragraph,
                            self._styles.traits(paragraph),
                            self._cached_plain(p).strip(),
                            title_page=p in self._title_page,
                        )
                        is not None
                    ):
                        break
                    pictures[index] = block
                    block.images = []
                rid = blip.get(f"{{{_NS['r']}}}embed")
                if not rid:
                    continue
                part = paragraph.part.related_parts.get(rid)
                if part is None or not getattr(part, "blob", None):
                    continue
                if remaining:
                    block.images.append(part)
                    remaining -= 1
                else:
                    self._figures_dropped += 1
        return pictures

    def _paragraph_styled(self, p) -> str | None:
        """A ``w:p``'s text with its runs' inline formatting, as a styled source."""
        builder = StyledText()
        w_nbh = f"{{{_NS['w']}}}noBreakHyphen"

        def walk(el) -> None:
            for child in el.iterchildren():
                tag = child.tag
                if tag == _W_R:
                    style = _run_style(child, self._styles)
                    for sub in child:
                        stag = sub.tag
                        if stag == _W_T:
                            builder.add(sub.text or "", style)
                        elif stag in _RUN_SEPARATORS:
                            builder.add(" ")
                        elif stag == w_nbh:
                            builder.add("-", style)
                        elif stag == _M_OMATH and (math := _omml_to_text(sub)):
                            builder.add(math)
                elif tag == _M_OMATH:
                    if math := _omml_to_text(child):
                        builder.add(math)
                elif tag in _INLINE_WRAPPERS:
                    walk(child)

        walk(p)
        return builder.markup()

    def _remember_paragraph_style(self, text: str, p) -> None:
        """Keep the styled source of a caption paragraph, by its text."""
        if styled := self._paragraph_styled(p):
            self._caption_styles[text] = styled

    def _record_limit_warnings(self) -> None:
        """Record what the table and figure limits left out of the parse."""
        if self._tables_dropped:
            self.processing_warnings.append(
                ProcessingWarning(
                    WarningCode.DOCX_TABLE_DROPPED,
                    f"Dropped {self._tables_dropped} table(s) over the size limits "
                    f"({_MAX_TABLE_CELLS:,} grid cells per table; {_MAX_DOCUMENT_TABLE_CELLS:,} "
                    f"grid cells and {_MAX_DOCUMENT_TABLE_BYTES // 2**20} MiB of "
                    "table HTML per document)",
                )
            )
        if self._figures_dropped:
            self.processing_warnings.append(
                ProcessingWarning(
                    WarningCode.DOCX_FIGURES_DROPPED,
                    f"Dropped {self._figures_dropped} picture(s) past the first "
                    f"{_MAX_FIGURES:,} figures",
                )
            )
        if self._figure_images_omitted:
            self.processing_warnings.append(
                ProcessingWarning(
                    WarningCode.DOCX_FIGURE_IMAGES_OMITTED,
                    f"Kept {self._figure_images_omitted} figure(s) without their image: the "
                    f"figures' image data would pass {_MAX_FIGURE_IMAGE_BYTES // 2**20} MiB",
                )
            )

    def _make_sentence(
        self,
        entry: DeferredText,
        text: str,
        text_id: int,
        paragraph_id: int,
    ) -> PaperSentence:
        """Build a DOCX sentence — no provenance/region_meta side-channels, and
        never OCR text. It keeps the paragraph's inline equations whose ``$…$``
        text it holds, so the late clean-up unwraps them even where a word
        touches them ("the $n$th"). Held means the text occurs in the sentence:
        a literal "$n$" elsewhere in a paragraph with an equation ``n`` would
        be unwrapped too, and an equation the segmenter splits is not held.

        The deferred buffer wraps display math in ``$$``. Replace just those
        delimiters with the flag used by the equation exporter.
        """
        return PaperSentence(
            text_id=text_id,
            text=text[2:-2] if entry.is_formula else text,
            section_id=entry.section_id,
            paragraph_id=paragraph_id,
            page_number=entry.page_number,
            is_display_formula=entry.is_formula,
            formula_label=entry.formula_label,
            from_ocr=False,
            inline_math=tuple(span for span in entry.inline_math if span in text),
            styled_source=entry.styled,
        )

    def apply_segmentation(
        self,
        contents: PaperContents,
        all_segments: list[list[str]],
    ) -> None:
        """Emit sentences, then match Word note fields and hyperlinks by offset."""
        start_paragraph = self._paragraph_counter
        self.sentences, self._sentence_counter, self._paragraph_counter = self.assembler.emit(
            all_segments,
            sentence_factory=self._make_sentence,
            sentence_counter=self._sentence_counter,
            paragraph_counter=self._paragraph_counter,
        )
        index = SentenceIndex(self.assembler, self.sentences, start_paragraph)
        fallback = self._anchor_fallbacks(index)
        self._resolve_note_marks(index, fallback)
        self.links.extend(index.links(self._pending_url_links, fallback=fallback))

        contents.sentences = self.sentences
        contents.links = self.links
        contents.sections_text = DocumentAssembler.build_sections_text(self.sentences)
        contents.xrefs = detect_xrefs(self.sentences, self.tables, self.figures)

    def _anchor_fallbacks(self, index: SentenceIndex) -> dict[int, PaperSentence]:
        """Last prose sentence before a gap, or the first after a leading gap.

        Skip display equations because they leave text[] on export. Carry
        the latest sentence forward once, even across many empty entries.
        """
        latest = next((s for s in self.sentences if not s.is_display_formula), None)
        if latest is None:
            return {}
        fallback = {-1: latest}
        for i in range(len(self.assembler)):
            group = index.by_entry.get(i)
            if group and not group[-1].is_display_formula:
                latest = group[-1]
            else:
                fallback[i] = latest
        fallback[len(self.assembler)] = latest
        return fallback

    def _resolve_note_marks(self, index: SentenceIndex, fallback: dict[int, PaperSentence]) -> None:
        """Link each note once per citing sentence within its source entry."""
        for i, marks in self._note_marks.items():
            candidates = [fallback[i]] if i in fallback else index.by_entry.get(i, [])
            if not candidates or candidates[0].is_display_formula:
                continue
            starts = index.starts(i) if len(candidates) > 1 else []
            seen: set[tuple[int, int]] = set()
            for note, offset in marks:
                # A Word field has no width. If it coincides with the next
                # sentence's start, it closes the preceding one.
                pos = -1 if offset is None else max(bisect_left(starts, offset) - 1, 0)
                key = (note, candidates[pos].text_id)
                if key not in seen:
                    seen.add(key)
                    self._note_refs.append(key)

    def create_content_sections(self, contents: PaperContents) -> None:
        """Create dedicated sections for figures, tables, and footnotes.

        Mirrors :meth:`PDFParser.create_content_sections` so downstream
        post-parse logic sees the same shape.
        """
        # --- Figure sections ---
        for fig in self.figures:
            fig._body_section_id = fig.section_id
            self._section_counter += 1
            section = PaperSection(
                section_id=self._section_counter,
                header=f"Figure {fig.figure_id}",
                level=1,
                parent_section_id=0,
                section_type=CanonicalSection.FIGURE,
                synthetic_kind="figure",
            )
            contents.sections.append(section)
            fig.section_id = self._section_counter

            if fig.caption:
                self._paragraph_counter += 1
                caption_text_id = self._sentence_counter
                contents.sentences.append(
                    PaperSentence(
                        text_id=caption_text_id,
                        text=fig.caption,
                        section_id=self._section_counter,
                        paragraph_id=self._paragraph_counter,
                        page_number=None,
                        from_ocr=False,
                        styled_source=self._caption_styles.get(fig.caption),
                    )
                )
                self._sentence_counter += 1
                for note_idx in self._figure_caption_notes.get(fig.figure_id, ()):
                    key = (note_idx, caption_text_id)
                    if key not in self._note_refs:
                        self._note_refs.append(key)

        # --- Table sections ---
        for tbl in self.tables:
            tbl._body_section_id = tbl.section_id
            self._section_counter += 1
            section = PaperSection(
                section_id=self._section_counter,
                header=f"Table {tbl.table_id}",
                level=1,
                parent_section_id=0,
                section_type=CanonicalSection.TABLE,
                synthetic_kind="table",
            )
            contents.sections.append(section)
            tbl.section_id = self._section_counter

            if tbl.caption:
                self._paragraph_counter += 1
                caption_text_id = self._sentence_counter
                contents.sentences.append(
                    PaperSentence(
                        text_id=caption_text_id,
                        text=tbl.caption,
                        section_id=self._section_counter,
                        paragraph_id=self._paragraph_counter,
                        page_number=None,
                        from_ocr=False,
                        styled_source=self._caption_styles.get(tbl.caption),
                    )
                )
                self._sentence_counter += 1
                for note_idx in self._table_caption_notes.get(tbl.table_id, ()):
                    key = (note_idx, caption_text_id)
                    if key not in self._note_refs:
                        self._note_refs.append(key)

        # --- Footnote / endnote sections + xrefs ---
        # Word numbers footnotes and endnotes independently, so the *printed*
        # marker is each note's position within its own kind. ``xref_id`` is the
        # note's own text row (``text_id``), unique across both kinds.
        printed_counts: dict[str, int] = {}
        note_rows: list[tuple[int, int]] = []  # (text_id, printed number) per note
        for fn_text, kind, fn_styled in self._pending_footnotes:
            printed_counts[kind] = printed_counts.get(kind, 0) + 1
            printed_num = printed_counts[kind]
            label = "Endnote" if kind == "endnote" else "Footnote"
            self._section_counter += 1
            footnote_section_id = self._section_counter
            contents.sections.append(
                PaperSection(
                    section_id=footnote_section_id,
                    header=f"{label} {printed_num}",
                    level=1,
                    parent_section_id=0,
                    section_type=CanonicalSection.FOOTNOTE,
                    synthetic_kind="footnote",
                    footnote_label=str(printed_num),
                )
            )

            self._paragraph_counter += 1
            footnote_text_id = self._sentence_counter
            contents.sentences.append(
                PaperSentence(
                    text_id=footnote_text_id,
                    text=fn_text,
                    section_id=footnote_section_id,
                    paragraph_id=self._paragraph_counter,
                    page_number=None,
                    from_ocr=False,
                    styled_source=fn_styled,
                )
            )
            self._sentence_counter += 1
            note_rows.append((footnote_text_id, printed_num))

        for index, source_text_id in self._note_refs:
            footnote_text_id, printed_num = note_rows[index]
            contents.xrefs.append(
                PaperXref(
                    xref_id=footnote_text_id,
                    xref_type="foot",
                    contents=str(printed_num),
                    text_id=source_text_id,
                )
            )

        contents.xrefs.extend(detect_caption_xrefs(contents))

    # ------------------------------------------------------------------
    # The opening as page regions
    # ------------------------------------------------------------------

    def front_regions(self) -> list[FrontRegion]:
        """The document's opening pages as regions, as the layout model gives a PDF's.

        The front-matter tagger of a standard run reads them
        (:mod:`bibr.input.docx_front`). A title page can be set in a table or in
        text boxes, so those are read too. Running heads and the file's properties
        are left out. A document that prints no text has no regions.
        """
        from docx.text.paragraph import Paragraph

        from bibr.front_tagger.contract import MAX_PAGES
        from bibr.front_tagger.runtime import ABSTRACT_WINDOW_STARTS

        # The tagger reads two pages, looks for an abstract that is not on them
        # up to two pages later, and reads one that runs off those a page on.
        pages = OpeningPages(
            MAX_PAGES + max(ABSTRACT_WINDOW_STARTS) + 1,
            laid_out=next(self._doc.element.body.iter(_W_RENDERED_BREAK), None) is not None,
        )
        for block in _iter_blocks(self._doc):
            if pages.full:
                break
            if isinstance(block, _ParagraphBlock):
                self._add_opening_paragraph(pages, block.paragraph, boxes=True)
            elif isinstance(block, _TableBlock):
                for p in block.table._tbl.iter(_W_P):
                    if pages.full:
                        break
                    # A text box in a cell is read with the paragraph it is anchored to.
                    if next(p.iterancestors(_W_TXBX_CONTENT), None) is None:
                        self._add_opening_paragraph(pages, Paragraph(p, self._doc), boxes=True)
        return pages.regions()

    def _add_opening_paragraph(
        self, pages: OpeningPages, paragraph: Paragraph, *, boxes: bool
    ) -> None:
        """Add a paragraph to the opening's pages as one row.

        A page break inside it splits it, and so does a line break between two
        type sizes, as on a title page typed as one paragraph. The text of the
        text boxes anchored in it goes above it, or below it when the anchor
        follows text of its own.
        """
        p = paragraph._p
        style_id = p.style
        styles = self._styles
        traits = styles.traits(paragraph)
        align = _alignment(p) or styles.value(style_id, _alignment)
        starts_a_page = _starts_a_page(p)
        if starts_a_page is None:
            starts_a_page = styles.value(style_id, _starts_a_page)
        if starts_a_page:
            pages.end_page()

        row = OpeningRow(align=align)
        below: list[CT_P] = []
        last_size = 0.0
        line_ended = page_ended = False

        def close_row() -> None:
            nonlocal row
            if row.sizes:
                row.label = _opening_label(paragraph, traits, row)
                row.abstract_style = traits.name == "Abstract"
                pages.add(row)
            row = OpeningRow(align=align)

        def add_boxed(boxed: Iterable[CT_P]) -> None:
            for inner in boxed:
                if pages.full:
                    break
                self._add_opening_paragraph(
                    pages, type(paragraph)(inner, paragraph._parent), boxes=False
                )

        for run in _runs_and_math(p):
            if pages.full:
                break
            if run.tag == _M_OMATH:
                size = last_size or self._run_size(run, style_id)
                row.add(_omml_to_text(run), size=size, bold=False)
                continue
            if _is_hidden(run, style_id, styles):
                continue
            size = self._run_size(run, style_id)
            bold = _bold_value(run)
            if bold is None and (r_style := run.find(_W_R_STYLE)) is not None:
                bold = styles.bold(r_style.get(_W_VAL))
            bold = traits.bold if bold is None else bold
            run_style = _run_style(run, styles)
            for child in _run_children(run):
                tag = child.tag
                if tag in (_W_DRAWING, _W_PICT):
                    if boxes and row.sizes:
                        below.extend(child.iter(_W_P))
                    elif boxes:
                        add_boxed(child.iter(_W_P))
                    continue
                if tag == _W_RENDERED_BREAK:
                    # The row belongs to the page its text starts on.
                    if row.sizes:
                        page_ended = True
                    else:
                        pages.end_page()
                    continue
                if tag == _W_BR and child.get(_W_TYPE) == "page":
                    close_row()
                    pages.end_page()
                    page_ended = line_ended = False
                    continue
                if tag in (_W_BR, _W_CR):
                    line_ended = True
                    continue
                text = _run_child_text(child)
                if not text:
                    continue
                if text.strip():
                    if line_ended:
                        if row.sizes and size != last_size:
                            close_row()
                        else:
                            row.add("\n", size=size, bold=bold)
                        line_ended = False
                    last_size = size
                row.add(text, size=size, bold=bold, style=run_style)
        close_row()
        add_boxed(below)
        if page_ended or _section_ends_a_page(p):
            pages.end_page()

    def _run_size(self, run, style_id: str | None) -> float:
        """The type size of a run in a paragraph with the style *style_id*: its own,
        else its character style's, else the paragraph style's, else the document's
        default."""
        size = _size_value(run)
        if size is None and (r_style := run.find(_W_R_STYLE)) is not None:
            size = self._styles.value(r_style.get(_W_VAL), _size_value)
        if size is None:
            size = self._styles.value(style_id, _size_value)
        return size or self._styles.default_size

    # ------------------------------------------------------------------
    # Block handlers
    # ------------------------------------------------------------------

    def _queue_note(self, kind: str, note_id: str) -> int | None:
        """Queue the note text on first use and return its index, or ``None`` if empty."""
        index = self._note_index.get((kind, note_id))
        if index is None:
            if kind == "footnote":
                source, styles = self._footnotes_map, self._footnote_styles_map
            else:
                source, styles = self._endnotes_map, self._endnote_styles_map
            text = source.get(note_id, "").strip()
            if not text:
                return None
            index = self._note_index[kind, note_id] = len(self._pending_footnotes)
            self._pending_footnotes.append((text, kind, styles.get(note_id)))
        return index

    def _queue_notes_in_element(self, root_el) -> list[int]:
        """Queue any live footnote/endnote references inside a heading, caption, or table."""
        w = _NS["w"]
        fn_tag = f"{{{w}}}footnoteReference"
        en_tag = f"{{{w}}}endnoteReference"
        del_tags = {f"{{{w}}}del", f"{{{w}}}moveFrom"}
        queued: list[int] = []
        seen: set[int] = set()
        for el in root_el.iter():
            tag = el.tag
            if tag != fn_tag and tag != en_tag:
                continue
            if any(anc.tag in del_tags for anc in el.iterancestors()):
                continue
            note_id = el.get(f"{{{w}}}id")
            if note_id is None:
                continue
            kind = "footnote" if tag == fn_tag else "endnote"
            idx = self._queue_note(kind, note_id)
            if idx is not None and idx not in seen:
                seen.add(idx)
                queued.append(idx)
        return queued

    def _record_note_mark(
        self, kind: str, note_id: str, deferred_idx: int, offset: int | None
    ) -> None:
        """Queue the note text on first use and keep each mark's position."""
        index = self._queue_note(kind, note_id)
        if index is None:
            return
        self._note_marks.setdefault(deferred_idx, []).append((index, offset))

    def _handle_paragraph(
        self,
        paragraph: Paragraph,
        *,
        images: list[Part] | None = None,
        paired_figure_caption_p: CT_P | None = None,
        orphaned_caption: bool = False,
    ) -> None:
        self._current_paragraph = paragraph._p
        traits = self._styles.traits(paragraph)
        style_name, caption_style = traits.name, traits.caption

        # Quick path: heading paragraphs cannot host inline math/images/refs we care about.
        cached_plain = self._plain_cache.pop(paragraph._p, None)
        plain = (
            cached_plain.strip()
            if cached_plain is not None
            else _paragraph_text(paragraph._p).strip()
        )
        previous_text = self._previous_text
        if plain:
            self._previous_text = plain
        bibliography = traits.bibliography or paragraph._p in self._field_bibliography
        level = _heading_level(
            paragraph, traits, plain, title_page=paragraph._p in self._title_page
        )
        if level is None and plain and images is None and not (caption_style or bibliography):
            level = self._unstyled_heading_level(paragraph, traits, plain, previous_text)
        # A new picture group or section ends the previous group's captions.
        # After intervening prose, require an explicit figure label.
        if images is not None or level is not None:
            self._unfilled_caption_figures.clear()
            self._adjacent_to_picture = bool(images)
        elif plain and not caption_style:
            self._adjacent_to_picture = False
        if level is not None:
            if plain:
                self._handle_heading(plain, level, style_name)
            self._queue_notes_in_element(paragraph._p)
            return

        if bibliography and plain:
            # A reference manager's list under no references heading (its
            # entries follow the last body paragraph) gets one, so the list
            # is found.
            if not self._in_references:
                self._handle_heading(REFERENCES_HEADER, 1, None)
            self._in_generated_list = True
        elif plain and not (self._in_generated_list and YEARISH_RE.search(plain)):
            # A dated paragraph can be an entry typed in by hand after the
            # generated ones; anything else ends the list.
            self._end_generated_list()

        # Caption-styled paragraph: drain pending images, attach text as caption.
        if (
            self._unfilled_caption_figures
            and plain
            and caption_style
            and not orphaned_caption
            and (self._adjacent_to_picture or _FIGURE_CAPTION_START_RE.match(plain))
            and not _TABLE_CAPTION_START_RE.match(plain)
        ):
            fig = self._unfilled_caption_figures.popleft()
            fig.caption = plain
            self._remember_paragraph_style(plain, paragraph._p)
            fig.label = caption_label(plain, "figure")
            note_indices = self._queue_notes_in_element(paragraph._p)
            if note_indices:
                self._figure_caption_notes.setdefault(fig.figure_id, []).extend(note_indices)
            return

        # Walk the paragraph XML in document order to interleave:
        #   - w:t (text)
        #   - w:footnoteReference / w:endnoteReference (note IDs)
        #   - m:oMath (inline math → wrap in $...$)
        #   - m:oMathPara (display math → emit as separate deferred entry)
        #   - w:drawing (inline image → register as PaperFigure)
        first_entry = len(self.assembler)
        text_buf: list[str] = []
        # The ``$…$`` each inline equation became, for the late clean-up.
        math_buf: list[str] = []
        # The same text with its inline formatting (PaperSentence.styled_source).
        styled_buf = StyledText()
        # Footnote and endnote ids are independent. Offsets count characters
        # in the current deferred entry, starting over after display math.
        pending_note_refs: list[tuple[str, str, int]] = []
        pending_display: DeferredText | None = None
        prefix = CollapsedLength()
        measured = 0
        w = _NS["w"]
        m = _NS["m"]

        def anchor_offset() -> int:
            """Measure only the runs since the last anchor, including inline math."""
            nonlocal measured
            added = "".join(text_buf[measured:])
            measured = len(text_buf)
            if not prefix.last:
                added = added.lstrip()
            # The assembler composes Unicode across runs but preserves every
            # interior space. Count each space as a character during measurement.
            prefix.add(re.sub(r"\s", "_", added))
            return prefix.length()

        def flush_body(*, final: bool = False) -> None:
            nonlocal styled_buf, prefix, measured
            txt = "".join(text_buf).strip()
            text_buf.clear()
            prefix = CollapsedLength()
            measured = 0
            inline_math = tuple(math_buf)
            math_buf.clear()
            styled = styled_buf.markup()
            styled_buf = StyledText()
            # Only a plain label making up the entire tail of the same
            # paragraph belongs to the display. Keep marked text as prose
            # so notes and links still have an exported source sentence.
            if (
                final
                and pending_display is not None
                and not pending_note_refs
                and (label := PARENTHESIZED_LABEL.fullmatch(txt))
            ):
                pending_display.formula_label = label.group(1)
                return
            if txt:
                self.assembler.append(
                    txt,
                    None,
                    self._current_section_id,
                    True,
                    False,
                    inline_math=inline_math,
                    styled=styled,
                )
            # A paragraph containing only fields still owns its notes.
            deferred_idx = len(self.assembler) - 1
            for kind, note_id, offset in pending_note_refs:
                self._record_note_mark(kind, note_id, deferred_idx, offset if txt else None)
            pending_note_refs.clear()

        def inline_math(math_el, extra_buf: list[str] | None) -> None:
            """Emit an inline equation as ``$…$`` text."""
            inline = _omml_to_text(math_el)
            if inline:
                math_buf.append(f"${inline}$")
                text_buf.append(math_buf[-1])
                styled_buf.add(inline)
                if extra_buf is not None:
                    extra_buf.append(math_buf[-1])

        def walk_run(run_el, extra_buf: list[str] | None = None) -> None:
            """Pull text/footnotes/math from a single ``w:r`` run.

            If ``extra_buf`` is provided, text emitted into ``text_buf`` is
            mirrored into it — used so a ``w:hyperlink`` wrapper can capture
            its display text without re-implementing this walk.
            """
            nonlocal pending_display

            def emit_separator() -> None:
                """Space for markup that ends a run of text, if not already spaced."""
                if text_buf and text_buf[-1] and not text_buf[-1][-1].isspace():
                    text_buf.append(" ")
                    styled_buf.add(" ")
                    if extra_buf is not None:
                        extra_buf.append(" ")

            run_style = _run_style(run_el, self._styles)
            for run_child in _run_children(run_el):
                rt = run_child.tag
                if rt == f"{{{w}}}t" and run_child.text:
                    text_buf.append(run_child.text)
                    styled_buf.add(run_child.text, run_style)
                    if extra_buf is not None:
                        extra_buf.append(run_child.text)
                elif rt == f"{{{w}}}noBreakHyphen":
                    text_buf.append("-")
                    styled_buf.add("-", run_style)
                    if extra_buf is not None:
                        extra_buf.append("-")
                elif rt in _RUN_SEPARATORS:
                    if rt != _W_TAB:
                        pending_display = None
                    # A line break, tab or carriage return inside a run carries
                    # no text of its own, so dropping it fused the words on
                    # either side: a Shift+Enter title page collapsed to
                    # "Cognitive load and recallJane SmithDepartment of...".
                    # Word splits runs mid-word for formatting, so only these
                    # explicit separators may contribute whitespace — adjacent
                    # <w:t> must still concatenate untouched.
                    emit_separator()
                elif rt == f"{{{w}}}footnoteReference":
                    fn_id = run_child.get(f"{{{w}}}id")
                    if fn_id is not None:
                        pending_note_refs.append(("footnote", fn_id, anchor_offset()))
                elif rt == f"{{{w}}}endnoteReference":
                    # Endnote references were dropped on the floor, so a
                    # document using endnotes (the humanities convention for
                    # bibliographies) exported none of them.
                    en_id = run_child.get(f"{{{w}}}id")
                    if en_id is not None:
                        pending_note_refs.append(("endnote", en_id, anchor_offset()))
                elif rt == f"{{{m}}}oMath":
                    inline_math(run_child, extra_buf)
                elif rt == f"{{{w}}}drawing" or rt == _W_PICT:
                    pending_display = None
                    # A drawing can be a text box rather than a picture, and
                    # its paragraphs are real document text — pull quotes,
                    # boxed methods notes, poster-style layouts. Nothing walked
                    # into it, so that text was lost entirely. A text box in a
                    # text box is read with it: read again on its own, a nest
                    # 240 deep made 240 MB of text from 1 MB.
                    for txbx in run_child.iter(_W_TXBX_CONTENT):
                        if next(txbx.iterancestors(_W_TXBX_CONTENT), None) is not None:
                            continue
                        # Word splits a word across runs for formatting, so the
                        # runs of a paragraph concatenate; paragraphs are
                        # separated by a space.
                        paragraphs: dict[object, list[str]] = {}
                        for t in txbx.iter(f"{{{w}}}t"):
                            owner = next(t.iterancestors(f"{{{w}}}p"), txbx)
                            paragraphs.setdefault(owner, []).append(t.text or "")
                        boxed = " ".join(
                            " ".join("".join(runs).split()) for runs in paragraphs.values()
                        ).strip()
                        if boxed:
                            text_buf.append(boxed)
                            styled_buf.add(boxed)
                            if extra_buf is not None:
                                extra_buf.append(boxed)

        def walk_content(parent_el, into_buf: list[str] | None = None) -> None:
            """Walk a paragraph's inline content in document order: runs, math,
            hyperlinks, and the inline wrappers (``_INLINE_WRAPPERS``) at any
            depth, which hold the same content as the paragraph itself.

            ``into_buf``, if provided, mirrors the text emitted — used to
            capture hyperlink display text for ``PaperURLLink.link_text`` while
            still keeping the text inline in the paragraph stream.
            """
            nonlocal pending_display
            for child in parent_el.iterchildren():
                tag = child.tag
                if tag == f"{{{m}}}oMathPara":
                    # Display math — flush any text so far, then emit math as own entry
                    flush_body()
                    pending_display = self._handle_math_para(child)
                elif tag == f"{{{m}}}oMath":
                    inline_math(child, into_buf)
                elif tag == f"{{{w}}}r":
                    # Run: walk for w:t, note references, m:oMath, w:drawing
                    walk_run(child, into_buf)
                elif tag == f"{{{w}}}hyperlink":
                    walk_hyperlink(child, into_buf)
                    pending_display = None
                elif tag in _INLINE_WRAPPERS:
                    # Tracked insertion, content control, field, smart tag...:
                    # walk its content as paragraph-level text.
                    walk_content(child, into_buf)

        def walk_hyperlink(link_el, into_buf: list[str] | None) -> None:
            """Capture a hyperlink's URL from its relationship target, then walk
            its content so the text contributes to paragraph flow."""
            rel_id = link_el.get(f"{{{_NS['r']}}}id")
            target_url: str | None = None
            if rel_id is not None:
                rel = self._doc.part.rels.get(rel_id)
                if rel is not None and getattr(rel, "is_external", True):
                    raw_target = getattr(rel, "target_ref", None) or getattr(rel, "target", None)
                    if isinstance(raw_target, str):
                        low = raw_target.strip().lower()
                        if low.startswith(("http://", "https://", "ftp://")):
                            target_url = raw_target.strip()
            if not target_url or into_buf is not None:
                # A link without a URL is paragraph text, and a link inside a
                # link (Word never nests them) more of the outer link's text:
                # each level of a nest kept a copy of all the text under it,
                # 250 MB of link text from a 1 MB paragraph 250 deep.
                walk_content(link_el, into_buf)
                return
            deferred_idx = len(self.assembler)
            offset = anchor_offset()
            link_text_buf: list[str] = []
            walk_content(link_el, link_text_buf)
            display = normalize_unicode("".join(link_text_buf))
            if offset:
                offset += len(display) - len(display.lstrip())
            self._pending_url_links.append(
                (
                    target_url,
                    display.strip() or target_url,
                    self._current_section_id,
                    deferred_idx,
                    offset,
                )
            )

        walk_content(paragraph._element)

        # Images: extract after the text walk so we know section context
        if images:
            paired_caption_text = (
                _paragraph_text(paired_figure_caption_p).strip()
                if paired_figure_caption_p is not None
                else None
            )
            if paired_caption_text:
                self._remember_paragraph_style(paired_caption_text, paired_figure_caption_p)
            paired_caption_notes = (
                self._queue_notes_in_element(paired_figure_caption_p)
                if paired_caption_text and paired_figure_caption_p is not None
                else []
            )
            for img_pos, image_part in enumerate(images):
                image_b64 = self._figure_image(image_part)
                cap_for_fig = paired_caption_text if img_pos == 0 and paired_caption_text else None
                fig = PaperFigure(
                    figure_id=self._figure_counter,
                    section_id=self._current_section_id,
                    image_b64=image_b64,
                    caption=cap_for_fig,
                    label=caption_label(cap_for_fig, "figure") if cap_for_fig else None,
                    page_number=None,
                    parts=[
                        PaperFigurePart(
                            page_number=None,
                            bbox=None,
                            image_b64=image_b64,
                        )
                    ],
                )
                self.figures.append(fig)
                if cap_for_fig is not None and paired_caption_notes:
                    self._figure_caption_notes.setdefault(fig.figure_id, []).extend(
                        paired_caption_notes
                    )
                if cap_for_fig is None:
                    self._unfilled_caption_figures.append(fig)
                self._figure_counter += 1

        flush_body(final=True)
        if self._in_references and self._under_reference_list_name:
            texts = [e.text for e in self.assembler.entries[first_entry:] if not e.is_formula]
            if texts:
                self._reference_paragraphs.append(
                    ReferenceParagraph(
                        " ".join(texts), _line_texts(paragraph._p), self._current_section_id
                    )
                )

    def _unstyled_heading_level(
        self, paragraph, traits: _StyleTraits, plain: str, previous_text: str
    ) -> int | None:
        """The level of a heading that no style or outline level marks.

        A paragraph reading "References" (or the same heading in another
        language) heads the reference list whatever its formatting. In a
        document without heading styles or outline levels, a short paragraph
        bold throughout is a level-1 heading: authors bold the headings of a
        manuscript by hand. A document with only one or two styled headings
        counts as one without. Bold paragraphs above the first "Abstract" or
        "Introduction" are its title page, but for its labels ("Corresponding
        Author"), which keep its parts apart. A bold title under a table or
        figure label ("Table S1") is the float's, and a dated bold paragraph in
        the references is an entry. Neither kind of heading holds a picture, an
        equation, or a line of a table of contents.
        """
        p = paragraph._p
        if (traits.name or "").lower().startswith("toc") or next(
            p.iter(_M_OMATH), None
        ) is not None:
            return None
        if reads_as_reference_heading(plain):
            return 1
        if (
            self._bold_headings
            and reads_as_bold_heading(plain)
            and (p not in self._title_page or labels_a_title_page_part(plain))
            and not reads_as_float_label(previous_text)
            and not (self._in_references and YEARISH_RE.search(plain))
            and _is_bold_throughout(p, self._styles, traits)
        ):
            return 1
        return None

    def _end_generated_list(self) -> None:
        """Close a reference manager's list at the first block after it.

        What follows the list under the same heading (the tables and figures
        of a manuscript, a note) is not part of it: it goes back to the section
        open before the references heading, so it is not read as references.
        """
        if self._in_generated_list:
            self._in_generated_list = False
            self._in_references = False
            self._current_section_id = self._section_before_references

    def _handle_heading(self, text: str, level: int, style_name: str | None) -> None:
        in_references = names_reference_list(text)
        if in_references and not self._in_references:
            self._section_before_references = self._current_section_id
        self._in_references = in_references
        self._under_reference_list_name = in_references and is_reference_list_heading(text)
        self._in_generated_list = False
        # Capture the document Title style (or first Heading 1) as the paper title
        if self._detected_title is None and style_name in (
            "Title",
            "Heading 1",
            "heading 1",
        ):
            self._detected_title = text
            if self._current_paragraph is not None:
                self._title_styled = self._paragraph_styled(self._current_paragraph)

        # Deepen via numbering pattern when present (e.g. "2.3.1 Subsection" → 3)
        inferred = infer_level_from_numbering(text)
        if inferred is not None and inferred > level:
            level = inferred

        # The parent is the latest heading shallower than this one. Searching
        # back through every section for it was quadratic in a run of
        # same-level headings (20,000 Heading 1 paragraphs: 6 s), so the open
        # headings are kept as a stack, shallowest first.
        open_headings = self._open_headings
        while open_headings and open_headings[-1].level >= level:
            open_headings.pop()
        self._section_counter += 1
        section = PaperSection(
            section_id=self._section_counter,
            header=text,
            level=level,
            parent_section_id=open_headings[-1].section_id if open_headings else 0,
        )
        self.sections.append(section)
        open_headings.append(section)
        self._current_section_id = self._section_counter

    def _handle_math_para(self, omath_para_el) -> DeferredText | None:
        """Block-level OMML — emit as a non-segmented formula deferred entry."""
        math_text = _display_math_text(omath_para_el)
        if not math_text:
            return None
        index = self.assembler.append(
            f"$${math_text}$$",
            None,
            self._current_section_id,
            needs_segmentation=False,
            is_formula=True,
        )
        return self.assembler.entries[index]

    def _table_cells_of(self, table: Table) -> tuple[list[list[str]], int] | None:
        """A table's cell texts (one list per row padded to the widest row) and
        its leading ``<w:tblHeader/>`` row count, or ``None`` when the table
        has no cells or is over the size limits."""
        rows = _table_rows(table._tbl)
        width = max((sum(columns for _, columns in row) for row in rows), default=0)
        if not width:
            return None
        size = (len(rows) + _COLUMN_CELLS) * width
        if size > _MAX_TABLE_CELLS or self._table_cells + size > _MAX_DOCUMENT_TABLE_CELLS:
            self._tables_dropped += 1
            return None

        # A merged cell's text is read once, however many grid cells it fills,
        # and charged at its rendered size in each of them.
        texts: dict[CT_Tc, str] = {}
        costs: dict[CT_Tc, int] = {}
        chars = 0
        char_width = 1
        for row in rows:
            for tc, columns in row:
                if tc is None:
                    chars += _CELL_MARKUP_CHARS * columns
                    continue
                cost = costs.get(tc)
                if cost is None:
                    text = texts[tc] = "\n".join(_cell_paragraph_text(p) for p in tc.p_lst).strip()
                    cost, char_bytes = _rendered_size(text)
                    costs[tc] = cost
                    char_width = max(char_width, char_bytes)
                chars += (cost + _CELL_MARKUP_CHARS) * columns
        html_bytes = chars * char_width
        if self._table_bytes + html_bytes > _MAX_DOCUMENT_TABLE_BYTES:
            self._tables_dropped += 1
            return None
        self._table_cells += size
        self._table_bytes += html_bytes

        cell_rows: list[list[str]] = []
        for row in rows:
            cells: list[str] = []
            for tc, columns in row:
                cells.extend(["" if tc is None else texts[tc]] * columns)
            # Pad ragged rows so DataFrame construction is uniform
            cells.extend([""] * (width - len(cells)))
            cell_rows.append(cells)
        return cell_rows, _table_header_row_count(table._tbl)

    def _handle_table(
        self,
        cell_rows: list[list[str]],
        *,
        caption: str | None = None,
        header_row_count: int = 0,
    ) -> None:
        from bibr.ocr.table_headers import count_html_header_rows

        use_multi = (
            header_row_count >= 2
            and header_row_count <= 6
            and not (header_row_count == len(cell_rows) and header_row_count > 4)
        )
        columns: pd.Index | list[str]
        if use_multi:
            hdr_rows = [r for r in cell_rows[:header_row_count] if any(r)]
            data_rows = cell_rows[header_row_count:]
            if len(hdr_rows) >= 2:
                columns = pd.MultiIndex.from_arrays(hdr_rows)
            else:
                columns = hdr_rows[0] if hdr_rows else cell_rows[0]
        else:
            columns = cell_rows[0]
            data_rows = cell_rows[1:] if len(cell_rows) > 1 else []
        df = pd.DataFrame(data_rows, columns=columns)
        html = frame_html(df)
        header_rows = count_html_header_rows(html, df) if len(df.columns) > 0 else None
        self.tables.append(
            PaperTable(
                table_id=self._table_counter,
                df=df,
                tbl_html=html,
                section_id=self._current_section_id,
                caption=caption or None,
                page_number=None,
                parts=[
                    PaperTablePart(
                        page_number=None,
                        bbox=None,
                        tbl_html=html,
                        df=df,
                    )
                ],
                label=caption_label(caption, "table"),
                header_rows=header_rows,
            )
        )
        self._table_counter += 1

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _figure_image(self, image_part) -> str | None:
        """The base64 image for a new figure showing *image_part*, or ``None``
        once the figures' image data would pass the limit."""
        size = len(image_part.blob)
        if self._figure_image_bytes + size > _MAX_FIGURE_IMAGE_BYTES:
            self._figure_images_omitted += 1
            return None
        self._figure_image_bytes += size
        image_b64 = self._image_b64.get(image_part)
        if image_b64 is None:
            image_b64 = self._image_b64[image_part] = base64.b64encode(image_part.blob).decode(
                "ascii"
            )
        return image_b64
