"""Native HTML parser: article HTML/XHTML -> PaperContents.

This mirrors the native DOCX/JATS parser surface so the pipeline can parse
publisher HTML without OCR. It is intentionally structural rather than
browser-like: scripts/styles/navigation are discarded, no remote resources are
fetched, and body text is mapped into the same deferred sentence-segmentation
contract used by the other native inputs.
"""

from __future__ import annotations

import codecs
import contextlib
import itertools
import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pandas as pd
import webencodings  # html5lib's encoding table (a dependency of html5lib)
from bs4 import BeautifulSoup, CData, NavigableString, Tag
from bs4.dammit import EncodingDetector

from bibr.input.heading_cues import (
    REFERENCES_HEADER,
    names_reference_list,
    reads_as_bold_heading,
    reads_as_reference_heading,
)
from bibr.input.inline_styles import styled_from_soup
from bibr.input.mathml_whitespace import FlatText, mspace_separates
from bibr.input.sentence_offsets import SentenceIndex
from bibr.models import PaperAuthor, PaperMetadata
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
)
from bibr.structure.assembler import DeferredText, DocumentAssembler
from bibr.structure.float_labels import caption_label
from bibr.structure.html_table import (
    HtmlParserName,
    TableBudget,
    html_table_frame,
    is_hidden_table,
    validate_html_parser,
)
from bibr.structure.xref_utils import detect_caption_xrefs, detect_xrefs
from bibr.utils.text import YEARISH_RE, clean_extracted_url, collapse_ws

logger = logging.getLogger(__name__)

_DROP_TAGS = {
    "script",
    "style",
    "noscript",
    "template",
    "nav",
    "aside",
    "form",
    "iframe",
    "svg",
}
_BLOCK_TEXT_TAGS = {"p", "blockquote", "pre"}
_FIGURE_MEDIA = {"img", "video", "audio", "canvas", "object", "embed"}
_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
# Elements a browser lays out inline, MathML presentation markup included:
# their text continues the word around them. Every other element is a word
# boundary.
_INLINE_TAGS = frozenset(
    {
        "a",
        "abbr",
        "acronym",
        "b",
        "bdi",
        "bdo",
        "big",
        "cite",
        "code",
        "data",
        "del",
        "dfn",
        "em",
        "font",
        "i",
        "ins",
        "kbd",
        "label",
        "mark",
        "q",
        "s",
        "samp",
        "small",
        "span",
        "strike",
        "strong",
        "sub",
        "sup",
        "time",
        "tt",
        "u",
        "var",
        "wbr",
        "math",
        "menclose",
        "mfenced",
        "mfrac",
        "mi",
        "mmultiscripts",
        "mn",
        "mo",
        "mover",
        "mpadded",
        "mphantom",
        "mprescripts",
        "mroot",
        "mrow",
        "ms",
        "mspace",
        "msqrt",
        "mstyle",
        "msub",
        "msubsup",
        "msup",
        "mtext",
        "munder",
        "munderover",
        "semantics",
    }
)
# What a run of inline content between blocks can hold: the inline elements, a
# line break and an image. A browser lays such a run out as a paragraph of its
# own, whatever element it sits in.
_RUN_TAGS = _INLINE_TAGS | {"br", "img"}
# Document metadata, never page text: an ePub's chapters each bring a <head>,
# and html5lib keeps a <title> met inside <body> where it stands.
_NON_CONTENT_TAGS = frozenset({"head", "title", "meta", "link", "base"})
# Elements that set their text bold, and a style declaration that does.
_BOLD_TAGS = frozenset({"b", "strong"})
_BOLD_STYLE_RE = re.compile(r"font-weight\s*:\s*(?:bold(?:er)?|[6-9]00)\b", re.IGNORECASE)
# Class names of a reference list's entries in HTML that Word ("Save as Web
# Page") writes for its Bibliography and EndNote's EndNote Bibliography style.
_BIBLIOGRAPHY_CLASSES = frozenset({"msobibliography", "endnotebibliography"})
# Class and id names of a container holding a reference list and nothing
# else: pandoc and Quarto's citeproc output (<div id="refs" class="references
# csl-bib-body">), MediaWiki's and others. Whole names only: a substring such
# as "citation" also names a page's "Cite this article" tools.
_REFERENCE_CONTAINER_NAMES = frozenset(
    {"refs", "references", "bibliography", "csl-bib-body", "ref-list", "reflist"}
)
# Upper bound on HTML fed to the pure-Python html5lib parser (audit L9). Well
# above any real article/JATS/EPUB spine document, below what makes parsing a
# DoS. Kept below the serve upload cap so it fails fast on the parse path.
_MAX_HTML_BYTES = 48 * 1024 * 1024
# How much of a file inspect_html reads for markup before parsing it: far
# more than a doctype, a licence comment or inline styles ahead of the first
# element.
_SNIFF_BYTES = 1024 * 1024
_ELEMENT_RE = re.compile(
    r"<\s*(?:html|body|article|main|section|p|h[1-6]|table|figure|div|li|blockquote|ol|ul)\b",
    re.ASCII | re.IGNORECASE,
)
_BOMS = (codecs.BOM_UTF8, codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)
# The encoding an XML declaration names, when the declaration reads as ASCII.
XML_DECLARED_ENCODING_RE = re.compile(
    rb"""\s*<\?xml\s[^>]*?\bencoding\s*=\s*["']([A-Za-z0-9._:-]+)["']"""
)
_META_CHARSET_RE = re.compile(
    rb"""<meta\s[^<>]*?charset\s*=\s*["']?\s*([^\s"'/<>;]+)""", re.IGNORECASE
)
_ASCII_BYTES = bytes(range(0x80))
_BYTE_WORD_RE = re.compile(rb"[A-Za-z\x80-\xff]{1,50}")
_NON_ASCII_RUN_RE = re.compile(rb"[\x80-\xff]{4,}")
# A byte that is not UTF-8, as "surrogateescape" leaves it.
_FOREIGN_BYTE_RE = re.compile("[\udc80-\udcff]")
# What a letter turns into in the wrong encoding, when not into another letter: a
# control character, or a sign inside a word (Polish "była" as "by³a").
_MISREAD_SIGN_RE = re.compile("[\x80-\x9f\ufffd]|(?<=[a-zß-ÿ])[³¹¿¼¾¶](?=[a-zß-ÿ])")
# The letters outside ASCII of languages written in these encodings: Polish, Czech,
# Slovak, Hungarian, Croatian (and Slovene), Romanian; Lithuanian, Latvian;
# Turkish. Of the Western languages only those stand here whose letters another
# encoding could turn into such an alphabet: Spanish, French, Italian (and
# Catalan), Scandinavian (and German), Estonian.
_CENTRAL_EUROPEAN = (
    "ąćęłńóśźż",
    "áčďéěíňóřšťúůýž",
    "áäčďéíĺľňóôŕšťúýž",
    "áéíóöőúüű",
    "čćđšž",
    "âăîşţ",
)
_LATIN_ALPHABETS = {
    "cp1252": ("áéíñóúü", "àâæçèéêëîïôœùûüÿ", "àèéìíîòóùú", "ßäåæéöøü", "äõöü"),
    "cp1250": _CENTRAL_EUROPEAN,
    "iso8859_2": _CENTRAL_EUROPEAN,
    "cp1257": ("ąčęėįšųūž", "āčēģīķļņšūž"),
    "cp1254": ("âçğıîöşüû",),
}
# collapse_ws's whitespace rule: every run of whitespace becomes one space.
_WS_RUN_RE = re.compile(r"\s+")
_DOI_RE = re.compile(r"\b10\.\d{4,9}/\S+\b", re.IGNORECASE)
_DATE_RE = re.compile(r"(\d{4})(?:[-/](\d{1,2})(?:[-/](\d{1,2}))?)?")


@dataclass(slots=True)
class _InlineRun:
    """Read-only virtual paragraph wrapping a contiguous run of inline DOM nodes."""

    nodes: list[Any]


def _tag_name(tag: Any) -> str:
    return (getattr(tag, "name", "") or "").lower()


def _flatten(tag: Tag | _InlineRun) -> str:
    """Concatenate *tag*'s text the way a browser lays it out.

    ``get_text(" ")`` put a space around every element, so ``H<sub>2</sub>O``
    read "H 2 O", ``m<sup>6</sup>A`` "m 6 A" and a linked citation
    "( Figure 1 )". Inline elements now join their neighbours, as they do in
    the JATS parser; any other element still separates words. The strings
    kept are the ones ``get_text`` keeps (no comments).

    The walk keeps its own stack: html5lib does not bound nesting depth, and
    legacy markup such as unclosed ``<font>`` or ``<span>`` tags nests every
    later element one level deeper, past Python's recursion limit.

    Whitespace between MathML elements is dropped as a renderer drops it,
    except where it keeps two words apart (:mod:`bibr.input.mathml_whitespace`).
    """
    flat = FlatText()
    if isinstance(tag, _InlineRun):
        name = "p"
        root_children = iter(tag.nodes)
    else:
        name = _tag_name(tag)
        root_children = iter(tag.children)
    serials = itertools.count()

    # One frame per open element: its remaining children, whether the element
    # separates words (a boundary goes in on entry and on exit), its name,
    # whether it sits inside ``<math>``, and the serial numbers of the element
    # and of its parent.
    stack: list[tuple[Iterator[Any], bool, str, bool, int, int]] = [
        (root_children, False, name, name == "math", next(serials), next(serials))
    ]
    while stack:
        children, separates, name, in_math, serial, parent = stack[-1]
        child = next(children, None)
        if child is None:
            stack.pop()
            if separates:
                flat.separate()
        elif isinstance(child, Tag):
            child_name = _tag_name(child)
            separates = child_name not in _INLINE_TAGS
            if separates or (child_name == "mspace" and mspace_separates(child.attrs)):
                flat.separate()
            in_child_math = in_math or child_name == "math"
            stack.append(
                (iter(child.children), separates, child_name, in_child_math, next(serials), serial)
            )
        elif type(child) in (NavigableString, CData):
            if in_math:
                flat.add_math(str(child), name, parent)
            else:
                flat.add(str(child))
    return flat.join()


def _text(tag: Any) -> str:
    if tag is None:
        return ""
    text = collapse_ws(_flatten(tag)).strip()
    return re.sub(r"\s+([,.;:!?])", r"\1", text)


def _attr_tokens(tag: Tag, *names: str) -> str:
    values: list[str] = []
    for name in names:
        value = tag.get(name)
        if isinstance(value, list):
            values.extend(str(v) for v in value)
        elif value is not None:
            values.append(str(value))
    return " ".join(values).lower()


def _normal_meta_key(value: str | None) -> str:
    return (value or "").lower().replace(":", ".").replace("_", ".").strip()


def _split_keywords(values: list[str]) -> list[str]:
    out: list[str] = []
    for value in values:
        for item in re.split(r"[;,]", value):
            item = item.strip()
            if item:
                out.append(item)
    return out


def _parse_date(value: str | None) -> str | None:
    if not value:
        return None
    match = _DATE_RE.search(value.strip())
    if not match:
        return None
    year, month, day = match.groups()
    if month and day:
        return f"{year}-{int(month):02d}-{int(day):02d}"
    if month:
        return f"{year}-{int(month):02d}"
    return year


def _split_person_name(value: str) -> tuple[str, str]:
    value = collapse_ws(value).strip()
    if not value:
        return "", ""
    if "," in value:
        family, given = [part.strip() for part in value.split(",", 1)]
        return given, family
    parts = value.split()
    if len(parts) == 1:
        return "", parts[0]
    return " ".join(parts[:-1]), parts[-1]


def _map_heading(header: str) -> CanonicalSection:
    if reads_as_reference_heading(header):
        # "Literature Cited", "Reference list", "Literaturverzeichnis", ...
        return CanonicalSection.REFERENCES
    norm = re.sub(r"^\s*\d+(?:\.\d+)*\.?\s*", "", header.lower()).strip()
    for canon, aliases in {
        CanonicalSection.ABSTRACT: {"abstract", "summary"},
        CanonicalSection.INTRODUCTION: {"introduction", "background", "intro"},
        CanonicalSection.METHODS: {"methods", "method", "materials and methods"},
        CanonicalSection.RESULTS: {"results", "findings"},
        CanonicalSection.DISCUSSION: {"discussion", "conclusion", "conclusions"},
        CanonicalSection.REFERENCES: {"references", "bibliography", "works cited"},
        CanonicalSection.ACKNOWLEDGMENT: {"acknowledgments", "acknowledgements"},
        CanonicalSection.FUNDING: {"funding"},
        CanonicalSection.KEYWORDS: {"keywords", "key words"},
        CanonicalSection.OPEN_DATA: {"data availability", "code availability"},
        CanonicalSection.COI: {"conflict of interest", "competing interests"},
        CanonicalSection.ETHICS: {"ethics", "ethical approval"},
        CanonicalSection.AUTHOR_CONTRIBUTIONS: {"author contributions"},
        CanonicalSection.APPENDIX: {"appendix"},
        CanonicalSection.ENDNOTE: {"supplementary material"},
    }.items():
        if norm in aliases:
            return canon
    return CanonicalSection.UNKNOWN


def _nfc_cut(text: str, start: int) -> int:
    """Index of the last character of *text*, from *start* on, that NFC cannot
    join to what precedes it, or 0 when there is none.

    Normalising each side of that point apart gives the text normalised
    whole: the character starts with a starter, so canonical reordering stops
    there and what follows composes with it or later, and it does not compose
    with what precedes it. Every ASCII character qualifies.
    """
    nfc = unicodedata.normalize
    for at in range(len(text) - 1, max(start, 1) - 1, -1):
        char = text[at]
        if char < "\x80":
            return at
        if unicodedata.combining(nfc("NFD", char)[0]):
            continue
        head = text[:at]
        if nfc("NFC", head + char) == nfc("NFC", head) + nfc("NFC", char):
            return at
    return 0


def _without_inert_marks(text: str) -> tuple[str, int]:
    """*text* in NFD without the marks that cannot change how NFC joins it,
    and how many were left out.

    NFC composes at most three marks onto one character, so after a starter
    the fifth and later marks of a combining class never compose, and one of
    the first four stays to block whatever they would block: each adds one
    character to the NFC length wherever it stands.
    """
    kept: list[str] = []
    per_class: dict[int, int] = {}
    decomposed = unicodedata.normalize("NFD", text)
    for char in decomposed:
        ccc = unicodedata.combining(char)
        if not ccc:
            per_class.clear()
        elif per_class.get(ccc, 0) < 4:
            per_class[ccc] = per_class.get(ccc, 0) + 1
        else:
            continue
        kept.append(char)
    return "".join(kept), len(decomposed) - len(kept)


def _with_collapsed(state: tuple[int, bool, bool], text: str) -> tuple[int, bool, bool]:
    """*state* with *text* appended: the length of the text read so far with
    collapse_ws applied but not its strip, and whether it starts and ends
    with a space. The text must start where NFC cannot reach back."""
    piece = _WS_RUN_RE.sub(" ", unicodedata.normalize("NFC", text))
    if not piece:
        return state
    length, lead, trail = state
    if not length:
        lead = piece[0] == " "
    return length + len(piece) - (trail and piece[0] == " "), lead, piece[-1] == " "


class _CollapsedLength:
    """``len(collapse_ws(text))`` of text that grows piece by piece.

    The text before the last point NFC cannot reach across (:func:`_nfc_cut`)
    is collapsed once and kept as its length, so each measurement reads only
    the text after that point instead of the whole text again. Only a run of
    combining marks has no such point; past a few hundred characters its
    marks that NFC cannot join are counted and left out
    (:func:`_without_inert_marks`), so that text stays short too.
    """

    def __init__(self) -> None:
        self._done = (0, False, False)
        self._tail: list[str] = []
        # Tail positions below this were searched for a cut and hold none.
        self._searched = 0
        # Marks left out of the tail, and the tail length that prompts the
        # next leaving out.
        self._left_out = 0
        self._shorten_at = 256

    def add(self, text: str) -> None:
        self._tail.append(text)

    def measure(self) -> int:
        tail = "".join(self._tail)
        cut = _nfc_cut(tail, self._searched)
        if cut:
            length, lead, trail = _with_collapsed(self._done, tail[:cut])
            self._done = (length + self._left_out, lead, trail)
            tail = tail[cut:]
            self._left_out, self._shorten_at = 0, 256
        if len(tail) > self._shorten_at:
            tail, left_out = _without_inert_marks(tail)
            self._left_out += left_out
            self._shorten_at = 2 * len(tail) + 256
        self._tail = [tail]
        self._searched = len(tail)
        length, lead, trail = _with_collapsed(self._done, tail)
        length += self._left_out - lead
        return length - 1 if trail and length else length


def _iter_block_nodes(block: Tag | _InlineRun) -> Iterator[Any]:
    """Yield every node inside *block* in document order without DOM mutation."""
    if isinstance(block, _InlineRun):
        for node in block.nodes:
            yield node
            if isinstance(node, Tag):
                yield from node.descendants
    else:
        yield from block.descendants


def _anchor_offsets(block: Tag | _InlineRun, anchors: list[tuple[Tag, str]]) -> list[int]:
    """Character offsets where each anchor's display text starts in the block
    text, for ``(anchor, display text)`` pairs.

    The strings before an anchor in document order are the anchor's prefix;
    block text is that accumulation collapsed, so the collapsed prefix
    length is the anchor's start, plus one separator space when the source
    spells whitespace on either side of it. One walk measures every prefix:
    collapsing each from the block start took time links x block size.
    """
    if not anchors:
        return []
    order = {id(anchor): i for i, (anchor, _) in enumerate(anchors)}
    offsets = [0] * len(anchors)
    prefix = _CollapsedLength()
    last = ""
    for node in _iter_block_nodes(block):
        i = order.get(id(node))
        if i is not None:
            anchor, display = anchors[i]
            offset = prefix.measure()
            if offset and display:
                first_inside = next(
                    (str(s) for s in anchor.descendants if type(s) in (NavigableString, CData)),
                    "",
                )
                if last.isspace() or first_inside[:1].isspace():
                    offset += 1
            offsets[i] = offset
        elif type(node) in (NavigableString, CData) and (text := str(node)):
            prefix.add(text)
            last = text[-1]
    return offsets


def _block_holders(root: Tag) -> set[int]:
    """The ids of the inline elements under *root* that hold a block element,
    at any depth, found in one pass from the leaves up."""
    holders: set[int] = set()
    for tag in reversed(root.find_all(True)):
        for child in tag.children:
            if isinstance(child, Tag) and (
                _tag_name(child) not in _RUN_TAGS or id(child) in holders
            ):
                holders.add(id(tag))
                break
    return holders


def _is_bold_el(el: Tag) -> bool:
    if _tag_name(el) in _BOLD_TAGS:
        return True
    style = el.get("style")
    return style is not None and _BOLD_STYLE_RE.search(str(style)) is not None


def _bold_throughout(block: Tag | _InlineRun) -> bool:
    """Whether every piece of text in *block* is bold: inside ``<b>`` or
    ``<strong>``, or under an element whose style sets a bold font weight
    (the block's own included)."""
    seen = False
    if isinstance(block, _InlineRun):
        stack: list[tuple[Iterator[Any], bool]] = [(iter(block.nodes), False)]
    else:
        stack = [(iter(block.children), _is_bold_el(block))]
    while stack:
        children, in_bold = stack[-1]
        child = next(children, None)
        if child is None:
            stack.pop()
            continue
        if isinstance(child, Tag):
            stack.append((iter(child.children), in_bold or _is_bold_el(child)))
        elif type(child) in (NavigableString, CData) and child.strip():
            if not in_bold:
                return False
            seen = True
    return seen


def _run_has_text(nodes: list[Any]) -> bool:
    """True when any node in *nodes* holds non-whitespace text (matches ``get_text().strip()``)."""
    stack: list[Iterator[Any]] = [iter(nodes)]
    while stack:
        child = next(stack[-1], None)
        if child is None:
            stack.pop()
            continue
        if isinstance(child, Tag):
            stack.append(iter(child.children))
        elif type(child) in (NavigableString, CData) and child.strip():
            return True
    return False


class HtmlParser:
    """Parses article HTML/XHTML bytes into :class:`PaperContents`."""

    def __init__(
        self,
        html_bytes: bytes,
        *,
        metadata_overrides: dict[str, Any] | None = None,
        parsed_soup: BeautifulSoup | None = None,
        parser: HtmlParserName = "lxml",
    ):
        self.html_bytes = html_bytes
        self.metadata_overrides = metadata_overrides or {}
        self._parsed_soup = parsed_soup
        self._html_parser: HtmlParserName = validate_html_parser(parser)
        self.assembler = DocumentAssembler()

        self.sections: list[PaperSection] = []
        self.sentences: list[PaperSentence] = []
        self.links: list[PaperURLLink] = []
        self.tables: list[PaperTable] = []
        self.figures: list[PaperFigure] = []

        self._section_counter = 0
        self._sentence_counter = 1
        self._paragraph_counter = 0
        self._table_counter = 1
        self._figure_counter = 1
        self._current_section_id = 0
        # Each section's type by id, so _in_references is a lookup per block.
        self._section_types: dict[int, CanonicalSection] = {}
        self._heading_stack: list[tuple[int, int]] = [(0, 0)]
        self._detected_title: str | None = None
        # Styled sources (bibr.utils.inline_markup) of the title and of
        # captions, by caption text, when they print formatting.
        self._title_styled: str | None = None
        self._caption_styles: dict[str, str] = {}
        self._metadata: PaperMetadata = PaperMetadata(doi="", title="")
        self._has_structured_metadata: bool = False
        self._native_ref_strings: list[str] | None = None
        self._pending_url_links: list[tuple[str, str, int, int, int]] = []
        # Spans repeat a cell's text in every slot they cover: the tables of
        # one document (an ePub's chapters together) share one limit.
        self._table_budget = TableBudget()
        # The parsed document, the inline elements holding a block (read as
        # containers), and whether bold paragraphs are headings: all set when
        # parse() reads the document.
        self._soup: BeautifulSoup | None = None
        self._block_holders: set[int] = set()
        self._bold_headings = False
        # The section open before the references heading, and whether a
        # reference list (a list element, or paragraphs Word or EndNote marked
        # as entries) has been read under it.
        self._section_before_references = 0
        self._reference_list = False

    @property
    def _deferred_texts(self) -> list[tuple[str, int | None, int, bool, bool]]:
        """Legacy 5-tuple view of deferred text, matching DOCX/JATS."""
        return [
            (e.text, e.page_number, e.section_id, e.needs_segmentation, e.is_formula)
            for e in self.assembler.entries
        ]

    def parse(self) -> PaperContents:
        """Parse HTML structure and leave sentence segmentation deferred."""
        from bibr.exceptions import ProcessingError

        # html5lib is pure-Python and slow on large/pathological markup; bound the
        # input so a huge document can't tie up the parser (audit L9). Byte size
        # bounds node count, so this caps parse work proportionally. Only applies
        # when we parse here: a _parsed_soup comes from inspect_html, which
        # applies the same cap before parsing.
        if self._parsed_soup is None and len(self.html_bytes) > _MAX_HTML_BYTES:
            raise ProcessingError(
                f"HTML input exceeds the {_MAX_HTML_BYTES}-byte parse limit "
                f"({len(self.html_bytes)} bytes)"
            )

        try:
            soup = (
                self._parsed_soup
                if self._parsed_soup is not None
                else _parse_soup(self.html_bytes, parser=self._html_parser)
            )
        except Exception as exc:
            raise ProcessingError(f"Failed to parse HTML: {exc}") from exc

        self._remove_noise(soup)
        self._metadata, self._has_structured_metadata = self._parse_metadata(soup)
        self._detected_title = self._metadata.title or self._first_heading_text(soup)
        if self._detected_title:
            norm_title = " ".join(self._detected_title.split()).casefold()
            for heading in soup.find_all("h1"):
                h_text = " ".join(_text(heading).split()).casefold()
                if (
                    h_text
                    and (
                        h_text == norm_title
                        or (len(h_text) >= 12 and (h_text in norm_title or norm_title in h_text))
                    )
                    and (styled := styled_from_soup(heading))
                ):
                    self._title_styled = styled
                    break
        if self._detected_title and not self._metadata.title:
            self._metadata.title = self._detected_title

        self.sections.append(
            PaperSection(section_id=0, header="Root", level=0, parent_section_id=None)
        )

        root = soup.find("article") or soup.find("main") or soup.body or soup
        self._soup = soup
        self._block_holders = _block_holders(root)
        # A page without heading elements (HTML a word processor wrote from a
        # manuscript whose headings were bolded by hand) has no other sign of
        # its sections.
        self._bold_headings = root.find(_HEADING_TAGS) is None
        self._process_children(root)

        if not self.assembler.entries and not self.tables and not self.figures:
            raise ProcessingError("HTML input did not contain parseable article content")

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
            preparsed_metadata=self._metadata if self._has_structured_metadata else None,
            native_ref_strings=self._native_ref_strings,
            processing_warnings=self._table_budget.warnings(),
        )

    def _make_sentence(
        self,
        entry: DeferredText,
        text: str,
        text_id: int,
        paragraph_id: int,
    ) -> PaperSentence:
        return PaperSentence(
            text_id=text_id,
            text=text,
            section_id=entry.section_id,
            paragraph_id=paragraph_id,
            page_number=entry.page_number,
            from_ocr=False,
            styled_source=entry.styled,
        )

    def apply_segmentation(self, contents: PaperContents, all_segments: list[list[str]]) -> None:
        """Populate sentences from externally-produced segment lists."""
        start_paragraph = self._paragraph_counter
        self.sentences, self._sentence_counter, self._paragraph_counter = self.assembler.emit(
            all_segments,
            sentence_factory=self._make_sentence,
            sentence_counter=self._sentence_counter,
            paragraph_counter=self._paragraph_counter,
        )

        index = SentenceIndex(self.assembler, self.sentences, start_paragraph)
        self.links.extend(index.links(self._pending_url_links))
        contents.sentences = self.sentences
        contents.links = self.links
        contents.sections_text = DocumentAssembler.build_sections_text(self.sentences)
        contents.xrefs = detect_xrefs(self.sentences, self.tables, self.figures)

    def create_content_sections(self, contents: PaperContents) -> None:
        """Create synthetic figure/table sections like DOCX/JATS."""
        for fig in self.figures:
            fig._body_section_id = fig.section_id
            self._section_counter += 1
            contents.sections.append(
                PaperSection(
                    section_id=self._section_counter,
                    header=f"Figure {fig.figure_id}",
                    level=1,
                    parent_section_id=0,
                    section_type=CanonicalSection.FIGURE,
                    synthetic_kind="figure",
                )
            )
            fig.section_id = self._section_counter
            if fig.caption:
                self._paragraph_counter += 1
                contents.sentences.append(
                    PaperSentence(
                        text_id=self._sentence_counter,
                        text=fig.caption,
                        section_id=self._section_counter,
                        paragraph_id=self._paragraph_counter,
                        page_number=None,
                        from_ocr=False,
                        styled_source=self._caption_styles.get(fig.caption),
                    )
                )
                self._sentence_counter += 1

        for tbl in self.tables:
            tbl._body_section_id = tbl.section_id
            self._section_counter += 1
            contents.sections.append(
                PaperSection(
                    section_id=self._section_counter,
                    header=f"Table {tbl.table_id}",
                    level=1,
                    parent_section_id=0,
                    section_type=CanonicalSection.TABLE,
                    synthetic_kind="table",
                )
            )
            tbl.section_id = self._section_counter
            if tbl.caption:
                self._paragraph_counter += 1
                contents.sentences.append(
                    PaperSentence(
                        text_id=self._sentence_counter,
                        text=tbl.caption,
                        section_id=self._section_counter,
                        paragraph_id=self._paragraph_counter,
                        page_number=None,
                        from_ocr=False,
                        styled_source=self._caption_styles.get(tbl.caption),
                    )
                )
                self._sentence_counter += 1

        contents.xrefs.extend(detect_caption_xrefs(contents))

    @staticmethod
    def _remove_noise(soup: BeautifulSoup) -> None:
        if getattr(soup, "_bibr_noise_removed", False):
            return
        # find_all takes a snapshot. Removing an ancestor also destroys the
        # attributes of every descendant still in that snapshot.
        for tag in soup.find_all(_DROP_TAGS):
            if tag.decomposed:
                continue
            # ASP.NET WebForms and similar frameworks wrap the entire page body
            # in an outer <form>. Keep a form that encloses the article root or
            # substantial structured prose instead of deleting the document.
            if tag.name == "form" and (
                tag.find(("article", "main", "h1", "h2")) is not None
                or len(tag.find_all("p", limit=2)) >= 2
            ):
                continue
            tag.decompose()
        for tag in soup.find_all(role=True):
            if tag.decomposed:
                continue
            role = str(tag.get("role") or "").lower()
            if role in {"navigation", "complementary", "banner", "contentinfo", "search"}:
                tag.decompose()
        soup._bibr_noise_removed = True  # type: ignore[attr-defined]

    def _parse_metadata(self, soup: BeautifulSoup) -> tuple[PaperMetadata, bool]:
        meta = PaperMetadata(doi="", title="")
        lookup: dict[str, list[str]] = {}
        for tag in soup.find_all("meta"):
            name = tag.get("name") or tag.get("property") or tag.get("itemprop")
            key = _normal_meta_key(str(name or ""))
            content = str(tag.get("content") or "").strip()
            if key and content:
                lookup.setdefault(key, []).append(content)

        def values(*keys: str) -> list[str]:
            out: list[str] = []
            for key in keys:
                out.extend(lookup.get(_normal_meta_key(key), []))
            return out

        def first_group(*keys: str) -> list[str]:
            """Values from the first populated meta-tag family (avoids doubling
            authors/keywords when both citation_* and dc.* tags are present)."""
            for key in keys:
                vals = lookup.get(_normal_meta_key(key))
                if vals:
                    return list(vals)
            return []

        def first(*keys: str) -> str:
            vals = values(*keys)
            return vals[0] if vals else ""

        structured_title = first("citation_title", "dc.title")
        title = structured_title or first("og.title") or _text(soup.find("title"))
        meta.title = title

        from bibr.utils.text import normalize_doi

        meta_doi = ""
        for raw_id in values("citation_doi", "dc.identifier.doi", "dc.identifier"):
            norm = normalize_doi(raw_id)
            if norm:
                meta_doi = norm
                break
        meta.doi = meta_doi

        meta.abstract = first("citation_abstract", "dc.description", "description")
        meta.keywords = _split_keywords(first_group("citation_keywords", "keywords", "dc.subject"))
        meta.journal = first("citation_journal_title", "citation_journal_abbrev") or None
        meta.volume = first("citation_volume") or None
        meta.issue = first("citation_issue") or None
        meta.first_page = first("citation_firstpage", "citation_first_page") or None
        meta.last_page = first("citation_lastpage", "citation_last_page") or None
        meta.published = _parse_date(
            first("citation_publication_date", "article.published_time", "dc.date", "date")
        )
        meta.publisher = first("dc.publisher", "citation_publisher", "publisher") or None
        meta.license = first("dc.rights", "rights") or None
        meta.pmid = first("citation_pmid") or None
        meta.arxiv = first("citation_arxiv_id") or None
        html_tag = soup.find("html")
        meta.language = (
            first("citation_language", "dc.language")
            or (str(html_tag.get("lang") or "") if html_tag else "")
            or None
        )
        license_link = soup.find("link", rel=lambda rel: rel and "license" in rel)
        if not meta.license and license_link is not None:
            meta.license = str(license_link.get("href") or "").strip() or None

        authors = first_group("citation_author", "dc.creator", "author")
        meta.authors = []
        for idx, author in enumerate(authors, start=1):
            given, family = _split_person_name(author)
            if family or given:
                meta.authors.append(
                    PaperAuthor(
                        author_id=idx,
                        given=given,
                        family=family,
                        affiliation="",
                    )
                )

        overrides = self.metadata_overrides
        has_overrides = False
        for field, value in overrides.items():
            if value not in (None, "", []):
                setattr(meta, field, value)
                has_overrides = True

        # Only treat HTML metadata as preparsed when bibliographic <meta> tags
        # (citation_*/dc.* title, authors, DOI/PMID/arXiv) or explicit overrides
        # actually supplied article metadata; meta-less HTML (or pages carrying
        # only <title>/SEO description tags) leaves preparsed_metadata=None so
        # CoreMetadataExtractor can recover authors, DOI, and abstract from text.
        has_structured = bool(
            structured_title or meta.authors or meta_doi or meta.pmid or meta.arxiv or has_overrides
        )
        return meta, has_structured

    @staticmethod
    def _first_heading_text(soup: BeautifulSoup) -> str | None:
        heading = soup.find(_HEADING_TAGS)
        text = _text(heading)
        return text or None

    def _process_children(self, parent: Tag) -> None:
        # The walk keeps its own stack, as _flatten does: html5lib does not
        # bound nesting depth, and recursing per container hit Python's
        # recursion limit on deeply nested <div>s or unclosed <span>s.
        stack: list[Iterator[Any]] = [iter(self._blocks(parent))]
        while stack:
            child = next(stack[-1], None)
            if child is None:
                stack.pop()
                continue
            if isinstance(child, _InlineRun):
                self._handle_text_block(child)
                continue
            if not isinstance(child, Tag):
                continue
            name = _tag_name(child)
            if name in _NON_CONTENT_TAGS:
                continue
            if name in _HEADING_TAGS:
                self._handle_heading(child)
            elif name in _BLOCK_TEXT_TAGS:
                self._handle_text_block(child)
            elif name in {"ol", "ul"}:
                if self._in_references() or self._looks_like_reference_list(child):
                    self._handle_reference_items(child)
                else:
                    self._process_list(child)
            elif name == "li":
                if self._in_references():
                    self._append_reference(_text(child))
                else:
                    self._handle_text_block(child)
            elif name == "dl" and (self._in_references() or self._looks_like_reference_list(child)):
                self._handle_reference_definitions(child)
            elif name == "table":
                self._handle_table(child)
            elif name == "figure":
                stack.append(self._figure_blocks(child))
            elif self._is_reference_container(child):
                self._handle_reference_container(child)
            else:
                # Every other element (known containers and unknown tags alike)
                # may hold text deeper down — descend rather than drop it.
                stack.append(iter(self._blocks(child)))

    def _blocks(self, container: Tag) -> list[Any]:
        """*container*'s children, each run of inline content between them
        (text, inline elements, line breaks) wrapped in a read-only ``_InlineRun``.

        A browser lays out such a run as a paragraph whatever element holds
        it, but the walk only read text from blocks: the paragraphs of a page
        written as ``<div>text</div>`` (ScienceDirect's are), a definition
        list's entries and citeproc's ``<div class="csl-entry">`` references
        were all dropped. An inline element holding a block (``<a>`` around a
        ``<div>``) stays a container.
        """
        out: list[Any] = []
        run: list[Any] = []

        def flush() -> None:
            if run and _run_has_text(run):
                out.append(_InlineRun(list(run)))
            run.clear()

        for child in container.children:
            if isinstance(child, Tag):
                if _tag_name(child) in _RUN_TAGS and id(child) not in self._block_holders:
                    run.append(child)
                    continue
                flush()
                out.append(child)
            elif type(child) in (NavigableString, CData):
                run.append(child)
        flush()
        return out

    def _handle_heading(self, tag: Tag) -> None:
        header = _text(tag)
        if not header:
            return
        self._open_section(header, int(_tag_name(tag)[1]))

    def _open_section(self, header: str, level: int) -> None:
        if names_reference_list(header) and not self._in_references():
            self._section_before_references = self._current_section_id
        self._reference_list = False
        while self._heading_stack and self._heading_stack[-1][0] >= level:
            self._heading_stack.pop()
        parent_id = self._heading_stack[-1][1] if self._heading_stack else 0
        self._section_counter += 1
        section_id = self._section_counter
        section_type = _map_heading(header)
        if (
            self._detected_title
            and header == self._detected_title
            and section_type == CanonicalSection.UNKNOWN
        ):
            # A page without a title of its own takes its first heading as
            # one; a "References" or "Abstract" heading still heads its section.
            section_type = CanonicalSection.TITLE
        self.sections.append(
            PaperSection(
                section_id=section_id,
                header=header,
                level=level,
                parent_section_id=parent_id,
                section_type=section_type,
                classification_score=1.0 if section_type != CanonicalSection.UNKNOWN else 0.0,
                classification_source=(
                    "title" if section_type == CanonicalSection.TITLE else "exact_alias"
                )
                if section_type != CanonicalSection.UNKNOWN
                else None,
            )
        )
        self._section_types[section_id] = section_type
        self._heading_stack.append((level, section_id))
        self._current_section_id = section_id

    def _handle_text_block(self, tag: Tag | _InlineRun) -> None:
        text = _text(tag)
        if not text:
            return
        if isinstance(tag, _InlineRun) or _tag_name(tag) == "p":
            if reads_as_reference_heading(text):
                # A paragraph reading "References" heads the list whatever its
                # markup; under a references heading already, it repeats it.
                if not self._in_references():
                    self._open_section(text, self._top_heading_level())
                return
            if self._bold_headings and reads_as_bold_heading(text) and _bold_throughout(tag):
                self._open_section(text, self._top_heading_level())
                return
            if isinstance(tag, Tag) and (
                _BIBLIOGRAPHY_CLASSES & set(_attr_tokens(tag, "class").split())
            ):
                if not self._in_references():
                    self._ensure_references_section()
                self._reference_list = True
                self._append_reference(text)
                return
        # A dated paragraph after a reference list can be one more entry
        # (typed in by hand after the ones Word marked); anything else follows
        # the list rather than belonging to it.
        if self._in_references() and self._reference_list and not YEARISH_RE.search(text):
            self._end_reference_list()
        if self._in_references():
            self._append_reference(text)
            return
        deferred_index = self.assembler.append(
            text,
            None,
            self._current_section_id,
            True,
            False,
            styled=styled_from_soup(
                tag.nodes if isinstance(tag, _InlineRun) else tag,
                separate=lambda name: name not in _INLINE_TAGS,
            ),
        )

        def _external_href(raw_href: str) -> str:
            href = raw_href.strip()
            if not href or href.startswith("#"):
                return ""
            low = href.lower()
            if not (
                low.startswith("http://")
                or low.startswith("https://")
                or low.startswith("ftp://")
                or low.startswith("doi:")
            ):
                return ""
            return clean_extracted_url(href)

        links: list[tuple[Tag, str, str]] = []
        if isinstance(tag, _InlineRun):
            for node in _iter_block_nodes(tag):
                if isinstance(node, Tag) and _tag_name(node) == "a" and node.has_attr("href"):
                    url = _external_href(str(node.get("href") or ""))
                    if url:
                        links.append((node, url, _text(node)))
        else:
            for a in tag.find_all("a", href=True):
                url = _external_href(str(a.get("href") or ""))
                if url:
                    links.append((a, url, _text(a)))
        if links:
            offsets = _anchor_offsets(tag, [(a, display) for a, _, display in links])
            for (_, url, display), offset in zip(links, offsets, strict=True):
                self._pending_url_links.append(
                    (url, display, self._current_section_id, deferred_index, offset)
                )

    def _process_list(self, tag: Tag) -> None:
        for li in tag.find_all("li", recursive=False):
            self._handle_text_block(li)

    def _handle_reference_items(self, tag: Tag) -> None:
        if not self._in_references():
            self._ensure_references_section()
        for li in tag.find_all("li", recursive=False):
            self._append_reference(_text(li))
        self._reference_list = True

    def _handle_reference_definitions(self, tag: Tag) -> None:
        """A reference list written as a definition list: each ``<dd>``
        entry, after the label its ``<dt>`` prints ("[1]")"""
        if not self._in_references():
            self._ensure_references_section()
        label = ""
        for child in tag.find_all(["dt", "dd"], recursive=False):
            if _tag_name(child) == "dt":
                label = _text(child)
                continue
            self._append_reference(f"{label} {_text(child)}")
            label = ""
        if label:
            self._append_reference(label)
        self._reference_list = True

    def _is_reference_container(self, tag: Tag) -> bool:
        """Whether *tag* holds a reference list and nothing else, by its
        class or id (``_REFERENCE_CONTAINER_NAMES``)."""
        if _tag_name(tag) in _RUN_TAGS:
            return False
        names = set(_attr_tokens(tag, "id", "class").split())
        return bool(names & _REFERENCE_CONTAINER_NAMES)

    def _handle_reference_container(self, tag: Tag) -> None:
        """Each entry of a reference-list container: its lists' items, and
        its other blocks (citeproc's ``<div class="csl-entry">``) one each,
        without the headings inside it."""
        if not self._in_references():
            self._ensure_references_section()
        stack: list[Iterator[Any]] = [iter(self._blocks(tag))]
        while stack:
            child = next(stack[-1], None)
            if child is None:
                stack.pop()
                continue
            if isinstance(child, _InlineRun):
                self._append_reference(_text(child))
                continue
            name = _tag_name(child)
            if name in _HEADING_TAGS or name in _NON_CONTENT_TAGS:
                continue
            if name in {"ol", "ul"}:
                for li in child.find_all("li", recursive=False):
                    self._append_reference(_text(li))
            elif name in {"p", "li", "dd", "dt"} or self._holds_only_runs(child):
                self._append_reference(_text(child))
            else:
                stack.append(iter(self._blocks(child)))
        self._reference_list = True

    def _holds_only_runs(self, tag: Tag) -> bool:
        """Whether *tag* holds text and inline elements only, no block."""
        return all(
            not isinstance(child, Tag)
            or (_tag_name(child) in _RUN_TAGS and id(child) not in self._block_holders)
            for child in tag.children
        )

    def _end_reference_list(self) -> None:
        """Close the reference list: what follows it under the same heading
        (a note, a licence, the page's tables) goes back to the section open
        before the references heading, so it is not read as references."""
        self._reference_list = False
        self._current_section_id = self._section_before_references
        while len(self._heading_stack) > 1 and self._heading_stack[-1][1] != (
            self._current_section_id
        ):
            self._heading_stack.pop()

    def _top_heading_level(self) -> int:
        """The level of a heading no element marks: that of the shallowest
        section heading so far other than the title, else 1."""
        levels = [
            section.level
            for section in self.sections[1:]
            if section.section_type != CanonicalSection.TITLE
        ]
        return min(levels, default=1)

    def _ensure_references_section(self) -> None:
        self._section_before_references = self._current_section_id
        self._reference_list = False
        self._section_counter += 1
        section_id = self._section_counter
        self.sections.append(
            PaperSection(
                section_id=section_id,
                header=REFERENCES_HEADER,
                level=1,
                parent_section_id=0,
                section_type=CanonicalSection.REFERENCES,
                classification_score=1.0,
                classification_source="exact_alias",
            )
        )
        self._section_types[section_id] = CanonicalSection.REFERENCES
        self._heading_stack = [(0, 0), (1, section_id)]
        self._current_section_id = section_id

    def _append_reference(self, text: str) -> None:
        text = collapse_ws(text).strip()
        if not text:
            return
        if self._native_ref_strings is None:
            self._native_ref_strings = []
        self._native_ref_strings.append(text)
        self.assembler.append(text, None, self._current_section_id, False, False)

    def _in_references(self) -> bool:
        return self._section_types.get(self._current_section_id) == CanonicalSection.REFERENCES

    @staticmethod
    def _looks_like_reference_list(tag: Tag) -> bool:
        tokens = _attr_tokens(tag, "id", "class", "role", "aria-label")
        return any(word in tokens for word in ("reference", "bibliography", "citation"))

    def _handle_table(self, tag: Tag, *, fallback_caption: Tag | None = None) -> bool:
        """Return whether the table was kept, including labelled scans."""
        if is_hidden_table(tag):
            # A display:none table (a print-only or responsive duplicate of a
            # visible one) is not part of the page as read.
            return False
        caption_tag = tag.find("caption", recursive=False)
        caption = _text(caption_tag) or None
        if not caption and fallback_caption is not None:
            caption_tag = fallback_caption
            caption = _text(caption_tag) or None
        label = caption_label(caption, "table")
        try:
            df = html_table_frame(tag, self._table_budget)
        except Exception as exc:  # noqa: BLE001
            logger.warning("HTML table parse failed: %s", exc)
            df = None
        if df is None:
            # No cell grid (an image-only table, say, or one over the table
            # limits, which the budget's warning records). A table whose caption
            # prints a table label ("Table 3. ...") is still a table that
            # mentions resolve to, so it is kept with its markup and no
            # contents. Any other grid-less table is dropped: a spacer, or a
            # layout table holding a figure ("Figure 1. ...").
            if label is None:
                return False
            df = pd.DataFrame()
        from bibr.ocr.table_headers import count_html_header_rows

        self._remember_caption_style(caption, caption_tag)
        if (
            fallback_caption is not None
            and caption_tag is not fallback_caption
            and _text(fallback_caption) != caption
        ):
            # A table can have both its own caption and a separate note
            # printed by the surrounding figure.
            self._handle_text_block(fallback_caption)
        html = str(tag)
        header_rows = count_html_header_rows(html, df) if len(df.columns) > 0 else None
        self.tables.append(
            PaperTable(
                table_id=self._table_counter,
                df=df,
                tbl_html=html,
                section_id=self._current_section_id,
                caption=caption,
                page_number=None,
                parts=[
                    PaperTablePart(
                        page_number=None,
                        bbox=None,
                        tbl_html=html,
                        df=df,
                    )
                ],
                label=label,
                header_rows=header_rows,
            )
        )
        self._table_counter += 1
        return True

    def _remember_caption_style(self, caption: str | None, caption_tag: Any) -> None:
        """Keep the styled source of a caption, by its text."""
        if caption and caption_tag is not None:
            styled = styled_from_soup(caption_tag, separate=lambda name: name not in _INLINE_TAGS)
            if styled:
                self._caption_styles[caption] = styled

    def _figure_children(self, tag: Tag) -> Iterator[Tag]:
        """Find the caption, media and text blocks owned by this figure.

        A figure can wrap a table several containers deep. Stop at each table
        and subfigure so a cell's contents stay in the grid and a subfigure
        keeps its own caption. The outer block walk handles nested figures.
        """
        stack: list[Iterator[Any]] = [iter(tag.children)]
        while stack:
            child = next(stack[-1], None)
            if child is None:
                stack.pop()
                continue
            if not isinstance(child, Tag):
                continue
            name = _tag_name(child)
            if name in {"table", "figure", "figcaption"} or name in _FIGURE_MEDIA:
                yield child
            else:
                # Listings and quotes can sit alongside a table. Read each
                # text block at its innermost level and still find any image.
                if name in _BLOCK_TEXT_TAGS and id(child) not in self._block_holders:
                    yield child
                stack.append(iter(child.children))

    def _figure_blocks(self, tag: Tag) -> Iterator[Tag]:
        """Assign the caption once, then visit the figure's blocks in order."""
        blocks: list[Tag] = []
        caption_tag: Tag | None = None
        image: Tag | None = None
        has_media = False
        for child in self._figure_children(tag):
            name = _tag_name(child)
            if name == "figcaption":
                if caption_tag is None:
                    caption_tag = child
            elif name in _FIGURE_MEDIA:
                has_media = True
                if name == "img" and image is None:
                    image = child
            else:
                blocks.append(child)

        caption = _text(caption_tag)
        # A separate image or an explicit Figure label keeps the caption.
        # Otherwise a table wrapper's caption belongs to its first visible
        # table only. Repeating the label would make references ambiguous.
        table_wrapper = (
            not has_media
            and any(block.name == "table" for block in blocks)
            and not any(block.name == "figure" for block in blocks)
            and not caption_label(caption, "figure")
        )
        if table_wrapper:
            kept = False
            fallback = caption_tag
            for block in blocks:
                if block.name != "table":
                    yield block
                    continue
                if is_hidden_table(block):
                    continue
                if self._handle_table(block, fallback_caption=fallback):
                    kept = True
                elif image is None:
                    image = block.find("img")
                fallback = None
            if kept:
                return
            if image is None:
                # Gridless layout tables can still have a visible note.
                if caption_tag is not None:
                    self._handle_text_block(caption_tag)
                return
            # An image in a gridless layout table is still a figure.
            blocks.clear()

        if caption or has_media or not blocks:
            self._remember_caption_style(caption, caption_tag)
            if not caption and image is not None:
                caption = str(image.get("alt") or "").strip()
            self._add_figure(caption)
        yield from blocks

    def _add_figure(self, caption: str) -> None:
        self.figures.append(
            PaperFigure(
                figure_id=self._figure_counter,
                section_id=self._current_section_id,
                image_b64=None,
                caption=caption or None,
                page_number=None,
                parts=[
                    PaperFigurePart(
                        page_number=None,
                        bbox=None,
                        image_b64=None,
                    )
                ],
                label=caption_label(caption, "figure"),
            )
        )
        self._figure_counter += 1


def _declared_encodings(html_bytes: bytes) -> list[str]:
    """The names a page gives for its encoding: its ``<meta charset>``, then its XML declaration."""
    # What stands in a comment declares nothing.
    first, *rest = html_bytes.split(b"<!--")
    markup = first + b"".join(part.partition(b"-->")[2] for part in rest)
    found = (_META_CHARSET_RE.search(markup), XML_DECLARED_ENCODING_RE.match(html_bytes))
    return [match.group(1).decode("ascii", "replace") for match in found if match]


def _misread_letters(words: str, alphabets: tuple[str, ...]) -> int:
    """How many letters of *words* are not of one language: the best fitting of *alphabets*.

    Words with a capital are left out: names come from many languages.
    """
    text = " ".join(word for word in words.split() if word.islower())
    # "ª", "º" and "µ" count as letters in Unicode, but are signs in a text.
    letters = Counter(c for c in text if c.isalpha() and not c.isascii() and c not in "ªºµ")
    fitting = max(sum(letters[c] for c in alphabet) for alphabet in alphabets)
    return letters.total() - fitting + len(_MISREAD_SIGN_RE.findall(text))


def _undeclared_encoding(html_bytes: bytes) -> str:
    """The encoding of a page that is not in UTF-8 and names no encoding bibr can use."""
    # Latin text has a letter outside ASCII here and there; long runs of such bytes
    # are the words of another script. A row of one or two signs is no word: an
    # indent of non-breaking spaces, a line of dashes.
    runs = _NON_ASCII_RUN_RE.findall(html_bytes)
    in_words = sum(len(run) for run in runs if len(set(run)) > 2)
    if in_words > len(html_bytes.translate(None, _ASCII_BYTES)) - sum(map(len, runs)):
        # Beautiful Soup guesses which script.
        for guess in EncodingDetector(html_bytes, is_html=True).encodings:
            with contextlib.suppress(LookupError, ValueError):
                html_bytes.decode(guess)
                return guess
        return "cp1252"
    # The first words with a byte outside ASCII are enough to tell the language.
    found = (match.group() for match in _BYTE_WORD_RE.finditer(html_bytes))
    words = b" ".join(itertools.islice((w for w in found if not w.isascii()), 20_000))
    misread = {
        encoding: _misread_letters(words.decode(encoding, "replace"), alphabets)
        for encoding, alphabets in _LATIN_ALPHABETS.items()
    }
    western = misread.pop("cp1252")
    other = min(misread, key=misread.__getitem__)
    # Clearly better only: a page in several Western languages fits no single
    # alphabet either.
    return other if western >= 3 + 6 * misread[other] else "cp1252"


def _detect_utf16_encoding(html_bytes: bytes) -> tuple[str, int] | None:
    """Detect UTF-16 HTML encoding and BOM length (0 or 2), or ``None``.

    Explicitly excludes UTF-32 BOMs (``\\xff\\xfe\\x00\\x00`` shares a prefix
    with ``BOM_UTF16_LE``) so UTF-32 inputs stay rejected. Recognizes both
    BOM-prefixed UTF-16 (``utf-16``, ``utf-16-le``, ``utf-16-be``) and
    BOM-less UTF-16LE/BE markup opening with ASCII tag/whitespace bytes.
    """
    if html_bytes.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        return None
    if html_bytes.startswith(codecs.BOM_UTF16_LE):
        return ("utf-16-le", 2)
    if html_bytes.startswith(codecs.BOM_UTF16_BE):
        return ("utf-16-be", 2)
    head = html_bytes[: min(len(html_bytes), 64)]
    if len(head) >= 8 and b"\x00" in head:
        evens = head[0::2]
        odds = head[1::2]
        if (
            all(b == 0 for b in odds[:4])
            and all(0x09 <= b <= 0x7E for b in evens[:4])
            and b"<" in evens
        ):
            return ("utf-16-le", 0)
        if (
            all(b == 0 for b in evens[:4])
            and all(0x09 <= b <= 0x7E for b in odds[:4])
            and b"<" in odds
        ):
            return ("utf-16-be", 0)
    return None


def _to_utf8(html_bytes: bytes) -> bytes:
    """*html_bytes* in UTF-8, whatever encoding the page is written in.

    Bytes with a UTF-16 BOM or unambiguous BOM-less UTF-16 markup are decoded
    explicitly to UTF-8. Bytes that decode as UTF-8 are UTF-8 text in practice,
    whatever the page declares: a saved page has lost the HTTP header, which
    goes before a ``<meta charset>``. Other bytes are in the encoding the page
    declares, and without one in the encoding its letters fit, mostly
    windows-1252.
    """
    utf16 = _detect_utf16_encoding(html_bytes)
    if utf16 is not None:
        enc, bom_len = utf16
        return html_bytes[bom_len:].decode(enc, "replace").lstrip("\ufeff").encode("utf-8")
    if html_bytes.startswith(codecs.BOM_UTF8):
        return html_bytes[len(codecs.BOM_UTF8) :]
    try:
        html_bytes.decode("utf-8")
    except UnicodeDecodeError:
        pass
    else:
        # ISO-2022-JP and its like write every letter in ASCII bytes, after an escape.
        if not (html_bytes.isascii() and b"\x1b" in html_bytes):
            return html_bytes
    names = _declared_encodings(html_bytes)
    declared = [webencodings.lookup(name) for name in names]
    for name, known in zip(names, declared, strict=True):
        if known is None or known.name == "replacement":
            # Not for browsers, but Python may read it: ibm850, iso-2022-kr.
            try:
                return html_bytes.decode(name).encode("utf-8")
            except (LookupError, ValueError):
                continue
        # A declaration that reads as ASCII is not in UTF-16, and
        # "x-user-defined" stands for no characters.
        if not known.name.startswith("utf-") and known.name != "x-user-defined":
            page: str = webencodings.decode(html_bytes, known)[0]
            return page.encode("utf-8")
    # A UTF-8 page can hold a few foreign bytes, such as quotation marks pasted
    # in windows-1252. Text in another encoding holds next to no valid UTF-8
    # characters; Chinese, Japanese, Korean and Thai hold up to one for three
    # foreign bytes.
    text = html_bytes.decode("utf-8", "surrogateescape")
    valid = html_bytes.decode("utf-8", "ignore")
    characters = len(valid) - len(valid.encode("ascii", "ignore"))
    says_utf8 = any(known is not None and known.name == "utf-8" for known in declared)
    if characters * (10 if says_utf8 else 2) >= len(text) - len(valid):
        return _FOREIGN_BYTE_RE.sub(
            lambda byte: byte[0].encode("utf-8", "surrogateescape").decode("cp1252", "replace"),
            text,
        ).encode("utf-8")
    return html_bytes.decode(_undeclared_encoding(html_bytes), "replace").encode("utf-8")


def _parse_soup(html_bytes: bytes, *, parser: HtmlParserName = "lxml") -> BeautifulSoup:
    """Parse *html_bytes* with *parser* (``"html5lib"`` or ``"lxml"``) in the encoding they are in.

    UTF-16 (with or without BOM) and non-UTF-8 pages are transcoded to UTF-8
    via :func:`_to_utf8` so both parsers decode them reliably without losing
    markup or choking on BOM/encoding edge cases.
    """
    chosen = validate_html_parser(parser)
    if _detect_utf16_encoding(html_bytes) is not None:
        return BeautifulSoup(_to_utf8(html_bytes), chosen, from_encoding="utf-8")
    if html_bytes.startswith(codecs.BOM_UTF8):
        return BeautifulSoup(html_bytes, chosen)
    return BeautifulSoup(_to_utf8(html_bytes), chosen, from_encoding="utf-8")


def _reads_as_markup(html_bytes: bytes) -> bool:
    """Whether the start of *html_bytes* holds an HTML element tag.

    Decodes by BOM when present (UTF-8, UTF-16LE, UTF-16BE) as well as
    unambiguous BOM-less UTF-16LE/BE markup while refusing UTF-32, and
    otherwise decodes as windows-1252. A NUL ahead of the first tag means
    binary data that merely contains ``<p``, such as a gzipped page.
    """
    if html_bytes.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        return False
    utf16 = _detect_utf16_encoding(html_bytes)
    if utf16 is not None:
        enc, bom_len = utf16
        window = html_bytes[bom_len : bom_len + _SNIFF_BYTES]
        # Keep an even byte length so a truncated sniff window does not split a code unit.
        if len(window) % 2:
            window = window[:-1]
        text = window.decode(enc, errors="replace").lstrip("\ufeff")
    elif html_bytes.startswith(codecs.BOM_UTF8):
        text = html_bytes[len(codecs.BOM_UTF8) : _SNIFF_BYTES].decode("utf-8", errors="replace")
    else:
        text, _ = webencodings.decode(html_bytes[:_SNIFF_BYTES], "windows-1252", errors="replace")
    match = _ELEMENT_RE.search(text)
    return match is not None and "\x00" not in text[: match.start()]


def inspect_html(
    html_bytes: bytes, *, parser: HtmlParserName = "lxml"
) -> tuple[bool, BeautifulSoup | None]:
    """Return whether HTML has article text plus its reusable parsed DOM.

    Raises :class:`~bibr.exceptions.InputValidationError` for input over
    ``_MAX_HTML_BYTES`` before parsing: the pipeline hands the DOM returned
    here to :class:`HtmlParser`, so this is where the cap applies.
    """
    chosen = validate_html_parser(parser)
    if len(html_bytes) > _MAX_HTML_BYTES:
        from bibr.exceptions import InputValidationError

        raise InputValidationError(
            f"HTML input exceeds the {_MAX_HTML_BYTES}-byte parse limit ({len(html_bytes)} bytes)"
        )
    if not _reads_as_markup(html_bytes):
        return False, None
    try:
        soup = _parse_soup(html_bytes, parser=chosen)
    except Exception:
        return False, None
    HtmlParser._remove_noise(soup)
    root = soup.find("article") or soup.find("main") or soup.body or soup
    has_content = bool(collapse_ws(root.get_text(" ", strip=True)).strip())
    return has_content, soup if has_content else None
