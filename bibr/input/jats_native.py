"""Native JATS-XML parser: ``<article>`` XML → PaperContents.

Accepts a JATS (Journal Article Tag Suite) XML document and produces the same
:class:`~bibr.paper_contents.PaperContents` shape the PDF and DOCX paths build,
so the pipeline can dispatch on file type without further branching. Because
JATS carries the full front matter and a structured reference list, this parser
also pre-populates a :class:`~bibr.models.PaperMetadata` (stashed on
``contents.preparsed_metadata``) and ingests the ref-list natively — so
post-parse can skip the core LLM extraction and, for structured
``element-citation`` refs, the reference extractor entirely.

Mirrors :class:`bibr.input.docx_native.DocxParser`'s public surface
(``parse``, ``_deferred_texts``, ``apply_segmentation``,
``create_content_sections``) and reuses the shared
:class:`~bibr.structure.assembler.DocumentAssembler`. Sentence segmentation is
deferred exactly like the DOCX path — every entry has ``page_number=None``.

JATS files may or may not declare namespaces (default JATS namespace, the
``xlink`` namespace for hrefs, ``mml`` for math). All element/attribute lookups
match on the local name so both namespaced and bare documents parse.
"""

from __future__ import annotations

import base64
import bisect
import itertools
import logging
import re
from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Protocol

import pandas as pd

from bibr.exceptions import InputValidationError
from bibr.input.inline_styles import (
    DF_COMP_AFTER_RE,
    DF_STAT_BEFORE_RE,
    DF_SUB_TEXT_RE,
    SUB_DF_TRANS,
    chi_square_unicode,
    df_subscript_unicode,
    math_power_ten,
    power_ten_unicode,
    split_ten_prefix,
    styled_from_xml,
    xml_tail_after,
)
from bibr.input.jats_bundle import (
    MAX_AGGREGATE_IMAGE_BYTES,
    ValidatedJatsDocument,
    load_local_graphic_asset,
    resolve_asset_from_map,
    unwrap_jats_tree,
)
from bibr.input.mathml_whitespace import FlatText, mspace_separates
from bibr.input.sentence_offsets import SentenceIndex, printed_links
from bibr.input.xml_entities import parse_xml, resolve_entity_refs
from bibr.models import (
    ORGANIZATION_ROLE,
    Affiliation,
    FundingEntry,
    PaperAuthor,
    PaperMetadata,
    PaperReference,
    canonicalize_orcid,
    migrate_bib_type,
)
from bibr.paper_contents import (
    CanonicalSection,
    NativeReferenceAnchor,
    PaperContents,
    PaperContributor,
    PaperFigure,
    PaperFigurePart,
    PaperReview,
    PaperReviewText,
    PaperSection,
    PaperSentence,
    PaperSubject,
    PaperSupplement,
    PaperTable,
    PaperTablePart,
    PaperURLLink,
    PaperXref,
)
from bibr.structure.assembler import DeferredText, DocumentAssembler
from bibr.structure.float_labels import FloatKind, caption_label, label_element_label
from bibr.structure.html_table import (
    _MAX_COLSPAN,
    _MAX_ROWSPAN,
    TableBudget,
    TableSpans,
    _span,
    max_table_width,
)
from bibr.structure.xref_utils import detect_xrefs, printed_number, tagged_equation_labels
from bibr.utils.frame_html import frame_html
from bibr.utils.inline_markup import join_styled
from bibr.utils.inline_markup import parse as parse_inline
from bibr.utils.inline_markup import render as render_inline
from bibr.utils.text import (
    CollapsedLength,
    clean_extracted_url,
    collapse_ws,
    normalize_doi,
)

logger = logging.getLogger(__name__)

# JATS ``@publication-type`` values → BibType strings. Falls back to
# ``migrate_bib_type`` (which knows the BibTeX/Crossref spellings) for anything
# not listed here, e.g. "book-chapter".
_JATS_PUB_TYPE: dict[str, str] = {
    "journal": "journal_article",
    "book": "book",
    "chapter": "book_chapter",
    "confproc": "conference_paper",
    "conf-proc": "conference_paper",
    "conference": "conference_paper",
    "data": "dataset",
    "database": "dataset",
    "software": "software",
    "preprint": "preprint",
    "report": "report",
    "web": "other",
    "webpage": "other",
    "other": "other",
}

_ROR_ID_RE = re.compile(r"^(?:https?://ror\.org/)?(0[a-z0-9]{6}[0-9]{2})/?$", re.IGNORECASE)
_REVIEW_ROUND_RE = re.compile(r"(?:\bround\s*|\br)([1-9][0-9]*)\b", re.IGNORECASE)
_JATS_IN_PRESS_RE = re.compile(
    r"\b(?:in\s+press|forthcoming|advance\s+online|epub\s+ahead\s+of\s+print"
    r"|ahead\s+of\s+print|to\s+appear)\b",
    re.IGNORECASE,
)
# How a comment names the link of its entry: "doi", "Medline", "Available from: ...".
_LINK_LABEL_RE = re.compile(
    r"https?://(?:dx\.)?doi\.org/"
    r"|\b(?:available(?:\s+(?:online|at|from))?|retrieved\s+from|doi|medline|pubmed|crossref"
    r"|google\s+scholar|url|link|accessed|isbn)\b",
    re.IGNORECASE,
)
_MONTH_NAME_TO_NUM: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}


def _says_more_than_its_link(comment: str, *links: str | None) -> bool:
    """Whether a reference's comment holds text besides the entry's own links and their labels."""
    rest = comment.casefold()
    for link in links:
        if link:
            rest = rest.replace(link.casefold(), " ")
    return any(char.isalnum() for char in _LINK_LABEL_RE.sub(" ", rest))


def _parse_month_num(raw: str) -> int | None:
    cleaned = raw.strip().rstrip(".").lower()
    if not cleaned:
        return None
    if cleaned.isdigit():
        val = int(cleaned)
        return val if 1 <= val <= 12 else None
    return _MONTH_NAME_TO_NUM.get(cleaned)


def _parse_day_num(raw: str) -> int | None:
    cleaned = raw.strip()
    if cleaned.isdigit():
        val = int(cleaned)
        return val if 1 <= val <= 31 else None
    return None


# JATS <sub-article article-type="..."> / <response response-type="..."> → Schema 12.6 review_type.
_REVIEW_TYPE_MAP: dict[str, str] = {
    "decision-letter": "decision_letter",
    "decision_letter": "decision_letter",
    "decision": "decision_letter",
    "referee-report": "referee_report",
    "referee_report": "referee_report",
    "reviewer-report": "referee_report",
    "reviewer_report": "referee_report",
    "peer-review": "referee_report",
    "peer_review": "referee_report",
    "peer-review-report": "referee_report",
    "review-comment": "referee_report",
    "reviewer-comment": "referee_report",
    "reviewer_comment": "referee_report",
    "public-review": "referee_report",
    "public_review": "referee_report",
    "review": "referee_report",
    "reply": "author_response",
    "author-reply": "author_response",
    "author_reply": "author_response",
    "rebuttal": "author_response",
    "author-comment": "author_response",
    "author_comment": "author_response",
    "author-response": "author_response",
    "author_response": "author_response",
    "response": "author_response",
    "editor-report": "editor_report",
    "editor_report": "editor_report",
    "editorial-decision": "editor_report",
    "assessment": "assessment",
    "elife-assessment": "assessment",
    "elife_assessment": "assessment",
    "acceptance-letter": "acceptance_letter",
    "acceptance_letter": "acceptance_letter",
}

# JATS <xref ref-type="..."> → bibr PaperXref.xref_type.
_JATS_XREF_TYPE_MAP: dict[str, str] = {
    "bibr": "bib",
    "fig": "figure",
    "figure": "figure",
    "table": "table",
    "table-wrap": "table",
    "fn": "foot",
    "table-fn": "foot",
    "foot": "foot",
    "supplementary-material": "supplementary",
    "supplement": "supplementary",
    "supp": "supplementary",
    "disp-formula": "equation",
    "formula": "equation",
    "sec": "section",
    "app": "section",
}
_IGNORED_XREF_REF_TYPES: frozenset[str] = frozenset({"aff", "corresp", "author-notes", "contrib"})
_FLOAT_OVERLAP_TYPES: frozenset[str] = frozenset({"figure", "table", "supplementary"})


def _locate_xref_span(
    sentence_text: str, local_offset: int, xref_text: str
) -> tuple[int, int] | None:
    """Return ``(start, end)`` of *xref_text* in *sentence_text* near *local_offset*."""
    if not xref_text:
        return None
    length = len(xref_text)
    if local_offset >= 0 and sentence_text[local_offset : local_offset + length] == xref_text:
        return local_offset, local_offset + length
    lo = max(0, local_offset - 4)
    hi = min(len(sentence_text), max(0, local_offset) + length + 4)
    pos = sentence_text.find(xref_text, lo, hi)
    if pos >= 0:
        return pos, pos + length
    pos = sentence_text.find(xref_text)
    if pos >= 0:
        return pos, pos + length
    return None


class _JatsAuthor(PaperAuthor):
    """Keep printed suffixes without changing the model-generated author schema."""

    suffix: str | None = None


class _XmlElement(Protocol):
    """The read-only subset of the lxml element API used by the text helpers."""

    @property
    def text(self) -> str | None: ...

    @property
    def attrib(self) -> Mapping[str, str]: ...

    def __iter__(self) -> Iterator[_XmlElement]: ...

    def iter(self) -> Iterator[_XmlElement]: ...

    def get(self, key: str) -> str | None: ...

    def getparent(self) -> _XmlElement | None: ...


def _leading_text(el: _XmlElement) -> str | None:
    if el.text:
        return el.text
    for child in el:
        if child.text:
            return child.text
        break
    return None


def _resolve_xref_sentence(
    candidates,
    xref_text: str,
    entry_text: str,
    anchor_offset: int,
    starts: list[int],
):
    """Pick the sentence and its index covering *anchor_offset* for an inline ``<xref>``."""
    if not candidates:
        return None, 0
    if entry_text:
        idx = max(bisect.bisect_right(starts, anchor_offset) - 1, 0)
        picked = candidates[idx]
        if not xref_text or xref_text in picked.text:
            return picked, idx
    if xref_text:
        for idx, sent in enumerate(candidates):
            if xref_text in sent.text:
                return sent, idx
    return None, 0


# <kwd-group kwd-group-type="..."> values that belong in metadata.keywords rather than subject[].
_AUTHOR_KWD_GROUP_TYPES: frozenset[str] = frozenset(
    {"", "author", "author-keywords", "author_keywords", "keywords", "kwd"}
)
_SKIP_KWD_SUBJECT_TYPES: frozenset[str] = frozenset({"abbreviations", "abbreviation"})


def _canonicalize_ror(raw: str | None) -> str | None:
    if not raw:
        return None
    m = _ROR_ID_RE.match(raw.strip())
    return f"https://ror.org/{m.group(1).lower()}" if m else None


def _collapse_inline_styled(styled: str) -> tuple[str, list[int]]:
    """Parse *styled* and collapse whitespace runs while keeping per-char styles."""
    plain, bits = parse_inline(styled)
    out_chars: list[str] = []
    out_bits: list[int] = []
    in_ws = False
    for ch, bit in zip(plain, bits, strict=True):
        if ch.isspace():
            if out_chars and not in_ws:
                out_chars.append(" ")
                out_bits.append(bit)
            in_ws = True
        else:
            out_chars.append(ch)
            out_bits.append(bit)
            in_ws = False
    if out_chars and out_chars[-1] == " ":
        out_chars.pop()
        out_bits.pop()
    return "".join(out_chars), out_bits


# ----------------------------------------------------------------------------
# Namespace-agnostic element helpers
# ----------------------------------------------------------------------------


def _ln(el) -> str:
    """Local name of an element's tag (namespace stripped)."""
    tag = el.tag
    if not isinstance(tag, str):  # comments / PIs
        return ""
    return tag.rsplit("}", 1)[-1]


def _iter_children(el, name: str):
    """Yield direct children whose local name is *name*."""
    for child in el:
        if _ln(child) == name:
            yield child


def _first_child(el, name: str):
    """First direct child with local name *name*, or ``None``."""
    return next(_iter_children(el, name), None)


def _first_desc(el, name: str):
    """First descendant (any depth) with local name *name*, or ``None``."""
    for desc in el.iter():
        if desc is not el and _ln(desc) == name:
            return desc
    return None


def _iter_contrib_descs(contrib, names: Collection[str]):
    """Collect a contributor's fields without reading any nested members."""
    for child in contrib:
        if not isinstance(getattr(child, "tag", None), str):
            continue
        ln = _ln(child)
        if not ln:
            continue
        if ln in {"contrib-group", "contrib"}:
            continue
        if ln == "collab":
            # A consortium's own affiliation marker can sit inside its
            # printed name. Its members' markers stay inside contrib-group.
            if "xref" in names:
                yield from _iter_contrib_descs(child, {"xref"})
            continue
        if ln in names:
            yield child
        yield from _iter_contrib_descs(child, names)


def _collab_name(collab) -> str:
    return collapse_ws(_flatten_excluding(collab, {"contrib-group", "contrib", "xref"})).strip()


def _attr(el: _XmlElement, name: str) -> str | None:
    """Attribute value matched by local name (handles ``xlink:href`` etc.)."""
    for key, value in el.attrib.items():
        if key.rsplit("}", 1)[-1] == name:
            return value
    return None


def _topmost_ref_lists(scope) -> list:
    """``<ref-list>`` descendants of *scope* not nested in another ref-list."""
    found = []
    for el in scope.iter():
        if el is scope or _ln(el) != "ref-list":
            continue
        parent = el.getparent()
        nested = False
        while parent is not None and parent is not scope:
            if _ln(parent) == "ref-list":
                nested = True
                break
            parent = parent.getparent()
        if not nested:
            found.append(el)
    return found


def _collect_refs(ref_list) -> list:
    """Direct ``<ref>`` children plus those of nested ``<ref-list>``s, in order."""
    refs = []
    for child in ref_list:
        ln = _ln(child)
        if ln == "ref":
            refs.append(child)
        elif ln == "ref-list":
            refs.extend(_collect_refs(child))
    return refs


_HTML_SUP_DIGITS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
_HTML_SUB_DIGITS = str.maketrans("₀₁₂₃₄₅₆₇₈₉₊₋", "0123456789+-")
_OTHER_CITATION_TAGS = ("element-citation", "nlm-citation", "citation")

# Semantic field groups that prove a <mixed-citation> / <nlm-citation> /
# <citation> is genuinely field-tagged (not bare prose or italic-only markup).
_STRUCTURED_CIT_AUTHOR_TAGS = frozenset({"person-group", "name", "string-name", "collab"})
_STRUCTURED_CIT_TITLE_TAGS = frozenset({"article-title", "chapter-title", "data-title"})
_STRUCTURED_CIT_LOCATOR_TAGS = frozenset({"volume", "fpage", "elocation-id", "pub-id"})


def _has_structured_citation_fields(el) -> bool:
    """Whether *el* carries enough tagged JATS citation fields to parse natively.

    Requires at least two distinct field groups (author, year, title, source,
    locator) AND a tagged title or source — so partially tagged prose such as
    ``<mixed-citation><string-name>Smith</string-name> (<year>2020</year>)
    Untagged title text.</mixed-citation>`` still routes to the NER/LLM parser
    instead of dropping its untagged title.
    """
    groups: set[str] = set()
    for desc in el.iter():
        if desc is el:
            continue
        ln = _ln(desc)
        if ln in _STRUCTURED_CIT_AUTHOR_TAGS:
            groups.add("author")
        elif ln == "year":
            groups.add("year")
        elif ln in _STRUCTURED_CIT_TITLE_TAGS:
            groups.add("title")
        elif ln == "source":
            groups.add("source")
        elif ln in _STRUCTURED_CIT_LOCATOR_TAGS:
            groups.add("locator")
    return len(groups) >= 2 and ("title" in groups or "source" in groups)


def _single_citation_doi(ref) -> str | None:
    """Keep an explicit DOI even when the title needs parsing from prose."""
    citations = [
        c
        for c in ref
        if _ln(c) in (*_OTHER_CITATION_TAGS, "mixed-citation", "citation-alternatives")
    ]
    if len(citations) != 1:
        return None
    values = {
        doi.casefold(): doi
        for el in citations[0].iter()
        if _ln(el) == "pub-id"
        and (_attr(el, "pub-id-type") or "").strip().lower() == "doi"
        and (doi := normalize_doi(_text(el)))
    }
    return next(iter(values.values())) if len(values) == 1 else None


def _structured_citation_els(ref) -> list:
    """Return all distinct structured citation elements inside *ref*.

    A ``<citation-alternatives>`` wrapper represents ONE work in multiple
    markups and yields at most one element. Multiple direct sibling
    ``<element-citation>`` / ``<nlm-citation>`` / structured
    ``<mixed-citation>`` elements represent distinct cited works inside one
    ``<ref>`` and are all returned in document order.
    """
    results: list = []
    for child in ref:
        ln = _ln(child)
        if ln == "citation-alternatives":
            chosen = _structured_citation_el(child)
            if chosen is not None:
                results.append(chosen)
        elif ln == "element-citation":
            results.append(child)
        elif ln in ("nlm-citation", "mixed-citation", "citation"):
            if _has_structured_citation_fields(child):
                results.append(child)
    if results:
        return results
    single = _structured_citation_el(ref)
    return [single] if single is not None else []


def _structured_citation_el(ref):
    """Return the best field-tagged citation element inside *ref*, or ``None``.

    Prefers ``<element-citation>`` (always structured in JATS), then falls back
    to ``<nlm-citation>``, ``<mixed-citation>``, or ``<citation>`` when it
    carries genuine tagged bibliographic sub-elements (MDPI, Springer, SAGE,
    Taylor & Francis, SciELO, OJS dialects).
    """
    if (ec := _first_desc(ref, "element-citation")) is not None:
        return ec
    for tag in ("nlm-citation", "mixed-citation", "citation"):
        cand = _first_desc(ref, tag)
        if cand is not None and _has_structured_citation_fields(cand):
            return cand
    return None


def _ref_ordered_text(ref) -> str:
    """Join a ``<ref>``'s citation and note texts in document order.

    A <ref> may carry several citations (ACS 'refs 62a/62b' style) with a
    <note> such as 'See also:' between them. Reading all citations first and
    the notes second would move the note after every citation, so collect
    each child where it stands. Mixed-citations are the printed text and win
    when present; otherwise an element-citation, nlm-citation or citation
    takes that position, flattened with its fields kept apart. Citations inside
    <citation-alternatives> count at the position of that element. A note
    never stands in for the citation: when no child citation is found, the
    first nested one is read and put ahead of the notes.
    """
    children = list(ref)
    mixed_mode = any(
        _ln(child) == "mixed-citation"
        or (
            _ln(child) == "citation-alternatives"
            and _first_desc(child, "mixed-citation") is not None
        )
        for child in children
    )
    ordered: list[str] = []
    found_citation = False
    for child in children:
        ln = _ln(child)
        txt = ""
        if ln == "note":
            txt = _text(child)
        elif ln == "citation-alternatives":
            if mixed_mode:
                alt = _first_desc(child, "mixed-citation")
                txt = _text(alt) if alt is not None else ""
            else:
                alt = _first_desc(child, "element-citation")
                txt = _citation_text(alt) if alt is not None else _text(child)
            found_citation = found_citation or bool(txt)
        elif ln == "mixed-citation" or (not mixed_mode and ln in _OTHER_CITATION_TAGS):
            txt = _text(child) if ln == "mixed-citation" else _citation_text(child)
            found_citation = found_citation or bool(txt)
        if txt:
            ordered.append(txt)
    if not found_citation:
        nested = _first_desc(ref, "mixed-citation")
        if nested is not None:
            txt = _text(nested)
        else:
            element_citation = _first_desc(ref, "element-citation")
            txt = _citation_text(element_citation) if element_citation is not None else ""
        if txt:
            ordered.insert(0, txt)
    return " ".join(ordered).strip()


# Elements that end the run of text they sit in. XML carries no whitespace of
# its own between adjacent children, so plain concatenation fuses the words on
# either side of these: "Line one<break/>Line two" collapses to "Line oneLine
# two", and a structured <aff> becomes "Dept of PsychologyUtrecht University".
# Inline markup (italic, sup, xref, ext-link...) is deliberately absent — a
# separator there would split "H<sub>2</sub>O" into "H 2 O".
_TEXT_BOUNDARY = frozenset(
    {
        # Explicit line break, and block-level containers.
        "break",
        "p",
        "sec",
        "title",
        "label",
        "abstract",
        "disp-quote",
        "list-item",
        "def",
        "term",
        "tr",
        "td",
        "th",
        # MathML matrix rows and cells, as in the HTML parser.
        "mtr",
        "mlabeledtr",
        "mtd",
        # Structured <aff>/<address> fields — sibling values, not a sentence.
        "institution",
        "institution-wrap",
        "institution-id",
        "addr-line",
        "city",
        "state",
        "country",
        "postal-code",
        "phone",
        "fax",
        "email",
    }
)


# Boundaries that also end the run they sit in. ``_TEXT_BOUNDARY`` inserts a
# space before the element; these additionally need one after, because the
# source spells no whitespace there either: a printed ``<label>`` fuses with
# whatever follows it ("(2)where", "1Smith"). Restricted to elements that
# never occur inside MathML, where a trailing space would corrupt a formula
# ("[ 0 1 10 20]" must not become "[ 0 1 10 20 ]").
_TEXT_BOUNDARY_AFTER = frozenset({"label", "title", "term"})

# Children of <alternatives> that carry no text of their own — never the
# fallback representative.
_ALT_GRAPHIC = frozenset({"graphic", "inline-graphic", "media", "inline-media"})

# Block-level JATS that may sit inside a <p> (PMC nests display equations in
# paragraphs; author manuscripts nest floats). A paragraph walker flushes the
# prose so far, dispatches the child to its handler, and continues with the
# child's tail.
_P_BLOCKS = frozenset(
    {
        "fig",
        "table-wrap",
        "table",
        "array",
        "code",
        "speech",
        "verse-group",
        "chem-struct-wrap",
        "disp-formula",
        "disp-formula-group",
        "list",
        "list-item",
        "boxed-text",
        "disp-quote",
        "fig-group",
        "table-wrap-group",
        "floats-group",
        "def-list",
        "def-item",
        "fn-group",
        "ref-list",
        "statement",
        "supplementary-material",
        "preformat",
        "caption",
    }
)

_TEX_BEGIN_DOCUMENT = re.compile(r"\\begin\{document\}")
_TEX_END_DOCUMENT = re.compile(r"\\end\{document\}")

# Citation sub-elements that end the run of text they sit in. An
# element-citation has no whitespace of its own between fields, so plain
# flattening fuses "Smith" + "J" + "Sleep and memory". Inline markup (italic,
# sub, sup, xref...) stays absent so "H<sub>2</sub>O" keeps reading "H2O".
# Used only for reference rows — never for body prose.
_CITATION_BOUNDARY_EXTRA = frozenset(
    {
        "person-group",
        "name",
        "string-name",
        "surname",
        "given-names",
        "suffix",
        "prefix",
        "degrees",
        "etal",
        "collab",
        "article-title",
        "chapter-title",
        "trans-title",
        "trans-source",
        "source",
        "series",
        "year",
        "month",
        "day",
        "volume",
        "issue",
        "supplement",
        "fpage",
        "lpage",
        "elocation-id",
        "pub-id",
        "comment",
        "annotation",
        "publisher-name",
        "publisher-loc",
        "edition",
        "version",
        "conf-name",
        "conf-date",
        "conf-loc",
        "conf-sponsor",
        "size",
    }
)
_CITATION_BOUNDARY = _TEXT_BOUNDARY | _CITATION_BOUNDARY_EXTRA


def _citation_text(ec) -> str:
    """Flatten an ``<element-citation>`` with its fields kept apart.

    Unlike a string synthesized from the parsed reference, this keeps every
    sub-element the parser does not model — ``<comment>`` access notes and
    their URLs, consortium authors, name suffixes, conference details — so a
    row never loses printed text the old fused flattening kept.
    """
    return collapse_ws(_Walker(None, boundaries=_CITATION_BOUNDARY).run(ec)).strip()


# ``notes-type`` values with an unambiguous canonical section. Anything else
# (competing-interest wordings, funding statements, plain notes) keeps its
# text under an UNKNOWN section the classifier can still re-type by header.
_NOTES_TYPE_MAP = {
    "data-availability": CanonicalSection.OPEN_DATA,
    "data-access": CanonicalSection.OPEN_DATA,
    "open-data": CanonicalSection.OPEN_DATA,
    "coi-statement": CanonicalSection.COI,
    "coi": CanonicalSection.COI,
    "disclosure": CanonicalSection.COI,
    "disclosures": CanonicalSection.COI,
    "conflicts-of-interest": CanonicalSection.COI,
    "conflict": CanonicalSection.COI,
    "conflict-of-interest": CanonicalSection.COI,
    "competing-interest": CanonicalSection.COI,
    "competing-interests": CanonicalSection.COI,
    "declaration-of-interest": CanonicalSection.COI,
    "financial-disclosure": CanonicalSection.FUNDING,
    "funding": CanonicalSection.FUNDING,
    "funding-statement": CanonicalSection.FUNDING,
    "supported-by": CanonicalSection.FUNDING,
    "con": CanonicalSection.AUTHOR_CONTRIBUTIONS,
    "author-contributions": CanonicalSection.AUTHOR_CONTRIBUTIONS,
    "contribution": CanonicalSection.AUTHOR_CONTRIBUTIONS,
    "contributions": CanonicalSection.AUTHOR_CONTRIBUTIONS,
    "ethics": CanonicalSection.ETHICS,
    "ethics-statement": CanonicalSection.ETHICS,
    "ethical-approval": CanonicalSection.ETHICS,
    "acknowledgments": CanonicalSection.ACKNOWLEDGMENT,
    "acknowledgements": CanonicalSection.ACKNOWLEDGMENT,
    "supplementary-material": CanonicalSection.ENDNOTE,
    "supporting-information": CanonicalSection.ENDNOTE,
}

# Human headers for back-matter <notes> / front <author-notes><fn> without a
# <title> (the raw ``notes-type`` / ``fn-type`` attribute would otherwise leak,
# e.g. 'data-availability' or 'con').
_NOTES_HEADER_MAP = {
    "data-availability": "Data availability",
    "data-access": "Data availability",
    "open-data": "Data availability",
    "coi-statement": "Competing interests",
    "coi": "Competing interests",
    "disclosure": "Disclosures",
    "disclosures": "Disclosures",
    "conflicts-of-interest": "Conflicts of interest",
    "conflict": "Competing interests",
    "conflict-of-interest": "Competing interests",
    "competing-interest": "Competing interests",
    "competing-interests": "Competing interests",
    "declaration-of-interest": "Competing interests",
    "financial-disclosure": "Financial disclosure",
    "funding": "Funding",
    "funding-statement": "Funding",
    "supported-by": "Funding",
    "con": "Author contributions",
    "author-contributions": "Author contributions",
    "contribution": "Author contributions",
    "contributions": "Author contributions",
    "ethics": "Ethics statement",
    "ethics-statement": "Ethics statement",
    "ethical-approval": "Ethics statement",
    "acknowledgments": "Acknowledgments",
    "acknowledgements": "Acknowledgments",
    "supplementary-material": "Supplementary material",
    "supporting-information": "Supplementary material",
}


def _role_key(value: str | None) -> str:
    return re.sub(r"[\s|_-]+", "-", (value or "").strip().lower())


def _notes_header_fallback(notes_type: str | None) -> str:
    if not notes_type:
        return "Notes"
    key = _role_key(notes_type)
    if key in _NOTES_HEADER_MAP:
        return _NOTES_HEADER_MAP[key]
    return notes_type.replace("-", " ").replace("_", " ").title() or "Notes"


_BARE_DOI_RE = re.compile(r"10\.\d{4,9}/\S+")


def _normalize_ext_href(el, href: str) -> str | None:
    """Map an ``<ext-link>``/``<uri>`` href to an exported URL, or ``None``.

    Bare DOIs (``ext-link-type=\"doi\"`` or a ``10.xxxx/...`` href) become
    ``https://doi.org/...``. Anything without a web scheme (GenBank/PDB/OMIM
    accessions, ``ncbi-n:``/``pdb:`` prefixes, relative anchors) is skipped —
    as an href it would be a broken relative link; a printed URL is still
    caught by the regex pass over the sentence text.
    """
    href = (href or "").strip()
    if not href:
        return None
    link_type = (_attr(el, "ext-link-type") or "").lower()
    if link_type == "doi" or _BARE_DOI_RE.match(href):
        if "://" in href:
            return clean_extracted_url(href) or None
        m = _BARE_DOI_RE.search(href)
        if not m:
            return None
        doi = clean_extracted_url(m.group(0))
        return f"https://doi.org/{doi}" if doi else None
    lowered = href.lower()
    if lowered.startswith(("ncbi-n:", "pdb:", "genbank:", "omim:")):
        return None
    if "://" in href or lowered.startswith("www."):
        return clean_extracted_url(href) or None
    return None


def _trim_tex_math(text: str) -> str:
    """Keep only a TeX preamble's document body, with ``$$`` delimiters stripped."""
    body = text
    m = _TEX_BEGIN_DOCUMENT.search(body)
    if m:
        body = body[m.end() :]
    m = _TEX_END_DOCUMENT.search(body)
    if m:
        body = body[: m.start()]
    return collapse_ws(body.replace("$$", "")).strip()


def _choose_alternative(alt, cut=()) -> tuple[object | None, str | None]:
    """Pick the single representative child of an ``<alternatives>`` element.

    Returns ``(element, None)`` to walk, or ``(None, text)`` to emit — never
    both. MathML first (it is the rendered form), else the TeX body without
    its document preamble (and the subtrees in *cut*), else the first
    non-graphic child.
    """
    math = tex = fallback = first = None
    for child in alt:
        ln = _ln(child)
        if not ln:  # comments / processing instructions are not content
            continue
        if first is None:
            first = child
        if ln == "math" and math is None:
            math = child
        elif ln == "tex-math" and tex is None:
            tex = child
        elif ln not in _ALT_GRAPHIC and fallback is None:
            fallback = child
    if math is not None:
        return math, None
    if tex is not None:
        body = _trim_tex_math(_Walker(None, cut=cut).run(tex))
        if body:
            return None, body
    target = fallback if fallback is not None else first
    return target, None


def _display_expression(formula) -> str:
    """Keep a single display expression, preferring TeX when alternatives are supplied.

    A MathML semantics annotation can encode the same expression a second
    time. Only an annotation on the whole expression can stand in for it.
    Inline formulas retain their usual rendered MathML representation.
    """
    exclude = {"label", "object-id", "annotation", "annotation-xml"}
    parts = [child for child in formula if _ln(child) and _ln(child) not in exclude]
    # A formula can also contain prose or multiple math fragments. In that
    # case a single fragment's TeX would discard the rest of the expression.
    if (
        len(parts) != 1
        or (formula.text or "").strip()
        or any((child.tail or "").strip() for child in formula)
    ):
        return collapse_ws(_flatten_excluding(formula, exclude)).strip()

    expr = parts[0]
    if _ln(expr) == "alternatives":
        for tex in _iter_children(expr, "tex-math"):
            if body := _trim_tex_math(_text(tex)):
                return body
        expr = _first_child(expr, "math")
    if expr is not None and _ln(expr) == "math":
        semantics = _first_child(expr, "semantics")
        if semantics is not None:
            for annotation in _iter_children(semantics, "annotation"):
                encoding = (_attr(annotation, "encoding") or "").strip().lower()
                if encoding in ("application/x-tex", "application/x-latex", "tex", "latex") and (
                    body := _trim_tex_math(_text(annotation))
                ):
                    return body
    return collapse_ws(_flatten_excluding(formula, exclude)).strip()


def _anchor_offset(pre_len: int, trail: bool, lead_raw: str | None, link_text: str) -> int:
    """Character offset where an anchor's display text starts in entry text.

    Entry text is the walker's raw accumulation collapsed, so *pre_len*, the
    collapsed length of the accumulation before the anchor child, is the
    anchor's start, plus one separator space when the source spells
    whitespace on either side of the anchor (*trail*: the accumulation ends
    in whitespace).
    """
    if not pre_len or not link_text:
        return pre_len
    lead = bool(lead_raw and lead_raw[:1].isspace())
    return pre_len + (1 if trail or lead else 0)


# The most unsettled MathML pieces, and characters, an anchor's offset joins
# again (_Walker._pre_link).
_MAX_OPEN_PIECES = 64
_MAX_OPEN_CHARS = 1024


# Elements whose text is never part of running prose (matches inline_styles.py
# and evaluation/jats_metrics.py).
_WALKER_DEFAULT_SKIP = frozenset({"alt-text", "long-desc"})
_HEADING_SKIP = frozenset({"fn"})
_HEADING_FN_XREF_TYPES = frozenset({"fn", "table-fn", "corresp", "author-notes"})

# Non-main <abstract abstract-type="..."> values (summaries, digests, graphical
# abstracts) that must never take precedence over the article's main abstract.
_NON_MAIN_ABSTRACT_TYPES = frozenset(
    {
        "graphical",
        "toc",
        "teaser",
        "key-points",
        "precis",
        "short",
        "author-summary",
        "digest",
        "editor-summary",
        "plain-language",
        "executive-summary",
        "plain-language-summary",
        "lay-summary",
        "highlights",
        "summary",
        "significance",
        "editor",
        "patient-summary",
        "web-summary",
        "synopsis",
        "capsule",
        "abstract-summary",
        "video",
        "audio",
        "e-summary",
    }
)
_ABSTRACT_PROSE_SKIP = frozenset({"title", "fig", "table-wrap", "object-id", "disp-formula"})


def _base_lang(lang: str | None) -> str:
    """Normalize BCP-47 / xml:lang tag to its primary language subtag (e.g. 'en-US' -> 'en')."""
    return (lang or "").strip().lower().replace("_", "-").split("-", 1)[0]


def _el_lang(el) -> str:
    return _base_lang(el.get("{http://www.w3.org/XML/1998/namespace}lang") or el.get("lang"))


def _heading_text(el) -> str:
    """Flatten a title/heading excluding inline footnote bodies and footnote/corresp markers."""
    if el is None:
        return ""
    return collapse_ws(_Walker(_HEADING_SKIP, skip_fn_xrefs=True).run(el)).strip()


def _heading_styled(el) -> str | None:
    if el is None:
        return None
    return styled_from_xml(el, skip=_HEADING_SKIP, skip_fn_xrefs=True)


class _Walker:
    """One text-flattening pass over an element.

    :meth:`run` matches the old ``_flatten`` exactly (plus the
    ``<alternatives>`` single-emission, the bare ``<tex-math>`` preamble trim
    and the after-boundary spaces).
    :class:`JatsParser` reuses it to split a ``<p>`` at block children:
    *on_block* flushes the prose so far and dispatches the child, and
    *on_link* records each ``ext-link``/``uri`` target for the entry being
    accumulated.
    """

    def __init__(
        self,
        exclude,
        on_block=None,
        on_link=None,
        on_xref=None,
        boundaries=None,
        cut=(),
        *,
        skip_fn_xrefs: bool = False,
    ) -> None:
        self.reset()
        self.serials = itertools.count()
        self.exclude = (
            _WALKER_DEFAULT_SKIP if exclude is None else (set(exclude) | _WALKER_DEFAULT_SKIP)
        )
        self.skip_fn_xrefs = skip_fn_xrefs
        # Subtrees read elsewhere: left out like *exclude*, but still a word
        # boundary.
        self.cut = cut
        self.on_block = on_block
        self.on_link = on_link
        self.on_xref = on_xref
        self.boundaries = _TEXT_BOUNDARY if boundaries is None else boundaries

    def run(self, el) -> str:
        self.walk(el, False, next(self.serials), True)
        return self.flat.join()

    def reset(self) -> None:
        self.flat = FlatText()
        self._pre = CollapsedLength()
        self._pre_from = 0  # the pieces before it are in _pre
        # The last _pre_link result, keyed by the text's end then.
        self._pre_cached: tuple[int, tuple[int, bool]] | None = None

    def _pre_link(self) -> tuple[int, bool]:
        """The collapsed length of the text so far, and whether it ends in whitespace.

        Joining and collapsing all of it again at every anchor is quadratic,
        so the pieces whose rendering is settled are collapsed once and only
        the rest (the last MathML gap and the tokens after it) is joined again.
        A rest of more than :data:`_MAX_OPEN_PIECES` pieces or
        :data:`_MAX_OPEN_CHARS` characters is taken as it stands, which is
        exact unless its gap still reads the tokens added later (sibling
        tokens of digits with at most one letter among them).
        """
        flat = self.flat
        end = flat.text_end
        # Gaps added since only trail the text: they render nothing and change
        # nothing before them.
        if self._pre_cached is not None and self._pre_cached[0] == end:
            return self._pre_cached[1]
        start = max(flat.settled, self._pre_from)
        if end - start > _MAX_OPEN_PIECES or sum(map(len, flat.parts[start:end])) > _MAX_OPEN_CHARS:
            start = end
        if start > self._pre_from:
            self._pre.add(flat.join(self._pre_from, start))
            self._pre_from = start
        rest = flat.join(self._pre_from, end)
        pre = self._pre.length(rest), (rest[-1:] or self._pre.last).isspace()
        self._pre_cached = end, pre
        return pre

    def _add(self, text: str, in_math: bool, owner: str | None, group: int) -> None:
        if in_math:
            self.flat.add_math(text, owner, group)
        else:
            self.flat.add(text)

    def _walk_alternative(self, alt, in_math: bool, serial: int) -> None:
        chosen, text = _choose_alternative(alt, self.cut)
        if chosen is not None:
            self.walk(chosen, in_math, serial, False)
        elif text:
            self._add(text, False, "alternatives", serial)

    def _recent_text(self, limit: int = 16) -> str:
        """Trailing plain characters accumulated so far (O(1) bounded tail)."""
        parts = self.flat.parts
        chunks: list[str] = []
        total = 0
        for part in reversed(parts):
            if not isinstance(part, str) or not part:
                continue
            chunks.append(part[-limit:])
            total += len(part)
            if total >= limit:
                break
        chunks.reverse()
        return "".join(chunks)[-limit:]

    def walk(self, node, in_math: bool, parent: int, top: bool) -> None:
        ln = _ln(node)
        in_math = in_math or ln == "math"
        serial = next(self.serials)
        if node.text:
            self._add(node.text, in_math, ln, parent)
        for child in node:
            child_ln = _ln(child)
            if not child_ln:  # comments / processing instructions are not content
                if child.tail:
                    self._add(child.tail, in_math, None, serial)
                continue
            if top and self.on_block is not None and self.on_block(child):
                # Dispatched (and flushed) by the caller; the tail still
                # belongs to the running text that follows the block.
                pass
            elif child_ln in self.cut:
                self.flat.separate()
            elif (
                self.skip_fn_xrefs
                and child_ln == "xref"
                and (_attr(child, "ref-type") or "").strip().lower() in _HEADING_FN_XREF_TYPES
            ):
                pass
            elif child_ln not in self.exclude:
                if child_ln in self.boundaries or (
                    child_ln == "mspace" and mspace_separates(child.attrib)
                ):
                    self.flat.separate()
                # An anchor's offset is the accumulation before it is walked;
                # entry text is that accumulation collapsed.
                pre = None
                if self.on_link is not None and child_ln in ("ext-link", "uri"):
                    pre = self._pre_link()
                pre_xref = None
                if self.on_xref is not None and child_ln == "xref":
                    pre_xref = self._pre_link()
                if child_ln == "alternatives":
                    self._walk_alternative(child, in_math, serial)
                elif child_ln == "tex-math":
                    # A bare TeX formula (no <alternatives> around it) carries
                    # the same Springer preamble — keep only its body.
                    body = _trim_tex_math(_Walker(None, cut=self.cut).run(child))
                    if body:
                        self._add(body, False, "tex-math", serial)
                elif child_ln == "sup" and (
                    (u_exp := power_ten_unicode(child, self._recent_text())) is not None
                    or (u_exp := chi_square_unicode(child, self._recent_text())) is not None
                ):
                    self._add(u_exp, in_math, "sup", serial)
                elif child_ln == "sub" and (
                    (u_sub := df_subscript_unicode(child, self._recent_text())) is not None
                ):
                    self._add(u_sub, in_math, "sub", serial)
                elif child_ln == "msup":
                    kids = [c for c in child if isinstance(c.tag, str)]
                    if len(kids) == 2:
                        base_txt = collapse_ws(_Walker(None, cut=self.cut).run(kids[0])).strip()
                        exp_txt = collapse_ws(_Walker(None, cut=self.cut).run(kids[1])).strip()
                        if (
                            power := math_power_ten(base_txt, exp_txt, self._recent_text())
                        ) is not None:
                            self._add(power, in_math, "mn", serial)
                        elif base_txt in ("χ", "X") and exp_txt == "2":
                            self._add(base_txt + "²", False, "msup", serial)
                        else:
                            self.walk(child, in_math, serial, False)
                    else:
                        self.walk(child, in_math, serial, False)
                elif child_ln == "msub":
                    kids = [c for c in child if isinstance(c.tag, str)]
                    if len(kids) == 2:
                        base_txt = collapse_ws(_Walker(None, cut=self.cut).run(kids[0])).strip()
                        sub_txt = collapse_ws(_Walker(None, cut=self.cut).run(kids[1])).strip()
                        if (
                            DF_STAT_BEFORE_RE.search(base_txt)
                            and DF_SUB_TEXT_RE.fullmatch(sub_txt)
                            and DF_COMP_AFTER_RE.match(xml_tail_after(child))
                        ):
                            self._add(
                                base_txt + sub_txt.translate(SUB_DF_TRANS), False, "msub", serial
                            )
                        else:
                            self.walk(child, in_math, serial, False)
                    else:
                        self.walk(child, in_math, serial, False)
                elif child_ln == "msubsup":
                    kids = [c for c in child if isinstance(c.tag, str)]
                    if len(kids) == 3:
                        base_txt = collapse_ws(_Walker(None, cut=self.cut).run(kids[0])).strip()
                        sub_txt = collapse_ws(_Walker(None, cut=self.cut).run(kids[1])).strip()
                        sup_txt = collapse_ws(_Walker(None, cut=self.cut).run(kids[2])).strip()
                        if (
                            base_txt in ("χ", "X")
                            and sup_txt == "2"
                            and DF_SUB_TEXT_RE.fullmatch(sub_txt)
                            and DF_COMP_AFTER_RE.match(xml_tail_after(child))
                        ):
                            self._add(
                                base_txt + "²" + sub_txt.translate(SUB_DF_TRANS),
                                False,
                                "msubsup",
                                serial,
                            )
                        else:
                            self.walk(child, in_math, serial, False)
                    else:
                        self.walk(child, in_math, serial, False)
                else:
                    self.walk(child, in_math, serial, False)
                if child_ln in _TEXT_BOUNDARY_AFTER:
                    self.flat.separate()
                if pre is not None:
                    href = _attr(child, "href")
                    if href:
                        url = _normalize_ext_href(child, href)
                        if url:
                            link_text = _text(child)
                            self.on_link(
                                url,
                                link_text,
                                _anchor_offset(*pre, child.text, link_text),
                            )
                if pre_xref is not None:
                    xref_text = _text(child)
                    if xref_text:
                        ref_type = (_attr(child, "ref-type") or "").strip().lower()
                        rids = tuple(dict.fromkeys((_attr(child, "rid") or "").split()))
                        if rids or ref_type:
                            self.on_xref(
                                ref_type,
                                rids,
                                xref_text,
                                _anchor_offset(*pre_xref, _leading_text(child), xref_text),
                            )
            if child.tail and not (in_math and child.tail.isspace() and split_ten_prefix(child)):
                self._add(child.tail, in_math, None, serial)


def _flatten(el, exclude: set[str] | None = None) -> str:
    """Concatenate descendant text, skipping local names in *exclude*.

    Inserts a single space where :data:`_TEXT_BOUNDARY` markup implies a word
    boundary the source itself does not spell out — but never where the text so
    far already ends in whitespace, so an ``<aff>`` whose fields are separated
    by ", " in the source stays "X, Y" instead of becoming "X , Y". Whitespace
    between MathML elements is dropped as a renderer drops it, except where it
    keeps two words apart (:mod:`bibr.input.mathml_whitespace`).
    """
    return _Walker(exclude).run(el)


def _text(el) -> str:
    """Flatten all descendant text to a whitespace-collapsed string."""
    if el is None:
        return ""
    return collapse_ws(_flatten(el)).strip()


def _flatten_excluding(el, exclude: set[str]) -> str:
    """Concatenate text of *el* skipping subtrees whose local name is in *exclude*."""
    return _flatten(el, exclude)


def _unwrap_article_root(root) -> tuple[_XmlElement, object | None]:
    """Return ``(effective_root, parent_book_meta)`` for JATS/BITS/OAI-PMH XML."""
    try:
        doc = unwrap_jats_tree(root)
    except InputValidationError as exc:
        raise ValueError(str(exc)) from exc
    return doc.root, doc.book_meta


class JatsParser:
    """Parses JATS/BITS XML bytes directly into a :class:`PaperContents`.

    Sentence segmentation is deferred — call :meth:`apply_segmentation` after
    :meth:`parse` with externally-produced segments, identical to the PDF and
    DOCX parsers.
    """

    def __init__(
        self,
        xml_bytes: bytes,
        *,
        parsed_root: object | None = None,
        book_meta: object | None = None,
        assets: dict[str, bytes] | None = None,
        local_asset_dir: Path | None = None,
    ) -> None:
        self.xml_bytes = xml_bytes
        if isinstance(parsed_root, ValidatedJatsDocument):
            self._parsed_root = parsed_root.root
            self._book_meta = book_meta if book_meta is not None else parsed_root.book_meta
            self._assets = assets if assets is not None else dict(parsed_root.assets)
        else:
            self._parsed_root = parsed_root
            self._book_meta = book_meta
            self._assets = dict(assets) if assets else {}
        self._local_asset_dir = local_asset_dir
        self._figure_asset_bytes_used = 0
        # page_number is None for XML — pages are a render-time concept.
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
        self._detected_title: str | None = None

        self._metadata: PaperMetadata = PaperMetadata(doi="", title="")
        self._native_references: list[PaperReference] | None = None
        self._native_ref_strings: list[str] | None = None
        self._native_partial_references: dict[int, PaperReference] | None = None
        # (text, printed <label>) of each back-matter <fn>.
        self._footnotes: list[tuple[str, str | None]] = []
        # Styled sources (bibr.utils.inline_markup) of footnote and caption
        # texts, and of the title and abstract, when they print formatting.
        self._footnote_styles: dict[str, str] = {}
        self._caption_styles: dict[str, str] = {}
        self._title_styled: str | None = None
        self._abstract_styled: str | None = None
        self._aff_map: dict[str, str] = {}
        self._aff_ror_map: dict[str, str] = {}
        self._aff_text_ror: dict[str, str] = {}
        self._aff_text_structured: dict[
            str, tuple[str | None, str | None, str | None, str | None, str | None]
        ] = {}
        self._corresp_email_map: dict[str, list[str]] = {}
        self._unlinked_corresp_emails: list[str] = []
        self.supplements: list[PaperSupplement] = []
        self._supplement_deferred: list[tuple[PaperSupplement, int]] = []
        self.subjects: list[PaperSubject] = []
        self._subject_seen: set[tuple[str, str, str | None]] = set()
        self.contributors: list[PaperContributor] = []
        self._contributor_key_to_id: dict[tuple, int] = {}
        self.reviews: list[PaperReview] = []
        self.review_texts: list[PaperReviewText] = []
        self._body_ref_lists: list[tuple[_XmlElement, int]] = []
        self._handled_ref_lists: set[object] = set()
        # Anchor targets seen while walking paragraphs: (url, display text,
        # section id, deferred entry index, anchor offset in the entry text),
        # resolved to text_ids in apply_segmentation like the HTML parser's
        # _pending_url_links.
        self._pending_url_links: list[tuple[str, str, int, int, int]] = []
        # Inline <xref> anchors seen while walking paragraphs:
        # (ref_type, rids, display text, deferred entry index, offset in entry).
        self._pending_xrefs: list[tuple[str, tuple[str, ...], str, int, int]] = []
        # Footnote xrefs resolved to sentences in apply_segmentation and
        # materialized once footnote text_ids are created in create_content_sections:
        # (sentence_text_id, start, end, display_text, footnote_index).
        self._resolved_fn_xrefs: list[tuple[int, int | None, int | None, str, int]] = []
        # Inline <xref>s and <ext-link>/<uri>s captured inside figure/table
        # captions and footnotes, materialized in create_content_sections.
        self._fig_caption_xrefs: dict[int, list[tuple[str, tuple[str, ...], str, int]]] = {}
        self._table_caption_xrefs: dict[int, list[tuple[str, tuple[str, ...], str, int]]] = {}
        self._fn_body_xrefs: dict[int, list[tuple[str, tuple[str, ...], str, int]]] = {}
        self._fig_caption_links: dict[int, list[tuple[str, str, int]]] = {}
        self._table_caption_links: dict[int, list[tuple[str, str, int]]] = {}
        self._fn_body_links: dict[int, list[tuple[str, str, int]]] = {}
        # XML @id → internal bibr object ids, populated during parse() so
        # inline <xref rid="..."> links resolve deterministically.
        self._ref_id_to_bib_id: dict[str, int] = {}
        self._ref_id_to_bib_ids: dict[str, list[int]] = {}
        self._table_id_to_internal: dict[str, int] = {}
        self._fig_id_to_internal: dict[str, int] = {}
        self._fn_id_to_index: dict[str, int] = {}
        # XML id -> (kind, section/supplement ID or deferred formula entry).
        # None marks a duplicate ID or an equation with no readable body.
        self._structural_targets: dict[str, tuple[str, int | None]] = {}
        # Reference accumulation across every <ref-list> (fix: a later list
        # must extend the bibliography, not replace it). Rows and structured
        # refs collect here with one continuous bib_id counter; the
        # structured-vs-strings invariant is decided once, over the union, in
        # _finalize_references after the whole back matter is walked.
        self._ref_rows: list[str] = []
        self._ref_anchors: dict[int, NativeReferenceAnchor] = {}
        self._ref_structured: list[PaperReference] = []
        self._ref_structured_by_pos: dict[int, PaperReference] = {}
        self._ref_all_structured = True
        self._ref_next_id = 1
        # The table limits HTML input has, with one budget for the document.
        self._table_budget = TableBudget()

    # ------------------------------------------------------------------
    # Public API (mirrors DocxParser / PDFParser)
    # ------------------------------------------------------------------

    @property
    def _deferred_texts(self) -> list[tuple[str, int | None, int, bool, bool]]:
        """Legacy 5-tuple view of the deferred-text buffer (read-only)."""
        return [
            (e.text, e.page_number, e.section_id, e.needs_segmentation, e.is_formula)
            for e in self.assembler.entries
        ]

    def parse(self) -> PaperContents:
        """Parse the JATS document and populate sections/tables/deferred texts."""
        # Root section (section_id=0) — matches the DOCX/PDF contract.
        self.sections.append(
            PaperSection(section_id=0, header="Root", level=0, parent_section_id=None)
        )

        try:
            if self._parsed_root is not None:
                root = self._parsed_root
                resolve_entity_refs(root)
            else:
                root = parse_xml(self.xml_bytes)
        except Exception as exc:
            from bibr.exceptions import ProcessingError

            raise ProcessingError(f"Failed to parse JATS XML: {exc}") from exc

        try:
            root, unwrapped_book_meta = _unwrap_article_root(root)
        except ValueError as exc:
            from bibr.exceptions import ProcessingError

            raise ProcessingError(str(exc)) from exc
        if unwrapped_book_meta is not None and self._book_meta is None:
            self._book_meta = unwrapped_book_meta

        # Extract article/part language BEFORE _parse_front so abstract and
        # <aff-alternatives> selection are language-aware.
        self._doc_language: str | None = (
            root.get("{http://www.w3.org/XML/1998/namespace}lang") or root.get("lang") or None
        )

        front = _first_child(root, "front")
        book_part_meta = _first_child(root, "book-part-meta")
        body = _first_child(root, "body")
        if body is None:
            body = _first_child(root, "named-book-part-body")
        back = _first_child(root, "back")

        if front is not None:
            self._metadata = self._parse_front(front)
            self._metadata.language = self._doc_language
        elif book_part_meta is not None or self._book_meta is not None:
            self._metadata = self._parse_bits_front(book_part_meta, self._book_meta)
            self._metadata.language = self._doc_language
        article_type = (
            _attr(root, "article-type") or _attr(root, "book-part-type") or ""
        ).strip() or None
        if article_type:
            self._metadata.article_type = article_type
        if body is not None:
            self._process_container(body, section_id=0, depth=0)
            self._recover_body_ref_list()
        if front is not None:
            self._parse_front_notes(front)
        elif book_part_meta is not None:
            self._parse_front_notes(book_part_meta)
        if back is not None:
            self._parse_back(back)
        # Article-level <floats-group> holds figures/tables outside body/back;
        # walk it so those floats register instead of vanishing.
        for floats in _iter_children(root, "floats-group"):
            self._process_container(floats, section_id=0, depth=0)
        # Peer-review sub-articles and responses live outside body/back so
        # their paragraphs go strictly into review_text[], never text[].
        for child in root:
            if _ln(child) in ("sub-article", "response"):
                self._parse_review_sub_article(child)
        self._finalize_references()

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
            abstract_styled=self._abstract_styled,
            preparsed_metadata=self._metadata,
            native_references=self._native_references,
            native_ref_strings=self._native_ref_strings,
            native_ref_strings_authoritative=True,
            native_partial_references=self._native_partial_references,
            processing_warnings=self._table_budget.warnings(),
            supplements=self.supplements,
            subjects=self.subjects,
            contributors=self.contributors,
            reviews=self.reviews,
            review_texts=self.review_texts,
            native_xml_authoritative=True,
        )

    def _make_sentence(
        self, entry: DeferredText, text: str, text_id: int, paragraph_id: int
    ) -> PaperSentence:
        """Build a sentence — no provenance/region_meta side-channels, never OCR text
        (like DOCX)."""
        return PaperSentence(
            text_id=text_id,
            text=text,
            section_id=entry.section_id,
            paragraph_id=paragraph_id,
            page_number=entry.page_number,
            is_display_formula=entry.is_formula,
            formula_label=entry.formula_label,
            from_ocr=False,
            styled_source=entry.styled,
        )

    def apply_segmentation(self, contents: PaperContents, all_segments: list[list[str]]) -> None:
        """Populate sentences from externally-segmented results (mirrors DOCX)."""
        start_paragraph = self._paragraph_counter
        self.sentences, self._sentence_counter, self._paragraph_counter = self.assembler.emit(
            all_segments,
            sentence_factory=self._make_sentence,
            sentence_counter=self._sentence_counter,
            paragraph_counter=self._paragraph_counter,
        )

        index = SentenceIndex(self.assembler, self.sentences, start_paragraph)
        self.links.extend(index.links(self._pending_url_links))
        # A <ref> is an atomic assembler entry. Keep its label and parent
        # list even when the field parser later declines the entry.
        for entry, anchor in self._ref_anchors.items():
            row = index.by_entry[entry][0]
            row.native_reference = anchor
            if structured := self._ref_structured_by_pos.get(anchor.position):
                structured._native_position = anchor.position
                structured.text_id = row.text_id
        for supp, entry in self._supplement_deferred:
            if candidates := index.by_entry.get(entry):
                supp.text_id = candidates[0].text_id

        contents.sentences = self.sentences
        contents.links = self.links
        contents.sections_text = DocumentAssembler.build_sections_text(self.sentences)
        contents.xrefs, contents.native_bib_xrefs = self._resolve_native_xrefs(index)

    def _register_target(self, el: _XmlElement, kind: str, position: int | None) -> None:
        if xml_id := (_attr(el, "id") or "").strip():
            if xml_id in self._structural_targets:
                position = None
            self._structural_targets[xml_id] = (kind, position)

    def _native_target_id(self, kind: str, rid: str) -> int | None:
        """Translate an XML target to an internal ID before export renumbers the rows."""
        if not rid:
            return None
        target = self._structural_targets.get(rid)
        if target is None or target[0] != kind or target[1] is None:
            return 0
        if kind == "equation":
            # A formula is an atomic entry, even after a many-sentence paragraph.
            return self.assembler.last_text_id[target[1]] or 0
        return target[1]

    def _infer_xref_type(self, ref_type: str, rid: str) -> str | None:
        if ref_type == "fn" and self._structural_targets.get(rid, (None,))[0] == "section":
            # A named disclosure in a footnote group has its own section.
            return "section"
        if ref_type:
            if ref_type in _IGNORED_XREF_REF_TYPES:
                return None
            return _JATS_XREF_TYPE_MAP.get(ref_type)
        if rid in self._ref_id_to_bib_id:
            return "bib"
        if rid in self._fig_id_to_internal:
            return "figure"
        if rid in self._table_id_to_internal:
            return "table"
        if rid in self._fn_id_to_index:
            return "foot"
        if target := self._structural_targets.get(rid):
            return target[0]
        return None

    def _resolve_native_xrefs(
        self,
        index: SentenceIndex,
    ) -> tuple[list[PaperXref], list[PaperXref]]:
        """Resolve captured inline ``<xref>`` elements against parsed XML ``@id`` maps."""
        non_bib: list[PaperXref] = []
        bib: list[PaperXref] = []
        untyped: dict[int, list[tuple[int, int]]] = {}
        self._resolved_fn_xrefs.clear()

        for ref_type, rids, xref_text, deferred_index, anchor_offset in self._pending_xrefs:
            if ref_type in _IGNORED_XREF_REF_TYPES:
                continue
            candidates = index.by_entry.get(deferred_index)
            if not candidates:
                continue
            starts = index.starts(deferred_index)
            entry_text = self.assembler.entries[deferred_index].text
            sentence, sent_idx = _resolve_xref_sentence(
                candidates, xref_text, entry_text, anchor_offset, starts
            )
            if sentence is None:
                continue
            local_offset = anchor_offset - starts[sent_idx]
            if not ref_type and all(self._infer_xref_type("", rid) is None for rid in rids):
                # An unknown RID without ref-type can still be recognizable
                # as "Section 1". Keep the mention, suppress the number guess.
                if span := _locate_xref_span(sentence.text, local_offset, xref_text):
                    untyped.setdefault(sentence.text_id, []).append(span)
                continue
            self._emit_native_xrefs_for_sentence(
                sentence,
                [(ref_type, rids, xref_text, local_offset)],
                non_bib,
                bib,
            )
        detected = detect_xrefs(self.sentences, self.tables, self.figures)
        return self._merge_non_bib_xrefs(non_bib, detected, untyped), bib

    @staticmethod
    def _merge_non_bib_xrefs(
        native: list[PaperXref],
        detected: list[PaperXref],
        untyped: dict[int, list[tuple[int, int]]],
    ) -> list[PaperXref]:
        """Keep authoritative native XML xrefs and append non-overlapping regex xrefs."""
        if not native and not untyped:
            return detected
        spans_by_sentence: dict[int, list[tuple[int, int, str]]] = {}
        for xref in native:
            if xref.start is not None and xref.end is not None and xref.start < xref.end:
                spans_by_sentence.setdefault(xref.text_id, []).append(
                    (xref.start, xref.end, xref.xref_type)
                )
        merged = list(native)
        for xref in detected:
            start, end = xref.start, xref.end
            if start is not None and end is not None:
                if any(
                    ns < end
                    and start < ne
                    and (
                        ntype == xref.xref_type
                        or (
                            ntype in _FLOAT_OVERLAP_TYPES and xref.xref_type in _FLOAT_OVERLAP_TYPES
                        )
                    )
                    for ns, ne, ntype in spans_by_sentence.get(xref.text_id, ())
                ):
                    continue
                if xref.xref_type in ("section", "equation", "supplementary") and any(
                    ns < end and start < ne for ns, ne in untyped.get(xref.text_id, ())
                ):
                    xref.native_target_id = 0
            merged.append(xref)
        return merged

    def _emit_native_xrefs_for_sentence(
        self,
        sentence: PaperSentence,
        captured: list[tuple[str, tuple[str, ...], str, int]],
        non_bib: list[PaperXref],
        bib: list[PaperXref],
    ) -> None:
        """Resolve captured ``<xref>`` items whose offsets are already local to *sentence*."""
        for ref_type, rids, xref_text, local_offset in captured:
            if ref_type in _IGNORED_XREF_REF_TYPES:
                continue
            span = _locate_xref_span(sentence.text, local_offset, xref_text)
            start = span[0] if span is not None else None
            end = span[1] if span is not None else None
            for rid in rids or ("",):
                mapped_type = self._infer_xref_type(ref_type, rid)
                if mapped_type is None:
                    continue
                if mapped_type == "foot":
                    fn_idx = self._fn_id_to_index.get(rid)
                    if fn_idx is not None:
                        self._resolved_fn_xrefs.append(
                            (sentence.text_id, start, end, xref_text, fn_idx)
                        )
                    continue

                native_target_id = None
                if mapped_type == "bib":
                    # Preserve every tagged span until the citation linker has
                    # suppressed competing numeric guesses at each occurrence.
                    bib_ids = self._ref_id_to_bib_ids.get(rid)
                    if bib_ids:
                        for bid in bib_ids:
                            bib.append(
                                PaperXref(
                                    xref_id=bid,
                                    xref_type="bib",
                                    contents=xref_text,
                                    text_id=sentence.text_id,
                                    tier="native",
                                    start=start,
                                    end=end,
                                    native_target_id=None,
                                )
                            )
                        continue
                    item_id = self._ref_id_to_bib_id.get(rid)
                elif mapped_type in ("figure", "table"):
                    floats = (
                        self._fig_id_to_internal
                        if mapped_type == "figure"
                        else self._table_id_to_internal
                    )
                    item_id = floats.get(rid)
                    if item_id is None and self._infer_xref_type("", rid) == "supplementary":
                        mapped_type = "supplementary"
                else:
                    item_id = None

                if mapped_type in ("supplementary", "equation", "section"):
                    item_id = printed_number(xref_text)
                    native_target_id = self._native_target_id(mapped_type, rid)
                if item_id is None:
                    continue
                links = bib if mapped_type == "bib" else non_bib
                xref = PaperXref(
                    xref_id=item_id,
                    xref_type=mapped_type,
                    contents=xref_text,
                    text_id=sentence.text_id,
                    tier="native",
                    start=start,
                    end=end,
                    native_target_id=native_target_id,
                )
                if (
                    mapped_type == "equation"
                    and not rid
                    and (labels := tagged_equation_labels(xref_text))
                ):
                    links.extend(
                        replace(xref, xref_id=printed_number(label), equation_label=label)
                        for label in labels
                    )
                else:
                    links.append(xref)

    def _emit_captured_sentence_links(
        self,
        sentence: PaperSentence,
        captured: list[tuple[str, str, int]],
        *,
        existing: list[PaperURLLink] | None = None,
    ) -> None:
        """Materialize captured ``<ext-link>``/``<uri>`` items onto *sentence*.

        When *existing* already holds an unanchored printed-URL match for the
        same URL on the same sentence, replace it with the native anchor so
        offsets and link_text are preserved without duplicating the URL.
        """
        existing_by_url: dict[str, PaperURLLink] = {
            lnk.url: lnk for lnk in (existing or ()) if lnk.text_id == sentence.text_id
        }
        seen: set[tuple[str, int | None, int | None]] = set()
        for url, link_text, local_offset in captured:
            span = _locate_xref_span(sentence.text, local_offset, link_text) if link_text else None
            start = span[0] if span is not None else None
            end = span[1] if span is not None else None
            key = (url, start, end)
            if key in seen:
                continue
            seen.add(key)
            if prev := existing_by_url.pop(url, None):
                prev.link_text = link_text or prev.link_text
                prev.start = start
                prev.end = end
                continue
            self.links.append(
                PaperURLLink(
                    url=url,
                    section_id=sentence.section_id,
                    paragraph_id=sentence.paragraph_id,
                    text_id=sentence.text_id,
                    link_text=link_text or None,
                    start=start,
                    end=end,
                )
            )

    def create_content_sections(self, contents: PaperContents) -> None:
        """Create dedicated sections for figures, tables, and footnotes (mirrors DOCX)."""
        extra_non_bib: list[PaperXref] = []
        extra_bib: list[PaperXref] = []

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
                caption_sent = PaperSentence(
                    text_id=self._sentence_counter,
                    text=fig.caption,
                    section_id=self._section_counter,
                    paragraph_id=self._paragraph_counter,
                    page_number=None,
                    from_ocr=False,
                    styled_source=self._caption_styles.get(fig.caption),
                )
                contents.sentences.append(caption_sent)
                added_printed: list[PaperURLLink] = []
                if fig._in_paragraph:
                    # Met inside a <p>: the caption merged into the paragraph
                    # sentence, so its URLs were linked — keep that regex pass.
                    added_printed = list(printed_links(caption_sent))
                    self.links.extend(added_printed)
                if cap_links := self._fig_caption_links.get(fig.figure_id):
                    self._emit_captured_sentence_links(
                        caption_sent, cap_links, existing=added_printed
                    )
                if cap_xrefs := self._fig_caption_xrefs.get(fig.figure_id):
                    self._emit_native_xrefs_for_sentence(
                        caption_sent, cap_xrefs, extra_non_bib, extra_bib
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
                caption_sent = PaperSentence(
                    text_id=self._sentence_counter,
                    text=tbl.caption,
                    section_id=self._section_counter,
                    paragraph_id=self._paragraph_counter,
                    page_number=None,
                    from_ocr=False,
                    styled_source=self._caption_styles.get(tbl.caption),
                )
                contents.sentences.append(caption_sent)
                added_printed = []
                if tbl._in_paragraph:
                    # As for figures met inside a <p>.
                    added_printed = list(printed_links(caption_sent))
                    self.links.extend(added_printed)
                if cap_links := self._table_caption_links.get(tbl.table_id):
                    self._emit_captured_sentence_links(
                        caption_sent, cap_links, existing=added_printed
                    )
                if cap_xrefs := self._table_caption_xrefs.get(tbl.table_id):
                    self._emit_native_xrefs_for_sentence(
                        caption_sent, cap_xrefs, extra_non_bib, extra_bib
                    )
                self._sentence_counter += 1

        fn_text_ids: list[int] = []
        for fn_idx, (fn_text, fn_label) in enumerate(self._footnotes):
            footnote_num = fn_idx + 1
            self._section_counter += 1
            footnote_section_id = self._section_counter
            contents.sections.append(
                PaperSection(
                    section_id=footnote_section_id,
                    header=f"Footnote {footnote_num}",
                    level=1,
                    parent_section_id=0,
                    section_type=CanonicalSection.FOOTNOTE,
                    synthetic_kind="footnote",
                    footnote_label=fn_label,
                )
            )
            self._paragraph_counter += 1
            fn_text_id = self._sentence_counter
            fn_text_ids.append(fn_text_id)
            fn_sent = PaperSentence(
                text_id=fn_text_id,
                text=fn_text,
                section_id=footnote_section_id,
                paragraph_id=self._paragraph_counter,
                page_number=None,
                from_ocr=False,
                styled_source=self._footnote_styles.get(fn_text),
            )
            contents.sentences.append(fn_sent)
            if fn_links := self._fn_body_links.get(fn_idx):
                self._emit_captured_sentence_links(fn_sent, fn_links)
            if fn_xrefs := self._fn_body_xrefs.get(fn_idx):
                self._emit_native_xrefs_for_sentence(fn_sent, fn_xrefs, extra_non_bib, extra_bib)
            self._sentence_counter += 1
        if extra_non_bib:
            contents.xrefs.extend(extra_non_bib)
        if extra_bib:
            contents.native_bib_xrefs.extend(extra_bib)
        for sent_text_id, start, end, xref_text, fn_idx in self._resolved_fn_xrefs:
            if 0 <= fn_idx < len(fn_text_ids):
                contents.xrefs.append(
                    PaperXref(
                        xref_id=fn_text_ids[fn_idx],
                        xref_type="foot",
                        contents=xref_text,
                        text_id=sent_text_id,
                        tier="native",
                        start=start,
                        end=end,
                    )
                )

    # ------------------------------------------------------------------
    # Front matter → PaperMetadata
    # ------------------------------------------------------------------

    def _parse_bits_front(self, book_part_meta, book_meta) -> PaperMetadata:
        """Parse BITS ``<book-part-meta>`` keeping parent ``<book-meta>`` separate.

        Chapter identifiers, title, and authors come strictly from
        ``<book-part-meta>``; parent ``<book-meta>`` supplies only container
        metadata (book title -> journal/container, publisher, ISSN, and fallback
        pub-date/license when absent from the part).
        """
        meta = PaperMetadata(doi="", title="")

        if book_meta is not None:
            btg = _first_child(book_meta, "book-title-group")
            if btg is not None:
                meta.journal = _text(_first_child(btg, "book-title")) or None
            meta.issn = self._issn(book_meta)
            pub = _first_desc(book_meta, "publisher-name")
            meta.publisher = _text(pub) or None

        if book_part_meta is None:
            if book_meta is not None:
                meta.published = self._pub_date(book_meta)
                meta.license = self._license(book_meta)
            return meta

        # Chapter identifiers (distinct from parent <book-id>).
        for aid in _iter_children(book_part_meta, "book-part-id"):
            id_type = (_attr(aid, "pub-id-type") or "").lower()
            value = _text(aid) or None
            if id_type == "doi" and not meta.doi:
                meta.doi = value or ""
            elif id_type == "pmid" and meta.pmid is None:
                meta.pmid = value
            elif id_type in ("pmc", "pmcid") and meta.pmcid is None:
                meta.pmcid = (
                    value if value is None or value.upper().startswith("PMC") else f"PMC{value}"
                )

        # Chapter title (+ optional <subtitle>)
        title_group = _first_child(book_part_meta, "title-group")
        if title_group is not None:
            title_el = _first_child(title_group, "title")
            if title_el is None:
                title_el = _first_child(title_group, "article-title")
            subtitle_el = _first_child(title_group, "subtitle")
            title = _heading_text(title_el) if title_el is not None else ""
            subtitle = _heading_text(subtitle_el) if subtitle_el is not None else ""
            if title and subtitle:
                sep = " " if title[-1] in ":?!—–" else ": "
                full_title = f"{title}{sep}{subtitle}"
                meta.title = full_title
                self._detected_title = full_title
                t_styled = _heading_styled(title_el)
                s_styled = _heading_styled(subtitle_el)
                if t_styled or s_styled:
                    self._title_styled = join_styled(
                        [(title, t_styled), (subtitle, s_styled)], separator=sep
                    )
            elif title:
                meta.title = title
                self._detected_title = title
                self._title_styled = _heading_styled(title_el)

        # Abstract, subjects, keywords, authors, funding from <book-part-meta>
        abstract_el = self._select_main_abstract(book_part_meta)
        if abstract_el is not None:
            meta.abstract = self._emit_abstract_section(abstract_el)
        self._parse_subjects(book_part_meta)
        keywords: list[str] = []
        for kwd_group in _iter_children(book_part_meta, "kwd-group"):
            kwd_type = (_attr(kwd_group, "kwd-group-type") or "").strip().lower()
            if kwd_type in _AUTHOR_KWD_GROUP_TYPES:
                for kwd in kwd_group.iter():
                    if _ln(kwd) == "kwd":
                        kw = _text(kwd)
                        if kw:
                            keywords.append(kw)
        meta.keywords = keywords

        self._aff_map = self._collect_affs(book_part_meta)
        self._corresp_email_map = self._collect_corresp_emails(book_part_meta)
        meta.authors = self._parse_authors(book_part_meta)
        self._collect_non_author_contributors(book_part_meta, aff_map=self._aff_map)
        funding_entries, funding_stmt = self._parse_funding(book_part_meta)
        if funding_entries:
            meta.funding = funding_entries
        if funding_stmt and not meta.funding_statement:
            meta.funding_statement = funding_stmt

        meta.first_page = (
            _text(_first_child(book_part_meta, "fpage"))
            or _text(_first_child(book_part_meta, "elocation-id"))
            or None
        )
        meta.last_page = _text(_first_child(book_part_meta, "lpage")) or None
        meta.published = self._pub_date(book_part_meta) or (
            self._pub_date(book_meta) if book_meta is not None else None
        )
        meta.license = self._license(book_part_meta) or (
            self._license(book_meta) if book_meta is not None else None
        )
        return meta

    def _abstract_has_prose(self, el) -> bool:
        """True when *el* carries non-empty prose outside its direct heading and floats."""
        return bool(collapse_ws(_flatten_excluding(el, set(_ABSTRACT_PROSE_SKIP))).strip())

    def _select_main_abstract(self, meta_el):
        """Select ONE non-empty main textual abstract once, language-aware.

        Prefers untyped or ``abstract-type="standard"`` (IOP) ``<abstract>``
        matching the article's ``xml:lang`` (else English / untyped), excludes
        non-main summaries/digests/graphical abstracts, and falls back to
        ``<trans-abstract>`` when no main ``<abstract>`` is present.
        """
        doc_lang = _base_lang(getattr(self, "_doc_language", None))

        def _lang_rank(el) -> int:
            lang = _el_lang(el)
            if doc_lang and lang == doc_lang:
                return 0
            if not lang:
                return 1
            if lang == "en":
                return 2
            return 3

        abstracts = [
            el for el in _iter_children(meta_el, "abstract") if self._abstract_has_prose(el)
        ]
        primary = [
            el
            for el in abstracts
            if (_attr(el, "abstract-type") or "").strip().lower() in ("", "standard")
        ]
        if primary:
            return min(enumerate(primary), key=lambda item: (_lang_rank(item[1]), item[0]))[1]

        secondary = [
            el
            for el in abstracts
            if (_attr(el, "abstract-type") or "").strip().lower() not in _NON_MAIN_ABSTRACT_TYPES
        ]
        if secondary:
            return min(enumerate(secondary), key=lambda item: (_lang_rank(item[1]), item[0]))[1]

        trans = [
            el
            for el in _iter_children(meta_el, "trans-abstract")
            if self._abstract_has_prose(el)
            and (_attr(el, "abstract-type") or "").strip().lower() not in _NON_MAIN_ABSTRACT_TYPES
        ]
        if trans:
            return min(enumerate(trans), key=lambda item: (_lang_rank(item[1]), item[0]))[1]

        return None

    def _emit_abstract_section(self, abstract_el) -> str:
        """Emit ONE flat native ``CanonicalSection.ABSTRACT`` section from *abstract_el*.

        Structured ``<abstract><sec><title>...</title><p>...</p></sec></abstract>``
        subheadings stay inline once (never child ``PaperSection``s), embedded
        ``<fig>`` / ``<table-wrap>`` floats register normally without polluting
        abstract prose, and ``metadata.abstract`` / ``self._abstract_styled``
        are built from the exact same emitted paragraph texts.
        """
        explicit_title = _heading_text(_first_child(abstract_el, "title"))
        self._section_counter += 1
        abs_sid = self._section_counter
        self._register_target(abstract_el, "section", abs_sid)
        self.sections.append(
            PaperSection(
                section_id=abs_sid,
                header=explicit_title or "Abstract",
                level=1,
                parent_section_id=0,
                section_type=CanonicalSection.ABSTRACT,
                classification_score=1.0,
                classification_source="exact_alias",
                outline_level_authoritative=True,
                native_type_authoritative=True,
                header_is_synthetic=not bool(explicit_title),
            )
        )

        abstract_parts: list[tuple[str, str | None]] = []
        pending_prefix: list[tuple[str, str | None]] = []

        def _prepend_prefix(
            txt: str,
            styled: str | None,
            links: list[tuple[str, str, int]],
            xrefs: list[tuple[str, tuple[str, ...], str, int]],
        ) -> tuple[
            str,
            str | None,
            list[tuple[str, str, int]],
            list[tuple[str, tuple[str, ...], str, int]],
        ]:
            if not pending_prefix:
                return txt, styled, links, xrefs
            prefix_parts = list(pending_prefix)
            pending_prefix.clear()
            prefix_chunks: list[tuple[str, str | None]] = []
            for p_txt, p_styled in prefix_parts:
                sep = " " if p_txt[-1:] in ":?!.—–" else ": "
                prefix_chunks.append((p_txt + sep, (p_styled + sep) if p_styled else None))
            prefix_str = "".join(t for t, _ in prefix_chunks)
            shift = len(prefix_str)
            combined_txt = prefix_str + txt
            if styled or any(s for _, s in prefix_chunks):
                combined_styled = join_styled(
                    [*prefix_chunks, (txt, styled)],
                    separator="",
                )
            else:
                combined_styled = None
            shifted_links = [(u, lt, off + shift) for u, lt, off in links]
            shifted_xrefs = [(rt, rids, xt, off + shift) for rt, rids, xt, off in xrefs]
            return combined_txt, combined_styled, shifted_links, shifted_xrefs

        def _emit_abstract_p(p_el) -> None:
            links: list[tuple[str, str, int]] = []
            xrefs: list[tuple[str, tuple[str, ...], str, int]] = []
            styled = styled_from_xml(p_el, skip=_P_BLOCKS)
            styled_collapsed: tuple[str, list[int]] | None = None
            styled_cursor = 0
            has_blocks = any(desc is not p_el and _ln(desc) in _P_BLOCKS for desc in p_el.iter())

            def _chunk_styled(txt: str) -> str | None:
                nonlocal styled_collapsed, styled_cursor
                if styled is None:
                    return None
                if not has_blocks:
                    return styled
                if styled_collapsed is None:
                    styled_collapsed = _collapse_inline_styled(styled)
                c_plain, c_bits = styled_collapsed
                pos = c_plain.find(txt, styled_cursor)
                if pos < 0:
                    return None
                styled_cursor = pos + len(txt)
                chunk_bits = c_bits[pos : pos + len(txt)]
                if not any(chunk_bits):
                    return None
                return render_inline(txt, chunk_bits)

            def flush() -> None:
                txt = collapse_ws(walker.flat.join()).strip()
                walker.reset()
                seg_links = list(links)
                links.clear()
                seg_xrefs = list(xrefs)
                xrefs.clear()
                if not txt:
                    return
                chunk_s = _chunk_styled(txt)
                txt, chunk_s, seg_links, seg_xrefs = _prepend_prefix(
                    txt, chunk_s, seg_links, seg_xrefs
                )
                entry_idx = self.assembler.append(txt, None, abs_sid, True, False, styled=chunk_s)
                abstract_parts.append((txt, chunk_s))
                for url, link_text, offset in seg_links:
                    self._pending_url_links.append((url, link_text, abs_sid, entry_idx, offset))
                for ref_type, rids, xref_text, offset in seg_xrefs:
                    self._pending_xrefs.append((ref_type, rids, xref_text, entry_idx, offset))

            def on_block(child) -> bool:
                child_ln = _ln(child)
                if child_ln not in _P_BLOCKS:
                    return False
                flush()
                if child_ln == "fig":
                    self._handle_fig(child, abs_sid, in_paragraph=True)
                elif child_ln == "table-wrap":
                    self._handle_table_wrap(child, abs_sid, in_paragraph=True)
                elif child_ln == "disp-formula":
                    self._handle_formula(child, abs_sid)
                else:
                    _walk_abstract_node(child)
                return True

            walker = _Walker(
                None,
                on_block=on_block,
                on_link=lambda u, lt, off: links.append((u, lt, off)),
                on_xref=lambda rt, rids, xt, off: xrefs.append((rt, rids, xt, off)),
            )
            walker.run(p_el)
            flush()

        def _walk_abstract_node(container) -> None:
            for child in container:
                ln = _ln(child)
                if not ln or ln in ("title", "label", "object-id"):
                    continue
                if ln == "p":
                    _emit_abstract_p(child)
                elif ln == "sec":
                    sec_title_el = _first_child(child, "title")
                    sec_title = _heading_text(sec_title_el) if sec_title_el is not None else ""
                    if sec_title:
                        pending_prefix.append((sec_title, _heading_styled(sec_title_el)))
                    _walk_abstract_node(child)
                    if pending_prefix:
                        # A <sec> with only a title and no <p> still emits its text.
                        leftover = list(pending_prefix)
                        pending_prefix.clear()
                        for l_txt, l_styled in leftover:
                            self.assembler.append(
                                l_txt, None, abs_sid, True, False, styled=l_styled
                            )
                            abstract_parts.append((l_txt, l_styled))
                elif ln == "fig":
                    self._handle_fig(child, abs_sid)
                elif ln == "table-wrap":
                    self._handle_table_wrap(child, abs_sid)
                elif ln == "disp-formula":
                    self._handle_formula(child, abs_sid)
                elif ln in (
                    "list",
                    "list-item",
                    "disp-quote",
                    "boxed-text",
                    "statement",
                    "def-list",
                    "def-item",
                ):
                    _walk_abstract_node(child)
                elif ln in ("attrib", "term", "def", "preformat"):
                    txt = _text(child)
                    if txt:
                        s_txt = styled_from_xml(child)
                        txt, s_txt, _, _ = _prepend_prefix(txt, s_txt, [], [])
                        self.assembler.append(txt, None, abs_sid, True, False, styled=s_txt)
                        abstract_parts.append((txt, s_txt))

        _walk_abstract_node(abstract_el)

        # Fallback for an <abstract> with direct text and no <p>/<sec> children.
        if not abstract_parts:
            links: list[tuple[str, str, int]] = []
            xrefs: list[tuple[str, tuple[str, ...], str, int]] = []
            txt = collapse_ws(
                _Walker(
                    set(_ABSTRACT_PROSE_SKIP),
                    on_link=lambda u, lt, off: links.append((u, lt, off)),
                    on_xref=lambda rt, rids, xt, off: xrefs.append((rt, rids, xt, off)),
                ).run(abstract_el)
            ).strip()
            if txt:
                s_txt = styled_from_xml(
                    abstract_el, skip=_ABSTRACT_PROSE_SKIP, separate={"p", "sec"}
                )
                entry_idx = self.assembler.append(txt, None, abs_sid, True, False, styled=s_txt)
                abstract_parts.append((txt, s_txt))
                for url, link_text, offset in links:
                    self._pending_url_links.append((url, link_text, abs_sid, entry_idx, offset))
                for ref_type, rids, xref_text, offset in xrefs:
                    self._pending_xrefs.append((ref_type, rids, xref_text, entry_idx, offset))

        if not abstract_parts:
            # Remove empty abstract section if nothing was emitted.
            self.sections.pop()
            self._section_counter -= 1
            return ""

        plain = " ".join(txt for txt, _ in abstract_parts)
        if any(s for _, s in abstract_parts):
            self._abstract_styled = join_styled(abstract_parts, separator=" ")
        return plain

    def _parse_front(self, front) -> PaperMetadata:
        journal_meta = _first_desc(front, "journal-meta")
        article_meta = _first_desc(front, "article-meta")

        meta = PaperMetadata(doi="", title="")

        if journal_meta is not None:
            meta.journal = _text(_first_desc(journal_meta, "journal-title")) or None
            meta.issn = self._issn(journal_meta)
            pub = _first_desc(journal_meta, "publisher-name")
            meta.publisher = _text(pub) or None

        if article_meta is None:
            return meta

        # DOI and the other identifiers JATS declares
        for aid in _iter_children(article_meta, "article-id"):
            id_type = (_attr(aid, "pub-id-type") or "").lower()
            value = _text(aid) or None
            if id_type == "doi" and not meta.doi:
                meta.doi = value or ""
            elif id_type == "pmid" and meta.pmid is None:
                meta.pmid = value
            elif id_type in ("pmc", "pmcid") and meta.pmcid is None:
                meta.pmcid = (
                    value if value is None or value.upper().startswith("PMC") else f"PMC{value}"
                )
            elif id_type == "arxiv" and meta.arxiv is None:
                meta.arxiv = value

        def _first_child_or_desc(el, name: str):
            found = _first_child(el, name)
            return found if found is not None else _first_desc(el, name)

        # Title (+ optional <subtitle>), excluding inline footnote bodies/markers
        title_group = _first_child_or_desc(article_meta, "title-group")
        if title_group is not None:
            title_el = _first_child_or_desc(title_group, "article-title")
            subtitle_el = _first_child(title_group, "subtitle")
            title = _heading_text(title_el)
            subtitle = _heading_text(subtitle_el) if subtitle_el is not None else ""
            if title and subtitle:
                sep = " " if title[-1] in ":?!—–" else ": "
                full_title = f"{title}{sep}{subtitle}"
                meta.title = full_title
                self._detected_title = full_title
                t_styled = _heading_styled(title_el)
                s_styled = _heading_styled(subtitle_el)
                if t_styled or s_styled:
                    self._title_styled = join_styled(
                        [(title, t_styled), (subtitle, s_styled)], separator=sep
                    )
            elif title:
                meta.title = title
                self._detected_title = title
                self._title_styled = _heading_styled(title_el)

        # Abstract: select one non-empty main textual abstract once (language-aware)
        # and emit it as a real flat CanonicalSection.ABSTRACT section before body.
        abstract_el = self._select_main_abstract(article_meta)
        if abstract_el is not None:
            meta.abstract = self._emit_abstract_section(abstract_el)

        # Keywords and classified subjects
        self._parse_subjects(article_meta)
        keywords: list[str] = []
        for kwd_group in _iter_children(article_meta, "kwd-group"):
            kwd_type = (_attr(kwd_group, "kwd-group-type") or "").strip().lower()
            if kwd_type in _AUTHOR_KWD_GROUP_TYPES:
                for kwd in kwd_group.iter():
                    if _ln(kwd) == "kwd":
                        kw = _text(kwd)
                        if kw:
                            keywords.append(kw)
            elif kwd_type not in _SKIP_KWD_SUBJECT_TYPES:
                for kwd in kwd_group.iter():
                    if _ln(kwd) == "kwd":
                        term = _text(kwd)
                        if term:
                            code = (
                                _attr(kwd, "code") or _attr(kwd, "kwd-code") or ""
                            ).strip() or None
                            self._add_subject(kwd_type, term, code)
        meta.keywords = keywords

        # Authors + affiliations + corresponding-author emails from <author-notes><corresp>
        self._aff_map = self._collect_affs(article_meta)
        self._corresp_email_map = self._collect_corresp_emails(article_meta)
        meta.authors = self._parse_authors(article_meta)
        self._collect_non_author_contributors(article_meta, aff_map=self._aff_map)
        if self._aff_text_ror or self._aff_text_structured:
            from bibr.extract.research_integrity import affiliation_key, collect_affiliations

            unique_affs, aff_author_ids = collect_affiliations(meta.authors)
            ror_by_key = {
                affiliation_key(text): ror for text, ror in self._aff_text_ror.items() if ror
            }
            built_affs: list[Affiliation] = []
            for text, ids in zip(unique_affs, aff_author_ids, strict=True):
                akey = affiliation_key(text)
                parts = self._aff_text_structured.get(akey)
                ror = ror_by_key.get(akey) or (parts[4] if parts else None)
                inst = parts[0] if parts else None
                dept = parts[1] if parts else None
                city = parts[2] if parts else None
                country = parts[3] if parts else None
                if any((ror, inst, dept, city, country)):
                    built_affs.append(
                        Affiliation(
                            text=text,
                            institution=inst,
                            department=dept,
                            city=city,
                            country=country,
                            author_ids=ids,
                            ror=ror,
                        )
                    )
            if built_affs:
                meta.affiliations = built_affs
        # Structured funding from <funding-group>
        funding_entries, funding_stmt = self._parse_funding(article_meta)
        if funding_entries:
            meta.funding = funding_entries
        if funding_stmt and not meta.funding_statement:
            meta.funding_statement = funding_stmt

        # Bibliographic self-identity: use direct children of <article-meta> so
        # <product> and <related-article> never overwrite the article's own
        # volume, issue, or page numbers.
        meta.volume = _text(_first_child(article_meta, "volume")) or None
        meta.issue = _text(_first_child(article_meta, "issue")) or None
        meta.first_page = (
            _text(_first_child(article_meta, "fpage"))
            or _text(_first_child(article_meta, "elocation-id"))
            or None
        )
        meta.last_page = _text(_first_child(article_meta, "lpage")) or None
        if not meta.first_page and (pr_el := _first_child(article_meta, "page-range")) is not None:
            pr_first, pr_last = self._parse_page_range(_text(pr_el))
            meta.first_page = pr_first
            if not meta.last_page:
                meta.last_page = pr_last
        meta.published = self._pub_date(article_meta)
        meta.license = self._license(article_meta)

        return meta

    def _issn(self, journal_meta) -> str | None:
        """Prefer the print ISSN, else the first electronic one."""
        electronic: str | None = None
        for issn in _iter_children(journal_meta, "issn"):
            fmt = (_attr(issn, "pub-type") or _attr(issn, "publication-format") or "").lower()
            value = _text(issn)
            if not value:
                continue
            if fmt in ("ppub", "print"):
                return value
            if electronic is None:
                electronic = value
        return electronic

    def _pub_date(self, article_meta) -> str | None:
        """Format the preferred publication date as YYYY[-MM[-DD]].

        Ranks electronic publication (``epub`` / ``date-type="pub"`` +
        ``publication-format="electronic"``) ahead of ``epub-ppub``, ``ppub``,
        and ``collection``, demoting ``pmc-release``. Supports ``iso-8601-date``,
        named months, ``<string-date>``, and enforces calendar bounds (1..12 / 1..31).
        """
        dates = list(_iter_children(article_meta, "pub-date"))
        if not dates:
            return None

        def _date_rank(d) -> int:
            ptype = (_attr(d, "pub-type") or "").strip().lower()
            dtype = (_attr(d, "date-type") or "").strip().lower()
            pfmt = (_attr(d, "publication-format") or "").strip().lower()
            if ptype == "epub" or (dtype == "pub" and pfmt == "electronic"):
                return 0
            if ptype == "epub-ppub" or dtype == "pub":
                return 1
            if ptype == "ppub" or pfmt == "print":
                return 2
            if ptype in ("pmc-release", "ecorrection") or dtype == "pmc-release":
                return 5
            if ptype == "collection" or dtype == "collection":
                return 3
            return 4

        def _format_one(d) -> str | None:
            iso = (_attr(d, "iso-8601-date") or "").strip()
            if iso and (m_iso := re.match(r"^(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?$", iso)):
                y_s, m_s, d_s = m_iso.group(1), m_iso.group(2), m_iso.group(3)
                mm_v = int(m_s) if m_s and 1 <= int(m_s) <= 12 else None
                dd_v = int(d_s) if d_s and 1 <= int(d_s) <= 31 else None
                if mm_v and dd_v:
                    return f"{y_s}-{mm_v:02d}-{dd_v:02d}"
                if mm_v:
                    return f"{y_s}-{mm_v:02d}"
                return y_s
            raw_year = _text(_first_child(d, "year"))
            m_yr = re.search(r"\b((?:1[5-9]|20)\d{2})\b", raw_year) if raw_year else None
            if m_yr:
                year = m_yr.group(1)
                mm = _parse_month_num(_text(_first_child(d, "month")))
                dd = _parse_day_num(_text(_first_child(d, "day")))
                if mm is not None and dd is not None:
                    return f"{year}-{mm:02d}-{dd:02d}"
                if mm is not None:
                    return f"{year}-{mm:02d}"
                return year
            sdate = _text(_first_child(d, "string-date"))
            if sdate and (m_sd := re.search(r"\b((?:1[5-9]|20)\d{2})\b", sdate)):
                year = m_sd.group(1)
                mm = None
                for tok in re.findall(r"[A-Za-z]+", sdate):
                    if (parsed_m := _parse_month_num(tok)) is not None:
                        mm = parsed_m
                        break
                if mm is not None:
                    return f"{year}-{mm:02d}"
                return year
            return None

        ranked = sorted(enumerate(dates), key=lambda item: (_date_rank(item[1]), item[0]))
        for _idx, d in ranked:
            if formatted := _format_one(d):
                return formatted
        return None

    def _license(self, article_meta) -> str | None:
        """License URI (``@xlink:href`` or ``<ali:license_ref>``) or ``<license-p>`` text."""
        permissions = _first_desc(article_meta, "permissions")
        scope = permissions if permissions is not None else article_meta
        lic = _first_desc(scope, "license")
        if lic is not None:
            href = (_attr(lic, "href") or "").strip()
            if href:
                return href
            for el in lic.iter():
                if _ln(el) == "license_ref":
                    ref_val = _text(el).strip()
                    if ref_val:
                        return ref_val
        # Some JATS deposits place <ali:license_ref> directly under <permissions>.
        for el in scope.iter():
            if _ln(el) == "license_ref":
                ref_val = _text(el).strip()
                if ref_val:
                    return ref_val
        if lic is None:
            return None
        lic_p = _first_desc(lic, "license-p")
        text = _text(lic_p) if lic_p is not None else _text(lic)
        return text or None

    @staticmethod
    def _parse_aff_structured(
        aff,
    ) -> tuple[str | None, str | None, str | None, str | None]:
        """Extract native ``(institution, department, city, country)`` from structured ``<aff>`` tags."""
        city = _text(_first_desc(aff, "city")) or None
        country = _text(_first_desc(aff, "country")) or None
        inst_els: list[tuple[str, str]] = []
        for el in aff.iter():
            if _ln(el) != "institution":
                continue
            val = collapse_ws(_flatten_excluding(el, {"institution-id"})).strip(" ,;")
            if not val:
                continue
            ctype = (_attr(el, "content-type") or "").strip().lower()
            inst_els.append((ctype, val))
        institution: str | None = None
        department: str | None = None
        _DEPT_HINTS = (
            "dept",
            "department",
            "division",
            "school",
            "faculty",
            "center",
            "centre",
            "lab",
            "unit",
            "section",
            "program",
        )
        for ctype, val in inst_els:
            if any(h in ctype for h in _DEPT_HINTS):
                if department is None:
                    department = val
            elif (
                ctype in ("org-name", "university", "institution", "org", "orgname")
                and institution is None
            ):
                institution = val
        unassigned = [val for ctype, val in inst_els if val not in (institution, department)]
        if unassigned:
            if institution is None and department is None and len(unassigned) >= 2:
                first_low = unassigned[0].lower()
                if any(h in first_low for h in _DEPT_HINTS):
                    department = unassigned[0]
                    institution = unassigned[1]
                else:
                    institution = unassigned[0]
            elif institution is None:
                institution = unassigned[0]
            elif department is None and len(unassigned) >= 1:
                first_low = unassigned[0].lower()
                if any(h in first_low for h in _DEPT_HINTS):
                    department = unassigned[0]
        return institution, department, city, country

    def _register_aff_entry(
        self, aff, affs: dict[str, str], *, alias_ids: tuple[str, ...] = ()
    ) -> str:
        text = self._aff_text(aff)
        ids = [i for i in (_attr(aff, "id"), *alias_ids) if i]
        for aid in ids:
            affs[aid] = text
        ror = self._aff_ror(aff)
        if ror:
            for aid in ids:
                self._aff_ror_map[aid] = ror
            if text and text not in self._aff_text_ror:
                self._aff_text_ror[text] = ror
        inst, dept, city, country = self._parse_aff_structured(aff)
        if text and any((inst, dept, city, country, ror)):
            from bibr.extract.research_integrity import affiliation_key

            self._aff_text_structured.setdefault(
                affiliation_key(text), (inst, dept, city, country, ror)
            )
        return text

    def _collect_affs(self, scope) -> dict[str, str]:
        """Map every ``<aff>`` and ``<aff-alternatives>`` id to its text, ROR, and structured parts."""
        affs: dict[str, str] = {}
        doc_lang = _base_lang(getattr(self, "_doc_language", None))
        handled_affs: set[object] = set()

        def _lang_rank(el) -> int:
            lang = _el_lang(el)
            if doc_lang and lang == doc_lang:
                return 0
            if not lang:
                return 1
            if lang == "en":
                return 2
            return 3

        for alt in scope.iter():
            if _ln(alt) != "aff-alternatives":
                continue
            alt_id = _attr(alt, "id")
            children = [c for c in alt if _ln(c) == "aff" and self._aff_text(c)]
            if not children:
                continue
            chosen = min(enumerate(children), key=lambda item: (_lang_rank(item[1]), item[0]))[1]
            inner_ids = tuple(cid for c in children if (cid := _attr(c, "id")))
            alias_ids = tuple(dict.fromkeys([*(i for i in (alt_id,) if i), *inner_ids]))
            self._register_aff_entry(chosen, affs, alias_ids=alias_ids)
            handled_affs.update(children)

        for aff in scope.iter():
            if _ln(aff) != "aff" or aff in handled_affs:
                continue
            self._register_aff_entry(aff, affs)
        return affs

    @staticmethod
    def _aff_ror(aff) -> str | None:
        """Extract canonical ROR URI from ``<institution-id institution-id-type='ror'>``."""
        for el in aff.iter():
            if _ln(el) != "institution-id":
                continue
            id_type = (_attr(el, "institution-id-type") or "").strip().lower()
            raw = _text(el)
            if (id_type == "ror" or (raw and "ror.org/" in raw.lower())) and (
                ror := _canonicalize_ror(raw)
            ):
                return ror
        return None

    def _add_subject(self, scheme: str, term: str, code: str | None = None) -> None:
        scheme_norm = scheme.strip().lower() or "heading"
        term_clean = term.strip()
        if not term_clean:
            return
        key = (scheme_norm, term_clean, code)
        if key in self._subject_seen:
            return
        self._subject_seen.add(key)
        self.subjects.append(
            PaperSubject(
                subject_id=len(self.subjects) + 1,
                scheme=scheme_norm,
                term=term_clean,
                code=code,
            )
        )

    def _parse_subjects(self, article_meta) -> None:
        """Collect ``<article-categories><subj-group><subject>`` terms into ``subjects``."""
        categories = _first_child(article_meta, "article-categories")
        if categories is None:
            return

        def walk_group(group, inherited_scheme: str) -> None:
            scheme = (_attr(group, "subj-group-type") or "").strip().lower() or inherited_scheme
            for child in group:
                ln = _ln(child)
                if ln == "subject":
                    term = _text(child)
                    code = (_attr(child, "code") or _attr(child, "subj-code") or "").strip() or None
                    if term:
                        self._add_subject(scheme, term, code)
                elif ln == "subj-group":
                    walk_group(child, scheme)

        for sg in _iter_children(categories, "subj-group"):
            walk_group(sg, "heading")

    @staticmethod
    def _parse_funding(scope) -> tuple[list[FundingEntry], str | None]:
        """Parse all ``<funding-group>`` elements under *scope* into ``FundingEntry`` rows and statement."""
        entries: list[FundingEntry] = []
        statements: list[str] = []
        seen_stmts: set[str] = set()
        for fg in scope.iter():
            if _ln(fg) != "funding-group":
                continue
            for stmt_el in _iter_children(fg, "funding-statement"):
                st = _text(stmt_el)
                if st and st not in seen_stmts:
                    seen_stmts.add(st)
                    statements.append(st)
            for ag in _iter_children(fg, "award-group"):
                award_ids = [aid for el in _iter_children(ag, "award-id") if (aid := _text(el))]
                sources = list(_iter_children(ag, "funding-source"))
                if not sources:
                    continue
                for src in sources:
                    funder_doi: str | None = None
                    for desc in src.iter():
                        dln = _ln(desc)
                        if dln == "institution-id":
                            id_type = (_attr(desc, "institution-id-type") or "").strip().lower()
                            raw = _text(desc)
                            if not raw:
                                continue
                            if (
                                id_type
                                in (
                                    "fundref",
                                    "funder_id",
                                    "doi",
                                    "crossref",
                                    "open-funder-registry",
                                )
                                or "10.13039/" in raw
                            ) and (doi := normalize_doi(raw)):
                                funder_doi = doi
                                break
                        elif dln == "named-content":
                            ctype = (_attr(desc, "content-type") or "").strip().lower()
                            if "funder-id" in ctype or "funder-identifier" in ctype:
                                raw = _text(desc)
                                if raw and (doi := normalize_doi(raw)):
                                    funder_doi = doi
                                    break
                    # Exclude <named-content content-type="funder-identifier"> from funder name.
                    funder_name = ""
                    for nc in src.iter():
                        if _ln(nc) == "named-content" and "funder-name" in (
                            (_attr(nc, "content-type") or "").strip().lower()
                        ):
                            funder_name = _text(nc)
                            if funder_name:
                                break
                    if not funder_name:
                        funder_name = collapse_ws(
                            _flatten_excluding(src, {"institution-id"})
                        ).strip()
                    if not funder_name:
                        continue
                    entries.append(
                        FundingEntry(
                            funder=funder_name,
                            award_ids=list(award_ids),
                            funder_doi=funder_doi,
                        )
                    )
        statement = " ".join(statements) or None
        return entries, statement

    @staticmethod
    def _select_name_el(contrib):
        """Return ``(name_el, string_name_el)`` supporting ``<name-alternatives>``."""
        name_el = _first_child(contrib, "name")
        string_name_el = _first_child(contrib, "string-name")
        if name_el is not None or string_name_el is not None:
            return name_el, string_name_el
        name_alts = _first_child(contrib, "name-alternatives")
        if name_alts is not None:
            names = [c for c in name_alts if _ln(c) in ("name", "string-name")]
            if names:
                # Prefer Latin-script variant (standard ASCII/Latin surname) when multiple scripts exist.
                def _script_rank(el) -> int:
                    txt = _text(el)
                    return 0 if any("A" <= ch <= "z" for ch in txt) else 1

                chosen = min(enumerate(names), key=lambda item: (_script_rank(item[1]), item[0]))[1]
                if _ln(chosen) == "name":
                    return chosen, None
                return None, chosen
        return None, None

    def _register_contributor(
        self,
        contrib,
        *,
        aff_map: dict[str, str],
        default_role: str | None = None,
    ) -> int | None:
        """Parse one non-author ``<contrib>`` into ``self.contributors`` (deduped)."""
        contrib_type = (_attr(contrib, "contrib-type") or "").strip()
        name_el, string_name_el = self._select_name_el(contrib)
        collab = _first_child(contrib, "collab")

        given: str | None = None
        family: str | None = None
        literal: str | None = None
        if name_el is not None:
            given = _text(_first_child(name_el, "given-names")) or None
            family = _text(_first_child(name_el, "surname")) or None
        elif string_name_el is not None:
            sn_given = _text(_first_child(string_name_el, "given-names")) or None
            sn_surname = _text(_first_child(string_name_el, "surname")) or None
            if sn_given or sn_surname:
                given, family = sn_given, sn_surname
            else:
                family = _text(string_name_el) or None
        elif collab is not None:
            literal = _collab_name(collab) or None

        if not given and not family and not literal:
            return None

        orcid: str | None = None
        for desc in _iter_contrib_descs(contrib, frozenset({"contrib-id"})):
            if (_attr(desc, "contrib-id-type") or "").strip().lower() == "orcid":
                orcid = canonicalize_orcid(_text(desc))
                if orcid:
                    break

        roles: list[str] = []
        for role_el in _iter_children(contrib, "role"):
            r = _text(role_el)
            if r and r not in roles:
                roles.append(r)
        if not roles:
            fallback = (
                contrib_type.replace("-", " ").replace("_", " ").title()
                if contrib_type
                else default_role
            )
            if fallback:
                roles.append(fallback)

        aff_texts: list[str] = []
        seen_aff: set[str] = set()
        for aff in _iter_children(contrib, "aff"):
            txt = self._aff_text(aff)
            if txt and txt not in seen_aff:
                seen_aff.add(txt)
                aff_texts.append(txt)
        for xref in _iter_contrib_descs(contrib, frozenset({"xref"})):
            if (_attr(xref, "ref-type") or "").lower() == "aff":
                for rid in dict.fromkeys((_attr(xref, "rid") or "").split()):
                    linked = aff_map.get(rid)
                    if linked and linked not in seen_aff:
                        seen_aff.add(linked)
                        aff_texts.append(linked)
        affiliation = "; ".join(aff_texts) or None

        dedup_key = (
            (given or "").casefold(),
            (family or "").casefold(),
            (literal or "").casefold(),
            orcid or "",
        )
        if existing_id := self._contributor_key_to_id.get(dedup_key):
            existing = self.contributors[existing_id - 1]
            for r in roles:
                if r not in existing.role:
                    existing.role.append(r)
            if not existing.affiliation and affiliation:
                existing.affiliation = affiliation
            return existing_id

        cid = len(self.contributors) + 1
        self._contributor_key_to_id[dedup_key] = cid
        self.contributors.append(
            PaperContributor(
                contributor_id=cid,
                given=given,
                family=family,
                literal=literal,
                orcid=orcid,
                role=roles,
                affiliation=affiliation,
            )
        )
        return cid

    @staticmethod
    def _group_contrib_type(group) -> str:
        """Infer inherited contributor role from ``<contrib-group content-type='...'>``."""
        raw = (_attr(group, "content-type") or "").strip().lower()
        if not raw:
            return ""
        if "editor" in raw:
            return "editor"
        if "review" in raw or "referee" in raw:
            return "reviewer"
        if "author" in raw:
            return "author"
        return raw

    def _collect_non_author_contributors(
        self,
        scope,
        *,
        aff_map: dict[str, str],
        include_authors: bool = False,
        default_role: str | None = None,
    ) -> list[int]:
        """Collect credited non-author ``<contrib>``s (or all contribs in a review)."""
        cids: list[int] = []
        for child in scope:
            ln = _ln(child)
            if ln == "contrib-group":
                group_role = self._group_contrib_type(child)
                contribs = [(c, group_role) for c in _iter_children(child, "contrib")]
            elif ln == "contrib":
                contribs = [(child, "")]
            else:
                contribs = []
            for contrib, group_role in contribs:
                ctype = (_attr(contrib, "contrib-type") or group_role or "author").strip().lower()
                if not include_authors and ctype == "author":
                    continue
                eff_role = default_role or (
                    group_role.replace("-", " ").replace("_", " ").title() if group_role else None
                )
                cid = self._register_contributor(contrib, aff_map=aff_map, default_role=eff_role)
                if cid is not None and cid not in cids:
                    cids.append(cid)
        return cids

    def _record_supplement(self, el, start_entry: int, end_entry: int) -> None:
        """Record a ``<supplementary-material>`` element in ``self.supplements``."""
        label_el = _first_child(el, "label")
        label = _text(label_el) if label_el is not None else None
        caption_el = _first_child(el, "caption")
        caption = _text(caption_el) if caption_el is not None else None
        if not caption:
            title_el = _first_child(el, "title")
            caption = _text(title_el) if title_el is not None else None

        doi: str | None = None
        for oid in _iter_children(el, "object-id"):
            if (_attr(oid, "pub-id-type") or "").strip().lower() == "doi" and (
                d := normalize_doi(_text(oid))
            ):
                doi = d
                break

        media_el = _first_child(el, "media")
        href = (_attr(el, "href") or "").strip()
        if not href and media_el is not None:
            href = (_attr(media_el, "href") or "").strip()
        url: str | None = None
        file_name: str | None = None
        if href:
            if href.lower().startswith(("http://", "https://")):
                url = clean_extracted_url(href) or href
                tail = href.rstrip("/").rsplit("/", 1)[-1].split("?", 1)[0]
                if "." in tail and not tail.startswith("."):
                    file_name = tail
            else:
                file_name = href

        if url is None:
            for desc in el.iter():
                if _ln(desc) == "ext-link":
                    ehref = (_attr(desc, "href") or "").strip()
                    if ehref.lower().startswith(("http://", "https://")):
                        url = clean_extracted_url(ehref) or ehref
                        break

        mime_src = el if _attr(el, "mimetype") else media_el
        media_type: str | None = None
        if mime_src is not None:
            mt = (_attr(mime_src, "mimetype") or "").strip()
            mst = (_attr(mime_src, "mime-subtype") or "").strip()
            if mt and mst:
                media_type = f"{mt}/{mst}"
            elif mt:
                media_type = mt

        supp = PaperSupplement(
            supplement_id=len(self.supplements) + 1,
            label=label or None,
            text_id=None,
            caption=caption or None,
            doi=doi,
            url=url,
            file_name=file_name,
            media_type=media_type,
        )
        self.supplements.append(supp)
        self._register_target(el, "supplementary", supp.supplement_id)
        if end_entry > start_entry:
            self._supplement_deferred.append((supp, start_entry))

    def _parse_review_sub_article(self, el) -> None:
        """Parse a peer-review ``<sub-article>`` or ``<response>`` into ``review[]`` / ``review_text[]``."""
        ln = _ln(el)
        raw_type = (
            _attr(el, "article-type") if ln == "sub-article" else _attr(el, "response-type")
        ) or ""
        review_type = _REVIEW_TYPE_MAP.get(raw_type.strip().lower())
        if review_type is None:
            if ln == "response":
                review_type = "author_response"
            else:
                return  # skip non-review sub-articles (e.g. translations)

        front_stub = _first_child(el, "front-stub")
        if front_stub is None:
            front_stub = _first_child(el, "front")
        meta_scope = (
            _first_desc(front_stub, "article-meta")
            if front_stub is not None and _ln(front_stub) == "front"
            else front_stub
        )
        title: str | None = None
        date: str | None = None
        doi: str | None = None
        url: str | None = None
        round_num: int | None = None
        contributor_ids: list[int] = []

        if meta_scope is not None:
            title_el = _first_desc(meta_scope, "article-title")
            title = _text(title_el) if title_el is not None else None
            date = self._pub_date(meta_scope)
            for aid in _iter_children(meta_scope, "article-id"):
                if (_attr(aid, "pub-id-type") or "").strip().lower() == "doi" and (
                    d := normalize_doi(_text(aid))
                ):
                    doi = d
                    break
            for uri in _iter_children(meta_scope, "self-uri"):
                href = (_attr(uri, "href") or "").strip()
                if href.lower().startswith(("http://", "https://")):
                    url = clean_extracted_url(href) or href
                    break
            for cm in meta_scope.iter():
                if _ln(cm) == "custom-meta":
                    mname = _text(_first_child(cm, "meta-name")).lower()
                    if "round" in mname:
                        mval = _text(_first_child(cm, "meta-value"))
                        if mval.isdigit() and int(mval) >= 1:
                            round_num = int(mval)
                            break
            sub_affs = {**self._aff_map, **self._collect_affs(meta_scope)}
            contributor_ids = self._collect_non_author_contributors(
                meta_scope,
                aff_map=sub_affs,
                include_authors=True,
                default_role="Reviewer" if review_type == "referee_report" else "Editor",
            )

        if round_num is None:
            for hint in (_attr(el, "id") or "", title or ""):
                if m := _REVIEW_ROUND_RE.search(hint):
                    round_num = int(m.group(1))
                    break

        review_id = len(self.reviews) + 1
        body = _first_child(el, "body")
        para_id = 0

        def _walk_review_body(node) -> None:
            nonlocal para_id
            for ch in node:
                cln = _ln(ch)
                if not cln or cln in ("sub-article", "response"):
                    continue
                if cln == "sec":
                    sec_title = _heading_text(_first_child(ch, "title"))
                    if sec_title:
                        para_id += 1
                        self.review_texts.append(
                            PaperReviewText(
                                review_text_id=len(self.review_texts) + 1,
                                review_id=review_id,
                                paragraph_id=para_id,
                                text=sec_title,
                            )
                        )
                    _walk_review_body(ch)
                elif cln == "p":
                    txt = _text(ch)
                    if txt:
                        para_id += 1
                        self.review_texts.append(
                            PaperReviewText(
                                review_text_id=len(self.review_texts) + 1,
                                review_id=review_id,
                                paragraph_id=para_id,
                                text=txt,
                            )
                        )
                else:
                    _walk_review_body(ch)

        if body is not None:
            _walk_review_body(body)

        if para_id > 0 or title or doi or url or contributor_ids:
            self.reviews.append(
                PaperReview(
                    review_id=review_id,
                    review_type=review_type,
                    title=title or None,
                    round=round_num,
                    date=date,
                    doi=doi,
                    url=url,
                    contributor_ids=contributor_ids,
                )
            )
        # Recurse into nested <sub-article>/<response> (e.g. an author response
        # nested inside a decision letter) without duplicating paragraphs.
        for child in el:
            if _ln(child) in ("sub-article", "response"):
                self._parse_review_sub_article(child)
        if body is not None:
            for child in body:
                if _ln(child) in ("sub-article", "response"):
                    self._parse_review_sub_article(child)

    def _collect_corresp_emails(self, scope) -> dict[str, list[str]]:
        """Map ``<corresp id="...">`` (and correspondence ``<author-notes><fn id="...">``)
        to all ``<email>`` addresses, and record unlinked ``<corresp>`` emails."""
        emails: dict[str, list[str]] = {}
        self._unlinked_corresp_emails = []

        def _extract_emails(node) -> list[str]:
            found: list[str] = []
            for d in node.iter():
                if _ln(d) == "email":
                    addr = _text(d).strip()
                    if addr and "@" in addr and addr not in found:
                        found.append(addr)
            return found

        for el in scope.iter():
            ln = _ln(el)
            if ln == "corresp":
                cid = _attr(el, "id")
                addrs = _extract_emails(el)
                if cid and addrs:
                    emails[cid] = addrs
                elif addrs:
                    for a in addrs:
                        if a not in self._unlinked_corresp_emails:
                            self._unlinked_corresp_emails.append(a)
            elif ln == "author-notes":
                for fn in _iter_children(el, "fn"):
                    cid = _attr(fn, "id")
                    if not cid or cid in emails:
                        continue
                    fn_type = (_attr(fn, "fn-type") or "").strip().lower()
                    text_low = _text(fn).lower()
                    if fn_type != "corresp" and "correspond" not in text_low:
                        continue
                    addrs = _extract_emails(fn)
                    if addrs:
                        emails[cid] = addrs
        return emails

    def _parse_front_notes(self, front) -> None:
        """Emit recognized integrity/statement sections declared inside ``<front>``.

        PLOS, Frontiers, eLife, BMC and Wiley routinely place competing-interest,
        author-contribution, funding, ethics, and data-availability statements
        inside ``<front><notes>``, ``<article-meta><author-notes><fn fn-type="...">``,
        or ``<article-meta><notes notes-type="...">``. Only types mapped in
        :data:`_NOTES_TYPE_MAP` are promoted so publication-history notes
        (``notes-type="article-notes"``) and correspondence notes stay out of
        the document sections.
        """
        scopes = []
        if _ln(front) == "front":
            scopes.append(front)
            article_meta = _first_desc(front, "article-meta")
            if article_meta is not None:
                scopes.append(article_meta)
        else:
            scopes.append(front)
        for scope in scopes:
            for child in scope:
                ln = _ln(child)
                if ln == "notes":
                    notes_type = _role_key(_attr(child, "notes-type"))
                    if sec_type := _NOTES_TYPE_MAP.get(notes_type):
                        self._handle_back_section(
                            child,
                            sec_type,
                            header_fallback=_notes_header_fallback(notes_type),
                        )
                elif ln == "author-notes":
                    for fn in _iter_children(child, "fn"):
                        fn_type = _role_key(_attr(fn, "fn-type"))
                        if sec_type := _NOTES_TYPE_MAP.get(fn_type):
                            self._handle_back_section(
                                fn,
                                sec_type,
                                header_fallback=_notes_header_fallback(fn_type),
                            )

    def _aff_text(self, aff) -> str:
        """Flattened ``<aff>`` text, including id-less ones, without its label and registry IDs.

        Fields with nothing printed between them ("<institution>…</institution> <city>…</city>")
        are separated by commas; a web address among them is left out.
        """
        skip = {"label", "institution-id"}
        if (aff.text or "").strip() or any((child.tail or "").strip() for child in aff):
            return collapse_ws(_flatten_excluding(aff, skip)).strip()
        fields: list[tuple[str, str]] = []
        for child in aff:
            cln = _ln(child)
            if not cln or cln in skip:
                continue
            if cln == "institution-wrap":
                val = self._aff_text(child).strip(" ,;")
            else:
                val = collapse_ws(_flatten_excluding(child, skip)).strip(" ,;")
            fields.append((cln, val))
        return ", ".join(x for name, x in fields if x and (name != "ext-link" or " " in x))

    def _parse_authors(self, article_meta) -> list[PaperAuthor]:
        authors: list[PaperAuthor] = []
        idx = 0
        # A contributor in a later group or inside a consortium can claim an
        # affiliation printed anywhere in the article metadata.
        claimed: set[str] = set()
        for contrib in article_meta.iter():
            if _ln(contrib) != "contrib":
                continue
            for xref in _iter_contrib_descs(contrib, {"xref"}):
                if (_attr(xref, "ref-type") or "").lower() == "aff":
                    claimed.update((_attr(xref, "rid") or "").split())

        def _shared_affiliations(scope) -> list[str]:
            """Only unclaimed affiliations can be shared with xref-less authors."""
            affs = [
                (_attr(aff, "id"), text)
                for aff in _iter_children(scope, "aff")
                if (text := self._aff_text(aff))
            ]
            # Several article-level affiliations are ambiguous even if just
            # one remains unclaimed. Group-level affiliations can be shared.
            if scope is article_meta and len(affs) != 1:
                return []
            return [text for aid, text in affs if aid not in claimed]

        meta_fallback = _shared_affiliations(article_meta)

        _CONTRIB_FIELDS = frozenset(
            {"name", "string-name", "email", "contrib-id", "aff", "xref", "role"}
        )

        def _match_corresp_email(addrs: list[str], given: str, family: str) -> str:
            if len(addrs) == 1:
                return addrs[0]
            fam_low = re.sub(r"[^a-z]", "", family.lower())
            giv_low = re.sub(r"[^a-z]", "", given.lower())
            if fam_low:
                for addr in addrs:
                    local = re.sub(r"[^a-z]", "", addr.split("@", 1)[0].lower())
                    if fam_low in local:
                        return addr
            if giv_low:
                for addr in addrs:
                    local = re.sub(r"[^a-z]", "", addr.split("@", 1)[0].lower())
                    if giv_low in local:
                        return addr
            return addrs[0]

        def handle_contrib(
            contrib,
            group_fallback: list[str],
            group_role: str = "",
        ) -> None:
            nonlocal idx
            ctype = (_attr(contrib, "contrib-type") or group_role or "author").strip().lower()
            if ctype != "author":
                return
            # Single pruned-descendant pass collecting all author fields at once
            # instead of five separate tree walks per <contrib>.
            name_el, string_name_el = self._select_name_el(contrib)
            email_el = None
            orcid = None
            aff_els: list = []
            xref_els: list = []
            role_els: list = []
            for desc in _iter_contrib_descs(contrib, _CONTRIB_FIELDS):
                dln = _ln(desc)
                if dln == "name":
                    if name_el is None and string_name_el is None:
                        name_el = desc
                elif dln == "string-name":
                    if name_el is None and string_name_el is None:
                        string_name_el = desc
                elif dln == "email":
                    if email_el is None:
                        email_el = desc
                elif dln == "contrib-id":
                    if (
                        orcid is None
                        and (_attr(desc, "contrib-id-type") or "").strip().lower() == "orcid"
                    ):
                        orcid = canonicalize_orcid(_text(desc))
                elif dln == "aff":
                    aff_els.append(desc)
                elif dln == "xref":
                    xref_els.append(desc)
                elif dln == "role":
                    role_els.append(desc)

            name = name_el if name_el is not None else string_name_el
            given = family = ""
            suffix: str | None = None
            roles: list[str] = []
            is_group = False
            collab = None
            if name is not None:
                if _ln(name) == "string-name":
                    sn_given = _text(_first_child(name, "given-names"))
                    sn_surname = _text(_first_child(name, "surname"))
                    suffix = _text(_first_child(name, "suffix")) or None
                    if sn_surname or sn_given:
                        given = sn_given
                        family = sn_surname
                    else:
                        family = _text(name)
                else:
                    given = _text(_first_child(name, "given-names"))
                    family = _text(_first_child(name, "surname"))
                    suffix = _text(_first_child(name, "suffix")) or None
            else:
                # A consortium/working-group byline carries <collab> instead of
                # a personal name: one unsplit name, marked as an organization
                # so the export writes it to ``author[].literal``. Nested
                # member lists are not part of the name.
                collab = _first_child(contrib, "collab")
                if collab is not None:
                    family = _collab_name(collab)
                    roles = [ORGANIZATION_ROLE]
                    is_group = True

            if not is_group:
                for role_el in role_els:
                    r = _text(role_el) or (_attr(role_el, "vocab-term") or "").strip()
                    if r and r not in roles:
                        roles.append(r)

            if not given and not family:
                # No name of any kind — emitting the row would only produce a
                # blank author (VAL_AUTHOR_BLANK) and shift every later id.
                return
            idx += 1

            email_text = _text(email_el) if email_el is not None else ""
            email = email_text or None

            corresponding = (_attr(contrib, "corresp") or "").lower() == "yes"
            aff_texts: list[str] = []
            # A repeated rid (or the same affiliation cited twice) adds nothing
            # but a longer string; a hostile @rid can repeat one id 20,000 times.
            seen_affs: set[str] = set()
            for aff in aff_els:
                text = self._aff_text(aff)
                if text and text not in seen_affs:
                    seen_affs.add(text)
                    aff_texts.append(text)
            had_explicit_aff_xref = False
            for xref in xref_els:
                ref_type = (_attr(xref, "ref-type") or "").lower()
                if ref_type == "corresp":
                    corresponding = True
                    if not email:
                        for rid in dict.fromkeys((_attr(xref, "rid") or "").split()):
                            if found := self._corresp_email_map.get(rid):
                                email = _match_corresp_email(found, given, family)
                                break
                elif ref_type in ("author-notes", "fn"):
                    for rid in dict.fromkeys((_attr(xref, "rid") or "").split()):
                        if found := self._corresp_email_map.get(rid):
                            corresponding = True
                            if not email:
                                email = _match_corresp_email(found, given, family)
                            break
                elif ref_type == "aff":
                    rids = tuple(dict.fromkeys((_attr(xref, "rid") or "").split()))
                    if rids:
                        had_explicit_aff_xref = True
                    # @rid is IDREFS: one author may cite several affs.
                    for rid in rids:
                        linked = self._aff_map.get(rid)
                        if linked and linked not in seen_affs:
                            seen_affs.add(linked)
                            aff_texts.append(linked)
            if not aff_texts and not is_group and not had_explicit_aff_xref:
                aff_texts = group_fallback or meta_fallback

            affiliation = "; ".join(t for t in aff_texts if t)
            authors.append(
                _JatsAuthor(
                    author_id=idx,
                    given=given,
                    family=family,
                    affiliation=affiliation,
                    suffix=suffix,
                    email=email,
                    corresponding=corresponding,
                    orcid=orcid,
                    role=roles,
                )
            )
            if is_group and collab is not None:
                # Consortium members nested inside the <collab> are credited
                # authors in their own right — emit them once, right after
                # the group, instead of dropping them or folding their names
                # into the group row.
                for group in _iter_children(collab, "contrib-group"):
                    handle_group(group)

        def handle_group(group) -> None:
            fallback = _shared_affiliations(group)
            group_role = self._group_contrib_type(group)
            for contrib in _iter_children(group, "contrib"):
                handle_contrib(contrib, fallback, group_role=group_role)

        for child in article_meta:
            ln = _ln(child)
            if ln == "contrib-group":
                handle_group(child)
            elif ln == "contrib":
                handle_contrib(child, [])
        # Unlinked <corresp> fallback: when a sole corresponding author has no
        # email and <author-notes> carries an unlinked <corresp><email>, bind it.
        if self._unlinked_corresp_emails:
            corresp_without_email = [a for a in authors if a.corresponding and not a.email]
            if len(corresp_without_email) == 1:
                a = corresp_without_email[0]
                a.email = _match_corresp_email(self._unlinked_corresp_emails, a.given, a.family)
        return authors

    # ------------------------------------------------------------------
    # Body → sections / paragraphs / tables / figures
    # ------------------------------------------------------------------

    def _process_container(
        self, el, section_id: int, depth: int, in_paragraph: bool = False
    ) -> None:
        """Walk a container's children in document order into the current section."""
        for child in el:
            self._handle_block(child, section_id, depth, in_paragraph=in_paragraph)

    def _emit_wrapper_heading(self, el, section_id: int) -> None:
        """Keep a wrapper's printed heading text that recursion would drop.

        Flattening used to merge a boxed-text/statement/disp-quote's
        <label>/<title> into the paragraph, so dispatching them out of <p>
        must emit those strings, else tokens such as 'Box 1' disappear.
        A <caption>'s own <title> is left to the recursed <caption> below,
        which emits it once — emitting it here too would duplicate it.
        (<attrib> citation lines reach paragraphs through the regular
        recursion below.)
        """
        for child in el:
            ln = _ln(child)
            if ln in ("label", "title"):
                txt = _text(child)
                if txt:
                    self.assembler.append(
                        txt, None, section_id, True, False, styled=styled_from_xml(child)
                    )

    def _handle_block(self, child, section_id: int, depth: int, in_paragraph: bool = False) -> None:
        """Dispatch one block-level child (shared by containers and <p> interiors).

        *in_paragraph* marks floats met inside a ``<p>`` — their captions
        used to merge into the paragraph sentence, so caption URLs were
        linked; the flag lets caption sentences keep that regex pass.
        """
        ln = _ln(child)
        if ln == "sec":
            self._handle_sec(child, depth + 1, section_id)
        elif ln == "p":
            self._handle_paragraph(child, section_id, depth)
        elif ln == "disp-formula":
            self._handle_formula(child, section_id)
        elif ln in ("table-wrap", "array", "table"):
            self._handle_table_wrap(child, section_id, in_paragraph)
        elif ln == "fig":
            self._handle_fig(child, section_id, in_paragraph)
        elif ln == "ack":
            self._handle_sec(
                child,
                depth + 1,
                section_id,
                section_type=CanonicalSection.ACKNOWLEDGMENT,
                header_fallback="Acknowledgments",
            )
        elif ln == "notes":
            notes_type = _role_key(_attr(child, "notes-type"))
            self._handle_sec(
                child,
                depth + 1,
                section_id,
                section_type=_NOTES_TYPE_MAP.get(notes_type, CanonicalSection.UNKNOWN),
                header_fallback=_notes_header_fallback(_attr(child, "notes-type")),
            )
        elif ln == "code":
            txt = _text(child)
            if txt:
                self.assembler.append(
                    txt, None, section_id, False, False, styled=styled_from_xml(child)
                )
        elif ln == "speech":
            speaker = _text(_first_child(child, "speaker"))
            before_sp = len(self.assembler)
            self._process_container(child, section_id, depth, in_paragraph=in_paragraph)
            if speaker and len(self.assembler) > before_sp:
                first_e = self.assembler.entries[before_sp]
                self.assembler.entries[before_sp] = replace(
                    first_e, text=f"{speaker}: {first_e.text}"
                )
            elif speaker:
                self.assembler.append(speaker, None, section_id, True, False)
        elif ln == "verse-group":
            self._emit_wrapper_heading(child, section_id)
            lines = [txt for vl in child.iter() if _ln(vl) == "verse-line" and (txt := _text(vl))]
            if lines:
                self.assembler.append(
                    "\n".join(lines), None, section_id, False, False, styled=styled_from_xml(child)
                )
        elif ln == "chem-struct-wrap":
            self._emit_wrapper_heading(child, section_id)
            before_cs = len(self.assembler)
            self._process_container(child, section_id, depth, in_paragraph=in_paragraph)
            if len(self.assembler) == before_cs:
                txt = collapse_ws(_flatten_excluding(child, {"label", "title"})).strip()
                if txt:
                    self.assembler.append(txt, None, section_id, True, False)
        elif ln in (
            "list",
            "list-item",
            "boxed-text",
            "disp-quote",
            "disp-formula-group",
            "fig-group",
            "table-wrap-group",
            "floats-group",
            "def-list",
            "def-item",
            "statement",
            "supplementary-material",
            "caption",
            "fn",
        ):
            # Grouping wrappers and their items — recurse; list items carry
            # <p> children, a caption carries the <p> of its own text, and a
            # table-foot <fn> carries its <p> the same way. A wrapper's own
            # label/title is not a <p>/<sec> child, so emit it first — except
            # for a list-item or <fn>, whose <label> is a list marker ('1.',
            # 'a') rather than a heading: emitting it alone would add a
            # label-only sentence the flattening never produced.
            wrapper_start = len(self.assembler) if ln == "supplementary-material" else -1
            if ln not in ("list-item", "fn"):
                self._emit_wrapper_heading(child, section_id)
            caption_start = len(self.assembler) if ln == "supplementary-material" else -1
            self._process_container(child, section_id, depth, in_paragraph=in_paragraph)
            if ln == "supplementary-material":
                end_entry = len(self.assembler)
                ref_start = caption_start if end_entry > caption_start else wrapper_start
                self._record_supplement(child, ref_start, end_entry)
        elif ln in ("attrib", "term", "def", "preformat"):
            links: list[tuple[str, str, int]] = []
            xrefs: list[tuple[str, tuple[str, ...], str, int]] = []
            txt = collapse_ws(
                _Walker(
                    None,
                    on_link=lambda u, lt, off: links.append((u, lt, off)),
                    on_xref=lambda rt, rids, xt, off: xrefs.append((rt, rids, xt, off)),
                ).run(child)
            ).strip()
            if txt:
                entry_idx = self.assembler.append(
                    txt,
                    None,
                    section_id,
                    ln != "preformat",
                    False,
                    styled=styled_from_xml(child),
                )
                for url, link_text, offset in links:
                    self._pending_url_links.append((url, link_text, section_id, entry_idx, offset))
                for ref_type, rids, xref_text, offset in xrefs:
                    self._pending_xrefs.append((ref_type, rids, xref_text, entry_idx, offset))
        elif ln == "fn-group":
            # Notes printed under a heading of their own ("Footnotes")
            # are footnotes, like a back-matter <fn-group>.
            self._collect_footnotes(child)
        elif ln == "ref-list":
            # Recover body bibliographies before ingesting back-matter lists.
            self._body_ref_lists.append((child, section_id))
        elif ln in ("title", "label"):
            pass  # handled by the parent sec/fig/table-wrap
        else:
            logger.debug("JATS: ignoring <%s> in <%s>", ln, _ln(child.getparent()))

    def _collect_footnotes(self, fn_group) -> None:
        """Keep each <fn>'s text, links, xrefs, and printed <label> apart, for the footnote rows."""
        for fn in _iter_children(fn_group, "fn"):
            fn_type = _role_key(_attr(fn, "fn-type"))
            if sec_type := _NOTES_TYPE_MAP.get(fn_type):
                self._handle_back_section(fn, sec_type, _notes_header_fallback(fn_type))
                continue
            captured_xrefs: list[tuple[str, tuple[str, ...], str, int]] = []
            captured_links: list[tuple[str, str, int]] = []
            fn_text = collapse_ws(
                _Walker(
                    None,
                    on_link=lambda u, lt, off, buf=captured_links: buf.append((u, lt, off)),
                    on_xref=lambda rt, rids, txt, off, buf=captured_xrefs: buf.append(
                        (rt, rids, txt, off)
                    ),
                ).run(fn)
            ).strip()
            if fn_text:
                label_el = next(_iter_children(fn, "label"), None)
                label = _text(label_el) if label_el is not None else ""
                fn_idx = len(self._footnotes)
                self._footnotes.append((fn_text, label or None))
                if captured_xrefs:
                    self._fn_body_xrefs[fn_idx] = captured_xrefs
                if captured_links:
                    self._fn_body_links[fn_idx] = captured_links
                if fn_id := (_attr(fn, "id") or "").strip():
                    self._fn_id_to_index.setdefault(fn_id, fn_idx)
                if styled := styled_from_xml(fn):
                    self._footnote_styles[fn_text] = styled

    def _handle_sec(
        self,
        sec,
        depth: int,
        parent_id: int,
        *,
        section_type: CanonicalSection | None = None,
        header_fallback: str = "",
    ) -> int:
        self._section_counter += 1
        sid = self._section_counter
        self._register_target(sec, "section", sid)
        resolved_type = self._map_sec_type(sec) if section_type is None else section_type
        is_native_typed = resolved_type != CanonicalSection.UNKNOWN
        self.sections.append(
            PaperSection(
                section_id=sid,
                header=_heading_text(_first_child(sec, "title")) or header_fallback,
                section_label=_text(_first_child(sec, "label")) or None,
                level=min(depth, 6),
                parent_section_id=parent_id,
                section_type=resolved_type,
                classification_score=1.0 if is_native_typed else 0.0,
                classification_source="exact_alias" if is_native_typed else None,
                outline_level_authoritative=True,
                native_type_authoritative=is_native_typed,
            )
        )
        before_entries = len(self.assembler)
        self._process_container(sec, sid, depth)
        # Direct-text <fn fn-type="..."> / <notes> with no <p> children:
        # emit the element's non-title/non-label text so statements are not empty.
        if len(self.assembler) == before_entries and _ln(sec) in ("fn", "notes", "ack"):
            links: list[tuple[str, str, int]] = []
            xrefs: list[tuple[str, tuple[str, ...], str, int]] = []
            direct_txt = collapse_ws(
                _Walker(
                    {"title", "label"},
                    on_link=lambda u, lt, off: links.append((u, lt, off)),
                    on_xref=lambda rt, rids, xt, off: xrefs.append((rt, rids, xt, off)),
                ).run(sec)
            ).strip()
            if direct_txt:
                entry_idx = self.assembler.append(
                    direct_txt,
                    None,
                    sid,
                    True,
                    False,
                    styled=styled_from_xml(sec, skip={"title", "label"}),
                )
                for url, link_text, offset in links:
                    self._pending_url_links.append((url, link_text, sid, entry_idx, offset))
                for ref_type, rids, xref_text, offset in xrefs:
                    self._pending_xrefs.append((ref_type, rids, xref_text, entry_idx, offset))
        return sid

    @staticmethod
    def _map_sec_type(sec) -> CanonicalSection:
        """Map an unambiguous ``@sec-type`` to a canonical section.

        Recognized roles survive classification. The classifier still receives
        every heading for context when it labels untyped sections.
        """
        st = _role_key(_attr(sec, "sec-type"))
        mapping = {
            "intro": CanonicalSection.INTRODUCTION,
            "introduction": CanonicalSection.INTRODUCTION,
            "background": CanonicalSection.INTRODUCTION,
            "methods": CanonicalSection.METHODS,
            "methodology": CanonicalSection.METHODS,
            "materials-methods": CanonicalSection.METHODS,
            "materials-and-methods": CanonicalSection.METHODS,
            "patients-and-methods": CanonicalSection.METHODS,
            "subjects": CanonicalSection.METHODS,
            "results": CanonicalSection.RESULTS,
            "findings": CanonicalSection.RESULTS,
            "results-discussion": CanonicalSection.RESULTS,
            "results-and-discussion": CanonicalSection.RESULTS,
            "discussion": CanonicalSection.DISCUSSION,
            "conclusion": CanonicalSection.DISCUSSION,
            "conclusions": CanonicalSection.DISCUSSION,
        }
        return mapping.get(st) or _NOTES_TYPE_MAP.get(st, CanonicalSection.UNKNOWN)

    def _handle_paragraph(self, p, section_id: int, depth: int = 0) -> None:
        # A <p> may hold block children — PMC nests display equations in
        # paragraphs, manuscripts nest floats. Flattening the whole <p> would
        # merge captions and table cells into one body sentence and register
        # no figure, table or formula, so walk its children instead:
        # accumulate prose (with inline markup flattened, so detect_xrefs
        # still finds citation text), and on a block child flush the prose
        # so far as a paragraph entry, dispatch the child, and continue with
        # its tail. Anchor targets met along the way are attributed to the
        # entry being accumulated, with the anchor's offset in that entry so
        # apply_segmentation can place it on the sentence covering it.
        links: list[tuple[str, str, int]] = []  # (url, display text, offset)
        xrefs: list[tuple[str, tuple[str, ...], str, int]] = []  # (ref_type, rids, text, offset)
        styled = styled_from_xml(p, skip=_P_BLOCKS)
        styled_collapsed: tuple[str, list[int]] | None = None
        styled_cursor = 0
        has_blocks = any(desc is not p and _ln(desc) in _P_BLOCKS for desc in p.iter())

        def _chunk_styled(txt: str) -> str | None:
            nonlocal styled_collapsed, styled_cursor
            if styled is None:
                return None
            if not has_blocks:
                return styled
            if styled_collapsed is None:
                styled_collapsed = _collapse_inline_styled(styled)
            c_plain, c_bits = styled_collapsed
            pos = c_plain.find(txt, styled_cursor)
            if pos < 0:
                return None
            styled_cursor = pos + len(txt)
            chunk_bits = c_bits[pos : pos + len(txt)]
            if not any(chunk_bits):
                return None
            return render_inline(txt, chunk_bits)

        def flush() -> None:
            txt = collapse_ws(walker.flat.join()).strip()
            walker.reset()
            segment_links = list(links)
            links.clear()
            segment_xrefs = list(xrefs)
            xrefs.clear()
            if not txt:
                return
            entry_idx = self.assembler.append(
                txt, None, section_id, True, False, styled=_chunk_styled(txt)
            )
            for url, link_text, offset in segment_links:
                self._pending_url_links.append((url, link_text, section_id, entry_idx, offset))
            for ref_type, rids, xref_text, offset in segment_xrefs:
                self._pending_xrefs.append((ref_type, rids, xref_text, entry_idx, offset))

        def on_block(child) -> bool:
            if _ln(child) not in _P_BLOCKS:
                return False
            flush()
            self._handle_block(child, section_id, depth, in_paragraph=True)
            return True

        def on_link(url: str, link_text: str, offset: int) -> None:
            links.append((url, link_text, offset))

        def on_xref(ref_type: str, rids: tuple[str, ...], xref_text: str, offset: int) -> None:
            xrefs.append((ref_type, rids, xref_text, offset))

        walker = _Walker(None, on_block=on_block, on_link=on_link, on_xref=on_xref)
        walker.run(p)
        flush()

    def _handle_formula(self, formula, section_id: int) -> None:
        label = _text(_first_child(formula, "label"))
        if label.startswith("(") and label.endswith(")"):
            label = label[1:-1].strip()
        math = _display_expression(formula)
        entry = None
        if math:
            entry = self.assembler.append(
                math,
                None,
                section_id,
                needs_segmentation=False,
                is_formula=True,
                formula_label=label or None,
            )
        self._register_target(formula, "equation", entry)

    @staticmethod
    def _select_table_elements(table_wrap) -> list:
        """Select table elements from *table_wrap*, picking at most ONE per ``<alternatives>``."""
        wrap_ln = _ln(table_wrap)
        if wrap_ln in ("table", "tgroup"):
            if wrap_ln == "table" and not any(_ln(d) == "tr" for d in table_wrap.iter()):
                tgroups = [d for d in table_wrap.iter() if _ln(d) == "tgroup"]
                if tgroups:
                    return tgroups
            return [table_wrap]
        if wrap_ln == "array" and any(
            _ln(c) in ("thead", "tbody", "tfoot", "tr") for c in table_wrap
        ):
            return [table_wrap]

        selected: list = []

        def _pick_from_alternatives(alt) -> object | None:
            # Prefer XHTML <table> with <tr> over CALS <tgroup> with <row> over first table/tgroup.
            tables: list[_XmlElement] = [c for c in alt.iter() if _ln(c) == "table"]
            for t in tables:
                if any(_ln(d) == "tr" for d in t.iter()):
                    return t
            tgroups: list[_XmlElement] = [c for c in alt.iter() if _ln(c) == "tgroup"]
            for tg in tgroups:
                if any(_ln(d) == "row" for d in tg.iter()):
                    return tg
            if tables:
                return tables[0]
            if tgroups:
                return tgroups[0]
            return None

        def _walk(node) -> None:
            for child in node:
                ln = _ln(child)
                if not ln or ln == "table-wrap-foot":
                    continue
                if ln == "alternatives":
                    chosen = _pick_from_alternatives(child)
                    if chosen is not None:
                        selected.append(chosen)
                elif ln == "table":
                    if any(_ln(d) == "tr" for d in child.iter()):
                        selected.append(child)
                    else:
                        tgroups = [d for d in child.iter() if _ln(d) == "tgroup"]
                        if tgroups:
                            selected.extend(tgroups)
                        else:
                            selected.append(child)
                elif ln == "tgroup":
                    selected.append(child)
                else:
                    _walk(child)

        _walk(table_wrap)
        return selected

    @staticmethod
    def _cell_inline_html(cell, cut_tags: tuple[str, ...], plain_text: str) -> tuple[str, bool]:
        """Render a JATS table cell as safe inline HTML (``<i>``, ``<b>``, ``<sup>``, ``<sub>``).

        Returns ``(html_fragment, has_inline_markup)``. Fast-paths plain cells
        (escaping *plain_text* without re-walking nested tables/alternatives) and
        leaves ASCII digits inside ``<sup>``/``<sub>`` (never double-raising).
        """
        from html import escape as html_escape

        _INLINE_MAP = {
            "italic": "i",
            "i": "i",
            "em": "i",
            "bold": "b",
            "b": "b",
            "strong": "b",
            "sup": "sup",
            "sub": "sub",
        }
        _INLINE_CHECK = frozenset((*_INLINE_MAP, "msup", "msub"))

        def _has_inline_desc(node) -> bool:
            stack = list(node)
            while stack:
                ch = stack.pop()
                cln = _ln(ch)
                if not cln or cln in cut_tags or cln in _WALKER_DEFAULT_SKIP:
                    continue
                if cln in ("annotation", "annotation-xml", "tex-math"):
                    continue
                if cln in _INLINE_CHECK:
                    return True
                stack.extend(ch)
            return False

        if not _has_inline_desc(cell):
            return html_escape(plain_text, quote=False), False

        has_inline = False
        parts: list[str] = []

        def _script_value(node, tag: str) -> None:
            # The HTML element supplies the vertical shift. Translating only
            # inside it preserves bare Unicode exponents elsewhere in the cell.
            start = len(parts)
            _walk(node)
            trans = _HTML_SUP_DIGITS if tag == "sup" else _HTML_SUB_DIGITS
            for idx in range(start, len(parts)):
                parts[idx] = parts[idx].translate(trans)

        def _walk(node) -> None:
            nonlocal has_inline
            if node.text:
                parts.append(html_escape(node.text, quote=False))
            for ch in node:
                cln = _ln(ch)
                if not cln:
                    if ch.tail:
                        parts.append(html_escape(ch.tail, quote=False))
                    continue
                if (
                    cln in cut_tags
                    or cln in _WALKER_DEFAULT_SKIP
                    or cln in ("annotation", "annotation-xml", "tex-math")
                ):
                    if cln in cut_tags:
                        parts.append(" ")
                    if ch.tail:
                        parts.append(html_escape(ch.tail, quote=False))
                    continue
                if cln in _TEXT_BOUNDARY:
                    parts.append(" ")
                if cln == "alternatives":
                    chosen, alt_txt = _choose_alternative(ch, cut_tags)
                    if chosen is not None:
                        _walk(chosen)
                    elif alt_txt:
                        parts.append(html_escape(alt_txt, quote=False))
                elif cln == "msup":
                    kids = [k for k in ch if isinstance(k.tag, str)]
                    if len(kids) == 2:
                        has_inline = True
                        _walk(kids[0])
                        parts.append("<sup>")
                        _script_value(kids[1], "sup")
                        parts.append("</sup>")
                    else:
                        _walk(ch)
                elif cln == "msub":
                    kids = [k for k in ch if isinstance(k.tag, str)]
                    if len(kids) == 2:
                        has_inline = True
                        _walk(kids[0])
                        parts.append("<sub>")
                        _script_value(kids[1], "sub")
                        parts.append("</sub>")
                    else:
                        _walk(ch)
                elif (tag := _INLINE_MAP.get(cln)) is not None:
                    inner_before = len(parts)
                    parts.append(f"<{tag}>")
                    if tag in ("sup", "sub"):
                        _script_value(ch, tag)
                    else:
                        _walk(ch)
                    if len(parts) > inner_before + 1:
                        has_inline = True
                        parts.append(f"</{tag}>")
                    else:
                        parts.pop()
                else:
                    _walk(ch)
                if ch.tail:
                    parts.append(html_escape(ch.tail, quote=False))

        _walk(cell)
        raw_html = re.sub(r"\s+", " ", "".join(parts)).strip()
        return raw_html, has_inline

    def _handle_table_wrap(self, table_wrap, section_id: int, in_paragraph: bool = False) -> None:
        caption = self._caption_text(table_wrap)
        self._remember_caption_style(table_wrap, caption)
        table_els = self._select_table_elements(table_wrap)
        cell_links: list[tuple[str, str]] = []
        df, html, header_rows, header_rows_in_data = self._tables_to_df_and_html(
            table_els, self._table_budget, cell_links_out=cell_links
        )
        if df is not None:
            if not html:
                try:
                    html = frame_html(df)
                except Exception:  # noqa: BLE001 — degrade gracefully, never crash
                    html = ""
        elif caption:
            # No cell grid: a table printed as an image (<graphic> only), or
            # one over the table limits. A table-wrap is a table whatever it
            # holds, so one with a label or caption is kept with no contents
            # and mentions resolve to it, as the HTML parser keeps a captioned
            # image-only <table>.
            df = pd.DataFrame()
            html = ""
            header_rows = None
        else:
            logger.warning("JATS table-wrap produced no parseable table; skipping")
            return
        if header_rows is None and len(df.columns) > 0:
            from bibr.ocr.table_headers import count_html_header_rows

            header_rows = count_html_header_rows(html, df)
        record = PaperTable(
            table_id=self._table_counter,
            df=df,
            tbl_html=html,
            section_id=section_id,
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
            label=self._float_label(table_wrap, caption, "table"),
            header_rows=header_rows,
            _header_rows_in_data=header_rows_in_data,
            _in_paragraph=in_paragraph,
        )
        self.tables.append(record)
        # Materialize <ext-link>/<uri> captured inside table cells.
        seen_cell_links: set[tuple[str, str | None]] = set()
        for url, link_text in cell_links:
            key = (url, link_text or None)
            if key in seen_cell_links:
                continue
            seen_cell_links.add(key)
            self.links.append(
                PaperURLLink(
                    url=url,
                    section_id=section_id,
                    table_id=record.table_id,
                    link_text=link_text or None,
                )
            )
        if cap_links := self._caption_links(table_wrap):
            self._table_caption_links[record.table_id] = cap_links
        if cap_xrefs := self._caption_xrefs(table_wrap):
            self._table_caption_xrefs[record.table_id] = cap_xrefs
        if wrap_id := (_attr(table_wrap, "id") or "").strip():
            self._table_id_to_internal.setdefault(wrap_id, record.table_id)
        for tbl_el in table_els:
            if tbl_id := (_attr(tbl_el, "id") or "").strip():
                self._table_id_to_internal.setdefault(tbl_id, record.table_id)
        self._table_counter += 1
        # Table footnotes print under the table; keep their paragraphs (and
        # direct-text <fn>s without <p>) rather than dropping them with the grid.
        foot = _first_child(table_wrap, "table-wrap-foot")
        if foot is not None:
            before_foot = len(self.assembler)
            self._process_container(foot, section_id, 0)
            if len(self.assembler) == before_foot:
                for fn in _iter_children(foot, "fn"):
                    links: list[tuple[str, str, int]] = []
                    xrefs: list[tuple[str, tuple[str, ...], str, int]] = []
                    txt = collapse_ws(
                        _Walker(
                            {"label"},
                            on_link=lambda u, lt, off, _links=links: _links.append((u, lt, off)),
                            on_xref=lambda rt, rids, xt, off, _xrefs=xrefs: _xrefs.append(
                                (rt, rids, xt, off)
                            ),
                        ).run(fn)
                    ).strip()
                    if txt:
                        entry_idx = self.assembler.append(
                            txt,
                            None,
                            section_id,
                            True,
                            False,
                            styled=styled_from_xml(fn, skip={"label"}),
                        )
                        for url, lt, off in links:
                            self._pending_url_links.append((url, lt, section_id, entry_idx, off))
                        for rt, rids, xt, off in xrefs:
                            self._pending_xrefs.append((rt, rids, xt, entry_idx, off))

    @classmethod
    def _tables_to_df(
        cls, table_els: list, budget: TableBudget | None = None
    ) -> pd.DataFrame | None:
        df, *_ = cls._tables_to_df_and_html(table_els, budget)
        return df

    @classmethod
    def _tables_to_df_and_html(
        cls,
        table_els: list,
        budget: TableBudget | None = None,
        *,
        cell_links_out: list[tuple[str, str]] | None = None,
    ) -> tuple[pd.DataFrame | None, str, int | None, int]:
        """Return the frame, HTML, printed header depth and header rows left in the frame body.

        Emits compact canonical HTML matching ``archive_codec.py`` variant 0
        (single header row) or variant 2 (headerless) when the table has no
        spans or inline tags, enabling lossless ``.bibr`` table-HTML dedup,
        and preserves ``colspan``/``rowspan`` and inline ``<sup>``/``<sub>``/
        ``<i>``/``<b>`` for richer tables.
        """
        if budget is None:
            budget = TableBudget()
        tables = [el for el in table_els if el is not None]
        # A <table>/<tgroup> nested in another is read with it: reading it again
        # repeated its rows once for each table around it.
        listed = set(tables)
        tables = [
            el
            for el in tables
            if not any(
                a in listed
                for a in itertools.chain(
                    el.iterancestors("{*}table"), el.iterancestors("{*}tgroup")
                )
            )
        ]
        if not tables:
            return None, "", None, 0

        def refuse(reason: str) -> None:
            budget.refused += 1
            logger.warning("JATS table %s; its contents are not read", reason)

        try:
            all_trs: list = []
            for table_el in tables:
                trs = [tr for tr in table_el.iter() if _ln(tr) == "tr"]
                # Some publishers draw horizontal rules as an otherwise empty
                # row containing one spanning cell with an <hr/>. These aren't
                # header or data rows. Preserve physical rows when a rowspan
                # depends on them, including blank cells in ordinary rows.
                span_end = 0
                for index, tr in enumerate(trs):
                    for cell in tr:
                        if raw_span := cell.get("rowspan"):
                            span = _span(raw_span, _MAX_ROWSPAN)
                            if span > 1:
                                span_end = max(span_end, index + span)
                    if (
                        index >= span_end
                        and len(tr) == 1
                        and _ln(tr[0]) in ("th", "td")
                        and len(tr[0]) == 1
                        and _ln(tr[0][0]) == "hr"
                        and not _text(tr)
                    ):
                        continue
                    all_trs.append(tr)
            cals_mode = False
            if not all_trs:
                # OASIS / CALS table model (<tgroup><thead/tbody><row><entry>),
                # used by Taylor & Francis, IEEE, and older Wiley/Elsevier XML.
                for table_el in tables:
                    all_trs.extend(
                        [
                            r
                            for r in table_el.iter()
                            if _ln(r) == "row"
                            and not any(_ln(a) == "entrytbl" for a in r.iterancestors())
                        ]
                    )
                cals_mode = bool(all_trs)
            if not all_trs:
                return None, "", None, 0

            owners: dict[object, _XmlElement | None] = {}
            for tr in all_trs:
                parent = tr.getparent()
                if parent is not None and _ln(parent) in ("table", "tgroup"):
                    owners[tr] = parent
                else:
                    owners[tr] = parent.getparent() if parent is not None else tr

            colspec_maps: dict[object, dict[str, int]] = {}
            spanspec_maps: dict[object, dict[str, tuple[str, str]]] = {}
            if cals_mode:
                for owner in set(owners.values()):
                    if owner is None:
                        continue
                    cmap: dict[str, int] = {}
                    smap: dict[str, tuple[str, str]] = {}
                    seq = 0
                    for child in owner:
                        cln = _ln(child)
                        if cln == "colspec":
                            seq += 1
                            cname = (_attr(child, "colname") or "").strip()
                            raw_num = (_attr(child, "colnum") or "").strip()
                            cnum = int(raw_num) if raw_num.isdigit() and int(raw_num) > 0 else seq
                            seq = cnum
                            if cname:
                                cmap[cname] = cnum
                        elif cln == "spanspec":
                            sname = (_attr(child, "spanname") or "").strip()
                            nst = (_attr(child, "namest") or "").strip()
                            nend = (_attr(child, "nameend") or "").strip()
                            if sname and nst:
                                smap[sname] = (nst, nend)
                    colspec_maps[owner] = cmap
                    spanspec_maps[owner] = smap

            cell_tags = ("entry", "entrytbl") if cals_mode else ("td", "th")
            row_cells = [[c for c in tr if _ln(c) in cell_tags] for tr in all_trs]
            max_width = max_table_width(
                len(all_trs), sum(map(len, row_cells)), max(map(len, row_cells), default=0)
            )
            if cals_mode and colspec_maps:
                max_colspec = max(
                    (max(cmap.values(), default=0) for cmap in colspec_maps.values()),
                    default=0,
                )
                if max_colspec > max_width:
                    max_width = min(max_colspec, _MAX_COLSPAN)
            spans: dict[object, TableSpans] = defaultdict(lambda: TableSpans(max_width))
            cut_tags = ("table", "tgroup", "row") if cals_mode else ("table", "tr")

            def _cals_spans(cell, owner) -> tuple[int, int, int | None]:
                raw_more = (_attr(cell, "morerows") or "").strip()
                rowspan = _span(str(int(raw_more) + 1), _MAX_ROWSPAN) if raw_more.isdigit() else 1
                spanname = (_attr(cell, "spanname") or "").strip()
                namest = (_attr(cell, "namest") or "").strip()
                nameend = (_attr(cell, "nameend") or "").strip()
                if spanname and not namest:
                    resolved = spanspec_maps.get(owner, {}).get(spanname)
                    if resolved is not None:
                        namest, nameend = resolved
                colname = (_attr(cell, "colname") or "").strip()
                cmap = colspec_maps.get(owner, {})
                colspan = 1
                start_col: int | None = None
                if namest:
                    s_col = cmap.get(namest)
                    if s_col is not None and s_col >= 1:
                        start_col = s_col - 1
                        e_col = cmap.get(nameend) if nameend else None
                        if e_col is not None and e_col >= s_col:
                            colspan = _span(str(e_col - s_col + 1), _MAX_COLSPAN)
                elif colname:
                    c_col = cmap.get(colname)
                    if c_col is not None and c_col >= 1:
                        start_col = c_col - 1
                return rowspan, colspan, start_col

            has_rich_markup = False
            row_rich_cells: dict[object, list[tuple[str, int, int]]] = {}

            def cells(tr, row_els) -> list[str] | None:
                nonlocal has_rich_markup
                owner = owners[tr]
                rich_row: list[tuple[str, int, int]] = []

                def read_cell(c) -> tuple[str, int, int, int | None]:
                    nonlocal has_rich_markup
                    link_cb = (
                        (lambda url, lt, _off: cell_links_out.append((url, lt)))
                        if cell_links_out is not None
                        else None
                    )
                    text = collapse_ws(_Walker(None, on_link=link_cb, cut=cut_tags).run(c)).strip()
                    if cals_mode:
                        rowspan, colspan, start_col = _cals_spans(c, owner)
                    else:
                        rowspan = _span(c.get("rowspan"), _MAX_ROWSPAN)
                        colspan = _span(c.get("colspan"), _MAX_COLSPAN)
                        start_col = None
                    if rowspan > 1 or colspan > 1:
                        has_rich_markup = True
                    cell_html, cell_inline = cls._cell_inline_html(c, cut_tags, text)
                    if cell_inline:
                        has_rich_markup = True
                    rich_row.append((cell_html, rowspan, colspan))
                    return text, rowspan, colspan, start_col

                expanded = spans[owner].expand_row(row_els, read_cell)
                row_rich_cells[tr] = rich_row
                return expanded

            row_tag = "row" if cals_mode else "tr"
            thead = _first_desc(tables[0], "thead")
            first_owner = owners.get(all_trs[0])
            header_trs: list = []
            has_explicit_header = False
            if thead is not None:
                header_trs = [
                    tr
                    for tr in thead.iter()
                    if _ln(tr) == row_tag and owners.get(tr) is first_owner
                ]
                has_explicit_header = bool(header_trs)
            if not header_trs and not cals_mode:
                # Detect leading <th>-only header rows when <thead> is omitted.
                leading_th: list = []
                for tr, r_cells in zip(all_trs, row_cells, strict=True):
                    if owners.get(tr) is not first_owner:
                        break
                    if r_cells and all(_ln(c) == "th" for c in r_cells):
                        leading_th.append(tr)
                    else:
                        break
                if leading_th and len(leading_th) <= 4 and len(leading_th) < len(all_trs):
                    header_trs = leading_th
                    has_explicit_header = True
            if not header_trs:
                header_trs = [all_trs[0]]
            # Guard against pathological XMLs placing the entire table inside <thead>.
            if len(header_trs) > 6 or (len(header_trs) == len(all_trs) and len(header_trs) > 4):
                header_trs = [header_trs[0]]

            size = budget.size()
            grid: dict = {}
            for tr, row_els in zip(all_trs, row_cells, strict=True):
                row = cells(tr, row_els)
                if row is None:
                    refuse("pads its rows far past its cells")
                    return None, "", None, 0
                if not size.add(row):
                    refuse("text passes the table size limits")
                    return None, "", None, 0
                grid[tr] = row

            header_tr_set = set(header_trs)
            raw_headers = [grid[tr] for tr in header_trs]
            first_owner = owners.get(header_trs[0])
            body_trs: list = []
            if len(raw_headers) == 1:
                header = raw_headers[0]
                # Only drop repeated header rows on continuation tables (different
                # owner), never deleting a genuine body row inside the same table.
                data: list[list[str]] = []
                for tr, row in grid.items():
                    if tr in header_tr_set:
                        continue
                    if owners.get(tr) is not first_owner and header and row == header:
                        continue
                    data.append(row)
                    body_trs.append(tr)
                header_rows_list = [header]
            else:
                non_empty_headers = [r for r in raw_headers if any(r)] or [raw_headers[0]]
                header_row_tuples = {tuple(r) for r in non_empty_headers}
                data = []
                for tr, row in grid.items():
                    if tr in header_tr_set:
                        continue
                    if owners.get(tr) is not first_owner and tuple(row) in header_row_tuples:
                        continue
                    data.append(row)
                    body_trs.append(tr)
                header_rows_list = raw_headers if thead is None else non_empty_headers

            width = max(
                [*[len(h) for h in header_rows_list], *[len(r) for r in data]],
                default=0,
            )
            if width == 0:
                return None, "", None, 0
            rows = len(data) + len(header_rows_list)
            total_cells = sum(map(len, header_rows_list)) + sum(map(len, data))
            if width > max_table_width(rows, total_cells, width):
                refuse("pads its rows far past its cells")
                return None, "", None, 0
            if not budget.charge(size, rows * width):
                refuse("cells pass the document's table cell limit")
                return None, "", None, 0
            padded_headers = [h + [""] * (width - len(h)) for h in header_rows_list]
            data = [r + [""] * (width - len(r)) for r in data]
            # With no <thead>, the public frame has always used just the first
            # row as columns. Keep the remaining <th> rows in the frame while
            # exporting the complete, flattened header and the full HTML.
            header_rows_in_data = 0
            if thead is None or len(padded_headers) == 1:
                header_rows_in_data = len(padded_headers) - 1
                df = pd.DataFrame([*padded_headers[1:], *data], columns=padded_headers[0])
            else:
                df = pd.DataFrame(data, columns=pd.MultiIndex.from_arrays(padded_headers))

            # Build table HTML: compact canonical variant 0/2 for simple single-header
            # or headerless tables (exact-match dedup in .bibr), rich HTML with
            # spans & inline tags otherwise.
            if not has_rich_markup and len(padded_headers) == 1 and len(tables) == 1:
                from bibr.export.archive_codec import render_canonical_table_html

                contents_rows = [padded_headers[0], *data]
                variant = 0 if has_explicit_header else 2
                tbl_html = render_canonical_table_html(contents_rows, variant)
                hrows = 1 if has_explicit_header else 0
            else:

                def _render_rich_tr(tr_el, tag: str) -> str:
                    cells_html = []
                    for c_html, rspan, cspan in row_rich_cells.get(tr_el, ()):
                        attrs = ""
                        if cspan > 1:
                            attrs += f' colspan="{cspan}"'
                        if rspan > 1:
                            attrs += f' rowspan="{rspan}"'
                        cells_html.append(f"<{tag}{attrs}>{c_html}</{tag}>")
                    return "<tr>" + "".join(cells_html) + "</tr>"

                if has_explicit_header:
                    head_html = "".join(_render_rich_tr(tr, "th") for tr in header_trs)
                    body_html = "".join(_render_rich_tr(tr, "td") for tr in body_trs)
                    tbl_html = (
                        f"<table><thead>{head_html}</thead><tbody>{body_html}</tbody></table>"
                    )
                    hrows = len(header_trs)
                else:
                    body_html = "".join(
                        _render_rich_tr(tr, "td") for tr in (*header_trs, *body_trs)
                    )
                    tbl_html = f"<table><tbody>{body_html}</tbody></table>"
                    hrows = 0

            return df, tbl_html, hrows, header_rows_in_data
        except Exception:  # noqa: BLE001 — any malformed table degrades to skip
            return None, "", None, 0

    def _resolve_fig_image_b64(self, fig) -> str | None:
        """Resolve a ``<fig>``'s ``<graphic>`` href against bundle or local-folder raster assets."""
        if not self._assets and self._local_asset_dir is None:
            return None
        remaining = MAX_AGGREGATE_IMAGE_BYTES - self._figure_asset_bytes_used
        if remaining <= 0:
            return None
        hrefs: list[str] = []
        for desc in fig.iter():
            if isinstance(getattr(desc, "tag", None), str) and _ln(desc) == "graphic":
                href = (_attr(desc, "href") or "").strip()
                if href:
                    hrefs.append(href)
        for href in hrefs:
            raw: bytes | None = None
            if self._assets:
                raw = resolve_asset_from_map(self._assets, href)
            if raw is None and self._local_asset_dir is not None:
                raw = load_local_graphic_asset(
                    self._local_asset_dir, href, remaining_budget=remaining
                )
            if raw is not None and len(raw) <= remaining:
                self._figure_asset_bytes_used += len(raw)
                return base64.b64encode(raw).decode("ascii")
        return None

    def _handle_fig(self, fig, section_id: int, in_paragraph: bool = False) -> None:
        caption = self._caption_text(fig)
        self._remember_caption_style(fig, caption)
        image_b64 = self._resolve_fig_image_b64(fig)
        record = PaperFigure(
            figure_id=self._figure_counter,
            section_id=section_id,
            image_b64=image_b64,
            caption=caption or None,
            page_number=None,
            parts=[
                PaperFigurePart(
                    page_number=None,
                    bbox=None,
                    image_b64=image_b64,
                )
            ],
            label=self._float_label(fig, caption, "figure"),
            _in_paragraph=in_paragraph,
        )
        self.figures.append(record)
        if cap_links := self._caption_links(fig):
            self._fig_caption_links[record.figure_id] = cap_links
        if cap_xrefs := self._caption_xrefs(fig):
            self._fig_caption_xrefs[record.figure_id] = cap_xrefs
        if fig_id := (_attr(fig, "id") or "").strip():
            self._fig_id_to_internal.setdefault(fig_id, record.figure_id)
        self._figure_counter += 1

    @staticmethod
    def _caption_text(el) -> str:
        """Label + caption text for a fig/table-wrap."""
        label = _text(_first_child(el, "label"))
        caption_el = _first_child(el, "caption")
        caption = _text(caption_el) if caption_el is not None else ""
        return " ".join(x for x in (label, caption) if x)

    @staticmethod
    def _caption_links(el) -> list[tuple[str, str, int]]:
        """Capture inline ``<ext-link>``/``<uri>`` inside a float's ``<caption>`` with caption-local offsets."""
        caption_el = _first_child(el, "caption")
        if caption_el is None:
            return []
        label = _text(_first_child(el, "label"))
        captured: list[tuple[str, str, int]] = []
        caption = collapse_ws(
            _Walker(
                None,
                on_link=lambda u, lt, off: captured.append((u, lt, off)),
            ).run(caption_el)
        ).strip()
        if not caption or not captured:
            return []
        shift = len(label) + 1 if label else 0
        return [(u, lt, off + shift) for u, lt, off in captured]

    @staticmethod
    def _caption_xrefs(el) -> list[tuple[str, tuple[str, ...], str, int]]:
        """Capture inline ``<xref>`` elements inside a float's ``<caption>`` with caption-local offsets."""
        caption_el = _first_child(el, "caption")
        if caption_el is None:
            return []
        label = _text(_first_child(el, "label"))
        captured: list[tuple[str, tuple[str, ...], str, int]] = []
        caption = collapse_ws(
            _Walker(
                None,
                on_xref=lambda rt, rids, txt, off: captured.append((rt, rids, txt, off)),
            ).run(caption_el)
        ).strip()
        if not caption or not captured:
            return []
        shift = len(label) + 1 if label else 0
        return [(rt, rids, txt, off + shift) for rt, rids, txt, off in captured]

    def _remember_caption_style(self, el, caption: str) -> None:
        """Keep the styled source of a fig/table-wrap's caption, by its text."""
        if not caption:
            return
        label_el = _first_child(el, "label")
        caption_el = _first_child(el, "caption")
        parts = [
            (_text(part), styled_from_xml(part, separate={"p", "title"}))
            for part in (label_el, caption_el)
            if part is not None and _text(part)
        ]
        if styled := join_styled(parts):
            self._caption_styles[caption] = styled

    @staticmethod
    def _float_label(el, caption: str, kind: FloatKind) -> str | None:
        """The printed label of a fig/table-wrap: its ``<label>`` without the
        word ("Table 2" → "2", a bare "S1" stays "S1"), else the label a
        caption opens with when there is no ``<label>``."""
        label_el = _first_child(el, "label")
        if label_el is not None:
            return label_element_label(_text(label_el), kind)
        return caption_label(caption, kind)

    # ------------------------------------------------------------------
    # Back matter → acknowledgments / footnotes / references
    # ------------------------------------------------------------------

    def _parse_back(self, back) -> None:
        # Also pick up <funding-group> placed in <back> or <ack> (common in
        # Springer, Nature, and BMJ JATS deposits).
        back_funding, back_funding_stmt = self._parse_funding(back)
        if back_funding:
            seen_funders = {
                (f.funder.strip().casefold(), tuple(f.award_ids)) for f in self._metadata.funding
            }
            for fe in back_funding:
                key = (fe.funder.strip().casefold(), tuple(fe.award_ids))
                if key not in seen_funders:
                    seen_funders.add(key)
                    self._metadata.funding.append(fe)
        if back_funding_stmt and not self._metadata.funding_statement:
            self._metadata.funding_statement = back_funding_stmt

        ref_lists = list(_iter_children(back, "ref-list"))
        ref_lists_handled = bool(ref_lists)
        for child in back:
            ln = _ln(child)
            if ln == "ack":
                self._handle_back_section(
                    child,
                    CanonicalSection.ACKNOWLEDGMENT,
                    header_fallback="Acknowledgments",
                )
            elif ln == "sec":
                sid = self._handle_sec(child, 1, 0)
                # Some producers nest the bibliography in a back <sec>;
                # reuse its section only when the ref-list is its substance
                # (or the sec is itself a references sec) — else a
                # 'Competing interests' sec with a nested list would retype.
                nested_lists = _topmost_ref_lists(child)
                if nested_lists:
                    if self._sec_is_reflist_wrapper(child):
                        for nested_list in nested_lists:
                            self._handle_ref_list(nested_list, section_id=sid)
                    else:
                        for nested_list in nested_lists:
                            self._handle_ref_list(nested_list)
                    ref_lists_handled = True
            elif ln == "ref-list":
                self._handle_ref_list(child)
            elif ln == "fn-group":
                self._collect_footnotes(child)
            elif ln == "notes":
                notes_type = _role_key(_attr(child, "notes-type"))
                self._handle_back_section(
                    child,
                    _NOTES_TYPE_MAP.get(notes_type, CanonicalSection.UNKNOWN),
                    header_fallback=_notes_header_fallback(_attr(child, "notes-type")),
                )
            elif ln in ("app-group", "app"):
                apps = [child] if ln == "app" else [app for app in child if _ln(app) == "app"]
                if apps:
                    for app in apps:
                        app_sid = self._handle_back_section(
                            app,
                            CanonicalSection.APPENDIX,
                            header_fallback=_attr(app, "id") or "Appendix",
                        )
                        for nested_list in _topmost_ref_lists(app):
                            self._handle_ref_list(nested_list, parent_section_id=app_sid, level=2)
                            ref_lists_handled = True
                else:
                    app_sid = self._handle_back_section(
                        child, CanonicalSection.APPENDIX, header_fallback="Appendix"
                    )
                    for nested_list in _topmost_ref_lists(child):
                        self._handle_ref_list(nested_list, parent_section_id=app_sid, level=2)
                        ref_lists_handled = True
            elif ln == "glossary":
                self._handle_back_section(
                    child, CanonicalSection.UNKNOWN, header_fallback="Glossary"
                )
            elif ln == "bio":
                self._handle_back_section(
                    child, CanonicalSection.UNKNOWN, header_fallback="Biography"
                )
            elif ln == "floats-group":
                self._process_container(child, section_id=0, depth=0)
            else:
                logger.debug("JATS: ignoring back-matter <%s>", ln)

        # A ref-list nested anywhere else in <back> (not a direct child, not
        # in a <sec>) is still the bibliography when nothing else was handled.
        if not ref_lists_handled:
            nested = _first_desc(back, "ref-list")
            if nested is not None:
                self._handle_ref_list(nested)

    def _handle_back_section(self, el, section_type: CanonicalSection, header_fallback: str) -> int:
        """Emit one back-matter section (notes/app/glossary/bio) from its <title>."""
        return self._handle_sec(
            el, 1, 0, section_type=section_type, header_fallback=header_fallback
        )

    @staticmethod
    def _sec_is_reflist_wrapper(sec) -> bool:
        """Whether a back <sec> holding a ref-list may be retyped REFERENCES.

        Only when the ref-list is the sec's substance (no other paragraph text)
        or the sec presents itself as the bibliography by type or title.
        """
        sec_type = (_attr(sec, "sec-type") or "").lower()
        if "ref" in sec_type or "bibliograph" in sec_type:
            return True
        header = _text(_first_child(sec, "title")).lower()
        if "reference" in header or "bibliograph" in header:
            return True
        for child in sec:
            ln = _ln(child)
            if ln in ("title", "label", "ref-list"):
                continue
            if _text(child).strip():
                return False
        return True

    def _retype_as_references(self, section_id: int, ref_list) -> None:
        """Mark an existing body section as the references section."""
        for section in self.sections:
            if section.section_id != section_id:
                continue
            section.section_type = CanonicalSection.REFERENCES
            section.classification_score = 1.0
            section.classification_source = "exact_alias"
            section.native_type_authoritative = True
            if not section.header:
                section.header = _heading_text(_first_child(ref_list, "title")) or "References"
            return

    def _recover_body_ref_list(self) -> None:
        """Ingest body bibliographies before the back matter, in document order."""
        if not self._body_ref_lists:
            return
        by_id = {s.section_id: s for s in self.sections}
        for ref_list, section_id in self._body_ref_lists:
            if ref_list in self._handled_ref_lists:
                continue
            parent_el = ref_list.getparent()
            if section_id and parent_el is not None and _ln(parent_el) == "sec":
                if self._sec_is_reflist_wrapper(parent_el):
                    self._handle_ref_list(ref_list, section_id=section_id)
                else:
                    parent_sec = by_id.get(section_id)
                    lvl = min((parent_sec.level if parent_sec else 1) + 1, 6)
                    self._handle_ref_list(ref_list, parent_section_id=section_id, level=lvl)
            else:
                self._handle_ref_list(ref_list, section_id=None)

    def _collect_refs(self, ref_list) -> list:
        """Direct ``<ref>`` children plus those of nested ``<ref-list>``s, in order."""
        return _collect_refs(ref_list)

    def _finalize_references(self) -> None:
        """Decide the structured-vs-strings invariant once, over every ref-list."""
        if self._ref_all_structured and self._ref_structured:
            self._native_references = self._ref_structured
            self._native_partial_references = None
        elif self._ref_rows:
            self._native_ref_strings = self._ref_rows
            self._native_partial_references = (
                dict(self._ref_structured_by_pos) if self._ref_structured_by_pos else None
            )

    def _handle_ref_list(
        self,
        ref_list,
        section_id: int | None = None,
        *,
        parent_section_id: int = 0,
        level: int = 1,
    ) -> None:
        if ref_list in self._handled_ref_lists:
            return
        self._handled_ref_lists.add(ref_list)
        if section_id is None:
            self._section_counter += 1
            ref_sid = self._section_counter
            header = _heading_text(_first_child(ref_list, "title")) or "References"
            self.sections.append(
                PaperSection(
                    section_id=ref_sid,
                    header=header,
                    level=min(level, 6),
                    parent_section_id=parent_section_id,
                    section_type=CanonicalSection.REFERENCES,
                    classification_score=1.0,
                    classification_source="exact_alias",
                    outline_level_authoritative=True,
                    native_type_authoritative=True,
                )
            )
        else:
            ref_sid = section_id
            self._retype_as_references(ref_sid, ref_list)

        # Refs accumulate across every ref-list with one continuous bib_id
        # counter (a later list extends the bibliography); nested groupings
        # contribute their refs and rows to the enclosing list's section.
        list_ids: dict[object, int] = {}
        for ref in self._collect_refs(ref_list):
            ref_id = (_attr(ref, "id") or "").strip()
            structured_els = _structured_citation_els(ref)
            label_el = _first_child(ref, "label")
            label_text = _text(label_el) if label_el is not None else ""
            if len(structured_els) > 1:
                # Multiple distinct structured citations inside one <ref>
                # (outside <citation-alternatives>): emit each work so none is lost.
                for idx_c, structured_el in enumerate(structured_els):
                    pos = self._ref_next_id
                    self._ref_next_id += 1
                    if ref_id:
                        self._ref_id_to_bib_id.setdefault(ref_id, pos)
                        self._ref_id_to_bib_ids.setdefault(ref_id, []).append(pos)
                    structured = self._build_reference(structured_el, pos)
                    row = _citation_text(structured_el) or _text(structured_el)
                    if idx_c == 0 and label_text:
                        row = f"{label_text} {row}".strip() if row else label_text
                    text = row or _text(ref)
                    self._ref_structured.append(structured)
                    self._ref_structured_by_pos[pos] = structured
                    index = self.assembler.append(
                        text, None, ref_sid, needs_segmentation=False, is_formula=False
                    )
                    list_id = list_ids.setdefault(ref.getparent(), pos)
                    self._ref_anchors[index] = NativeReferenceAnchor(
                        pos, list_id, label_text if idx_c == 0 else ""
                    )
                    self._ref_rows.append(text)
                continue

            pos = self._ref_next_id
            self._ref_next_id += 1
            if ref_id:
                self._ref_id_to_bib_id.setdefault(ref_id, pos)
                self._ref_id_to_bib_ids.setdefault(ref_id, []).append(pos)
            structured_el = structured_els[0] if structured_els else None
            ordered_text = _ref_ordered_text(ref)
            tagged_doi = _single_citation_doi(ref)
            if structured_el is not None:
                structured = self._build_reference(structured_el, pos)
                if tagged_doi and not structured.doi:
                    structured.doi = tagged_doi
                row = ordered_text or _citation_text(structured_el)
                if label_text:
                    row = f"{label_text} {row}".strip() if row else label_text
                text = row or _text(ref)
                self._ref_structured.append(structured)
                self._ref_structured_by_pos[pos] = structured
            else:
                # No structured citation element: plain-text reference.
                # The whole-ref fallback keeps the printed label, as before.
                text = ordered_text
                if label_text and text:
                    text = f"{label_text} {text}"
                if not text:
                    text = _text(ref)
                self._ref_all_structured = False
            # One atomic sentence per ref (needs_segmentation=False) so each ref
            # stays a single row in the REFERENCES section for RefLocator.
            index = self.assembler.append(
                text, None, ref_sid, needs_segmentation=False, is_formula=False
            )
            list_id = list_ids.setdefault(ref.getparent(), pos)
            self._ref_anchors[index] = NativeReferenceAnchor(
                pos, list_id, label_text, doi=tagged_doi if structured_el is None else None
            )
            self._ref_rows.append(text)

    @staticmethod
    def _parse_page_range(raw: str) -> tuple[str | None, str | None]:
        """Split a ``<page-range>`` string (e.g. ``'120-135'``) into ``(fpage, lpage)``."""
        text = raw.strip()
        if not text:
            return None, None
        m = re.match(r"^([A-Za-z]?\d+[A-Za-z]?)\s*[-–—‐‑]\s*([A-Za-z]?\d+[A-Za-z]?)\b", text)
        if m:
            return m.group(1), m.group(2)
        first = text.split(",", 1)[0].strip()
        return (first or None), None

    def _build_reference(self, ec, pos: int) -> PaperReference:
        authors = self._person_names(ec, "author")
        editors = self._person_names(ec, "editor")

        def _first_non_access(tag_name: str):
            return next(
                (
                    el
                    for el in ec.iter()
                    if _ln(el) == tag_name
                    and not any(_ln(a) == "date-in-citation" for a in el.iterancestors())
                ),
                None,
            )

        year_el = _first_non_access("year")
        year_text = _text(year_el)
        year: int | None = None
        year_suffix: str | None = None
        if year_text:
            m_year = re.search(r"(?<!\d)((?:1[5-9]|20)\d{2})\s*([a-zA-Z])(?![a-zA-Z])", year_text)
            if m_year:
                year = int(m_year.group(1))
                year_suffix = m_year.group(2).lower()
            else:
                digits = "".join(c for c in year_text if c.isdigit())
                if len(digits) >= 4:
                    try:
                        year = int(digits[:4])
                    except ValueError:
                        year = None

        date: str | None = None
        if year_el is not None:
            iso_year = (_attr(year_el, "iso-8601-date") or "").strip()
            if len(iso_year) > 4 and re.match(r"^\d{4}-\d{2}(?:-\d{2})?$", iso_year):
                date = iso_year
        if date is None:
            date_el = _first_non_access("date")
            if date_el is not None:
                iso_date_attr = (_attr(date_el, "iso-8601-date") or "").strip()
                if re.match(r"^\d{4}-\d{2}(?:-\d{2})?$", iso_date_attr):
                    date = iso_date_attr
                    if year is None:
                        year = int(iso_date_attr[:4])
        if date is None and year is not None:
            month_el = _first_non_access("month")
            day_el = _first_non_access("day")
            mm = _parse_month_num(_text(month_el)) if month_el is not None else None
            dd = _parse_day_num(_text(day_el)) if day_el is not None else None
            if mm is not None and dd is not None:
                date = f"{year:04d}-{mm:02d}-{dd:02d}"
            elif mm is not None:
                date = f"{year:04d}-{mm:02d}"

        title = (
            _text(_first_desc(ec, "article-title"))
            or _text(_first_desc(ec, "chapter-title"))
            or _text(_first_desc(ec, "data-title"))
            or _text(_first_desc(ec, "part-title"))
            or _text(_first_desc(ec, "trans-title"))
        )
        container = _text(_first_desc(ec, "source")) or _text(_first_desc(ec, "conf-name")) or None

        from bibr.utils.text import normalize_doi

        doi: str | None = None
        pmid: str | None = None
        arxiv: str | None = None
        for pid in ec.iter():
            if _ln(pid) != "pub-id":
                continue
            pid_type = (_attr(pid, "pub-id-type") or "").strip().lower()
            raw_val = _text(pid) or None
            if not raw_val:
                continue
            if pid_type == "doi" and doi is None:
                doi = normalize_doi(raw_val) or raw_val
            elif pid_type == "pmid" and pmid is None:
                pmid = raw_val
            elif arxiv is None and (
                pid_type == "arxiv" or re.match(r"^arxiv\s*:", raw_val, re.IGNORECASE)
            ):
                arxiv = raw_val

        eloc_text = _text(_first_desc(ec, "elocation-id"))
        if arxiv is None and eloc_text and re.match(r"^arxiv\s*:", eloc_text, re.IGNORECASE):
            arxiv = eloc_text

        url = None
        for ext in ec.iter():
            if _ln(ext) != "ext-link":
                continue
            ext_type = (_attr(ext, "ext-link-type") or "").strip().lower()
            raw_href = _attr(ext, "href") or _text(ext) or ""
            if ext_type == "doi" and doi is None and raw_href:
                doi = normalize_doi(raw_href) or raw_href.strip()
            if url is None and raw_href:
                url = _normalize_ext_href(ext, raw_href)
        if url is None:
            uri = _first_desc(ec, "uri")
            if uri is not None:
                raw_href = _attr(uri, "href") or _text(uri) or ""
                url = _normalize_ext_href(uri, raw_href)

        edition = _text(_first_desc(ec, "edition")) or None
        version = _text(_first_desc(ec, "version")) or None
        series = _text(_first_desc(ec, "series")) or None

        access_date: str | None = None
        date_in_cits = [el for el in ec.iter() if _ln(el) == "date-in-citation"]
        if date_in_cits:
            preferred = next(
                (
                    el
                    for el in date_in_cits
                    if any(
                        tok in (_attr(el, "content-type") or "").lower()
                        for tok in ("access", "cit", "retriev")
                    )
                ),
                date_in_cits[0],
            )
            access_date = (
                _text(preferred) or (_attr(preferred, "iso-8601-date") or "").strip() or None
            )

        note_parts = [
            txt
            for el in ec.iter()
            if _ln(el) in ("comment", "annotation")
            and (txt := _text(el))
            and _says_more_than_its_link(txt, doi, url)
        ]
        note = "; ".join(note_parts) or None

        in_press_haystack = " ".join(
            part
            for part in (
                year_text,
                note or "",
                access_date or "",
                _text(_first_desc(ec, "season")),
            )
            if part
        )
        is_in_press = bool(_JATS_IN_PRESS_RE.search(in_press_haystack))

        pub_type = _attr(ec, "publication-type")
        bib_type: str | None = None
        pub_key = ""
        if pub_type:
            pub_key = pub_type.lower().strip()
            bib_type = _JATS_PUB_TYPE.get(pub_key) or migrate_bib_type(pub_key)

        # In JATS, standalone works (books, theses, reports, datasets, software,
        # standards) place their title in <source> with no <article-title>.
        # Promote <source> -> title ONLY for unambiguous standalone types
        # (never for web/webpage/other where <source> is a site/container name).
        _STANDALONE_PUB_TYPES = frozenset(
            {"book", "thesis", "dissertation", "report", "software", "data", "database", "standard"}
        )
        if not title and container and pub_key in _STANDALONE_PUB_TYPES:
            title = container
            container = None

        first_page = _text(_first_desc(ec, "fpage")) or eloc_text or None
        last_page = _text(_first_desc(ec, "lpage")) or None
        if not first_page and (pr_el := _first_desc(ec, "page-range")) is not None:
            pr_first, pr_last = self._parse_page_range(_text(pr_el))
            first_page = pr_first
            if not last_page:
                last_page = pr_last

        return PaperReference(
            bib_id=pos,
            title=title or "",
            first_page=first_page,
            volume=_text(_first_desc(ec, "volume")) or None,
            authors=authors or None,
            year=year,
            year_suffix=year_suffix,
            container=container,
            doi=doi,
            bib_type=bib_type,
            last_page=last_page,
            issue=_text(_first_desc(ec, "issue")) or None,
            editors=editors or None,
            publisher=_text(_first_desc(ec, "publisher-name")) or None,
            url=url,
            date=date,
            edition=edition,
            version=version,
            is_in_press=is_in_press,
            arxiv=arxiv,
            pmid=pmid,
            series=series,
            access_date=access_date,
            note=note,
        )

    @staticmethod
    def _person_names(ec, group_type: str) -> str:
        """Join all matching person-groups' names as 'Family, G.; Family, G.'."""
        accepted_types = {"author", "allauthors"} if group_type == "author" else {group_type}
        targets = []
        for group in ec.iter():
            if _ln(group) != "person-group":
                continue
            gtype = (_attr(group, "person-group-type") or "author").strip().lower()
            if gtype in accepted_types:
                targets.append(group)
        # Authors may appear without an explicit person-group wrapper — but
        # only fall back to the whole citation when NO person-group exists at
        # all, else an editor group's names would be swept up as authors.
        if not targets and group_type == "author":
            has_any_group = any(_ln(el) == "person-group" for el in ec.iter())
            if not has_any_group:
                targets = [ec]
        if not targets:
            return ""

        names: list[str] = []
        for target in targets:
            for name in target.iter():
                ln = _ln(name)
                if ln == "name":
                    surname = _text(_first_child(name, "surname"))
                    given = _text(_first_child(name, "given-names"))
                    suffix = _text(_first_child(name, "suffix"))
                    if surname:
                        full = f"{surname}, {given}" if given else surname
                        if suffix:
                            full = f"{full} {suffix}"
                        names.append(full)
                elif ln == "string-name":
                    surname = _text(_first_child(name, "surname"))
                    given = _text(_first_child(name, "given-names"))
                    suffix = _text(_first_child(name, "suffix"))
                    if surname:
                        full = f"{surname}, {given}" if given else surname
                        if suffix:
                            full = f"{full} {suffix}"
                        names.append(full)
                    else:
                        value = _text(name)
                        if value:
                            names.append(value)
                elif ln == "collab":
                    value = _text(name)
                    if value:
                        names.append(value)
        return "; ".join(names)
