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

import bisect
import itertools
import logging
import re

import pandas as pd

from bibr.input.inline_styles import styled_from_xml
from bibr.input.mathml_whitespace import FlatText, mspace_separates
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
from bibr.structure.assembler import DocumentAssembler
from bibr.structure.float_labels import FloatKind, caption_label, label_element_label
from bibr.structure.html_table import (
    _MAX_COLSPAN,
    _MAX_ROWSPAN,
    TableBudget,
    _span,
    max_table_width,
)
from bibr.structure.xref_utils import detect_xrefs
from bibr.utils.inline_markup import join_styled
from bibr.utils.inline_markup import parse as parse_inline
from bibr.utils.inline_markup import render as render_inline
from bibr.utils.text import (
    CollapsedLength,
    clean_extracted_url,
    collapse_ws,
    find_text_links,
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
    "review": "referee_report",
    "reply": "author_response",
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
}
_IGNORED_XREF_REF_TYPES: frozenset[str] = frozenset({"aff", "corresp", "author-notes", "contrib"})
_FLOAT_OVERLAP_TYPES: frozenset[str] = frozenset({"figure", "table", "supplementary"})
_XREF_NUM_RE = re.compile(r"\d+")


def _xref_printed_number(text: str) -> int:
    match = _XREF_NUM_RE.search(text)
    return int(match.group()) if match else 0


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


def _leading_text(el) -> str | None:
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


# Subtrees that never belong to the enclosing <contrib>: a consortium
# <collab> nests member <contrib>s whose names, emails and affiliations must
# not stand in for the group's own.
_CONTRIB_PRUNE = frozenset({"collab", "contrib-group"})


def _iter_contrib_descs(contrib, names: set[str]):
    """Yield descendants of *contrib* named in *names*, pruning collab groups."""
    for child in contrib:
        if not isinstance(getattr(child, "tag", None), str):
            continue
        ln = _ln(child)
        if not ln:
            continue
        if ln in _CONTRIB_PRUNE:
            continue
        if ln in names:
            yield child
        yield from _iter_contrib_descs(child, names)


def _first_contrib_desc(contrib, name: str):
    """First pruned-descendant with local name *name*, or ``None``."""
    return next(_iter_contrib_descs(contrib, {name}), None)


def _attr(el, name: str) -> str | None:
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


def _notes_header_fallback(notes_type: str | None) -> str:
    if not notes_type:
        return "Notes"
    key = notes_type.lower()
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


def _sentence_starts(candidates, entry_text: str) -> list[int]:
    """Where each candidate sentence starts in *entry_text*, in order.

    Sentence spans are recovered with the same progressive ``find`` the
    assembler uses at emission, so externally-segmented sentences map back
    onto the entry they were split from.
    """
    starts = []
    cursor = 0
    for sent in candidates:
        found = entry_text.find(sent.text, cursor)
        start = found if found >= 0 else cursor
        starts.append(start)
        cursor = start + len(sent.text)
    return starts


def _sentence_at_offset(candidates, entry_text: str, offset: int, starts: list[int] | None = None):
    """Return the candidate sentence covering *offset* in *entry_text*.

    *starts* is :func:`_sentence_starts` of the candidates, which a caller
    resolving many anchors in one entry computes once.
    """
    if not candidates:
        return None
    if starts is None:
        starts = _sentence_starts(candidates, entry_text)
    return candidates[max(bisect.bisect_right(starts, offset) - 1, 0)]


def _resolve_link_sentence(
    candidates,
    url: str,
    link_text: str,
    fallback_id: int | None,
    entry_text: str = "",
    anchor_offset: int | None = None,
    starts: list[int] | None = None,
):
    """Pick the sentence of one deferred entry that holds an anchor.

    Anchors are recorded per paragraph entry but emitted per sentence, so a
    pending link must resolve to the sentence holding its display text (or,
    failing that, its href) — not blindly to the entry's last sentence, which
    duplicates URL-as-text links and misattributes named ones. The anchor's
    character offset picks its sentence directly; the text search below is
    the fallback for links recorded without one. A plain substring search
    would land a short anchor on the wrong sentence ('here' inside 'There'),
    so an offset pick stands only when it carries the anchor's evidence.
    *starts* is passed on to :func:`_sentence_at_offset`.
    """
    if anchor_offset is not None and entry_text:
        picked = _sentence_at_offset(candidates, entry_text, anchor_offset, starts)
        if picked is not None:
            needle = (link_text or "").strip()
            if not needle or needle in picked.text or url in picked.text:
                return picked
    if link_text:
        needle = link_text.strip()
        if needle:
            for sent in candidates:
                if needle in sent.text:
                    return sent
    for sent in candidates:
        if url in sent.text:
            return sent
    if fallback_id is not None:
        for sent in candidates:
            if sent.text_id == fallback_id:
                return sent
    return candidates[-1] if candidates else None


# The most unsettled MathML pieces, and characters, an anchor's offset joins
# again (_Walker._pre_link).
_MAX_OPEN_PIECES = 64
_MAX_OPEN_CHARS = 1024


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
        self, exclude, on_block=None, on_link=None, on_xref=None, boundaries=None, cut=()
    ) -> None:
        self.reset()
        self.serials = itertools.count()
        self.exclude = exclude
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
            elif self.exclude is None or child_ln not in self.exclude:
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
            if child.tail:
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


def _unwrap_article_root(root):
    """Return the ``<article>`` element for a parsed JATS document.

    An NCBI E-utilities efetch (db=pmc) response wraps its single article in
    a ``<pmc-articleset>`` element; unwrap that single child so programmatic
    PMC downloads parse. Multi-article sets and any other root raise
    ``ValueError`` with a specific message.
    """
    if _ln(root) == "article":
        return root
    if _ln(root) == "pmc-articleset":
        articles = [
            child
            for child in root
            if isinstance(getattr(child, "tag", None), str) and _ln(child) == "article"
        ]
        if len(articles) == 1:
            return articles[0]
        raise ValueError(
            f"PMC articleset contains {len(articles)} <article> documents; "
            "only single-article JATS <article> documents are supported"
        )
    raise ValueError(f"Expected <article> root, got <{_ln(root)}>")


class JatsParser:
    """Parses JATS-XML bytes directly into a :class:`PaperContents`.

    Sentence segmentation is deferred — call :meth:`apply_segmentation` after
    :meth:`parse` with externally-produced segments, identical to the PDF and
    DOCX parsers.
    """

    def __init__(self, xml_bytes: bytes, *, parsed_root: object | None = None) -> None:
        self.xml_bytes = xml_bytes
        self._parsed_root = parsed_root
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
        self._corresp_email_map: dict[str, str] = {}
        self.supplements: list[PaperSupplement] = []
        self._supplement_deferred: list[tuple[PaperSupplement, int]] = []
        self.subjects: list[PaperSubject] = []
        self._subject_seen: set[tuple[str, str, str | None]] = set()
        self.contributors: list[PaperContributor] = []
        self._contributor_key_to_id: dict[tuple, int] = {}
        self.reviews: list[PaperReview] = []
        self.review_texts: list[PaperReviewText] = []
        self._body_ref_lists: list[tuple[object, int]] = []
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
        # Inline <xref>s captured inside figure/table captions and footnotes,
        # materialized onto their caption/footnote sentences in create_content_sections.
        self._fig_caption_xrefs: dict[int, list[tuple[str, tuple[str, ...], str, int]]] = {}
        self._table_caption_xrefs: dict[int, list[tuple[str, tuple[str, ...], str, int]]] = {}
        self._fn_body_xrefs: dict[int, list[tuple[str, tuple[str, ...], str, int]]] = {}
        # XML @id → internal bibr object ids, populated during parse() so
        # inline <xref rid="..."> links resolve deterministically.
        self._ref_id_to_bib_id: dict[str, int] = {}
        self._table_id_to_internal: dict[str, int] = {}
        self._fig_id_to_internal: dict[str, int] = {}
        self._fn_id_to_index: dict[str, int] = {}
        self._sec_id_to_internal: dict[str, int] = {}
        self._supp_xml_ids: set[str] = set()
        self._formula_xml_ids: set[str] = set()
        # Reference accumulation across every <ref-list> (fix: a later list
        # must extend the bibliography, not replace it). Rows and structured
        # refs collect here with one continuous bib_id counter; the
        # structured-vs-strings invariant is decided once, over the union, in
        # _finalize_references after the whole back matter is walked.
        self._ref_rows: list[str] = []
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
            root = _unwrap_article_root(root)
        except ValueError as exc:
            from bibr.exceptions import ProcessingError

            raise ProcessingError(str(exc)) from exc

        front = _first_child(root, "front")
        body = _first_child(root, "body")
        back = _first_child(root, "back")

        if front is not None:
            self._metadata = self._parse_front(front)
            self._metadata.language = (
                root.get("{http://www.w3.org/XML/1998/namespace}lang") or root.get("lang") or None
            )
        article_type = (_attr(root, "article-type") or "").strip() or None
        if article_type:
            self._metadata.article_type = article_type
        if body is not None:
            self._process_container(body, section_id=0, depth=0)
        if front is not None:
            self._parse_front_notes(front)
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
        self._recover_body_ref_list()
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
        )

    def _make_sentence(self, entry, text: str, text_id: int, paragraph_id: int) -> PaperSentence:
        """Build a sentence — no provenance/region_meta side-channels, never OCR text
        (like DOCX)."""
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
        """Populate sentences from externally-segmented results (mirrors DOCX)."""
        start_paragraph = self._paragraph_counter
        self.sentences, self._sentence_counter, self._paragraph_counter = self.assembler.emit(
            all_segments,
            sentence_factory=self._make_sentence,
            sentence_counter=self._sentence_counter,
            paragraph_counter=self._paragraph_counter,
        )

        by_paragraph: dict[int, list] = {}
        for sent in self.sentences:
            by_paragraph.setdefault(sent.paragraph_id, []).append(sent)
        covered: set[tuple[str, int]] = set()
        # Sentence starts per entry, found once for all of the entry's anchors.
        entry_starts: dict[int, list[int]] = {}
        for url, link_text, section_id, deferred_index, anchor_offset in self._pending_url_links:
            if deferred_index >= len(self.assembler.last_text_id):
                continue
            fallback_id = self.assembler.last_text_id[deferred_index]
            if fallback_id is None:
                continue
            entry_para = start_paragraph + deferred_index + 1
            candidates = by_paragraph.get(entry_para, [])
            if not candidates:
                continue
            entry_text = ""
            if 0 <= deferred_index < len(self.assembler.entries):
                entry_text = self.assembler.entries[deferred_index].text
            starts = entry_starts.get(deferred_index)
            if starts is None:
                starts = entry_starts[deferred_index] = _sentence_starts(candidates, entry_text)
            sentence = _resolve_link_sentence(
                candidates, url, link_text, fallback_id, entry_text, anchor_offset, starts
            )
            if sentence is None:
                continue
            text_id = sentence.text_id
            paragraph_id = sentence.paragraph_id
            self.links.append(
                PaperURLLink(
                    url=url,
                    section_id=section_id,
                    paragraph_id=paragraph_id,
                    text_id=text_id,
                    link_text=link_text or None,
                )
            )
            covered.add((url, text_id))

        for sent in self.sentences:
            self._detect_urls(sent, covered)

        for supp, deferred_index in self._supplement_deferred:
            entry_para = start_paragraph + deferred_index + 1
            candidates = by_paragraph.get(entry_para, [])
            if candidates:
                supp.text_id = candidates[0].text_id

        contents.sentences = self.sentences
        contents.links = self.links
        contents.sections_text = DocumentAssembler.build_sections_text(self.sentences)
        native_non_bib, native_bib = self._resolve_native_xrefs(
            start_paragraph, by_paragraph, entry_starts
        )
        contents.native_bib_xrefs = native_bib
        detected = detect_xrefs(self.sentences, self.tables, self.figures)
        contents.xrefs = self._merge_non_bib_xrefs(native_non_bib, detected)

    def _infer_xref_type(self, ref_type: str, rid: str) -> str | None:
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
        if rid in self._supp_xml_ids:
            return "supplementary"
        if rid in self._formula_xml_ids:
            return "equation"
        if rid in self._sec_id_to_internal:
            return "section"
        return None

    def _resolve_native_xrefs(
        self,
        start_paragraph: int,
        by_paragraph: dict[int, list[PaperSentence]],
        entry_starts: dict[int, list[int]],
    ) -> tuple[list[PaperXref], list[PaperXref]]:
        """Resolve captured inline ``<xref>`` elements against parsed XML ``@id`` maps."""
        non_bib: list[PaperXref] = []
        bib: list[PaperXref] = []
        seen_bib: set[tuple[int, int]] = set()
        self._resolved_fn_xrefs.clear()

        for ref_type, rids, xref_text, deferred_index, anchor_offset in self._pending_xrefs:
            if ref_type in _IGNORED_XREF_REF_TYPES:
                continue
            entry_para = start_paragraph + deferred_index + 1
            candidates = by_paragraph.get(entry_para, [])
            if not candidates:
                continue
            entry_text = (
                self.assembler.entries[deferred_index].text
                if 0 <= deferred_index < len(self.assembler.entries)
                else ""
            )
            starts = entry_starts.get(deferred_index)
            if starts is None:
                starts = entry_starts[deferred_index] = _sentence_starts(candidates, entry_text)
            sentence, sent_idx = _resolve_xref_sentence(
                candidates, xref_text, entry_text, anchor_offset, starts
            )
            if sentence is None:
                continue
            local_offset = anchor_offset - starts[sent_idx]
            self._emit_native_xrefs_for_sentence(
                sentence,
                [(ref_type, rids, xref_text, local_offset)],
                non_bib,
                bib,
                seen_bib,
            )
        return non_bib, bib

    @staticmethod
    def _merge_non_bib_xrefs(native: list[PaperXref], detected: list[PaperXref]) -> list[PaperXref]:
        """Keep authoritative native XML xrefs and append non-overlapping regex xrefs."""
        if not native:
            return detected
        spans_by_sentence: dict[int, list[tuple[int, int, str]]] = {}
        for xref in native:
            if xref.start is not None and xref.end is not None and xref.start < xref.end:
                spans_by_sentence.setdefault(xref.text_id, []).append(
                    (xref.start, xref.end, xref.xref_type)
                )
        merged = list(native)
        for xref in detected:
            existing = spans_by_sentence.get(xref.text_id)
            if existing and xref.start is not None and xref.end is not None:
                overlaps = any(
                    ns < xref.end
                    and xref.start < ne
                    and (
                        ntype == xref.xref_type
                        or (
                            ntype in _FLOAT_OVERLAP_TYPES and xref.xref_type in _FLOAT_OVERLAP_TYPES
                        )
                    )
                    for ns, ne, ntype in existing
                )
                if overlaps:
                    continue
            merged.append(xref)
        return merged

    def _emit_native_xrefs_for_sentence(
        self,
        sentence: PaperSentence,
        captured: list[tuple[str, tuple[str, ...], str, int]],
        non_bib: list[PaperXref],
        bib: list[PaperXref],
        seen_bib: set[tuple[int, int]],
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
                if mapped_type == "bib":
                    bib_id = self._ref_id_to_bib_id.get(rid)
                    if bib_id is not None and (sentence.text_id, bib_id) not in seen_bib:
                        seen_bib.add((sentence.text_id, bib_id))
                        bib.append(
                            PaperXref(
                                xref_id=bib_id,
                                xref_type="bib",
                                contents=xref_text,
                                text_id=sentence.text_id,
                                tier="native",
                                start=start,
                                end=end,
                            )
                        )
                elif mapped_type == "figure":
                    fig_id = self._fig_id_to_internal.get(rid)
                    if fig_id is not None:
                        non_bib.append(
                            PaperXref(
                                xref_id=fig_id,
                                xref_type="figure",
                                contents=xref_text,
                                text_id=sentence.text_id,
                                tier="native",
                                start=start,
                                end=end,
                            )
                        )
                    elif rid in self._supp_xml_ids:
                        non_bib.append(
                            PaperXref(
                                xref_id=_xref_printed_number(xref_text),
                                xref_type="supplementary",
                                contents=xref_text,
                                text_id=sentence.text_id,
                                tier="native",
                                start=start,
                                end=end,
                            )
                        )
                elif mapped_type == "table":
                    tbl_id = self._table_id_to_internal.get(rid)
                    if tbl_id is not None:
                        non_bib.append(
                            PaperXref(
                                xref_id=tbl_id,
                                xref_type="table",
                                contents=xref_text,
                                text_id=sentence.text_id,
                                tier="native",
                                start=start,
                                end=end,
                            )
                        )
                    elif rid in self._supp_xml_ids:
                        non_bib.append(
                            PaperXref(
                                xref_id=_xref_printed_number(xref_text),
                                xref_type="supplementary",
                                contents=xref_text,
                                text_id=sentence.text_id,
                                tier="native",
                                start=start,
                                end=end,
                            )
                        )
                elif mapped_type == "foot":
                    fn_idx = self._fn_id_to_index.get(rid)
                    if fn_idx is not None:
                        self._resolved_fn_xrefs.append(
                            (sentence.text_id, start, end, xref_text, fn_idx)
                        )
                elif mapped_type in ("supplementary", "equation", "section"):
                    non_bib.append(
                        PaperXref(
                            xref_id=_xref_printed_number(xref_text),
                            xref_type=mapped_type,
                            contents=xref_text,
                            text_id=sentence.text_id,
                            tier="native",
                            start=start,
                            end=end,
                        )
                    )

    def create_content_sections(self, contents: PaperContents) -> None:
        """Create dedicated sections for figures, tables, and footnotes (mirrors DOCX)."""
        seen_bib: set[tuple[int, int]] = {
            (x.text_id, x.xref_id) for x in contents.native_bib_xrefs if x.xref_type == "bib"
        }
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
                if fig._in_paragraph:
                    # Met inside a <p>: the caption merged into the paragraph
                    # sentence, so its URLs were linked — keep that regex pass.
                    self._detect_urls(caption_sent)
                if cap_xrefs := self._fig_caption_xrefs.get(fig.figure_id):
                    self._emit_native_xrefs_for_sentence(
                        caption_sent, cap_xrefs, extra_non_bib, extra_bib, seen_bib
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
                if tbl._in_paragraph:
                    # As for figures met inside a <p>.
                    self._detect_urls(caption_sent)
                if cap_xrefs := self._table_caption_xrefs.get(tbl.table_id):
                    self._emit_native_xrefs_for_sentence(
                        caption_sent, cap_xrefs, extra_non_bib, extra_bib, seen_bib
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
            if fn_xrefs := self._fn_body_xrefs.get(fn_idx):
                self._emit_native_xrefs_for_sentence(
                    fn_sent, fn_xrefs, extra_non_bib, extra_bib, seen_bib
                )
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

        # Title (+ optional <subtitle>)
        title_group = _first_child_or_desc(article_meta, "title-group")
        if title_group is not None:
            title_el = _first_child_or_desc(title_group, "article-title")
            subtitle_el = _first_child(title_group, "subtitle")
            title = _text(title_el)
            subtitle = _text(subtitle_el) if subtitle_el is not None else ""
            if title and subtitle:
                sep = " " if title[-1] in ":?!—–" else ": "
                full_title = f"{title}{sep}{subtitle}"
                meta.title = full_title
                self._detected_title = full_title
                t_styled = styled_from_xml(title_el)
                s_styled = styled_from_xml(subtitle_el)
                if t_styled or s_styled:
                    self._title_styled = join_styled(
                        [(title, t_styled), (subtitle, s_styled)], separator=sep
                    )
            elif title:
                meta.title = title
                self._detected_title = title
                self._title_styled = styled_from_xml(title_el)

        # Abstract: prefer the main textual <abstract> over graphical/toc/teaser
        # abstracts (common in Elsevier/MDPI/PMC JATS where graphical precedes text).
        _NON_TEXT_ABSTRACT_TYPES = frozenset(
            {"graphical", "toc", "teaser", "key-points", "precis", "short"}
        )
        all_abstracts = list(_iter_children(article_meta, "abstract"))
        if not all_abstracts:
            first_desc_abs = _first_desc(article_meta, "abstract")
            if first_desc_abs is not None:
                all_abstracts = [first_desc_abs]
        abstract_el = None
        for cand in all_abstracts:
            atype = (_attr(cand, "abstract-type") or "").strip().lower()
            if (
                atype not in _NON_TEXT_ABSTRACT_TYPES
                and collapse_ws(_flatten_excluding(cand, {"title"})).strip()
            ):
                abstract_el = cand
                break
        if abstract_el is None and all_abstracts:
            abstract_el = all_abstracts[0]
        if abstract_el is not None:
            meta.abstract = collapse_ws(_flatten_excluding(abstract_el, {"title"})).strip()
            self._abstract_styled = styled_from_xml(
                abstract_el, skip={"title"}, separate={"p", "sec"}
            )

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
        if self._aff_text_ror:
            from bibr.extract.research_integrity import affiliation_key, collect_affiliations

            unique_affs, aff_author_ids = collect_affiliations(meta.authors)
            ror_by_key = {
                affiliation_key(text): ror for text, ror in self._aff_text_ror.items() if ror
            }
            meta.affiliations = [
                Affiliation(text=text, author_ids=ids, ror=ror)
                for text, ids in zip(unique_affs, aff_author_ids, strict=True)
                if (ror := ror_by_key.get(affiliation_key(text)))
            ]
        # Structured funding from <funding-group>
        funding_entries, funding_stmt = self._parse_funding(article_meta)
        if funding_entries:
            meta.funding = funding_entries
        if funding_stmt and not meta.funding_statement:
            meta.funding_statement = funding_stmt

        # Bibliographic self-identity
        meta.volume = _text(_first_child_or_desc(article_meta, "volume")) or None
        meta.issue = _text(_first_child_or_desc(article_meta, "issue")) or None
        meta.first_page = (
            _text(_first_child_or_desc(article_meta, "fpage"))
            or _text(_first_child_or_desc(article_meta, "elocation-id"))
            or None
        )
        meta.last_page = _text(_first_child_or_desc(article_meta, "lpage")) or None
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
        """Format the preferred publication date as YYYY[-MM[-DD]]."""
        dates = list(_iter_children(article_meta, "pub-date"))
        if not dates:
            return None
        chosen = None
        for d in dates:
            kind = (_attr(d, "pub-type") or _attr(d, "date-type") or "").lower()
            if kind in ("epub", "pub"):
                chosen = d
                break
        if chosen is None:
            chosen = dates[0]
        year = _text(_first_child(chosen, "year"))
        if not year:
            return None
        month = _text(_first_child(chosen, "month"))
        day = _text(_first_child(chosen, "day"))

        def _num(s: str) -> str | None:
            try:
                return f"{int(s):02d}"
            except (ValueError, TypeError):
                return None

        mm = _num(month) if month else None
        dd = _num(day) if day else None
        if mm and dd:
            return f"{year}-{mm}-{dd}"
        if mm:
            return f"{year}-{mm}"
        return year

    def _license(self, article_meta) -> str | None:
        """License href (preferred) or the license-p text."""
        permissions = _first_desc(article_meta, "permissions")
        scope = permissions if permissions is not None else article_meta
        lic = _first_desc(scope, "license")
        if lic is None:
            return None
        href = _attr(lic, "href")
        if href:
            return href
        lic_p = _first_desc(lic, "license-p")
        text = _text(lic_p) if lic_p is not None else _text(lic)
        return text or None

    def _collect_affs(self, scope) -> dict[str, str]:
        """Map every ``<aff>`` id to its flattened text (label excluded),
        and record any declared ROR IDs from ``<institution-id>``."""
        affs: dict[str, str] = {}
        for aff in scope.iter():
            if _ln(aff) != "aff":
                continue
            text = self._aff_text(aff)
            aid = _attr(aff, "id")
            if aid:
                affs[aid] = text
            ror = self._aff_ror(aff)
            if ror:
                if aid:
                    self._aff_ror_map[aid] = ror
                if text and text not in self._aff_text_ror:
                    self._aff_text_ror[text] = ror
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
    def _parse_funding(article_meta) -> tuple[list[FundingEntry], str | None]:
        """Parse ``<funding-group>`` into ``FundingEntry`` rows and optional statement."""
        entries: list[FundingEntry] = []
        statement: str | None = None
        for fg in _iter_children(article_meta, "funding-group"):
            if statement is None:
                stmt_el = _first_child(fg, "funding-statement")
                if stmt_el is not None:
                    statement = _text(stmt_el) or None
            for ag in _iter_children(fg, "award-group"):
                award_ids = [aid for el in _iter_children(ag, "award-id") if (aid := _text(el))]
                sources = list(_iter_children(ag, "funding-source"))
                if not sources:
                    continue
                for src in sources:
                    funder_doi: str | None = None
                    for iid in src.iter():
                        if _ln(iid) != "institution-id":
                            continue
                        id_type = (_attr(iid, "institution-id-type") or "").strip().lower()
                        raw = _text(iid)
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
                    funder_name = collapse_ws(_flatten_excluding(src, {"institution-id"})).strip()
                    if not funder_name:
                        continue
                    entries.append(
                        FundingEntry(
                            funder=funder_name,
                            award_ids=list(award_ids),
                            funder_doi=funder_doi,
                        )
                    )
        return entries, statement

    def _register_contributor(
        self,
        contrib,
        *,
        aff_map: dict[str, str],
        default_role: str | None = None,
    ) -> int | None:
        """Parse one non-author ``<contrib>`` into ``self.contributors`` (deduped)."""
        contrib_type = (_attr(contrib, "contrib-type") or "").strip()
        name_el = _first_child(contrib, "name")
        string_name_el = _first_child(contrib, "string-name")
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
            literal = collapse_ws(_flatten_excluding(collab, {"contrib-group"})).strip() or None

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
                    txt = aff_map.get(rid)
                    if txt and txt not in seen_aff:
                        seen_aff.add(txt)
                        aff_texts.append(txt)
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
            contribs = (
                list(_iter_children(child, "contrib"))
                if ln == "contrib-group"
                else [child]
                if ln == "contrib"
                else []
            )
            for contrib in contribs:
                ctype = (_attr(contrib, "contrib-type") or "author").strip().lower()
                if not include_authors and ctype == "author":
                    continue
                cid = self._register_contributor(
                    contrib, aff_map=aff_map, default_role=default_role
                )
                if cid is not None and cid not in cids:
                    cids.append(cid)
        return cids

    def _record_supplement(self, el, start_entry: int, end_entry: int) -> None:
        """Record a ``<supplementary-material>`` element in ``self.supplements``."""
        if supp_id := (_attr(el, "id") or "").strip():
            self._supp_xml_ids.add(supp_id)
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
        if body is not None:
            for desc in body.iter():
                if _ln(desc) != "p":
                    continue
                txt = _text(desc)
                if not txt:
                    continue
                para_id += 1
                self.review_texts.append(
                    PaperReviewText(
                        review_text_id=len(self.review_texts) + 1,
                        review_id=review_id,
                        paragraph_id=para_id,
                        text=txt,
                    )
                )

        if para_id == 0 and not title and not doi and not url and not contributor_ids:
            return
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

    @staticmethod
    def _collect_corresp_emails(scope) -> dict[str, str]:
        """Map ``<corresp id="...">`` (and correspondence ``<author-notes><fn id="...">``)
        to its first ``<email>`` text."""
        emails: dict[str, str] = {}
        for el in scope.iter():
            ln = _ln(el)
            if ln == "corresp":
                cid = _attr(el, "id")
                if not cid:
                    continue
                email_el = _first_desc(el, "email")
                addr = _text(email_el) if email_el is not None else ""
                if addr and "@" in addr:
                    emails[cid] = addr
            elif ln == "author-notes":
                for fn in _iter_children(el, "fn"):
                    cid = _attr(fn, "id")
                    if not cid or cid in emails:
                        continue
                    fn_type = (_attr(fn, "fn-type") or "").strip().lower()
                    text_low = _text(fn).lower()
                    if fn_type != "corresp" and "correspond" not in text_low:
                        continue
                    email_el = _first_desc(fn, "email")
                    addr = _text(email_el) if email_el is not None else ""
                    if addr and "@" in addr:
                        emails[cid] = addr
        return emails

    def _parse_front_notes(self, front) -> None:
        """Emit recognized integrity/statement sections declared inside ``<front>``.

        PLOS, Frontiers, eLife, BMC and Wiley routinely place competing-interest,
        author-contribution, funding, ethics, and data-availability statements
        inside ``<article-meta><author-notes><fn fn-type="...">`` or
        ``<article-meta><notes notes-type="...">``. Only types mapped in
        :data:`_NOTES_TYPE_MAP` are promoted so publication-history notes
        (``notes-type="article-notes"``) and correspondence notes stay out of
        the document sections.
        """
        article_meta = _first_desc(front, "article-meta")
        if article_meta is None:
            return
        for child in article_meta:
            ln = _ln(child)
            if ln == "notes":
                notes_type = (_attr(child, "notes-type") or "").strip().lower()
                if sec_type := _NOTES_TYPE_MAP.get(notes_type):
                    self._handle_back_section(
                        child,
                        sec_type,
                        header_fallback=_notes_header_fallback(notes_type),
                    )
            elif ln == "author-notes":
                for fn in _iter_children(child, "fn"):
                    fn_type = (_attr(fn, "fn-type") or "").strip().lower()
                    if sec_type := _NOTES_TYPE_MAP.get(fn_type):
                        self._handle_back_section(
                            fn,
                            sec_type,
                            header_fallback=_notes_header_fallback(fn_type),
                        )

    def _aff_text(self, aff) -> str:
        """Flattened ``<aff>`` text (label excluded), including id-less ones."""
        return collapse_ws(_flatten_excluding(aff, {"label"})).strip()

    def _parse_authors(self, article_meta) -> list[PaperAuthor]:
        authors: list[PaperAuthor] = []
        idx = 0
        # Article-meta-level <aff> elements: last-resort fallback when there
        # is exactly one (id-less ones count — _aff_map only holds ids).
        meta_affs = [self._aff_text(aff) for aff in _iter_children(article_meta, "aff")]
        meta_affs = [t for t in meta_affs if t]

        def _group_fallback(
            group_affs: list[tuple[str | None, str]], referenced: set[str]
        ) -> list[str]:
            """Shared <aff>s an xref-less author may inherit: only unclaimed ones."""
            return [t for aid, t in group_affs if t and (aid is None or aid not in referenced)]

        def _referenced_aff_ids(contribs: list) -> set[str]:
            rids: set[str] = set()
            for contrib in contribs:
                for xref in _iter_contrib_descs(contrib, {"xref"}):
                    if (_attr(xref, "ref-type") or "").lower() == "aff":
                        rids.update((_attr(xref, "rid") or "").split())
            return rids

        _CONTRIB_FIELDS = frozenset(
            {"name", "string-name", "email", "contrib-id", "aff", "xref", "role"}
        )

        def handle_contrib(
            contrib,
            group_fallback: list[str],
        ) -> None:
            nonlocal idx
            if (_attr(contrib, "contrib-type") or "author") != "author":
                return
            # Single pruned-descendant pass collecting all author fields at once
            # instead of five separate tree walks per <contrib>.
            name_el = None
            string_name_el = None
            email_el = None
            orcid = None
            aff_els: list = []
            xref_els: list = []
            role_els: list = []
            for desc in _iter_contrib_descs(contrib, _CONTRIB_FIELDS):
                dln = _ln(desc)
                if dln == "name":
                    if name_el is None:
                        name_el = desc
                elif dln == "string-name":
                    if string_name_el is None:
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
            roles: list[str] = []
            is_group = False
            collab = None
            if name is not None:
                if _ln(name) == "string-name":
                    sn_given = _text(_first_child(name, "given-names"))
                    sn_surname = _text(_first_child(name, "surname"))
                    if sn_surname or sn_given:
                        given = sn_given
                        family = sn_surname
                    else:
                        family = _text(name)
                else:
                    given = _text(_first_child(name, "given-names"))
                    family = _text(_first_child(name, "surname"))
            else:
                # A consortium/working-group byline carries <collab> instead of
                # a personal name: one unsplit name, marked as an organization
                # so the export writes it to ``author[].literal``. Nested
                # member lists are not part of the name.
                collab = _first_child(contrib, "collab")
                if collab is not None:
                    family = collapse_ws(_flatten_excluding(collab, {"contrib-group"})).strip()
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
            for xref in xref_els:
                ref_type = (_attr(xref, "ref-type") or "").lower()
                if ref_type == "corresp":
                    corresponding = True
                    if not email:
                        for rid in dict.fromkeys((_attr(xref, "rid") or "").split()):
                            if found := self._corresp_email_map.get(rid):
                                email = found
                                break
                elif ref_type in ("author-notes", "fn"):
                    for rid in dict.fromkeys((_attr(xref, "rid") or "").split()):
                        if found := self._corresp_email_map.get(rid):
                            corresponding = True
                            if not email:
                                email = found
                            break
                elif ref_type == "aff":
                    # @rid is IDREFS: one author may cite several affs.
                    for rid in dict.fromkeys((_attr(xref, "rid") or "").split()):
                        text = self._aff_map.get(rid)
                        if text and text not in seen_affs:
                            seen_affs.add(text)
                            aff_texts.append(text)
            if not aff_texts and not is_group:
                # No xref or nested aff: the JATS convention for a shared
                # affiliation is an <aff> beside the contribs, else a single
                # article-meta-level one. An xref-less author must not inherit
                # affiliations other authors claim by id — only unclaimed ones.
                aff_texts = group_fallback or (meta_affs if len(meta_affs) == 1 else [])

            affiliation = "; ".join(t for t in aff_texts if t)
            authors.append(
                PaperAuthor(
                    author_id=idx,
                    given=given,
                    family=family,
                    affiliation=affiliation,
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
                    nested_affs = [
                        (_attr(a, "id"), self._aff_text(a)) for a in _iter_children(group, "aff")
                    ]
                    members = list(_iter_children(group, "contrib"))
                    nested_ref = _referenced_aff_ids(members)
                    nested_fallback = _group_fallback(nested_affs, nested_ref)
                    for member in members:
                        handle_contrib(member, nested_fallback)

        # Affiliation ids claimed by any author in <article-meta>: an xref-less
        # author must not inherit an <aff> another author claims, even from a
        # later <contrib-group> — the claimed set is computed once, globally.
        all_contribs: list = []
        for child in article_meta:
            if _ln(child) == "contrib-group":
                all_contribs.extend(_iter_children(child, "contrib"))
            elif _ln(child) == "contrib":
                all_contribs.append(child)
        claimed_everywhere = _referenced_aff_ids(all_contribs)

        for child in article_meta:
            ln = _ln(child)
            if ln == "contrib-group":
                # Member contribs nested in a <collab> are not authors of
                # their own; only the group's direct contribs are.
                group_affs = [
                    (_attr(aff, "id"), self._aff_text(aff)) for aff in _iter_children(child, "aff")
                ]
                group_fallback = _group_fallback(group_affs, claimed_everywhere)
                contribs = list(_iter_children(child, "contrib"))
                for contrib in contribs:
                    handle_contrib(contrib, group_fallback)
            elif ln == "contrib":
                handle_contrib(child, [])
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
        elif ln == "table-wrap":
            self._handle_table_wrap(child, section_id, in_paragraph)
        elif ln == "fig":
            self._handle_fig(child, section_id, in_paragraph)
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
            txt = _text(child)
            if txt:
                self.assembler.append(
                    txt, None, section_id, True, False, styled=styled_from_xml(child)
                )
        elif ln == "fn-group":
            # Notes printed under a heading of their own ("Footnotes")
            # are footnotes, like a back-matter <fn-group>.
            self._collect_footnotes(child)
        elif ln == "ref-list":
            # EuropePMC's fullTextXML puts the bibliography in <body> as a
            # <sec sec-type="ref-list"> instead of in <back>. Record it and
            # let parse() decide — <back> is walked after the body, and a
            # ref-list there is the authoritative one.
            self._body_ref_lists.append((child, section_id))
        elif ln in ("title", "label"):
            pass  # handled by the parent sec/fig/table-wrap
        else:
            logger.debug("JATS: ignoring <%s> in <%s>", ln, _ln(child.getparent()))

    def _collect_footnotes(self, fn_group) -> None:
        """Keep each <fn>'s text, and its printed <label> apart, for the footnote rows."""
        for fn in _iter_children(fn_group, "fn"):
            captured: list[tuple[str, tuple[str, ...], str, int]] = []
            fn_text = collapse_ws(
                _Walker(
                    None,
                    on_xref=lambda rt, rids, txt, off, buf=captured: buf.append(
                        (rt, rids, txt, off)
                    ),
                ).run(fn)
            ).strip()
            if fn_text:
                label_el = next(_iter_children(fn, "label"), None)
                label = _text(label_el) if label_el is not None else ""
                fn_idx = len(self._footnotes)
                self._footnotes.append((fn_text, label or None))
                if captured:
                    self._fn_body_xrefs[fn_idx] = captured
                if fn_id := (_attr(fn, "id") or "").strip():
                    self._fn_id_to_index.setdefault(fn_id, fn_idx)
                if styled := styled_from_xml(fn):
                    self._footnote_styles[fn_text] = styled

    def _handle_sec(self, sec, depth: int, parent_id: int) -> int:
        title_el = _first_child(sec, "title")
        header = _text(title_el) if title_el is not None else ""
        self._section_counter += 1
        sid = self._section_counter
        if sec_id := (_attr(sec, "id") or "").strip():
            self._sec_id_to_internal.setdefault(sec_id, sid)
        self.sections.append(
            PaperSection(
                section_id=sid,
                header=header,
                level=depth,
                parent_section_id=parent_id,
                section_type=self._map_sec_type(sec),
            )
        )
        self._process_container(sec, sid, depth)
        return sid

    @staticmethod
    def _map_sec_type(sec) -> CanonicalSection:
        """Map a slam-dunk ``@sec-type`` to a canonical section; else UNKNOWN.

        Only unambiguous IMRaD+ types are set — the shared section classifier
        (which keys on header text) handles everything else and will re-type
        these anyway; setting them is a defensive no-cost hint.
        """
        st = " ".join(
            (_attr(sec, "sec-type") or "")
            .lower()
            .replace("|", " ")
            .replace("-", " ")
            .replace("_", " ")
            .split()
        )
        mapping = {
            "intro": CanonicalSection.INTRODUCTION,
            "introduction": CanonicalSection.INTRODUCTION,
            "background": CanonicalSection.INTRODUCTION,
            "methods": CanonicalSection.METHODS,
            "methodology": CanonicalSection.METHODS,
            "materials methods": CanonicalSection.METHODS,
            "materials and methods": CanonicalSection.METHODS,
            "patients and methods": CanonicalSection.METHODS,
            "subjects": CanonicalSection.METHODS,
            "results": CanonicalSection.RESULTS,
            "findings": CanonicalSection.RESULTS,
            "results discussion": CanonicalSection.RESULTS,
            "results and discussion": CanonicalSection.RESULTS,
            "discussion": CanonicalSection.DISCUSSION,
            "conclusion": CanonicalSection.DISCUSSION,
            "conclusions": CanonicalSection.DISCUSSION,
            "data availability": CanonicalSection.OPEN_DATA,
            "data access": CanonicalSection.OPEN_DATA,
            "coi statement": CanonicalSection.COI,
            "conflict of interest": CanonicalSection.COI,
            "competing interest": CanonicalSection.COI,
            "competing interests": CanonicalSection.COI,
            "ethics": CanonicalSection.ETHICS,
            "ethics statement": CanonicalSection.ETHICS,
            "ethical approval": CanonicalSection.ETHICS,
            "funding": CanonicalSection.FUNDING,
            "funding statement": CanonicalSection.FUNDING,
            "financial disclosure": CanonicalSection.FUNDING,
            "author contributions": CanonicalSection.AUTHOR_CONTRIBUTIONS,
            "acknowledgments": CanonicalSection.ACKNOWLEDGMENT,
            "acknowledgements": CanonicalSection.ACKNOWLEDGMENT,
            "supplementary material": CanonicalSection.ENDNOTE,
            "supporting information": CanonicalSection.ENDNOTE,
        }
        return mapping.get(st, CanonicalSection.UNKNOWN)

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
        if formula_id := (_attr(formula, "id") or "").strip():
            self._formula_xml_ids.add(formula_id)
        math = _text(formula)
        if not math:
            return
        self.assembler.append(math, None, section_id, needs_segmentation=False, is_formula=True)

    def _handle_table_wrap(self, table_wrap, section_id: int, in_paragraph: bool = False) -> None:
        caption = self._caption_text(table_wrap)
        self._remember_caption_style(table_wrap, caption)
        table_els = [el for el in table_wrap.iter() if _ln(el) == "table"]
        if not table_els:
            table_els = [el for el in table_wrap.iter() if _ln(el) == "tgroup"]
        df = self._tables_to_df(table_els, self._table_budget)
        if df is not None:
            try:
                html = df.to_html(index=False)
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
        else:
            logger.warning("JATS table-wrap produced no parseable table; skipping")
            return
        from bibr.ocr.table_headers import count_html_header_rows

        header_rows = count_html_header_rows(html, df) if len(df.columns) > 0 else None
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
            _in_paragraph=in_paragraph,
        )
        self.tables.append(record)
        if cap_xrefs := self._caption_xrefs(table_wrap):
            self._table_caption_xrefs[record.table_id] = cap_xrefs
        if wrap_id := (_attr(table_wrap, "id") or "").strip():
            self._table_id_to_internal.setdefault(wrap_id, record.table_id)
        for tbl_el in table_els:
            if tbl_id := (_attr(tbl_el, "id") or "").strip():
                self._table_id_to_internal.setdefault(tbl_id, record.table_id)
        self._table_counter += 1
        # Table footnotes print under the table; keep their paragraphs rather
        # than dropping them with the grid.
        foot = _first_child(table_wrap, "table-wrap-foot")
        if foot is not None:
            self._process_container(foot, section_id, 0)

    @staticmethod
    def _table_to_df(table_el) -> pd.DataFrame | None:
        """Convert a JATS/XHTML ``<table>`` to a DataFrame; ``None`` on failure."""
        if table_el is None:
            return None
        return JatsParser._tables_to_df([table_el])

    @staticmethod
    def _tables_to_df(table_els: list, budget: TableBudget | None = None) -> pd.DataFrame | None:
        """Combine every ``<table>`` of a wrap into one DataFrame.

        A wrap split across several <table>s (multi-page print) keeps only the
        first grid's rows when read singly; concatenating every row keeps the
        printed tokens. The first table's header stays the header — later
        headers join as data rows so no cell text is lost.

        Rows are padded to the widest within the HTML table limits
        (:func:`~bibr.structure.html_table.max_table_width`), and the table is
        charged to *budget* (by default, a budget of its own) at its rendered
        size. A table past either is not read: ``None``, counted in
        ``budget.refused``.
        """
        if budget is None:
            budget = TableBudget()
        tables = [el for el in table_els if el is not None]
        # A <table>/<tgroup> nested in another is read with it: reading it again
        # repeated its rows once for each table around it. Only table ancestors
        # are looked at, so the walk up stays in lxml.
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
            return None

        def refuse(reason: str) -> None:
            budget.refused += 1
            logger.warning("JATS table %s; its contents are not read", reason)

        try:
            all_trs: list = []
            for table_el in tables:
                all_trs.extend([tr for tr in table_el.iter() if _ln(tr) == "tr"])
            cals_mode = False
            if not all_trs:
                # OASIS / CALS table model (<tgroup><thead/tbody><row><entry>),
                # used by Taylor & Francis, IEEE, and older Wiley/Elsevier XML.
                for table_el in tables:
                    all_trs.extend([r for r in table_el.iter() if _ln(r) == "row"])
                cals_mode = bool(all_trs)
            if not all_trs:
                return None

            # The table/tgroup a row belongs to, for the rowspans that run down
            # it: its parent, or that section's parent (<thead>, <tbody>).
            owners: dict[object, object] = {}
            for tr in all_trs:
                parent = tr.getparent()
                if parent is not None and _ln(parent) in ("table", "tgroup"):
                    owners[tr] = parent
                else:
                    owners[tr] = parent.getparent() if parent is not None else tr

            colspec_maps: dict[object, dict[str, int]] = {}
            if cals_mode:
                for owner in set(owners.values()):
                    if owner is None:
                        continue
                    cmap: dict[str, int] = {}
                    seq = 0
                    for child in owner:
                        if _ln(child) != "colspec":
                            continue
                        seq += 1
                        cname = (_attr(child, "colname") or "").strip()
                        raw_num = (_attr(child, "colnum") or "").strip()
                        cnum = int(raw_num) if raw_num.isdigit() and int(raw_num) > 0 else seq
                        if cname:
                            cmap[cname] = cnum
                    colspec_maps[owner] = cmap

            cell_tags = ("entry",) if cals_mode else ("td", "th")
            row_cells = [[c for c in tr if _ln(c) in cell_tags] for tr in all_trs]
            max_width = max_table_width(
                len(all_trs), sum(map(len, row_cells)), max(map(len, row_cells), default=0)
            )
            # The rowspans still open below each table's rows so far.
            pending: dict[object, list[tuple[int, str, int]]] = {}
            cut_tags = ("table", "tgroup", "row") if cals_mode else ("table", "tr")

            def _cals_spans(cell, owner) -> tuple[int, int]:
                raw_more = (_attr(cell, "morerows") or "").strip()
                rowspan = _span(str(int(raw_more) + 1), _MAX_ROWSPAN) if raw_more.isdigit() else 1
                namest = (_attr(cell, "namest") or "").strip()
                nameend = (_attr(cell, "nameend") or "").strip()
                colspan = 1
                if namest and nameend:
                    cmap = colspec_maps.get(owner, {})
                    s_col, e_col = cmap.get(namest), cmap.get(nameend)
                    if s_col is not None and e_col is not None and e_col >= s_col:
                        colspan = _span(str(e_col - s_col + 1), _MAX_COLSPAN)
                return rowspan, colspan

            def cells(tr, row_els) -> list[str] | None:
                # A nested table's rows, and a <tr>/<row> put straight in a cell,
                # are rows of their own, so their text is left out of the cell
                # around them: every cell up the nesting repeated it, and
                # walked it again. A cell spanning columns or rows repeats its
                # text in every slot it covers, as the HTML tables do.
                owner = owners[tr]
                above = pending.get(owner, [])
                if len(row_els) + len(above) > max_width:
                    return None
                texts: list[str] = []
                still_open: list[tuple[int, str, int]] = []
                index = placed = 0

                def take_open() -> None:
                    nonlocal index, placed
                    col, text, left = above[placed]
                    placed += 1
                    texts.append(text)
                    if left > 1:
                        still_open.append((col, text, left - 1))
                    index += 1

                for k, c in enumerate(row_els):
                    while placed < len(above) and above[placed][0] <= index:
                        take_open()
                    text = collapse_ws(_Walker(None, cut=cut_tags).run(c)).strip()
                    if cals_mode:
                        rowspan, raw_colspan = _cals_spans(c, owner)
                    else:
                        rowspan = _span(c.get("rowspan"), _MAX_ROWSPAN)
                        raw_colspan = _span(c.get("colspan"), _MAX_COLSPAN)
                    room = max_width - len(texts) - (len(row_els) - k - 1) - (len(above) - placed)
                    for _ in range(min(raw_colspan, room)):
                        while placed < len(above) and above[placed][0] <= index:
                            take_open()
                        if len(texts) >= max_width:
                            break
                        texts.append(text)
                        if rowspan > 1:
                            still_open.append((index, text, rowspan - 1))
                        index += 1
                while placed < len(above):
                    take_open()
                pending[owner] = still_open
                return texts

            row_tag = "row" if cals_mode else "tr"
            thead = _first_desc(tables[0], "thead")
            header_tr = None
            if thead is not None:
                header_tr = next((tr for tr in thead.iter() if _ln(tr) == row_tag), None)
            if header_tr is None:
                header_tr = all_trs[0]
            # The table is measured as to_html renders it, row by row.
            size = budget.size()
            grid: dict = {}
            for tr, row_els in zip(all_trs, row_cells, strict=True):
                row = cells(tr, row_els)
                if row is None:
                    refuse("pads its rows far past its cells")
                    return None
                if not size.add(row):
                    refuse("text passes the table size limits")
                    return None
                grid[tr] = row
            header = grid[header_tr]
            # Later tables repeat the header print; a repeated header row adds
            # no tokens beyond the header itself, so drop exact repeats while
            # keeping any differing header as a data row.
            data: list[list[str]] = [
                row
                for tr, row in grid.items()
                if tr is not header_tr and not (header and row == header)
            ]
            width = max([len(header), *[len(r) for r in data]], default=0)
            if width == 0:
                return None
            # One wide row padding many short ones, as HTML tables are bounded.
            rows = len(data) + 1
            if width > max_table_width(rows, len(header) + sum(map(len, data)), width):
                refuse("pads its rows far past its cells")
                return None
            if not budget.charge(size, rows * width):
                refuse("cells pass the document's table cell limit")
                return None
            header = header + [""] * (width - len(header))
            data = [r + [""] * (width - len(r)) for r in data]
            return pd.DataFrame(data, columns=header)
        except Exception:  # noqa: BLE001 — any malformed table degrades to skip
            return None

    def _handle_fig(self, fig, section_id: int, in_paragraph: bool = False) -> None:
        caption = self._caption_text(fig)
        self._remember_caption_style(fig, caption)
        # <graphic> hrefs are unresolvable in a bare XML file — image stays None.
        record = PaperFigure(
            figure_id=self._figure_counter,
            section_id=section_id,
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
            label=self._float_label(fig, caption, "figure"),
            _in_paragraph=in_paragraph,
        )
        self.figures.append(record)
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
                notes_type = (_attr(child, "notes-type") or "").lower()
                self._handle_back_section(
                    child,
                    _NOTES_TYPE_MAP.get(notes_type, CanonicalSection.UNKNOWN),
                    header_fallback=_notes_header_fallback(_attr(child, "notes-type")),
                )
            elif ln == "app-group":
                apps = [app for app in child if _ln(app) == "app"]
                if apps:
                    for app in apps:
                        self._handle_back_section(
                            app,
                            CanonicalSection.APPENDIX,
                            header_fallback=_attr(app, "id") or "Appendix",
                        )
                        for nested_list in _topmost_ref_lists(app):
                            self._handle_ref_list(nested_list)
                            ref_lists_handled = True
                else:
                    self._handle_back_section(
                        child, CanonicalSection.APPENDIX, header_fallback="Appendix"
                    )
                    for nested_list in _topmost_ref_lists(child):
                        self._handle_ref_list(nested_list)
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

    def _handle_back_section(
        self, el, section_type: CanonicalSection, header_fallback: str
    ) -> None:
        """Emit one back-matter section (notes/app/glossary/bio) from its <title>."""
        title_el = _first_child(el, "title")
        header = _text(title_el) if title_el is not None else ""
        self._section_counter += 1
        sid = self._section_counter
        self.sections.append(
            PaperSection(
                section_id=sid,
                header=header or header_fallback,
                level=1,
                parent_section_id=0,
                section_type=section_type,
            )
        )
        self._process_container(el, sid, 1)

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
            if not section.header:
                section.header = _text(_first_child(ref_list, "title")) or "References"
            return

    def _recover_body_ref_list(self) -> None:
        """Ingest a ``<ref-list>`` found in ``<body>`` when ``<back>`` had none.

        Runs only when the document has otherwise yielded no references, so a
        well-formed ``<back>`` ref-list always wins and no document that parses
        correctly today changes. Without it a body-located bibliography is
        dropped in silence — ``_process_container`` has nowhere to put it.
        """
        if self._ref_rows or self._ref_structured:
            return
        if not self._body_ref_lists:
            return
        for ref_list, section_id in self._body_ref_lists:
            # The enclosing <sec> is the references heading the producer already
            # emitted; reuse it rather than appending a second, competing one.
            self._handle_ref_list(ref_list, section_id=section_id or None)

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

    def _handle_ref_list(self, ref_list, section_id: int | None = None) -> None:
        if section_id is None:
            self._section_counter += 1
            ref_sid = self._section_counter
            header = _text(_first_child(ref_list, "title")) or "References"
            self.sections.append(
                PaperSection(
                    section_id=ref_sid,
                    header=header,
                    level=1,
                    parent_section_id=0,
                    section_type=CanonicalSection.REFERENCES,
                )
            )
        else:
            ref_sid = section_id
            self._retype_as_references(ref_sid, ref_list)

        # Refs accumulate across every ref-list with one continuous bib_id
        # counter (a later list extends the bibliography); nested groupings
        # contribute their refs and rows to the enclosing list's section.
        for ref in self._collect_refs(ref_list):
            pos = self._ref_next_id
            self._ref_next_id += 1
            if ref_id := (_attr(ref, "id") or "").strip():
                self._ref_id_to_bib_id.setdefault(ref_id, pos)
            structured_el = _structured_citation_el(ref)
            ordered_text = _ref_ordered_text(ref)
            label_el = _first_child(ref, "label")
            label_text = _text(label_el) if label_el is not None else ""
            if structured_el is not None:
                structured = self._build_reference(structured_el, pos)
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
            self.assembler.append(text, None, ref_sid, needs_segmentation=False, is_formula=False)
            self._ref_rows.append(text)

    def _build_reference(self, ec, pos: int) -> PaperReference:
        authors = self._person_names(ec, "author")
        editors = self._person_names(ec, "editor")

        year_text = _text(_first_desc(ec, "year"))
        year: int | None = None
        if year_text:
            digits = "".join(c for c in year_text if c.isdigit())
            if len(digits) >= 4:
                try:
                    year = int(digits[:4])
                except ValueError:
                    year = None

        title = (
            _text(_first_desc(ec, "article-title"))
            or _text(_first_desc(ec, "chapter-title"))
            or _text(_first_desc(ec, "data-title"))
        )
        container = _text(_first_desc(ec, "source")) or None

        from bibr.utils.text import normalize_doi

        doi = None
        for pid in ec.iter():
            if _ln(pid) == "pub-id" and (_attr(pid, "pub-id-type") or "").strip().lower() == "doi":
                raw_doi = _text(pid) or None
                doi = normalize_doi(raw_doi) or raw_doi
                break

        url = None
        ext = _first_desc(ec, "ext-link")
        if ext is not None:
            raw_href = _attr(ext, "href") or _text(ext) or ""
            url = _normalize_ext_href(ext, raw_href)
        if url is None:
            uri = _first_desc(ec, "uri")
            if uri is not None:
                raw_href = _attr(uri, "href") or _text(uri) or ""
                url = _normalize_ext_href(uri, raw_href)

        pub_type = _attr(ec, "publication-type")
        bib_type: str | None = None
        if pub_type:
            key = pub_type.lower().strip()
            bib_type = _JATS_PUB_TYPE.get(key) or migrate_bib_type(key)

        return PaperReference(
            bib_id=pos,
            title=title or "",
            first_page=_text(_first_desc(ec, "fpage"))
            or _text(_first_desc(ec, "elocation-id"))
            or None,
            volume=_text(_first_desc(ec, "volume")) or None,
            authors=authors or None,
            year=year,
            container=container,
            doi=doi,
            bib_type=bib_type,
            last_page=_text(_first_desc(ec, "lpage")) or None,
            issue=_text(_first_desc(ec, "issue")) or None,
            editors=editors or None,
            publisher=_text(_first_desc(ec, "publisher-name")) or None,
            url=url,
        )

    @staticmethod
    def _person_names(ec, group_type: str) -> str:
        """Join a person-group's names as 'Family, G.; Family, G.'."""
        target = None
        for group in ec.iter():
            if _ln(group) != "person-group":
                continue
            gtype = (_attr(group, "person-group-type") or "author").lower()
            if gtype == group_type:
                target = group
                break
        # Authors may appear without an explicit person-group wrapper — but
        # only fall back to the whole citation when NO person-group exists at
        # all, else an editor group's names would be swept up as authors.
        if target is None and group_type == "author":
            has_any_group = any(_ln(el) == "person-group" for el in ec.iter())
            if not has_any_group:
                target = ec
        if target is None:
            return ""

        names: list[str] = []
        for name in target.iter():
            ln = _ln(name)
            if ln == "name":
                surname = _text(_first_child(name, "surname"))
                given = _text(_first_child(name, "given-names"))
                if surname:
                    names.append(f"{surname}, {given}" if given else surname)
            elif ln == "string-name":
                surname = _text(_first_child(name, "surname"))
                given = _text(_first_child(name, "given-names"))
                if surname:
                    names.append(f"{surname}, {given}" if given else surname)
                else:
                    value = _text(name)
                    if value:
                        names.append(value)
            elif ln == "collab":
                value = _text(name)
                if value:
                    names.append(value)
        return "; ".join(names)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _detect_urls(
        self, sent: PaperSentence, covered: set[tuple[str, int]] | None = None
    ) -> None:
        """Find the URLs written out in the sentence and append PaperURLLink entries.

        *(url, text_id)* pairs in *covered* (anchor targets collected while
        walking paragraphs) are skipped so one link is not recorded twice.
        """
        for found in find_text_links(sent.text, bare=False):
            url = found.url
            if covered is not None and (url, sent.text_id) in covered:
                continue
            self.links.append(
                PaperURLLink(
                    url=url,
                    section_id=sent.section_id,
                    paragraph_id=sent.paragraph_id,
                    text_id=sent.text_id,
                    link_text=None,
                )
            )
