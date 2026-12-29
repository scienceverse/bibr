"""Source-provenance DOI candidate collection and deterministic selection."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import replace
from difflib import SequenceMatcher
from typing import TYPE_CHECKING

from bibr.extract.ref_locator import _REF_HEADER_RE, _looks_like_terminal_reference_start
from bibr.input.consolidate_text import fix_ocr_artifacts
from bibr.paper_contents import CanonicalSection
from bibr.pipeline.identity import DoiCandidate, DoiSelection, ExpectedIdentity
from bibr.utils.text import CONTROL_CHAR_RE, DOI_CANDIDATE_RE, DOI_HYPHENS, normalize_doi
from bibr.validation import IssueSeverity, ValidationIssue

if TYPE_CHECKING:
    from bibr.extract.pdf_doi_evidence import PdfDoiEvidence, TextLayerLine

EXPECTED_VISIBLE = 4
EXPLICIT_SELF_ID = 3
FRONT_MATTER_OR_REPEATED_FURNITURE = 2
UNCONTESTED_UNTYPED = 1

# Candidate sources read from the PDF itself (``pdf_doi_evidence``) rather than
# from the parsed text. A text-layer DOI is printed on the page. A link target
# or a document-information DOI is not: it is recorded in the receipt as
# agreement evidence and never takes part in the selection.
TEXT_LAYER = "text_layer"
LINK_ANNOTATION = "link_annotation"
AGREEMENT_ONLY = "agreement_only"
# Text the PDF carries but never prints (white on white, off the page; the
# hidden_text rule of bibr.ocr.native_text) is an agreement-only row too: a
# white-on-white banner can carry a DOI the page never shows, even another
# paper's, left in a reused template. It may agree with the selected DOI
# (semantic context HIDDEN_TEXT_AGREEMENT) and never names the paper, breaks a
# tie or rejects another candidate.
HIDDEN_TEXT = "hidden_text"
HIDDEN_TEXT_AGREEMENT = "hidden_text_agreement"
LINE_JOIN_OVERRUN = "line_join_overrun"
# A DOI read from a text-layer region whose box cut its line short, which a
# longer candidate extends by an end the cut can lose (see _reject_edge_cuts).
EDGE_TRUNCATED = "edge_truncated"

_DOI_RE = DOI_CANDIDATE_RE
_REFERENCE_PREFIX_RE = re.compile(r"^\s*(?:\[\d+[A-Za-z]?\]|\d+[.)]\s)")
# A front-page credit can give the entire citation, including many authors,
# between this label and its DOI. The label must introduce the line.
_RELATED_ARTICLE_LABEL_RE = re.compile(
    r"^\W*(?:related|companion|linked)\s+(?:research\s+)?(?:articles?|papers?|works?)\s*:",
    re.IGNORECASE,
)
_REGISTRATION_LABEL_RE = re.compile(
    r"^\W*(?:trial|study|protocol)\s+(?:pre[- ]?)?registration\s*:", re.IGNORECASE
)
# A separate field can start even when the previous item had no DOI. A
# bare "DOI:" after the title of a companion paper still belongs to it.
_ARTICLE_FIELD_RE = re.compile(
    r"(?:^|[.;|\n])\s*(?:our\s+doi|(?:article|paper)\s+doi"
    r"|(?:doi\s+of\s+)?this\s+(?:article|paper)(?:\s+doi)?"
    r"|(?:how\s+to\s+|please\s+)?cite\s+this\s+(?:article|paper))\s*:",
    re.IGNORECASE,
)
# Component and supplement DOIs extend the article DOI they belong to. PLOS
# numbers a figure, table or supporting file with a zero-padded suffix
# (``.g001``, ``.t002``, ``.s003``); the padding is what separates it from the
# BMJ's 2013-14 article DOIs (``bmj.f1049``, ``bmj.g2276``), whose e-locators use
# the same letters. Supplements append a token instead: APA ``.supp``,
# Copernicus ``-supplement``, MDPI ``/s1`` and PeerJ ``/supp-1`` (PeerJ also
# prints ``/fig-1`` and ``/table-1``). eLife numbered the abstract, digest,
# figures and decision letters of its 2012-2017 articles with three digits
# (``eLife.00013.001``); its version DOIs take one (``eLife.88888.3``).
_COMPONENT_SUFFIX_RE = re.compile(
    r"(?:\.(?:[fgst]0\d{2}|fig\d+|table\d+)[A-Za-z]*"
    r"|\.supp|-supplement|/[^/]+/s\d+|/(?:fig|table|supp)-\d+)$"
    r"|^10\.7554/elife\.\d+\.\d{3}$",
    re.IGNORECASE,
)
# A sentence that labels a figure, table or supplement is a caption, and a DOI in
# it is the component's (eLife PDFs print "DOI: 10.7554/eLife.00013.003" under
# each figure, a number the suffix rule cannot tell from an article's).
_COMPONENT_LABEL_RE = re.compile(r"\b(?:fig(?:ure)?|table|component|supplement)\s*\d+")
# A supplement issue in a citation line ("30 (Supplement 5)", "Volume 30,
# Supplement 5") is the journal's issue, not such a label.
_SUPPLEMENT_ISSUE_RE = re.compile(r"(?:\(\s*|\bvol(?:ume)?\.?\s*\d+\s*,?\s*)supplement\s*\d+")
_NON_SELF_MARKERS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"reference\s+doi\s*[:.]?\s*$", re.IGNORECASE), "reference_doi"),
    (re.compile(r"parent(?:\s+article)?\s+doi\s*[:.]?\s*$", re.IGNORECASE), "parent_doi"),
    # A correction notice names the article it corrects.
    (
        re.compile(r"doi\s+of\s+(?:the\s+)?original\s+article\s*[:.]?\s*$", re.IGNORECASE),
        "parent_doi",
    ),
    (
        re.compile(
            r"(?:component|supplement(?:ary)?|figure|table)\s+doi\s*[:.]?\s*$",
            re.IGNORECASE,
        ),
        "component_doi",
    ),
    # APA author notes label the supplement's own DOI: "Supplemental
    # materials: https://doi.org/10.1037/xge0001234.supp".
    (
        re.compile(
            r"supplement(?:al|ary)?\s+(?:materials?|information|data|files?)\s*[:.]\s*$",
            re.IGNORECASE,
        ),
        "component_doi",
    ),
    (
        re.compile(
            r"(?:data(?:set)?|code|software|repository|archive|materials?)\s+doi\s*[:.]?\s*$",
            re.IGNORECASE,
        ),
        "data_doi",
    ),
)
_SELF_MARKERS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"article\s+doi\s*[:.]?\s*$", re.IGNORECASE), "article_doi"),
    (re.compile(r"please\s+cite\s+as\s*[:.]?\s*$", re.IGNORECASE), "please_cite_as"),
    (
        re.compile(r"abstract\s+citation\s+(?:id|doi)\s*[:.]?\s*$", re.IGNORECASE),
        "abstract_citation_id",
    ),
    (re.compile(r"\bcitation\s*[:.]?\s*$", re.IGNORECASE), "citation"),
    (
        re.compile(r"(?<!journal\s)\b(?:paper\s+)?doi\s*[:.]?\s*$", re.IGNORECASE),
        "explicit_doi",
    ),
)
_REPOSITORY_NAME_RE = re.compile(
    r"\b(?:osf|zenodo|dryad|mendeley(?:\s+data)?|figshare|dataverse)\b",
    re.IGNORECASE,
)
_FUNDER_REGISTRY_PREFIX = "10.13039/"
# Registrants that mint DOIs only for deposited data, code and materials:
# Zenodo, OSF projects and registrations, Figshare, Dryad, Mendeley Data
# (``10.17632/``), and Dataverse (``10.7910/DVN/``). The OSF-hosted preprint
# servers (PsyArXiv ``10.31234/osf.io/...``, SocArXiv ``10.31235``, OSF
# Preprints ``10.31219``, ...) are articles and use registrants of their own.
_DATA_REGISTRANT_RE = re.compile(
    r"10\.(?:5281/zenodo\.|17605/osf\.io/|6084/m9\.figshare\.|5061/dryad\.|17632/|7910/dvn/)",
    re.IGNORECASE,
)
_REPOSITORY_CONTEXT_RE = re.compile(
    r"\b(?:data|datasets?|code|software|materials?)\s+(?:availability|repository)\b"
    r"|\b(?:data|datasets?|code|software|materials?)\s+(?:are|is)\s+"
    r"(?:available|deposited|archived|hosted)\b"
    r"|\brepository\s+(?:doi|record|link|url)\s*[:.]?",
    re.IGNORECASE,
)
_FRONT_MATTER_SECTIONS = frozenset(
    {
        CanonicalSection.TITLE.value,
        CanonicalSection.ABSTRACT.value,
        CanonicalSection.KEYWORDS.value,
    }
)


# What a template prints where the DOI will stand ("10.1073/pnas.XXXXXXXXXX").
_PLACEHOLDER_RE = re.compile(r"x{4}|n{4}", re.IGNORECASE)


def _canonical_doi(value: str | None) -> str | None:
    normalized = normalize_doi(value)
    if not normalized or _PLACEHOLDER_RE.search(normalized):
        return None
    return normalized.casefold()


def doi_sha256(value: str) -> str:
    return hashlib.sha256(value.casefold().encode("utf-8")).hexdigest()


# Publishers print the resolver host with or without ``www.``; without it the
# label in front ("Journal DOI: www.doi.org/…") is left stranded on the prefix
# and every marker pattern below misses.
_DOI_HOST = r"(?:https?://)?(?:www\.)?(?:dx\.)?doi\.org/"
_EMPTY_REGISTRATION_RE = re.compile(
    rf"\s*(?:not\s+applicable|none|n/?a)\s*[.;|]?\s*doi\s*:\s*(?:{_DOI_HOST})?\s*",
    re.IGNORECASE,
)
# Some journals put the publication history and a bare DOI at the very
# end, after the reference list, without opening a new section.
_ARTICLE_DATE = r"(?:(?:\d{1,2}\s+[^\W\d_]+|[^\W\d_]+\s+\d{1,2},?)\s+(?:19|20)\d{2})"
_PUBLICATION_HISTORY_RE = re.compile(
    rf"\s*(?:submitted|received):?\s+{_ARTICLE_DATE}\s+accepted:?\s+{_ARTICLE_DATE}\s+"
    rf"published(?:\s+online)?:?\s+{_ARTICLE_DATE}\s+(?:doi:\s*|{_DOI_HOST})?",
    re.IGNORECASE,
)


def _marker_kind(text: str, start: int) -> str:
    prefix = text[max(0, start - 100) : start]
    if re.search(rf"journal\s+doi\s*[:.]?\s*{_DOI_HOST}\s*$", prefix, re.IGNORECASE):
        return "journal_doi"
    marker_prefix = re.sub(rf"{_DOI_HOST}\s*$", "", prefix, flags=re.IGNORECASE)
    for pattern, kind in _NON_SELF_MARKERS:
        if pattern.search(marker_prefix):
            return kind
    for pattern, kind in _SELF_MARKERS:
        if pattern.search(marker_prefix):
            return kind
    if re.search(rf"{_DOI_HOST}\s*$", prefix, re.IGNORECASE):
        return "doi_url"
    return "bare"


# A citation line that opens with the publication year ("2017. Proc Soc 2,
# 20:1-15. https://doi.org/…", printed as a running header above the title) is
# the article citing itself, not item 2017 of a numbered list.
_YEAR_LED_CITATION_RE = re.compile(r"^\s*(?:19|20)\d{2}[.)]\s")


# A source note that introduces a citation ("From: Moher D, … (2009) …").
_SOURCE_NOTE_RE = re.compile(
    r"^\s*(?:(?:adapted|reproduced|reprinted|modified)\s+)?(?:from|source)\s*:?\s*",
    re.IGNORECASE,
)
# The article's own citation, which reads like any other.
_SELF_CITATION_RE = re.compile(
    r"\b(?:cite\s+(?:this|as)\b|cite\s*:|how\s+to\s+cite|please\s+cite"
    r"|(?:recommended|suggested)\s+citation|citation\s*:)",
    re.IGNORECASE,
)
# The cue that opens the article's own citation block, which may print the DOI
# sentences later: "How to cite this article: Author A. Title [version 2; peer
# review: 1 approved]. Journal 2026, 6:335 https://doi.org/…" (F1000-family
# platforms), "Please cite this article as: …", or a line opening "Citation:
# Journal (2019) 129:467-486. https://doi.org/…". A referee report's "How to
# cite this report" names the report, not the article.
#
# The strong form names this article wherever it is printed: "How to cite this
# article", or a line opening "Cite this article" / "To cite this article"
# (a back-matter "How to cite this article" block names the article on its
# last page). The weak form is also how a methods section asks readers to cite
# software or a task ("please cite this paper as follows"), and how back matter
# introduces a companion paper or dataset ("Citation: …"), so it names the
# article only in the front matter.
_STRONG_CITATION_CUE_RE = re.compile(
    r"\bhow\s+to\s+cite\s+this\s+(?:article|paper|preprint|chapter|work)\b"
    r"|^\W*(?:to\s+)?cite\s+this\s+(?:article|paper|preprint|chapter)\b",
    re.IGNORECASE,
)
_WEAK_CITATION_CUE_RE = re.compile(
    r"\b(?:cite\s+this\s+(?:article|paper|preprint|chapter)"
    r"|please\s+cite\s+(?:in\s+press\s+)?as"
    r"|(?:recommended|suggested)\s+citation)\b"
    r"|^\s*citation\s*:",
    re.IGNORECASE,
)


# A reference entry's tail, split from it into a sentence of its own, opens
# with the DOI label, a URL or the DOI, a page range or volume, or in lower case.
_TAIL_OPENING_RE = re.compile(r"(?:doi\b|https?://|www\.|10\.\d)", re.IGNORECASE)
# A line that is only the DOI label or resolver host and the DOI ("DOI: …",
# "https://doi.org/…"): how a paper prints its own DOI as much as how a
# reference entry ends, so it is not read as a tail.
_LONE_DOI_LINE_RE = re.compile(
    rf"(?:doi\s*[:.]?\s*(?:{_DOI_HOST})?|{_DOI_HOST})\s*10\.\d{{4,9}}/\S+\s*",
    re.IGNORECASE,
)


def _reads_as_reference_tail(text: str) -> bool:
    """Whether *text* is the end of a reference entry split from its start.

    "131-138. Doi: …" or "prevalence rates. Clin J. (2018) 18:38–44. doi: …":
    no prose sentence opens that way. A line holding nothing but the labelled
    DOI is not a tail: a paper prints its own DOI that way too, after cover
    pages as much as on its first page.
    """
    opening = text.lstrip()
    if not opening or _LONE_DOI_LINE_RE.fullmatch(opening):
        return False
    return bool(
        _TAIL_OPENING_RE.match(opening)
        or opening[0].isdigit()
        or opening[0] in "(["
        or opening[0].islower()
    )


def _reads_as_citation(text: str) -> bool:
    """Whether *text* is a bibliographic citation (an author-date or numbered entry).

    A figure's source note is one too once its "From:" label is set aside. The
    article citing itself ("Cite this article: …", "Citation: …") is not.
    """
    if _SELF_CITATION_RE.search(text):
        return False
    return _looks_like_terminal_reference_start(_SOURCE_NOTE_RE.sub("", text, count=1))


def _in_front_matter(
    *, source_kind: str, section_type: str | None, page: int | None, front_block: bool
) -> bool:
    """Where a paper names itself: the page furniture, the title, abstract and
    keywords sections, pages 1-2, and an unpaged input's front block."""

    return (
        source_kind in {"header", "footer"}
        or str(section_type or "").casefold() in _FRONT_MATTER_SECTIONS
        or (page is not None and page <= 2)
        or front_block
    )


def _leading_notice(text: str, start: int) -> str | None:
    """Which front-page notice, if any, still owns the DOI at *start*?"""
    registration = _REGISTRATION_LABEL_RE.match(text)
    if not registration and not _RELATED_ARTICLE_LABEL_RE.match(text):
        return None
    first = _DOI_RE.search(text, 0, start)
    between = text[first.end() if first else 0 : start]
    if _ARTICLE_FIELD_RE.search(between) or (first and _SELF_CITATION_RE.search(between)):
        return None
    if not registration:
        return "related"
    # "Trial registration: not applicable. DOI: ..." is two fields. A
    # registration naming a registry or protocol keeps its DOI.
    if _EMPTY_REGISTRATION_RE.fullmatch(text, registration.end(), start):
        return None
    return "registration"


def _candidate_from_match(
    text: str,
    match: re.Match[str],
    *,
    raw: str,
    source_kind: str,
    page: int | None,
    section_id: int | None,
    section_type: str | None,
    region_index: int | None,
    region_type: str | None,
    text_id: int | None,
    repeated_count: int = 0,
    front_block: bool = False,
) -> DoiCandidate | None:
    normalized = _canonical_doi(match.group(0))
    if normalized is None:
        return None
    marker_kind = _marker_kind(text, match.start())
    lowered = text.casefold()
    # A repository name inside this DOI is not context: PsyArXiv's
    # 10.31234/osf.io/... names OSF in the identifier itself. Another DOI in the
    # sentence still is (a Zenodo DOI beside it marks a software citation).
    context = text.replace(match.group(0), " ")
    section_value = str(section_type or "").casefold()
    # A DOI label outside the front matter is how a cited work's DOI is printed.
    in_front = _in_front_matter(
        source_kind=source_kind, section_type=section_value, page=page, front_block=front_block
    )
    publication_history = (
        source_kind == "sentence"
        and region_type == "text"
        and _PUBLICATION_HISTORY_RE.fullmatch(text, 0, match.start())
        and not text[match.end() :].strip()
    )

    notice = _leading_notice(text, match.start())
    rejection_reason = None
    if (
        (section_value == CanonicalSection.REFERENCES.value and not publication_history)
        or (_REFERENCE_PREFIX_RE.match(text) and not _YEAR_LED_CITATION_RE.match(text))
        or notice == "related"
        or marker_kind == "reference_doi"
    ):
        semantic_context = "reference"
        rejection_reason = "reference_candidate"
        tier = 0
    elif marker_kind in {"parent_doi", "component_doi"}:
        semantic_context = "parent_or_component"
        rejection_reason = "component_candidate"
        tier = 0
    elif marker_kind == "data_doi" or notice == "registration":
        semantic_context = "data_or_code"
        rejection_reason = "data_or_code_candidate"
        tier = 0
    elif normalized.startswith(_FUNDER_REGISTRY_PREFIX):
        # 10.13039 is Crossref's Funder Registry registrant: these identify a
        # funding body, never an article, and are printed bare inside funding
        # statements where they otherwise land in the front-matter tier.
        semantic_context = "funder_registry"
        rejection_reason = "funder_registry_candidate"
        tier = 0
    elif marker_kind in {"article_doi", "please_cite_as", "abstract_citation_id"}:
        semantic_context = "article_self"
        tier = EXPLICIT_SELF_ID
    elif (
        section_value == CanonicalSection.OPEN_DATA.value
        or _REPOSITORY_NAME_RE.search(context)
        or _REPOSITORY_CONTEXT_RE.search(context)
        or _DATA_REGISTRANT_RE.match(normalized)
    ):
        semantic_context = "data_or_code"
        rejection_reason = "data_or_code_candidate"
        tier = 0
    elif (
        section_value in {CanonicalSection.FIGURE.value, CanonicalSection.TABLE.value}
        or _COMPONENT_SUFFIX_RE.search(normalized)
        or _COMPONENT_LABEL_RE.search(_SUPPLEMENT_ISSUE_RE.sub(" ", lowered))
    ):
        semantic_context = "parent_or_component"
        rejection_reason = "component_candidate"
        tier = 0
    elif publication_history:
        marker_kind = "publication_history"
        semantic_context = "article_self"
        tier = EXPLICIT_SELF_ID
    elif marker_kind == "explicit_doi" and in_front:
        semantic_context = "article_self"
        tier = EXPLICIT_SELF_ID
    elif marker_kind == "explicit_doi":
        # A DOI label outside the front matter never outranks the front matter,
        # but it can still name the paper as the only DOI left standing (a
        # preprint's "shared as a preprint …, doi: …" note), unless it is a
        # cited work's DOI: in a citation or in the tail of a reference entry.
        cited = _reads_as_citation(text) or _reads_as_reference_tail(text)
        semantic_context = "cited_work" if cited else "labelled_body"
        tier = UNCONTESTED_UNTYPED
    elif marker_kind == "citation":
        semantic_context = "article_self"
        tier = FRONT_MATTER_OR_REPEATED_FURNITURE
    elif source_kind in {"header", "footer"}:
        semantic_context = "repeated_furniture" if repeated_count > 1 else "structural_furniture"
        tier = FRONT_MATTER_OR_REPEATED_FURNITURE
    elif in_front:
        semantic_context = "front_matter"
        tier = FRONT_MATTER_OR_REPEATED_FURNITURE
    else:
        semantic_context = "untyped"
        tier = UNCONTESTED_UNTYPED

    if marker_kind == "journal_doi" and rejection_reason is None:
        semantic_context = "journal_identity"
        tier = UNCONTESTED_UNTYPED
    # No DOI ends in a slash. One that does ran on into the next field, as when
    # a line join glues the ISSN line under a DOI onto it ("…04.006" +
    # "1234-5678/© 2026 The Authors").
    if rejection_reason is None and normalized.endswith("/"):
        semantic_context = "line_join_overrun"
        rejection_reason = LINE_JOIN_OVERRUN
        tier = 0

    return DoiCandidate(
        raw=raw,
        normalized=normalized,
        source_kind=source_kind,
        page=page,
        section_id=section_id,
        section_type=section_type,
        region_index=region_index,
        region_type=region_type,
        text_id=text_id,
        marker_kind=marker_kind,
        repeated_header_footer_count=repeated_count,
        semantic_context=semantic_context,
        selection_tier=tier,
        rejection_reason=rejection_reason,
    )


# OCR sometimes wraps a DOI between the ``10.`` and its registrant digits
# ("https://doi.org/10. 1016/j.lanwpc.2023. 100933"), which every bridge in
# ``consolidate_text`` misses because they all require an intact ``10.\d{4,9}/``.
# Close that one gap only when an explicit DOI marker sits immediately in front
# of it and real registrant digits plus the path slash follow, so ordinary prose
# containing "10." can never be joined into a fabricated identifier.
_DOI_REGISTRANT_WRAP_RE = re.compile(
    rf"((?:{_DOI_HOST}|\bdoi\s*[:.]?[ \t]*)10\.)[ \t]*\r?\n?[ \t]*(?=\d{{4,9}}/)",
    re.IGNORECASE,
)


_DOI_RUN_RE = re.compile(r"\b10\.\d{4,9}/\S*")
_DOI_HYPHEN_WRAP_RE = re.compile(
    r"(10\.\d{4,9}/[-._;()/:A-Za-z0-9]*-)\s+"
    r"([-._;()/:A-Za-z0-9]*[\d.][-._;()/:A-Za-z0-9]*)"
)


def _repair_doi_text(text: str) -> str:
    # Typeset hyphens end the DOI pattern early: read them as ASCII inside a
    # DOI-shaped run, before the wrap repairs below look for a trailing hyphen.
    has_10_dot = "10." in text
    if has_10_dot:
        text = _DOI_RUN_RE.sub(lambda m: m.group().translate(DOI_HYPHENS), text)
    # Bridge the registrant wrap first: the downstream ``consolidate_text``
    # bridges (dot wrap, slash-space) only engage on an intact registrant.
    bridged = _DOI_REGISTRANT_WRAP_RE.sub(r"\1", text) if has_10_dot else text
    cleaned = fix_ocr_artifacts(bridged)
    if "10." in cleaned and "-" in cleaned:
        return _DOI_HYPHEN_WRAP_RE.sub(r"\1\2", cleaned)
    return cleaned


# The repairs are local, so the source and the repaired text are walked in step
# and only the stretch around each repair is diffed: SequenceMatcher over a
# whole footnote or text-layer line is quadratic in its length. A stretch ends
# where _RESYNC_RUN characters agree again: the first such run in a window that
# widens up to _RESYNC_WIDTH, else the nearest agreement within _RESYNC_REACH.
# The nearest, never the longest: the longest is often a later repeat (a second
# DOI under the same resolver and registrant, a run of spaces), which would
# turn everything before it into one replacement.
_RESYNC_RUN = 8
_RESYNC_WIDTH = 64
_RESYNC_REACH = 512
# Runs of the control characters fix_ocr_artifacts deletes (STX aside, which
# can become a hyphen) are set aside before the walk, which cannot see across
# a long one.
_DELETED_RUN_RE = re.compile(rf"(?:(?!\x02){CONTROL_CHAR_RE.pattern}){{{_RESYNC_WIDTH},}}")
_LONG_SPACE_RE = re.compile(rf"\s{{{_RESYNC_WIDTH},}}")

_Opcode = tuple[str, int, int, int, int]


def _shifted(ops: Sequence[_Opcode], i: int, j: int) -> list[_Opcode]:
    return [(tag, i + a1, i + a2, j + b1, j + b2) for tag, a1, a2, b1, b2 in ops]


def _telling(run: str) -> bool:
    """Whether *run* has three different characters besides whitespace.

    Only an agreement on such a run resyncs the walk: a run of spaces or dots
    agrees with any other.
    """

    return len({char for char in run if not char.isspace()}) >= 3


def _nearest_agreement(a: str, b: str) -> tuple[int, int] | None:
    """Offsets of a ``_RESYNC_RUN``-character run in both *a* and *b*, least far into the two."""

    best: tuple[int, int] | None = None
    for k in range(len(b) - _RESYNC_RUN + 1):
        reach = len(a) if best is None else sum(best) - k + _RESYNC_RUN - 1
        if reach < _RESYNC_RUN:
            break
        run = b[k : k + _RESYNC_RUN]
        if not _telling(run):
            continue
        at = a.find(run, 0, reach)
        if at >= 0:
            best = (at, k)
    return best


def _repaired_stretch(source: str, i: int, cleaned: str, j: int) -> tuple[list[_Opcode], int, int]:
    """Opcodes from ``source[i]`` and ``cleaned[j]``, which differ, to where the two agree again."""

    width = _RESYNC_RUN * 2
    while True:
        ops = SequenceMatcher(
            None, source[i : i + width], cleaned[j : j + width], autojunk=False
        ).get_opcodes()
        if i + width >= len(source) and j + width >= len(cleaned):
            return _shifted(ops, i, j), len(source), len(cleaned)
        for index, (tag, a1, a2, b1, _b2) in enumerate(ops):
            if tag == "equal" and a2 - a1 >= _RESYNC_RUN and _telling(source[i + a1 : i + a2]):
                return _shifted(ops[:index], i, j), i + a1, j + b1
        if width >= _RESYNC_WIDTH:
            break
        width *= 2
    a, b = source[i : i + _RESYNC_REACH], cleaned[j : j + _RESYNC_REACH]
    found = _nearest_agreement(a, b)
    if found is not None:
        before = SequenceMatcher(None, a[: found[0]], b[: found[1]], autojunk=False)
        return _shifted(before.get_opcodes(), i, j), i + found[0], j + found[1]
    if i + _RESYNC_REACH >= len(source) and j + _RESYNC_REACH >= len(cleaned):
        return (
            _shifted(SequenceMatcher(None, a, b, autojunk=False).get_opcodes(), i, j),
            len(source),
            len(cleaned),
        )
    # A wrap or URL bridge took out a whitespace run the window cannot see
    # past: it is deleted whole, and no alignment of the window crosses one
    # the repaired text lacks.
    if not b[0].isspace() and (run := _LONG_SPACE_RE.match(source, i)):
        return [("delete", i, run.end(), j, j)], run.end(), j
    space = _LONG_SPACE_RE.search(source, i, i + width + _RESYNC_WIDTH)
    cut = len(source)
    if space is not None and not _LONG_SPACE_RE.search(cleaned, j, j + width + _RESYNC_WIDTH):
        cut = space.start()
    # Nothing agrees within reach (a ligature in every word, a script NFC
    # composes): keep what the window aligned, through its last equal run,
    # one that could resync the walk if there is such a run.
    equal = [index for index, op in enumerate(ops) if op[0] == "equal" and i + op[2] <= cut]
    telling = [index for index in equal if _telling(source[i + ops[index][1] : i + ops[index][2]])]
    if telling or equal:
        last = (telling or equal)[-1]
        _tag, _a1, a2, _b1, b2 = ops[last]
        return _shifted(ops[: last + 1], i, j), i + a2, j + b2
    a2, b2 = min(width, len(source) - i), min(width, len(cleaned) - j)
    if i < cut < i + a2:
        a2 = cut - i
        b2 = min(a2, b2)
    return [("replace", i, i + a2, j, j + b2)], i + a2, j + b2


def _repair_opcodes(source: str, cleaned: str) -> list[_Opcode]:
    """``SequenceMatcher`` opcodes from *source* to *cleaned*, diffed one repair at a time."""

    ops: list[_Opcode] = []
    i = j = 0
    while i < len(source) and j < len(cleaned):
        k = 0
        while i + k < len(source) and j + k < len(cleaned) and source[i + k] == cleaned[j + k]:
            k += 1
        if k:
            ops.append(("equal", i, i + k, j, j + k))
            i, j = i + k, j + k
            continue
        stretch, i, j = _repaired_stretch(source, i, cleaned, j)
        ops.extend(stretch)
    if i < len(source):
        ops.append(("delete", i, len(source), j, j))
    elif j < len(cleaned):
        ops.append(("insert", i, i, j, len(cleaned)))
    return ops


def _cleaned_char_source_ranges(source: str, cleaned: str) -> list[tuple[int, int]]:
    """Map each cleaned character to its source interval for receipt provenance."""

    if cleaned == source:
        return [(index, index + 1) for index in range(len(source))]
    # Diffed without its long runs of deleted control characters.
    kept = [0]
    for run in _DELETED_RUN_RE.finditer(source):
        kept.extend(run.span())
    kept.append(len(source))
    spans = list(zip(kept[::2], kept[1::2], strict=True))
    shown = "".join(source[start:end] for start, end in spans)
    ranges: list[tuple[int, int]] = [(0, 0)] * len(cleaned)
    for tag, source_start, source_end, clean_start, clean_end in _repair_opcodes(shown, cleaned):
        clean_length = clean_end - clean_start
        source_length = source_end - source_start
        if tag == "equal":
            for offset in range(clean_length):
                source_index = source_start + offset
                ranges[clean_start + offset] = (source_index, source_index + 1)
        elif clean_length:
            for offset in range(clean_length):
                interval_start = source_start + (offset * source_length) // clean_length
                interval_end = (
                    source_start + ((offset + 1) * source_length + clean_length - 1) // clean_length
                )
                ranges[clean_start + offset] = (interval_start, interval_end)
    if len(spans) == 1:
        return ranges
    positions = [index for start, end in spans for index in range(start, end)]
    positions.append(len(source))
    return [
        (positions[start], positions[end - 1] + 1 if end > start else positions[start])
        for start, end in ranges
    ]


def _raw_source_match(
    source: str,
    match: re.Match[str],
    source_ranges: list[tuple[int, int]],
) -> str:
    if match.start() >= len(source_ranges) or match.end() <= match.start():
        return match.group(0)
    start = source_ranges[match.start()][0]
    end = source_ranges[match.end() - 1][1]
    if end <= start:
        return match.group(0)
    return source[start:end]


def _candidates_from_text(text: str, **provenance) -> list[DoiCandidate]:
    source = text or ""
    if not source:
        return []
    # Fast necessary-condition gate: on pure ASCII text without control chars,
    # _repair_doi_text cannot synthesize "10.", "." or "/" where none existed.
    if source.isascii() and (
        "/" not in source
        or "." not in source
        or ("10" not in source and not CONTROL_CHAR_RE.search(source))
    ):
        return []
    cleaned = _repair_doi_text(source)
    matches = tuple(_DOI_RE.finditer(cleaned))
    if not matches:
        return []
    source_ranges = _cleaned_char_source_ranges(source, cleaned)
    return [
        candidate
        for match in matches
        if (
            candidate := _candidate_from_match(
                cleaned,
                match,
                raw=_raw_source_match(source, match, source_ranges),
                **provenance,
            )
        )
        is not None
    ]


def _publication_table_doi_candidates(contents) -> list[DoiCandidate]:
    """Recover a publisher's identity box above one selected article title.

    Layout models sometimes call the journal's masthead a table. Require spatial
    ownership, complete OCR, one explicit DOI, an ISSN and publication furniture; ordinary data,
    literature-review tables and ambiguous multi-record pages remain excluded.
    """
    resolution = getattr(contents, "front_matter_resolution", None)
    if resolution is None or resolution.selected_block_id is None:
        return []
    by_id = {candidate.candidate_id: candidate for candidate in resolution.candidates}
    selected = next(
        (block for block in resolution.blocks if block.block_id == resolution.selected_block_id),
        None,
    )
    if selected is None:
        return []
    titles = [
        by_id[key]
        for key in selected.title_candidate_ids
        if key in by_id and by_id[key].page is not None and by_id[key].bbox is not None
    ]
    if not titles:
        return []
    page = min(candidate.page for candidate in titles)
    top = min(candidate.bbox[1] for candidate in titles if candidate.page == page)
    for block in resolution.blocks:
        if block.block_id == selected.block_id:
            continue
        pages = {by_id[key].page for key in block.candidate_ids if key in by_id}
        if not pages or None in pages or page in pages:
            return []

    candidates = []
    for region in getattr(contents, "region_summaries", ()):
        if region.label != "table" or region.page != page or region.bbox is None:
            continue
        if region.bbox[3] > top:
            continue
        # A captioned table is a document object, even when its cells contain
        # publication metadata. It is not the article's masthead.
        if any(
            table.caption
            and any(p.page_no == page and p.bbox == region.bbox for p in table.provenance)
            for table in getattr(contents, "tables", ())
        ):
            continue
        # The compact summary may be truncated at 200 characters. Only complete
        # retained OCR can establish that a publisher box has one DOI. Using it
        # also recovers evidence from a one-row box dropped by the table parser,
        # without inventing an additional scientific table in the public export.
        raw = region.canonical_ocr_content or region.raw_ocr_content
        if not raw or len(raw) > 2000:
            continue
        text = re.sub(r"<[^>]*>", "\n", raw)
        # Journal identifiers belong to the serial, even in an otherwise owned
        # publisher box. Keep the label intact before restoring field breaks.
        if re.search(r"\bjournal\s+doi\s*[:.]", text, re.IGNORECASE):
            continue
        # OCR can concatenate masthead lines, including a year immediately
        # followed by DOI. Restore boundaries only at explicit field labels.
        text = re.sub(
            r"(?<!\n)(?=DOI\s*:\s*10\.\d{4,9}/|Article\s+Number\s*:"
            r"|(?:e[- ]?)?ISSN\s*:?\s*\d{4}[- ]\d{3}[\dX]"
            r"|Copyright\s*(?:©|\(c\)|\d{4}))",
            "\n",
            text,
            flags=re.IGNORECASE,
        )
        if len(re.findall(r"\bDOI\s*:\s*10\.\d{4,9}/", text, re.IGNORECASE)) != 1:
            continue
        if not re.search(r"\b(?:e[- ]?)?ISSN\s*:?\s*\d{4}[- ]\d{3}[\dX]\b", text, re.IGNORECASE):
            continue
        if not re.search(
            r"\b(?:Vol(?:ume)?\.?\s*\d|Copyright\b|Article\s+Number\s*:)", text, re.IGNORECASE
        ):
            continue
        found = _candidates_from_text(
            text,
            source_kind="publication_region",
            page=page,
            section_id=region.section_id,
            section_type=None,
            region_index=region.index,
            region_type="publication_metadata",
            text_id=None,
        )
        # A second bare/linked DOI still makes this box ambiguous. Do not select
        # a favourite just because only one candidate has the explicit marker.
        if len({candidate.normalized.casefold() for candidate in found}) == 1:
            candidates.extend(found)
    return candidates


def _sentence_region_index(sentence) -> int | None:
    """Index of the layout region that began the sentence's paragraph.

    Together with the sentence's page it must name an ``extraction.regions``
    row. A paragraph joined across a page break assigns its later sentences to
    the page they were printed on, where that region does not exist, so those
    sentences get None.
    """
    region_meta = sentence.region_meta or {}
    region_page = region_meta.get("region_page")
    if region_page is None or region_page != sentence.page_number:
        return None
    return region_meta.get("region_index")


_UNCLASSIFIED_FRONT_SECTIONS = frozenset({None, CanonicalSection.UNKNOWN, CanonicalSection.TITLE})


def _pageless_front_block_end(contents, section_map) -> int | None:
    """First text id after the front block of an input without pages.

    Native parses (DOCX, ePub, HTML, JATS) give no sentence a page, so "page 1
    or 2" cannot mark their title page. The front block is the unclassified
    text (the Root section, a title heading) before the first sentence of a
    classified section, usually the Abstract. Without a classified section
    there is no bound, and nothing counts.
    """

    if not contents.sentences or any(s.page_number is not None for s in contents.sentences):
        return None
    classified = [
        sentence.text_id
        for sentence in contents.sentences
        if (section := section_map.get(sentence.section_id)) is not None
        and section.section_type not in _UNCLASSIFIED_FRONT_SECTIONS
    ]
    return min(classified, default=None)


def _section_type(section, page: int | None) -> str | None:
    """The section's type, taking a section headed "References" as one after page 2.

    The classifier can leave a reference list's section untyped; its heading
    still says what it is. On pages 1 and 2 the heading may not be printed:
    the parser names the section of a box the layout labels as reference text,
    such as the paper's own "Cite as" box, "References", and the paper's DOI in
    it must stay the paper's. There the section keeps its own type.
    """
    if section is None:
        return None
    if (
        (page is None or page > 2)
        and section.section_type != CanonicalSection.REFERENCES
        and _REF_HEADER_RE.match(section.header or "")
    ):
        return CanonicalSection.REFERENCES.value
    return section.section_type.value if section.section_type else None


# Contexts a self-citation cue does not promote: a DOI that reads as a cited
# work's, or a journal's own DOI.
_NOT_PROMOTED_CONTEXTS = frozenset({"cited_work", "journal_identity"})
# How many sentences after its cue a citation block may print its DOI: an
# F1000 "How to cite this article: … [version 2; …]" prints it two sentences
# on, and a "Citation:" line whose title holds full stops three.
_CITATION_BLOCK_SENTENCES = 3
# A sentence naming another work ("This is a commentary on https://doi.org/…",
# "See Comment page 12 https://doi.org/…") ends the citation block before its
# DOI: the block printed none of its own.
_ANOTHER_WORK_RE = re.compile(
    r"\b(?:(?:commentary|comments?)\s+on"
    r"|(?:reply|response|rebuttal)\s+to"
    r"|(?:retraction|correction|erratum|corrigendum)\s+(?:to|of|for)"
    r"|original\s+(?:article|paper|research|publication)"
    r"|linked\s+(?:article|paper)"
    r"|refers?\s+to"
    r"|see\s+(?:also|(?:online\s*/\s*)?comments?))\b"
    r"|\blinked\s*:"
    r"|(?<!-)\brelated\s+(?:article|content|commentary)\b|\brelated\s*:",
    re.IGNORECASE,
)


def _citation_cue(text: str) -> tuple[re.Match[str] | None, bool]:
    """The self-citation cue in *text*, and whether it is the strong form."""

    strong = _STRONG_CITATION_CUE_RE.search(text)
    if strong is not None:
        return strong, True
    return _WEAK_CITATION_CUE_RE.search(text), False


def _promote_self_citation(
    sentence,
    found: list[DoiCandidate],
    open_cues: dict[tuple[int | None, int | None], tuple[bool, int]],
    *,
    in_front: bool,
) -> list[DoiCandidate]:
    """Make the first DOI after a self-citation cue an explicit self-identification.

    The cue (``_citation_cue``) opens the article's citation block in
    its paragraph, and the block's first DOI is the article's, in the cue's own
    sentence or a later one: a version-2 F1000 article prints "How to cite this
    article: … [version 2; …]", then its ``.2`` DOI two sentences on, then
    "First published: … ….1". *open_cues* maps the paragraphs whose cue no
    DOI has followed yet to whether the cue is the strong form and how many
    more sentences the block may run; a sentence naming another work ends it.
    The first DOI closes the block; it is promoted to tier 3 unless it is
    rejected, already tier 3, or reads as another work's, or the cue is the
    weak form and the DOI is printed outside the front matter (*in_front*).
    """

    text = sentence.text or ""
    key = (sentence.section_id, sentence.paragraph_id)
    cue, strong = _citation_cue(text)
    carried = open_cues.pop(key, None)
    if (
        carried is not None
        and cue is None
        and (_ANOTHER_WORK_RE.search(text) or _RELATED_ARTICLE_LABEL_RE.match(text))
    ):
        return found
    target = None
    if carried is not None and found:
        target = 0
        strong = carried[0]
    elif cue is None:
        if carried is not None and carried[1] > 1:
            open_cues[key] = (carried[0], carried[1] - 1)
        return found
    else:
        position = 0
        for index, candidate in enumerate(found):
            at = text.find(candidate.raw, position)
            if at < 0:
                # A DOI the sentence does not spell as read: which DOI
                # follows the cue is unknown, so none is promoted.
                return found
            if at >= cue.end():
                target = index
                break
            position = at + len(candidate.raw)
    if target is None:
        open_cues[key] = (strong, _CITATION_BLOCK_SENTENCES)
        return found
    first = found[target]
    if (
        not (strong or in_front)
        or first.rejection_reason is not None
        or first.selection_tier >= EXPLICIT_SELF_ID
        or first.semantic_context in _NOT_PROMOTED_CONTEXTS
    ):
        return found
    promoted = list(found)
    promoted[target] = replace(
        first,
        marker_kind="self_citation",
        semantic_context="article_self",
        selection_tier=EXPLICIT_SELF_ID,
    )
    return promoted


# The DOI label alone, as the text before a DOI that opens its sentence ("doi:", "DOI: https://doi.org/").
_DOI_LABEL_OPENING_RE = re.compile(rf"\W*doi\s*[:.]?\s*(?:{_DOI_HOST})?\s*", re.IGNORECASE)


def _promote_before_citation_cue(
    text: str, found: list[DoiCandidate], following: list[str]
) -> list[DoiCandidate]:
    """Make a labelled DOI that the article's citation cue follows a self-identification.

    Some journals print the article's DOI once, after the reference list and
    directly above the citation block:

        doi:10.1234/2222-3333-7-15
        Cite this article as: Doe et al.: A study. Journal 2012 7:15.

    The parse leaves that line in the reference list's section, where a DOI is
    a cited work's, and the block prints no DOI after its cue for
    ``_promote_self_citation`` to take. The DOI of *text* is promoted to tier
    3 when its label opens the sentence (a DOI that closes a reference entry,
    "… 2019;12:34-9. doi:…", follows the entry instead), the strong cue
    (``_citation_cue``) is the next thing printed, in the same sentence or
    opening the next one (*following* holds the texts of the sentences after
    this one), and the block prints no DOI of its own within its reach: one
    that does names the article with that DOI.
    """

    if not found:
        return found
    last = found[-1]
    if (
        last.marker_kind != "explicit_doi"
        or last.rejection_reason not in (None, "reference_candidate")
        or last.selection_tier >= EXPLICIT_SELF_ID
    ):
        return found
    at = text.rfind(last.raw)
    if at < 0 or not _DOI_LABEL_OPENING_RE.fullmatch(text[:at]):
        return found
    rest = text[at + len(last.raw) :].lstrip(" \t\r\n.;,")
    block = list(following[: _CITATION_BLOCK_SENTENCES + 1])
    if not rest:
        if not block:
            return found
        rest = block.pop(0).lstrip()
    else:
        block = block[:_CITATION_BLOCK_SENTENCES]
    cue = _STRONG_CITATION_CUE_RE.match(rest)
    if cue is None or _DOI_RE.search(" ".join([rest[cue.end() :], *block])):
        return found
    promoted = list(found)
    promoted[-1] = replace(
        last,
        marker_kind="self_citation",
        semantic_context="article_self",
        selection_tier=EXPLICIT_SELF_ID,
        rejection_reason=None,
    )
    return promoted


def _resolve_printed_version(contents, candidates: list[DoiCandidate]) -> None:
    """Disambiguate a version history with the title's own peer-review tag.

    An earlier version PDF can list a newer version's DOI alongside its
    own. Require one title section, one printed version, and identical DOI
    stems. Repetitions elsewhere in the front matter must agree with the
    title. Never manufacture a missing DOI or override a self-citation.
    """
    title: list[int] = []
    other: set[str] = set()
    for i, candidate in enumerate(candidates):
        if candidate.selection_tier == EXPLICIT_SELF_ID:
            return
        if candidate.selection_tier < FRONT_MATTER_OR_REPEATED_FURNITURE:
            continue
        if candidate.page == 1 and candidate.section_type == CanonicalSection.TITLE.value:
            title.append(i)
        else:
            other.add(candidate.normalized)
    if len(title) < 2 or len({candidates[i].section_id for i in title}) != 1:
        return
    values = {candidates[i].normalized for i in title}
    if len(values) < 2 or len({v.rpartition(".")[0] for v in values}) != 1:
        return
    if not all(v.rpartition(".")[2].isdigit() for v in values):
        return
    from bibr.extract.title_marks import printed_review_version

    versions = {
        version
        for sentence in contents.sentences
        if sentence.page_number == 1
        and sentence.section_id == candidates[title[0]].section_id
        and (version := printed_review_version(sentence.text or ""))
    }
    if len(versions) != 1:
        return
    suffix = "." + versions.pop()
    for i in title:
        candidate = candidates[i]
        if candidate.normalized.endswith(suffix) and other.issubset({candidate.normalized}):
            candidates[i] = replace(
                candidate,
                marker_kind="printed_version",
                semantic_context="article_self",
                selection_tier=EXPLICIT_SELF_ID,
            )


def _reference_footer_lines(contents, section_map) -> set[str]:
    """Isolated reference continuations mislabelled as page footers.

    The list must continue on the following page. Require a hanging indent
    and ordinary line spacing under the preceding reference, unlike a page
    footer separated by white space or aligned with the page edge.
    """
    if not any(_LONE_DOI_LINE_RE.fullmatch(line.strip()) for line in contents.detected_footers):
        return set()
    regions = getattr(contents, "region_summaries", ()) or ()
    tails = set()
    for i, line in enumerate(regions):
        if not i or line.label != "footer" or not line.bbox or not line.content:
            continue
        text = line.content.strip()
        if not _LONE_DOI_LINE_RE.fullmatch(text):
            continue
        above = regions[i - 1]
        if (
            above.page != line.page
            or not above.bbox
            or _section_type(section_map.get(above.section_id), above.page)
            != CanonicalSection.REFERENCES.value
        ):
            continue
        x1, top, x2, bottom = line.bbox
        if (
            0 <= top - above.bbox[3] < bottom - top
            and above.bbox[0] < x1 < x2 < above.bbox[2]
            and any(
                row.page == line.page + 1 and row.section_id == above.section_id
                for row in regions[i + 1 :]
            )
        ):
            tails.add(text)
    return tails


def _post_reference_doi(contents, candidates: list[DoiCandidate]) -> DoiCandidate | None:
    """Recover a detached publication line joined to the last reference.

    Some short papers print their own DOI below the bibliography. The
    sentence parser can append that line to the last entry. Require both a
    distinct DOI already ending that entry and a separate, right-aligned
    resolver outside the reference box. Keep the sentence readings rejected.
    """
    if any(c.rejection_reason is None for c in candidates):
        return None
    resolution = getattr(contents, "front_matter_resolution", None)
    if resolution is not None and (
        resolution.selected_block_id is None or len(resolution.blocks) != 1
    ):
        return None
    refs = [
        c
        for c in candidates
        if c.source_kind == "sentence" and c.section_type == CanonicalSection.REFERENCES.value
    ]
    if len(refs) < 2:
        return None
    entry, tail = refs[-2:]
    if (
        entry.text_id != tail.text_id
        or entry.normalized == tail.normalized
        or tail.marker_kind != "doi_url"
        or tail.region_index is None
    ):
        return None
    regions = [
        r
        for r in getattr(contents, "region_summaries", ()) or ()
        if r.label not in {"header", "footer", "page_number"}
    ]
    if not regions:
        return None
    line = regions[-1]
    text = (line.content or "").strip()
    if (
        line.label != "text"
        or line.page != tail.page
        or line.section_id != tail.section_id
        or line.bbox is None
        or line.native_text_edge_cut
        or len(text) >= 200
        or not _LONE_DOI_LINE_RE.fullmatch(text)
    ):
        return None
    left, top, right, bottom = line.bbox
    height = bottom - top
    if height <= 0 or not any(
        box.label == "reference"
        and box.page == line.page
        and box.section_id == line.section_id
        and box.bbox is not None
        and box.index <= tail.region_index < line.index
        and left - box.bbox[0] > height
        and abs(right - box.bbox[2]) < height
        and top - box.bbox[3] >= height / 2
        for box in regions
    ):
        return None
    found = _candidates_from_text(
        text,
        source_kind="publication_region",
        page=line.page,
        section_id=line.section_id,
        section_type=None,
        region_index=line.index,
        region_type=line.label,
        text_id=None,
    )
    if len(found) != 1 or found[0].rejection_reason or found[0].normalized != tail.normalized:
        return None
    return replace(
        found[0],
        semantic_context="structural_furniture",
        selection_tier=FRONT_MATTER_OR_REPEATED_FURNITURE,
    )


def collect_doi_candidates(
    contents, pdf_evidence: PdfDoiEvidence | None = None
) -> tuple[DoiCandidate, ...]:
    """Collect every source-visible DOI with sentence or furniture provenance.

    With *pdf_evidence* (a PDF input) the pool also takes the DOIs the front
    pages' text layer prints outside the parsed text, and the link targets and
    document metadata as agreement-only rows; see ``_with_pdf_evidence``.
    """

    section_map = {section.section_id: section for section in contents.sections}
    front_block_end = _pageless_front_block_end(contents, section_map)
    candidates: list[DoiCandidate] = []
    open_cues: dict[tuple[int | None, int | None], tuple[bool, int]] = {}
    sentences = contents.sentences
    for position, sentence in enumerate(sentences):
        section = section_map.get(sentence.section_id)
        region_meta = sentence.region_meta or {}
        section_type = _section_type(section, sentence.page_number)
        front_block = front_block_end is not None and sentence.text_id < front_block_end
        found = _candidates_from_text(
            sentence.text,
            source_kind="sentence",
            page=sentence.page_number,
            section_id=sentence.section_id,
            section_type=section_type,
            region_index=_sentence_region_index(sentence),
            region_type=region_meta.get("region_type"),
            text_id=sentence.text_id,
            front_block=front_block,
        )
        if found:
            following = sentences[position + 1 : position + 2 + _CITATION_BLOCK_SENTENCES]
            found = _promote_before_citation_cue(
                sentence.text or "", found, [s.text or "" for s in following]
            )
        in_front = _in_front_matter(
            source_kind="sentence",
            section_type=section_type,
            page=sentence.page_number,
            front_block=front_block,
        )
        candidates.extend(_promote_self_citation(sentence, found, open_cues, in_front=in_front))

    furniture = [("header", line) for line in contents.detected_headers] + [
        ("footer", line) for line in contents.detected_footers
    ]
    counts = Counter(line.strip().casefold() for _, line in furniture)
    reference_tails = _reference_footer_lines(contents, section_map)
    in_margins: list[tuple[str, list[DoiCandidate]]] = []
    for source_kind, line in furniture:
        repeated = counts[line.strip().casefold()]
        reference = source_kind == "footer" and repeated == 1 and line.strip() in reference_tails
        found = _candidates_from_text(
            line,
            source_kind=source_kind,
            page=None,
            section_id=None,
            section_type=CanonicalSection.REFERENCES.value if reference else None,
            region_index=None,
            region_type=source_kind,
            text_id=None,
            repeated_count=repeated,
        )
        in_margins.append((line, found))
    cut_texts, cut_regions = _edge_cut_sources(contents)
    cut: set[int] = set()
    for line, found in _reject_cited_works(contents, in_margins):
        if _summary_key(line) in cut_texts:
            cut.update(id(candidate) for candidate in found)
        candidates.extend(found)
    cut.update(
        id(candidate)
        for candidate in candidates
        if candidate.source_kind == "sentence"
        and (candidate.page, candidate.region_index) in cut_regions
    )

    preparsed = getattr(contents, "preparsed_metadata", None)
    raw_doi = getattr(preparsed, "doi", None)
    structured_doi = _canonical_doi(raw_doi)
    if structured_doi:
        candidates.append(
            DoiCandidate(
                raw=str(raw_doi),
                normalized=structured_doi,
                source_kind="structured_metadata",
                page=None,
                section_id=None,
                section_type=None,
                region_index=None,
                region_type=None,
                text_id=None,
                marker_kind="structured_doi",
                repeated_header_footer_count=0,
                semantic_context="article_self",
                selection_tier=EXPLICIT_SELF_ID,
            )
        )
    candidates.extend(_publication_table_doi_candidates(contents))
    if pdf_evidence is not None:
        candidates = _with_pdf_evidence(contents, candidates, pdf_evidence, section_map)
    if publication_line := _post_reference_doi(contents, candidates):
        candidates.append(publication_line)
    candidates = _reject_page_number_overruns(candidates)
    if cut:
        candidates = _reject_edge_cuts(candidates, cut)
    _resolve_printed_version(contents, candidates)
    return tuple(candidates)


def _summary_key(text: str | None) -> str:
    """A region's text, whitespace-folded, cut to its first 150 characters.

    RegionSummary keeps the first 200 raw characters of a region; folding
    their line breaks and runs of spaces can shorten them, so both sides are
    compared on a shorter prefix that survives the fold.
    """
    return " ".join((text or "").split())[:150]


# The first page of a paper can follow some pages of a repository or publisher.
_LAST_FIRST_PAGE = 5
# The parser takes a line for a running head that only two pages have in the same place, such as
# an entry in the references of the paper and of its supplement.
_FEWEST_RUNNING_HEADS = 3


def _reject_cited_works(
    contents, in_margins: Sequence[tuple[str, list[DoiCandidate]]]
) -> list[tuple[str, list[DoiCandidate]]]:
    """Reject a DOI that the margins print once or twice, behind the first pages.

    A paper prints its own DOI on its first page, on all of them, or below its end. The
    layout model also labels the first or last line of a page "header" or "footer", mostly
    in the list of references, and the DOI in such a line is that of a cited work.
    """
    pages_of_line: defaultdict[str, set[int]] = defaultdict(set)
    last_page = 0
    for region in getattr(contents, "region_summaries", ()) or ():
        pages_of_line[_summary_key(region.content)].add(region.page)
        last_page = max(last_page, region.page)
    pages: defaultdict[str, set[int]] = defaultdict(set)
    for line, found in in_margins:
        for candidate in found:
            pages[candidate.normalized.casefold()] |= pages_of_line[_summary_key(line)]
    cited = {
        doi: max(on)
        for doi, on in pages.items()
        if 0 < len(on) < _FEWEST_RUNNING_HEADS and min(on) > _LAST_FIRST_PAGE
    }
    checked = []
    for line, found in in_margins:
        if not _SELF_CITATION_RE.search(line):
            found = [
                replace(
                    candidate,
                    semantic_context="reference",
                    selection_tier=0,
                    rejection_reason="reference_candidate",
                )
                if candidate.rejection_reason is None
                and (page := cited.get(candidate.normalized.casefold()))
                and (candidate.source_kind == "header" or page < last_page)
                else candidate
                for candidate in found
            ]
        checked.append((line, found))
    return checked


def _edge_cut_sources(contents) -> tuple[set[str], set[tuple[int, int]]]:
    """The text-layer regions whose box cut a printed line: their texts and ``(page, index)``."""
    texts: set[str] = set()
    regions: set[tuple[int, int]] = set()
    for region in getattr(contents, "region_summaries", ()) or ():
        if getattr(region, "native_text_edge_cut", False):
            texts.add(_summary_key(region.content))
            regions.add((region.page, region.index))
    texts.discard("")
    return texts, regions


# The page number a running header or footer prints after the DOI.
_GLUED_PAGE_NUMBER_RE = re.compile(r"\d{1,4}")


def _reject_page_number_overruns(candidates: list[DoiCandidate]) -> list[DoiCandidate]:
    """Reject header and footer DOIs that are another DOI with the page number glued on.

    A running footer prints the DOI and then the page number ("Volume 3 Issue 2
    10.1234/journal.00777-21 12"). Where the text layer leaves no gap the two
    read as one DOI, a different one on each page ("…00777-2112",
    "…00777-2113"), beside the DOI itself from the pages that kept the gap.
    Two or more header or footer DOIs that extend one printed DOI by digits
    alone, with ends as close together as page numbers are, are that DOI and
    its page numbers: an article has one DOI. A single longer DOI is left
    alone (it may be the full DOI and the shorter one cut, see
    ``_reject_edge_cuts``), and so are ends far apart (two misreadings of
    one DOI's last digits).
    """

    live = [c for c in candidates if c.rejection_reason is None and c.source_kind != HIDDEN_TEXT]
    furniture = _distinct_dois([c for c in live if c.source_kind in _FURNITURE_SOURCES])
    overruns: set[str] = set()
    for stem in _distinct_dois(live):
        longer = {
            value
            for value in furniture
            if value != stem
            and value.startswith(stem)
            and _GLUED_PAGE_NUMBER_RE.fullmatch(value[len(stem) :])
        }
        ends = sorted(int(value[len(stem) :]) for value in longer)
        if len(ends) >= 2 and ends[-1] - ends[0] <= 4 * len(ends):
            overruns |= longer
    if not overruns:
        return candidates
    return [
        replace(
            candidate,
            semantic_context="line_join_overrun",
            selection_tier=0,
            rejection_reason=LINE_JOIN_OVERRUN,
        )
        if candidate.rejection_reason is None and candidate.normalized.casefold() in overruns
        else candidate
        for candidate in candidates
    ]


def _reject_edge_cuts(candidates: list[DoiCandidate], cut: set[int]) -> list[DoiCandidate]:
    """Reject a DOI from a line-cutting text-layer region that another DOI extends.

    The region's box ended the printed line mid-token, so a DOI there that a
    longer candidate extends by an end a cut can lose (a few characters, see
    _LOST_END_RE) is that DOI cut short ("10.1177/117793222311603" beside
    "10.1177/11779322231160397") and must never outrank it. Extensions with
    letters past that (a figure's ".g001") are other DOIs and leave it alone.
    Only a longer DOI that could be the article's counts: one already rejected
    (a cited reference, a component) proves nothing about the cut one, and
    hidden text never decides against a printed candidate.
    """
    values = {
        candidate.normalized.casefold()
        for candidate in candidates
        if candidate.rejection_reason in (None, AGREEMENT_ONLY)
        and candidate.source_kind != HIDDEN_TEXT
    }
    out = []
    for candidate in candidates:
        value = candidate.normalized.casefold()
        if (
            id(candidate) in cut
            and candidate.rejection_reason is None
            and any(
                other != value
                and other.startswith(value)
                and _LOST_END_RE.match(other[len(value) :])
                for other in values
            )
        ):
            candidate = replace(
                candidate,
                semantic_context="edge_truncated",
                selection_tier=0,
                rejection_reason=EDGE_TRUNCATED,
            )
        out.append(candidate)
    return out


# Layout labels whose text a DOI inside them belongs to: a reference entry, a
# table, or a figure and its caption. The parse keeps these out of the body
# text, so their sentences carry these section types.
_REFERENCE_LABELS = frozenset({"reference", "reference_content"})
_FIGURE_LABELS = frozenset({"image", "chart", "figure_title", "header_image", "footer_image"})
# Characters that may follow a DOI without being part of the token after it.
_DOI_CLOSERS = frozenset(".,;:)]}>\"'\u2019\u201d")
_BANNER_RE = re.compile(r"\bfirst\s+published\s+as\b", re.IGNORECASE)


def _cut_unclosed(text: str) -> str:
    """*text* up to its first ``(`` that no ``)`` closes.

    A DOI's own parentheses are balanced (``…(20)30183-5``, a SICI
    ``(SICI)``). The text layer can run a DOI into an invisible neighbouring
    text run, such as ``(0123456789().,-volV)`` after the DOI line of some
    publishers, and the never-closed ``(`` is where the DOI ended.
    """
    open_at: list[int] = []
    for index, ch in enumerate(text):
        if ch == "(":
            open_at.append(index)
        elif ch == ")" and open_at:
            open_at.pop()
    return text[: open_at[0]] if open_at else text


def _region_at(regions: list, point: tuple[float, float]):
    """The smallest layout region on the page that contains *point*."""
    x, y = point
    best = None
    for region in regions:
        if region.bbox is None:
            continue
        x1, y1, x2, y2 = region.bbox
        if x1 - 2 <= x <= x2 + 2 and y1 - 2 <= y <= y2 + 2:
            area = (x2 - x1) * (y2 - y1)
            if best is None or area < best[0]:
                best = (area, region)
    return best[1] if best is not None else None


def _region_context(region, section_map) -> tuple[int | None, str | None]:
    """Section id and type a DOI printed inside *region* gets, as its sentences would."""
    if region is None:
        return None, None
    if region.label in _REFERENCE_LABELS:
        return region.section_id, CanonicalSection.REFERENCES.value
    if region.label == "table":
        return region.section_id, CanonicalSection.TABLE.value
    if region.label in _FIGURE_LABELS:
        return region.section_id, CanonicalSection.FIGURE.value
    section = section_map.get(region.section_id)
    if section is None or section.section_type is None:
        return region.section_id, None
    return region.section_id, section.section_type.value


def _text_layer_candidates(
    line: TextLayerLine, regions: list, section_map
) -> list[tuple[DoiCandidate, str]]:
    """Candidates of one text-layer line, each with the text after it on the line.

    Each takes the context of the layout region it is printed in, so a DOI in a
    reference entry, a table or a figure is rejected as its sentence would be.
    Text outside every region (a margin banner, a masthead the layout missed)
    has only its page and its own line for context. A repository banner states
    the article's DOI ("… first published as 10.1234/… on 1 May 1999.
    Downloaded from …"); the text layer may give its phrases in either order.
    """

    source = line.text
    cleaned = _repair_doi_text(source)
    matches = tuple(_DOI_RE.finditer(cleaned))
    if not matches:
        return []
    ranges = _cleaned_char_source_ranges(source, cleaned)
    banner = bool(_BANNER_RE.search(cleaned))
    found = []
    for match in matches:
        start = ranges[match.start()][0]
        end = max(ranges[match.end() - 1][1], start + 1)
        points = [point for point in line.centers[start:end] if point is not None]
        region = None
        if points:
            center = (
                sum(point[0] for point in points) / len(points),
                sum(point[1] for point in points) / len(points),
            )
            region = _region_at(regions, center)
        section_id, section_type = _region_context(region, section_map)
        region_type = region.label if region is not None else None
        if (
            line.article_access_box
            and region_type in {"image", "table"}
            and _section_type(section_map.get(section_id), line.page)
            != CanonicalSection.REFERENCES.value
        ):
            # The DOI and its access heading were printed beside a QR code.
            # Keep all ordinary component, funder and data DOI exclusions.
            region_type, section_type = "publication_metadata", None
        candidate = _candidate_from_match(
            cleaned,
            match,
            raw=source[start:end],
            source_kind=TEXT_LAYER,
            page=line.page,
            section_id=section_id,
            section_type=section_type,
            region_index=region.index if region is not None else None,
            region_type=region_type,
            text_id=None,
        )
        if candidate is None:
            continue
        cut = _cut_unclosed(candidate.raw)
        if cut != candidate.raw:
            normalized = _canonical_doi(cut)
            if normalized is None:
                continue
            candidate = replace(candidate, raw=cut, normalized=normalized)
        if banner and candidate.rejection_reason is None:
            candidate = replace(
                candidate,
                marker_kind="first_published_as",
                semantic_context="article_self",
                selection_tier=EXPLICIT_SELF_ID,
            )
        # The line after the DOI, including punctuation normalization dropped.
        # Found in the line itself: casefolding the line can lengthen it ("ß").
        at = re.compile(re.escape(candidate.normalized), re.IGNORECASE).search(
            cleaned, match.start()
        )
        found.append((candidate, cleaned[at.end() if at is not None else match.end() :]))
    return found


def _agreement_rows(evidence: PdfDoiEvidence) -> list[DoiCandidate]:
    """One receipt row per DOI a link target, the document information or hidden text names.

    They never take part in the selection; they record what the PDF says
    beside its print. A link target counts once per page. ``semantic_context``
    says whether the page prints that DOI under or next to the link
    (``printed_link``); the printed DOI itself is a candidate of the text it is
    printed in. A hidden-text row counts once per page; its context becomes
    ``hidden_text_agreement`` when the selection picks the same DOI.
    """

    rows: list[DoiCandidate] = []
    seen: set[tuple[str, int | None, str]] = set()

    def row(raw, normalized, source_kind, page, marker_kind, semantic_context) -> None:
        if (source_kind, page, normalized) in seen:
            return
        seen.add((source_kind, page, normalized))
        rows.append(
            DoiCandidate(
                raw=raw[:300],
                normalized=normalized,
                source_kind=source_kind,
                page=page,
                section_id=None,
                section_type=None,
                region_index=None,
                region_type=None,
                text_id=None,
                marker_kind=marker_kind,
                repeated_header_footer_count=0,
                semantic_context=semantic_context,
                selection_tier=0,
                rejection_reason=AGREEMENT_ONLY,
            )
        )

    for link in evidence.links:
        normalized = _canonical_doi(link.doi)
        if normalized is None:
            continue
        printed = normalized in "".join(link.printed_text.translate(DOI_HYPHENS).split()).casefold()
        context = "printed_link" if printed else "link_target"
        row(link.uri, normalized, LINK_ANNOTATION, link.page, "link_uri", context)
    for item in evidence.metadata:
        for match in _DOI_RE.finditer(item.value.translate(DOI_HYPHENS)):
            normalized = _canonical_doi(match.group(0))
            if normalized is not None:
                row(match.group(0), normalized, item.source, None, item.key, "pdf_metadata")
    for hidden in getattr(evidence, "hidden", ()):
        for match in _DOI_RE.finditer(hidden.text.translate(DOI_HYPHENS)):
            normalized = _canonical_doi(match.group(0))
            if normalized is not None:
                row(match.group(0), normalized, HIDDEN_TEXT, hidden.page, HIDDEN_TEXT, HIDDEN_TEXT)
    return rows


def _overruns_line(
    parsed: DoiCandidate, reading: DoiCandidate, tail: str, line: TextLayerLine
) -> bool | None:
    """Whether *parsed* ran past the line end where the text layer ends *reading*.

    *tail* is what the line prints after *reading*. None when *parsed* does
    not continue *reading* onto the next line. Otherwise the parse joined the
    two lines: True when the join ran into the next field (the continuation is
    glued to more text, as an ISSN to its copyright line), False for a DOI
    wrapped onto the next line.
    """

    rest = parsed.normalized[len(reading.normalized) :]
    joined = ("".join(tail.split()) + line.next_text.lstrip()).translate(DOI_HYPHENS).casefold()
    if not rest or not joined.startswith(rest):
        return None
    after = joined[len(rest) : len(rest) + 1]
    # A wrapped publisher URL can still carry its supplement path or query
    # after the DOI. Apply the same end rule as for an unwrapped URL.
    if after in {"/", "?"} and _canonical_doi(reading.normalized + joined) == parsed.normalized:
        return False
    return bool(after) and not after.isspace() and after not in _DOI_CLOSERS


def _with_pdf_evidence(
    contents, parsed: list[DoiCandidate], evidence: PdfDoiEvidence, section_map
) -> list[DoiCandidate]:
    """Add the PDF's own DOI evidence to the parsed-text candidates.

    A text-layer DOI joins the pool unless the parsed text already holds it on
    that page (or in the pageless page furniture) or reads more of it (the
    text layer broke a wrapped DOI at the line end), or the parse read the same
    layout region's DOI differently: the parse chose that region's text. The
    line geometry also sets a DOI's end: a parsed DOI that runs from a line's
    end into the next field, such as an ISSN printed on the next line
    ("…04.006" + "1234-5678/© 2026"), is rejected. Link targets and metadata
    DOIs are added as agreement-only rows.
    """

    regions_by_page: dict[int, list] = defaultdict(list)
    for region in getattr(contents, "region_summaries", ()) or ():
        if region.page is not None:
            regions_by_page[region.page].append(region)
    rows = _agreement_rows(evidence)

    readings = [
        (candidate, tail, line)
        for line in evidence.lines
        for candidate, tail in _text_layer_candidates(
            line, regions_by_page.get(line.page, []), section_map
        )
    ]
    checked: list[DoiCandidate] = []
    for candidate in parsed:
        for reading, tail, line in readings:
            if (
                candidate.rejection_reason is None
                and candidate.page in (None, reading.page)
                and len(candidate.normalized) > len(reading.normalized)
                and candidate.normalized.startswith(reading.normalized)
                and all(ch.isspace() or ch in _DOI_CLOSERS for ch in tail)
                and _overruns_line(candidate, reading, tail, line)
            ):
                candidate = replace(
                    candidate,
                    semantic_context="line_join_overrun",
                    selection_tier=0,
                    rejection_reason=LINE_JOIN_OVERRUN,
                )
                break
        checked.append(candidate)

    def read_by_parse(reading: DoiCandidate) -> bool:
        for candidate in checked:
            if candidate.page not in (None, reading.page):
                continue
            if candidate.normalized == reading.normalized:
                return True
            if candidate.rejection_reason != LINE_JOIN_OVERRUN and candidate.normalized.startswith(
                reading.normalized
            ):
                return True
            # Longer than the parse's reading by more than an end a parse can
            # lose: the text layer ran the DOI into the text after it.
            if reading.normalized.startswith(candidate.normalized) and not _LOST_END_RE.match(
                reading.normalized[len(candidate.normalized) :]
            ):
                return True
            if (
                reading.region_index is not None
                and candidate.page == reading.page
                and candidate.region_index == reading.region_index
                and not reading.normalized.startswith(candidate.normalized)
            ):
                return True
        return False

    added: list[DoiCandidate] = []
    for reading, _tail, _line in readings:
        if read_by_parse(reading) or any(
            (c.page, c.normalized) == (reading.page, reading.normalized) for c in added
        ):
            continue
        added.append(reading)
    return [*checked, *added, *rows]


_FURNITURE_SOURCES = frozenset({"header", "footer"})
_NUMERIC_EXTENSION_RE = re.compile(r"^[/.]\d")
# The end a parse can lose off a printed DOI: a few characters, at most two of
# them if a letter is among them (a Springer check letter, ``-x``).
_LOST_END_RE = re.compile(r"^(?:[-._;()/:0-9]{1,4}|[-._;()/:A-Za-z0-9]{1,2})$")


def _distinct_dois(candidates: list[DoiCandidate]) -> set[str]:
    return {candidate.normalized.casefold() for candidate in candidates}


def _drop_truncated_prefixes(candidates: list[DoiCandidate]) -> list[DoiCandidate]:
    """Drop a DOI another candidate strictly extends at a ``/`` or ``.`` boundary.

    Only a numeric extension counts: mastheads print journal-level stems that
    the article DOI extends with an issue or article number
    (``10.30574/wjarr`` → ``10.30574/wjarr.2022.14.3.0574``), while supplement
    and component spellings extend with a letter (``/s1``, ``.s001``, ``.g001``)
    and must never displace the article they belong to.

    A text-layer DOI is read from one printed line, so a parsed DOI it extends
    by a few characters without letters lost its end in the parse
    (``…/25.202.3`` for the printed ``…/25.202.33``) and is dropped too.
    """

    values = _distinct_dois(candidates)
    complete = {c.normalized.casefold() for c in candidates if c.source_kind == TEXT_LAYER}
    truncated = {
        value
        for value in values
        for other in values
        if other != value
        and other.startswith(value)
        and (
            _NUMERIC_EXTENSION_RE.match(other[len(value) :])
            or (other in complete and _LOST_END_RE.match(other[len(value) :]))
        )
    }
    kept = [c for c in candidates if c.normalized.casefold() not in truncated]
    return kept or candidates


def _prefer_structured(candidates: list[DoiCandidate]) -> list[DoiCandidate]:
    """Prefer the publisher's structured article DOI (JATS, HTML meta) over body text.

    Body text of the same tier is figure, box or supplement furniture
    (eLife's ``DOI: 10.7554/eLife.00013.005``) or a cited work.
    """

    structured = [c for c in candidates if c.source_kind == "structured_metadata"]
    return structured or candidates


def _prefer_marked(candidates: list[DoiCandidate]) -> list[DoiCandidate]:
    """Prefer a labelled or resolver-URL DOI over one printed with no marker."""

    marked = [c for c in candidates if c.marker_kind != "bare"]
    return marked or candidates


def _prefer_body_sources(candidates: list[DoiCandidate]) -> list[DoiCandidate]:
    """Prefer a DOI read from the page body over running header/footer furniture.

    A header or footer printed once may be an OCR twin or a stray reference line.
    One the running furniture repeats on several pages is the paper's own and is
    kept, so a DOI cited in an early footnote cannot displace it: the tie then
    abstains, unless ``_prefer_corroborated`` finds one DOI the body prints too.
    """

    body = [
        c
        for c in candidates
        if c.source_kind not in _FURNITURE_SOURCES or c.repeated_header_footer_count > 1
    ]
    return body or candidates


def _prefer_lowest_page(candidates: list[DoiCandidate]) -> list[DoiCandidate]:
    """Prefer the earliest page; the paper's own DOI is printed in front matter."""

    if any(c.page is None for c in candidates):
        return candidates
    lowest = min(c.page for c in candidates)  # type: ignore[type-var]
    return [c for c in candidates if c.page == lowest]


# OCR reads a DOI's letters as the digits they resemble: a running footer
# repeats "S0140-6736(…)" as "50140-6736(…)".
_OCR_DIGIT_FOLD = str.maketrans("oils", "0115")


def _ocr_folded(value: str) -> str:
    return value.casefold().translate(_OCR_DIGIT_FOLD)


def _prefer_corroborated(
    resolved: list[DoiCandidate], candidates: tuple[DoiCandidate, ...]
) -> list[DoiCandidate]:
    """Prefer the one tied DOI that both the page body and the running furniture print.

    The last rung, for a tie the ladder leaves. A first page can print the
    article's DOI beside a linked article's ("See Online/Comment
    https://doi.org/…"), and only the article's own also runs in the header or
    footer. Only printed sources count: the body (sentences, the text layer, a
    publication box) and header/footer lines repeated on several pages, which
    may misread letters as digits. A line printed once may be a stray
    reference or a linked article's, as for ``_prefer_body_sources``. Link
    targets and the document information never break a tie, so a DOI no second
    printed source names never wins.
    """

    body: set[str] = set()
    running: set[str] = set()
    for candidate in candidates:
        if candidate.rejection_reason is not None:
            continue
        if candidate.source_kind not in _FURNITURE_SOURCES:
            body.add(candidate.normalized.casefold())
        elif candidate.repeated_header_footer_count > 1:
            running.add(_ocr_folded(candidate.normalized))
    corroborated = [
        value
        for value in _distinct_dois(resolved)
        if value in body and _ocr_folded(value) in running
    ]
    if len(corroborated) != 1:
        return resolved
    return [c for c in resolved if c.normalized.casefold() == corroborated[0]]


# Lowest tier that can name the paper without an expected DOI.
_MIN_IDENTITY_TIER = FRONT_MATTER_OR_REPEATED_FURNITURE


_TIE_BREAK_LADDER = (
    _prefer_structured,
    _drop_truncated_prefixes,
    _prefer_marked,
    _prefer_body_sources,
    _prefer_lowest_page,
)


def _select_below_front_matter(candidates: tuple[DoiCandidate, ...]) -> DoiSelection:
    """Name the paper from a labelled DOI outside the front matter.

    Only when no candidate reaches tier 2. A tier-1 DOI alone does not name the
    paper: printed unmarked in the body it is usually a cited work. A DOI
    printed with a label outside the front matter and not in a citation
    ("labelled_body") is the paper's own when it is the only such DOI; two
    different ones are ambiguous and the selection abstains.
    """

    pool = [
        c
        for c in candidates
        if c.rejection_reason is None
        and c.selection_tier == UNCONTESTED_UNTYPED
        and c.semantic_context == "labelled_body"
    ]
    if not pool:
        return DoiSelection(None, candidates, ())
    resolved = _drop_truncated_prefixes(pool)
    if len(_distinct_dois(resolved)) == 1:
        return DoiSelection(resolved[0], candidates, ())
    issue = ValidationIssue(
        code="VAL_DOI_AMBIGUOUS",
        severity=IssueSeverity.WARNING,
        message="Conflicting labelled DOI candidates outside the front matter",
        origin_stage="identity",
        evidence_ids=tuple(
            f"text:{c.text_id}" if c.text_id is not None else c.source_kind for c in resolved
        ),
    )
    return DoiSelection(None, candidates, (issue,))


def _select_without_expected(
    candidates: tuple[DoiCandidate, ...], *, min_tier: int = UNCONTESTED_UNTYPED
) -> DoiSelection:
    eligible = [
        candidate
        for candidate in candidates
        if candidate.rejection_reason is None and candidate.selection_tier >= min_tier
    ]
    if not eligible:
        return _select_below_front_matter(candidates)
    highest_tier = max(candidate.selection_tier for candidate in eligible)
    highest = [candidate for candidate in eligible if candidate.selection_tier == highest_tier]
    if len(_distinct_dois(highest)) > 1:
        evidence = tuple(
            f"text:{candidate.text_id}" if candidate.text_id is not None else candidate.source_kind
            for candidate in highest
        )
        # A tier tie is real ambiguity and is always reported, but one spurious
        # co-tier candidate must not suppress a correctly read DOI: walk a
        # deterministic provenance ladder, then printed corroboration, and take
        # the winner only if the tie collapses to a single DOI. Otherwise
        # abstain, as before.
        resolved = highest
        for rule in _TIE_BREAK_LADDER:
            if len(_distinct_dois(resolved)) == 1:
                break
            resolved = rule(resolved)
        if len(_distinct_dois(resolved)) > 1:
            resolved = _prefer_corroborated(resolved, candidates)
        selected = resolved[0] if len(_distinct_dois(resolved)) == 1 else None
        message = f"Conflicting source-visible DOI candidates at tier {highest_tier}"
        if selected is not None:
            message += f", resolved by source provenance to {selected.normalized}"
        issue = ValidationIssue(
            code="VAL_DOI_AMBIGUOUS",
            severity=IssueSeverity.WARNING,
            message=message,
            origin_stage="identity",
            evidence_ids=evidence,
        )
        return DoiSelection(selected, candidates, (issue,))
    return DoiSelection(highest[0], candidates, ())


def _mark_hidden_agreement(selection: DoiSelection) -> DoiSelection:
    """Mark the hidden-text rows that name the selected DOI (``hidden_text_agreement``)."""
    selected = selection.selected
    if selected is None or not any(c.source_kind == HIDDEN_TEXT for c in selection.candidates):
        return selection
    value = selected.normalized.casefold()
    return replace(
        selection,
        candidates=tuple(
            replace(candidate, semantic_context=HIDDEN_TEXT_AGREEMENT)
            if candidate.source_kind == HIDDEN_TEXT and candidate.normalized.casefold() == value
            else candidate
            for candidate in selection.candidates
        ),
    )


def select_doi_candidates(
    candidates, expected_identity: ExpectedIdentity | None = None
) -> DoiSelection:
    """Select by explicit evidence tiers, then by source provenance within a tier.

    Agreement-only rows (link targets, document information, hidden text)
    take no part. A hidden-text row that names the selected DOI is marked
    ``hidden_text_agreement`` in the receipt: hidden text may agree with the
    paper's DOI, never name it.

    An equal-tier conflict always raises ``VAL_DOI_AMBIGUOUS``; it resolves to a
    candidate only when the provenance ladder in ``_select_without_expected``
    (and, last, printed corroboration: ``_prefer_corroborated``) collapses it
    to a single DOI, and abstains otherwise.

    Without a matching expected DOI only tiers 2 and 3 can name the paper. A
    tier-1 candidate is a DOI that no label names the article's (a bare DOI or
    a doi.org link) printed outside the front matter and the running
    furniture, or a journal-level DOI. In a manuscript with no DOI of its own
    such a DOI is a cited work. It becomes the paper's DOI only when it matches
    the expected identity; when only tier-1 candidates remain, a required or
    mismatched expected DOI reports ``VAL_EXPECTED_ID_MISSING``. The front
    matter is the title, abstract and keywords sections, pages 1-2, and in an
    input without pages the unclassified block before its first classified
    section.
    """

    return _mark_hidden_agreement(_select_doi_candidates(tuple(candidates), expected_identity))


def _select_doi_candidates(
    candidate_tuple: tuple[DoiCandidate, ...], expected_identity: ExpectedIdentity | None
) -> DoiSelection:
    if expected_identity is None or not (
        expected_identity.expected_doi or expected_identity.expected_doi_sha256
    ):
        selection = _select_without_expected(candidate_tuple, min_tier=_MIN_IDENTITY_TIER)
        if expected_identity and expected_identity.doi_required and selection.selected is None:
            issue = ValidationIssue(
                code="VAL_EXPECTED_ID_MISSING",
                severity=IssueSeverity.ERROR,
                message="A DOI is required but no eligible source-visible DOI candidate was found",
                origin_stage="identity",
                blocking=True,
                evidence_ids=(expected_identity.queue_record_id,),
            )
            return replace(selection, issues=(*selection.issues, issue))
        return selection

    expected_doi = _canonical_doi(expected_identity.expected_doi)
    expected_hash = (
        expected_identity.expected_doi_sha256.casefold()
        if expected_identity.expected_doi_sha256
        else None
    )
    matching_indexes = [
        index
        for index, candidate in enumerate(candidate_tuple)
        if candidate.rejection_reason is None
        and (
            (
                expected_doi is not None
                and candidate.normalized.casefold() == expected_doi.casefold()
            )
            or (expected_hash is not None and doi_sha256(candidate.normalized) == expected_hash)
        )
    ]
    if matching_indexes:
        boosted = tuple(
            replace(candidate, selection_tier=EXPECTED_VISIBLE)
            if index in matching_indexes
            else candidate
            for index, candidate in enumerate(candidate_tuple)
        )
        return DoiSelection(boosted[matching_indexes[0]], boosted, ())

    fallback = _select_without_expected(candidate_tuple, min_tier=_MIN_IDENTITY_TIER)
    if fallback.selected is None:
        issue = ValidationIssue(
            code="VAL_EXPECTED_ID_MISSING",
            severity=IssueSeverity.ERROR,
            message="Expected DOI is not present in eligible source-visible evidence",
            origin_stage="identity",
            evidence_ids=(expected_identity.queue_record_id,),
            blocking=True,
        )
    else:
        issue = ValidationIssue(
            code="VAL_EXPECTED_ID_MISMATCH",
            severity=IssueSeverity.ERROR,
            message=(
                f"Source-selected DOI {fallback.selected.normalized!r} does not match expected identity"
            ),
            origin_stage="identity",
            evidence_ids=(expected_identity.queue_record_id,),
            blocking=True,
        )
    return replace(fallback, issues=(*fallback.issues, issue))
