"""Heading / section-hint region handlers for :class:`PDFParser`.

:class:`HeadingHandlersMixin` classifies heading regions (section boundary,
caption, body-text demotion, publisher-noise drop), opens sections with
numbering-aware levels, reuses hint-created Abstract/References sections,
and joins split front-page titles. A heading can turn out to be body text or a
caption, so the heading handler builds on both lower-level handlers.
"""

import html as html_lib
import logging
import re
import unicodedata
from enum import StrEnum
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Sequence

    from bibr.input.pdf_outline import OutlineItem
    from bibr.structure.printed_headings import LetterType

from bibr.input.consolidate_text import strip_affiliation_markers
from bibr.ocr.ref_patterns import alnum_key
from bibr.paper_contents import (
    CanonicalSection,
    PaperSection,
    Provenance,
    is_cover_sheet_label,
)
from bibr.structure.float_labels import LABEL, SUPPLEMENT_WORD
from bibr.structure.parse_media import MediaHandlersMixin
from bibr.structure.parse_text import TextHandlersMixin
from bibr.structure.section_tree import STUDY_MARKER_RE, infer_level_from_numbering
from bibr.structure.text_repair import (
    bbox_to_tuple,
    collapse_numbered_prefix_spaces,
    repair_heading_artifacts,
    strip_heading_watermark_text,
    strip_markdown_emphasis,
)
from bibr.utils.text import normalize_text

logger = logging.getLogger(__name__)

_CONTENT_HEADING_MAX_CHARS = 80
_CONTENT_HEADING_MAX_WORDS = 8
# A body row that opens with a list-bullet glyph — never a heading, even bold.
_BULLET_ROW_RE = re.compile(r"^[-•*‣·]\s")
_BOLD_HEADING_MAX_WORDS = 6
# Run-in subheadings ("<b>Participants.</b> We recruited 200 adults...",
# "<i>Procedure:</i> All volunteers..."). Requires inline bold/italic emphasis
# on the opening label, a trailing '.' or ':', substantial body prose after it,
# and either a canonical academic subheading name or explicit subsection numbering.
_RUN_IN_STYLED_RE = re.compile(
    r"^\s*(?P<open>(?:<(?:b|i)>){1,2})(?P<label>[^<>]{2,110}?)(?P<close>(?:</(?:b|i)>){1,2})"
    r"\s*(?P<punct>[.:]?)\s+(?P<rest>.+)$",
    re.DOTALL,
)
_RUN_IN_MD_RE = re.compile(
    r"^\s*(?P<open>\*\*|\*)(?P<label>[^*\n]{2,60}?)(?P=open)"
    r"\s*(?P<punct>[.:]?)\s+(?P<rest>.+)$",
    re.DOTALL,
)
_RUN_IN_NUMBERED_RE = re.compile(r"^\d+(?:\.\d+)+\.?\s+[^\W\d_]")
_RUN_IN_MIN_BODY_CHARS = 25
_RUN_IN_MIN_BODY_WORDS = 4
# Words of a label that is neither numbered nor in the list below.
_RUN_IN_MAX_LABEL_WORDS = 8
_RUN_IN_NUMBERED_MAX_WORDS = 12
_RUN_IN_NOTE_RE = re.compile(r"(?:notes?|n\.?b\.?|abbreviations?|sources?)\b", re.IGNORECASE)
# Between a label and its paragraph: closing brackets or quotes, emphasis marks of
# OCR text, and the "." or ":" that ends the label.
_AFTER_RUN_IN_LABEL_RE = re.compile(r"([)\]'\"’”]*)[*_]*\s*[.:]?[*_]*\s*")
_RUN_IN_SUBHEADINGS = frozenset(
    {
        "analysis plan",
        "analytic strategy",
        "apparatus",
        "attention check",
        "attention checks",
        "blinding",
        "coding",
        "covariates",
        "data analyses",
        "data analysis",
        "data collection",
        "data preprocessing",
        "descriptive statistics",
        "design",
        "exclusion criteria",
        "exclusions",
        "experimental design",
        "exploratory analyses",
        "inclusion criteria",
        "instruments",
        "intervention",
        "interventions",
        "main findings",
        "manipulation check",
        "manipulation checks",
        "materials",
        "materials and apparatus",
        "measures",
        "outcome measures",
        "outcomes",
        "participants",
        "power analysis",
        "preliminary analyses",
        "preprocessing",
        "primary analyses",
        "primary outcome",
        "procedure",
        "procedures",
        "protocol",
        "questionnaires",
        "randomization",
        "reliability",
        "robustness checks",
        "sample",
        "sample size",
        "samples",
        "scales",
        "secondary analyses",
        "secondary outcomes",
        "sensitivity analyses",
        "statistical analyses",
        "statistical analysis",
        "stimuli",
        "study design",
        "subjects",
        "task",
        "tasks",
        "validity",
        "variables",
    }
)
# Only split run-in subheadings inside genuine Methods and Results sections (never
# Title, Abstract, Introduction, Discussion, References, or margin statement blocks).
_RUN_IN_ALLOWED_SECTIONS = frozenset(
    {
        CanonicalSection.METHODS,
        CanonicalSection.RESULTS,
    }
)
_RUN_IN_BLOCKED_SECTIONS = frozenset(
    {
        CanonicalSection.ABSTRACT,
        CanonicalSection.REFERENCES,
        CanonicalSection.TITLE,
        CanonicalSection.KEYWORDS,
    }
)


class _RunIn(NamedTuple):
    """A paragraph parted from the subheading it opens with."""

    heading: str
    body: str
    # The body with its inline formatting, None when the source has none.
    styled: str | None
    # How the label is set: its tags and the mark that ends it ("<b>.").
    print_type: str


def _cut_label(text: str, label: str) -> tuple[str, str] | None:
    """The printed *label* at the start of *text*, and the text behind it.

    *label* comes from the marked-up copy of the region, which keeps the
    line-end hyphens of the PDF, while *text* is repaired. So only the letters
    and digits are compared; None when *text* starts with other ones.
    """
    end = 0
    for char in filter(str.isalnum, unicodedata.normalize("NFKC", label)):
        while end < len(text) and not text[end].isalnum():
            end += 1
        if text[end : end + 1] != char:
            return None
        end += 1
    after = _AFTER_RUN_IN_LABEL_RE.match(text, end)
    if after is None:
        return None
    return text[: after.end(1)].strip(" *_"), text[after.end() :].strip()


# A candidate with more words that ends like a sentence is prose.
_HEADING_MAX_SENTENCE_WORDS = 12
_PRINTED_HEADING_MAX_WORDS = 25  # in the type of the headings
# "1) How old are you?" in a list of questions
_LIST_ITEM_RE = re.compile(r"\d{1,2}\)")
# "Research question 2: ...", "H1a. ..."
_NUMBERED_STATEMENT_RE = re.compile(r"(?:[^\W\d_]+\s+){0,2}[^\W\d_]*\s?\d+[a-z]?\s*[:.)]")

# Heading label → level (H1 or H2)
_HEADING_LEVELS: dict[str, int] = {
    "doc_title": 1,
    "paragraph_title": 2,
}

# Section hints that create implicit sections with known canonical names
_SECTION_HINT_NAMES: dict[str, str] = {
    "abstract": "Abstract",
    "reference": "References",
    "reference_content": "References",
}

# Printed spellings of each hint-created section that reuse it beyond the
# literal name ("5 References", "Literature Cited", "Abstract:"), keyed by
# the hint section's lowercase name and compared on ``_hint_alias_key``.
# Deliberately a closed list, not the classifier's whole ABSTRACT/REFERENCES
# class: "Summary", "Author summary", "Resumo" or "Supplementary references"
# are separate printed sections and must not fold into the hint's.
_HINT_REUSE_ALIASES: dict[str, frozenset[str]] = {
    "abstract": frozenset({"abstract"}),
    "references": frozenset(
        {
            "references",
            "reference list",
            "list of references",
            "references and notes",
            "references cited",
            "literature cited",
            "cited literature",
            "works cited",
            "bibliography",
            # The reference list's name in other languages ("BIBLIOGRAFIA",
            # "Literaturverzeichnis"); without them the printed heading stood
            # empty beside the synthetic "References" holding the entries.
            "bibliografi",
            "bibliografia",
            "bibliografía",
            "bibliographie",
            "daftar pustaka",
            "kaynakça",
            "literatur",
            "literatura",
            "literaturverzeichnis",
            "literatuur",
            "literatuurlijst",
            "referencias",
            "referencias bibliográficas",
            "referências",
            "referências bibliográficas",
            "références",
            "références bibliographiques",
            "riferimenti bibliografici",
            "литература",
            "список литературы",
            "список використаних джерел",
            "参考文献",
            "참고문헌",
        }
    ),
}
# A printed heading directly before a front-page abstract region may also
# read "Summary" (Lancet style); a "Summary" after the abstract region (a
# discussion subsection, a lay summary box) is its own section. Abstract
# names in other languages ("RIASSUNTO", "Resumen") do not take the region:
# on papers whose layout labels body regions as abstract, the printed heading
# then pulled body text into the front matter and split the metadata record.
# The empty printed twin is resolved after parsing instead.
_FRONT_ABSTRACT_HEADING_ALIASES = frozenset({"abstract", "summary"})
# What a reference entry carries and a back-matter paragraph usually does not:
# a year, "et al." or a DOI.
_REFERENCE_ENTRY_SIGNAL_RE = re.compile(
    r"(?<!\d)(?:1[5-9]\d\d|20\d\d)(?!\d)|\bet al\b|\bdoi\b", re.IGNORECASE
)
# Its digits are no year: "0000-0002-1623-1634".
_ORCID_ID_RE = re.compile(r"\d{4}-\s*\d{4}-\s*\d{4}-\s*\d{3}[\dXx]")
_HINT_ALIAS_PUNCT_RE = re.compile(r"[^\w\s]")
# The headings of a key-messages box printed beside the abstract (BMJ "What is
# already known on this topic", "What this study adds"; "Key points").
_KEY_MESSAGE_HEADING_RE = re.compile(
    r"(?:what (?:is|was) already known|what (?:this|the) (?:study|paper|article) adds"
    r"|how (?:this|the) study might affect|key (?:summary )?points|key messages|key findings"
    r"|research in context|evidence before this study|added value of this study"
    r"|implications of all the available evidence)\b",
    re.IGNORECASE,
)
# A printed "Reference" heading names the reference list, but the singular is
# no section alias: as a substring alias it would type "Reference group" or
# "Frame of reference" as references.
_SINGULAR_REFERENCE_HEADINGS = frozenset({"reference"})


_HINT_CANONICAL: dict[str, CanonicalSection] = {
    "abstract": CanonicalSection.ABSTRACT,
    "references": CanonicalSection.REFERENCES,
}


_SHORT_ANSWER = r"(?:none(?: declared)?|not (?:applicable|required|available)|n/?a)\.?"
_SHORT_ANSWER_RE = re.compile(_SHORT_ANSWER, re.IGNORECASE)
_RUN_ON_ANSWER_RE = re.compile(rf"\s({_SHORT_ANSWER})$", re.IGNORECASE)
_DECLARATION_TYPES = frozenset(
    {
        CanonicalSection.OPEN_DATA,
        CanonicalSection.COI,
        CanonicalSection.ETHICS,
        CanonicalSection.FUNDING,
        CanonicalSection.ACKNOWLEDGMENT,
    }
)


def is_short_declaration_answer(text: str, heading: str) -> bool:
    """A one-line answer to a declaration, even when bold or repeated."""
    if not _SHORT_ANSWER_RE.fullmatch(text.strip()):
        return False
    from bibr.structure.section_classifier import _classify_lookup

    header = normalize_text(heading)
    section, _score = _classify_lookup(header)
    return section in _DECLARATION_TYPES or header.startswith("availability of ")


def _names_declaration(heading: str) -> bool:
    """Whether a heading is the name of a declaration, or of two joined by "and"."""
    from bibr.extract.integrity_statements import _STATEMENT_LABEL_WORDS
    from bibr.structure.section_classifier import _classify_lookup

    label = rf"(?:{'|'.join(_STATEMENT_LABEL_WORDS.values())})(?: statements?)?"

    def is_name(text: str) -> bool:
        section, score = _classify_lookup(text)
        return (section in _DECLARATION_TYPES and score == 1.0) or bool(re.fullmatch(label, text))

    header = normalize_text(heading)
    return is_name(header) or all(map(is_name, header.split(" and ")))


def _split_short_answer(text: str) -> tuple[str, str]:
    """A declaration heading and the answer printed in its line ("" when none is).

    "Consent for publication Not applicable." is one region when both share a
    line; kept whole, it is a heading without text. "When Informed Consent Is
    Not Required" and "Funding not available" are phrases: the words before the
    answer have to be a declaration's name, and the answer starts with a capital.
    """
    match = _RUN_ON_ANSWER_RE.search(text)
    if match and match[1][0].isupper():
        heading = text[: match.start()].rstrip(" :.")
        if _names_declaration(heading):
            return heading, match[1]
    return text, ""


def has_reference_signal(text: str) -> bool:
    """Whether a text carries a year, "et al." or a DOI, as an entry of a reference list does."""
    return bool(_REFERENCE_ENTRY_SIGNAL_RE.search(_ORCID_ID_RE.sub(" ", text)))


def _hint_alias_key(header: str) -> str:
    """Normalize *header* for ``_HINT_REUSE_ALIASES`` matching.

    Drops numbering and punctuation ("5. References:" → "references").
    """
    return " ".join(_HINT_ALIAS_PUNCT_RE.sub(" ", normalize_text(header)).split())


def _is_hint_alias(header: str, hint_key: str, aliases: frozenset[str]) -> bool:
    """True when *header* is a printed alias of the ``hint_key`` section.

    Besides the alias list, the section classifier must put the header in
    the hint's class, so the reused section keeps the type the synthetic
    one would have had ("Reference" alone classifies as nothing and would
    turn the reference list into untyped body text).
    """
    if _hint_alias_key(header) not in aliases:
        return False
    from bibr.structure.section_classifier import _classify_lookup

    section_type, _score = _classify_lookup(normalize_text(header))
    return section_type == _HINT_CANONICAL.get(hint_key)


# A reference-list lead-in that OCR occasionally promotes to a heading, e.g.
# "Breiman [2001]:" or "Smith (1999)." — a capitalised surname immediately
# followed by a bracketed/parenthesised 4-digit year and a colon/period.
_REF_LEADIN_RE = re.compile(r"^[A-Z][\w'’\-]+\s*(?:\[\d{4}\]|\(\d{4}\))\s*[:.]")
# The square that a journal prints before each heading: "■ RESULTS".
_HEADING_SQUARE_RE = re.compile(r"^■\s*(?=\w)")
# The number of a heading: "3.1.4 | ", "2.5 ".
_HEADING_NUMBER_RE = re.compile(r"\d{1,2}(?:\.\d{1,2})*\.?(?:\s*\|\s*|\s+)(?=[^\W\d_])")

# A captured first doc_title that reads as a journal masthead ("INTERNATIONAL
# JOURNAL OF ...", a URL, an ISSN) is not the start of a split title, so the
# next doc_title region is not appended to it.
_SPLIT_TITLE_MASTHEAD_RE = re.compile(r"\bjournal\b|https?://|www\.|\bISSN\b", re.IGNORECASE)

# "https://doi.org/10.1234/5", "DOI: 10.1234/5", and the rest of a broken link ("no.html").
_WEB_ADDRESS_RE = re.compile(
    r"\W{0,2}(?:(?:doi|url)\W{0,3})?(?:https?\W|www\.|10\.\d{4,9}/|[\w./~%-]*\.html?\b)",
    re.IGNORECASE,
)

# Nor is an article-type kicker the layout model labelled ``doc_title`` above
# the title ("Retraction" over "Retracted: …", "ARTICLES" on an old scan,
# "Original Article"): the next doc_title region is the title, and the kicker
# stays out of it.
_TITLE_KICKER_RE = re.compile(
    r"(?:articles?|retraction(?:\s+notice)?|retracted\s+article|errat(?:um|a)|corrigendum"
    r"|correction|expression\s+of\s+concern|editorial|commentary|perspectives?|letters?"
    r"|review(?:\s+article)?|research(?:\s+(?:article|paper|letter|report))?"
    r"|original(?:\s+(?:article|research|paper|investigation))?"
    r"|(?:brief|short)\s+(?:report|communication)|case\s+report|news\s*(?:&|and)\s*views)",
    re.IGNORECASE,
)


def _is_title_kicker(text: str) -> bool:
    """Whether a captured page-1 title is only an article-type kicker."""
    return bool(_TITLE_KICKER_RE.fullmatch(" ".join(text.split()).strip(" .:")))


# A notice kicker ("Erratum", "Retraction", "Expression of Concern") may be the
# notice's own title, the notice signal ``_apply_correction_notice_guard`` and
# the model read. It gives way only to a title that is a notice too
# ("Retraction" over "Retracted: …"); over any other doc_title it stays the
# start of the title, as before.
_NOTICE_KICKER_RE = re.compile(
    r"retract|errat|corrigend|correction|expression\s+of\s+concern", re.IGNORECASE
)
_NOTICE_TITLE_RE = re.compile(
    r"\W*(?:retracted|retraction|withdrawn|erratum|errata|corrigendum|correction"
    r"|expression\s+of\s+concern|notice\s+of)\b",
    re.IGNORECASE,
)


def _kicker_gives_way_to(kicker: str, title: str) -> bool:
    """Whether a captured kicker gives way to the doc_title *title* after it."""
    if _SPLIT_TITLE_MASTHEAD_RE.search(title):
        return False
    return not _NOTICE_KICKER_RE.search(kicker) or bool(_NOTICE_TITLE_RE.match(title))


# A byline the layout model labelled ``doc_title`` ("ADRIAN LARNER" under an
# all-caps title on an old scan) is not a title continuation: joined into the
# title, the name leaves the byline zone and the author call never sees it.
# A byline row is one to eight comma/"and"-separated groups of two to four
# name-shaped tokens with no title function word (marker digits and symbols
# ignored).
_BYLINE_GROUP_SPLIT_RE = re.compile(r"\s*(?:[,;&·]|\band\b)\s*", re.IGNORECASE)
_BYLINE_MARKER_CHARS_RE = re.compile(r"[\d*∗†‡§¶]+")
_BYLINE_NAME_TOKEN_RE = re.compile(r"^(?:[^\W\d_]\.)+$|^[^\W\d_]+(?:['’\-][^\W\d_]+)*\.?$")
_BYLINE_NAME_PARTICLES = frozenset(
    {"al", "bin", "da", "das", "de", "del", "della", "der", "di", "do", "dos", "du"}
    | {"ibn", "la", "le", "van", "von", "y"}
)
_TITLE_FUNCTION_WORDS = frozenset(
    {"a", "an", "are", "as", "at", "by", "for", "from", "in", "into", "is", "of", "on"}
    | {"or", "the", "to", "towards", "versus", "via", "vs", "with", "without"}
)


def _looks_like_byline_row(text: str) -> bool:
    """Whether a heading row reads as a personal-name byline, not title words."""
    if any(mark in text for mark in ":?!"):
        return False
    groups = [
        group.split()
        for group in _BYLINE_GROUP_SPLIT_RE.split(_BYLINE_MARKER_CHARS_RE.sub(" ", text))
        if group.strip()
    ]
    if not 1 <= len(groups) <= 8:
        return False
    for tokens in groups:
        if not 2 <= len(tokens) <= 4:
            return False
        for token in tokens:
            folded = token.casefold()
            if folded in _BYLINE_NAME_PARTICLES:
                continue
            if (
                folded in _TITLE_FUNCTION_WORDS
                or not token[:1].isupper()
                or not _BYLINE_NAME_TOKEN_RE.match(token)
            ):
                return False
    return True


# OCR badge-glyph artifacts that the layout model occasionally merges into the
# trailing edge of a page-1 doc_title region (e.g. the Open-Practices "TC"
# transparency badge in Psychological Science). An explicit allowlist keeps the
# strip from clipping legitimate trailing acronyms / Roman numerals.
_TITLE_BADGE_GLYPH_RE = re.compile(r"\s+(?:TC)\s*$")
_LOOSE_FIGURE_CAPTION_RE = re.compile(
    rf"^{SUPPLEMENT_WORD}?(?:Figure|Fig\.?)\s+{LABEL}", re.IGNORECASE
)

# Prose that merely *opens* with a float reference. The loose caption
# discriminators require no separator, because a caption-labelled region may
# legitimately read "Table 1 Overview" — but applied to a ``paragraph_title``
# they also swallowed "Figure 3 illustrates the interaction between dose and
# latency", turning a body sentence into a caption candidate that usually
# found no owner and lost its text.
#
# The discriminator is what follows the number: a caption continues with its
# own capitalised noun phrase ("Overview of measures", "Mean latency"), prose
# continues with a lowercase finite verb ("illustrates", "shows", "reports").
# "Table 2 continued" is the one lowercase continuation that IS a caption, so
# it is excluded explicitly.
# Deliberately case-SENSITIVE: the lowercase continuation is the whole signal,
# so the label alternation spells its own case variants instead of using
# re.IGNORECASE. The printed label is any the loose discriminators accept
# ("Table S1 lists", "Supplementary Figure 2 shows").
_FLOAT_PROSE_CONTINUATION_RE = re.compile(
    r"^(?:[Ss]upplementa(?:ry|l)\s+|[Ss]uppl?\.\s*)?"
    r"(?:[Tt]able|[Ff]igure|[Ff]ig\.?)\s+"
    rf"{LABEL}\s+"
    r"(?!contin(?:ued|uation)\b)[a-z]"
)


class HeadingDisposition(StrEnum):
    """Terminal treatment for one OCR heading region."""

    SECTION_HEADING = "section_heading"
    TABLE_CAPTION = "table_caption"
    FIGURE_CAPTION = "figure_caption"
    BODY_TEXT = "body_text"
    DROP_PUBLISHER_NOISE = "drop_publisher_noise"


class HeadingHandlersMixin(MediaHandlersMixin, TextHandlersMixin):
    """Heading, section-hint, and outline-hierarchy handlers for ``PDFParser``."""

    def _init_headings(self, outline: "list[OutlineItem] | None") -> None:
        self._outline = outline
        self.detected_headers: list[str] = []
        self.detected_footers: list[str] = []
        # Section hints already created (avoid duplicates)
        self._created_hint_sections: set[str] = set()
        # Lowercase header → section_id for fast hint section lookup
        self._hint_section_lookup: dict[str, int] = {}
        # Lowercase hint name → last page a region was filed under that hint.
        self._hint_section_last_page: dict[str, int] = {}

        # Section IDs created by section hints (Abstract, References, etc.)
        # These should not act as parents for heading-created sections.
        self._hint_section_ids: set[int] = set()
        # Section IDs opened by inline run-in subheadings ("Participants. We..."), and
        # how each label is set (``_RunIn.print_type``). Consecutive run-in
        # subheadings stay siblings under their enclosing section.
        self._run_in_types: dict[int, str] = {}

        # First doc_title on page 1 (used as authoritative paper title)
        self._detected_title: str | None = None
        # The section a front-page split title opened, with the buffer state
        # at capture: a second adjacent doc_title region continues the title
        # instead of opening a stray section.
        self._title_section_id: int | None = None
        self._title_bbox: list | tuple | None = None
        self._title_page: int | None = None
        self._title_assembler_len: int = 0

        # Running-header de-dupe: set of (page_idx_0based, region_index_within_page)
        # tuples for heading regions whose normalized content appears on multiple
        # pages — those are running headers misclassified as ``doc_title`` /
        # ``paragraph_title`` and must not produce sections.
        self._running_header_regions: set[tuple[int, int]] = set()
        # The headings that the layout model labelled "doc_title".
        self._doc_title_ids: set[int] = set()
        # The types the headings are set in, read when the first one needs them.
        self._heading_types: frozenset[LetterType] | None = None
        # The heights between which the text stands, read when a heading is repeated.
        self._text_limits: tuple[float, float] | None = None
        self._reference_heading_positions: list[int] | None = None
        self._early_reference_limit = -1

    def _handle_structural(self, label: str, content: str) -> None:
        """Record headers/footers as metadata."""
        text = content.strip()
        if not text:
            return
        if label == "header":
            self.detected_headers.append(text)
        elif label == "footer":
            self.detected_footers.append(text)

    def _handle_heading(
        self,
        label: str,
        content: str,
        page_number: int,
        bbox: list | None = None,
        *,
        from_ocr: bool = True,
        print_style: tuple[float, int, bool, bool | None] | None = None,
    ) -> None:
        """Create a new PaperSection from a heading region."""
        self._expire_pending_table_label_fragment()

        # Strip markdown heading prefix (e.g. "## Methods" → "Methods")
        # glmocr ResultFormatter adds "# " for doc_title and "## " for paragraph_title
        text = re.sub(r"^#{1,6}\s*", "", content.strip()).strip()
        # Normalize Markdown-wrapped headings emitted by OCR (e.g.
        # "**References**" → "References") before hint-section deduplication.
        text = strip_markdown_emphasis(text)
        # Watermark letters, gutter line numbers, letter spacing and
        # overprinted repeats caught inside the heading box (see text_repair).
        text = strip_heading_watermark_text(text)
        text = repair_heading_artifacts(text)
        text = _HEADING_SQUARE_RE.sub("", text)
        if not text:
            return

        # Collapse stray spaces in numbered prefixes (e.g. "3. 1 Encoder" →
        # "3.1 Encoder"; see text_repair). Without this the heading both
        # displays oddly AND fails infer_level_from_numbering, which expects
        # tightly-spelled "N.M" for level inference.
        text = collapse_numbered_prefix_spaces(text)

        # Strip LaTeX affiliation markers (e.g. "Title $ ^{1} $" → "Title")
        text = strip_affiliation_markers(text)

        if label == "paragraph_title":
            heading, answer = _split_short_answer(text)
            if answer:
                self._handle_heading(label, heading, page_number, bbox, from_ocr=from_ocr)
                self._emit_content_without_promotion(answer, page_number, bbox, from_ocr=from_ocr)
                self._flush_carry_over()
                return

        disposition = self._classify_heading_disposition(label, text, print_style)
        if disposition == HeadingDisposition.DROP_PUBLISHER_NOISE:
            logger.info("Dropping heading %r as publisher noise (page %d)", text, page_number)
            return
        if disposition == HeadingDisposition.TABLE_CAPTION:
            self._handle_table_caption(text, bbox, page_number, from_ocr=from_ocr)
            return
        if disposition == HeadingDisposition.FIGURE_CAPTION:
            self._handle_figure_caption(text, bbox, page_number, from_ocr=from_ocr)
            return
        if disposition == HeadingDisposition.BODY_TEXT:
            if self._is_pull_quote(text, page_number):
                logger.debug("Dropping pull quote, already in the text: %r", text[:80])
                return
            logger.debug("Heading gate: demoting implausible heading to content: %r", text[:80])
            self._emit_content_without_promotion(text, page_number, bbox, from_ocr=from_ocr)
            return

        # Only a real section boundary flushes a pending cross-page
        # carry-over. Headings dropped as publisher noise or rerouted to
        # captions/body above must not split a paragraph in flight.
        self._flush_carry_over()
        # Only a real section boundary invalidates stale caption tracking.
        self._caption_barriers.append(self._source_region_index)
        self._caption_barrier_boxes[self._source_region_index] = bbox_to_tuple(bbox)
        self._terminal_reference_tail_section_id = None

        # Capture doc_title on page 1 as the detected paper title.
        # Skip text that looks like a copyright/permission/license notice or a
        # cover-sheet label ("Disclaimer: This manuscript is confidential ...");
        # these sometimes precede the actual title on page 1.
        captured_title = False
        if (
            label == "doc_title"
            and self._is_front_page(page_number)
            and self._detected_title is None
            and not self._is_copyright_notice(text)
            and not is_cover_sheet_label(text)
        ):
            # OCR sometimes merges an Open-Practices badge glyph (rendered " TC")
            # from the icon row beneath the title into the doc_title region.
            # Strip it here so it pollutes neither _detected_title nor the
            # section header below (both derive from this one value). Scoped to
            # page-1 doc_title and an explicit allowlist so legitimate trailing
            # acronyms / Roman numerals (MRI, II, PTSD, DNA) are preserved.
            text = _TITLE_BADGE_GLYPH_RE.sub("", text)
            self._detected_title = text
            logger.debug("Detected doc_title on page 1: %s", self._detected_title[:80])
            captured_title = True

        # A captured title that is only a kicker gives way to the next
        # front-page doc_title, which is the title: still on the title
        # section, nothing emitted since, vertically adjacent, and the new
        # region is no masthead, byline or copyright notice, nor (under a
        # notice kicker) a title that is not itself a notice. The title
        # section takes its text, box and page.
        if (
            label == "doc_title"
            and not captured_title
            and self._is_front_page(page_number)
            and self._detected_title is not None
            and _is_title_kicker(self._detected_title)
            and _kicker_gives_way_to(self._detected_title, text)
            and self._title_section_id is not None
            and self._current_section_id == self._title_section_id
            and len(self.assembler) == self._title_assembler_len
            and self._title_bbox is not None
            and self._is_bbox_nearby(self._title_bbox, self._title_page, bbox, page_number)
            and not self._is_byline_continuation(text)
            and not self._is_copyright_notice(text)
        ):
            kicker = self._detected_title
            self._detected_title = _TITLE_BADGE_GLYPH_RE.sub("", text)
            for section in self.sections:
                if section.section_id == self._title_section_id:
                    section.header = self._detected_title
                    section.provenance = [Provenance(page_no=page_number, bbox=bbox_to_tuple(bbox))]
                    break
            self._title_bbox = bbox_to_tuple(bbox)
            self._title_page = page_number
            logger.debug(
                "Title kicker %r gave way to doc_title on page 1: %s",
                kicker,
                self._detected_title[:80],
            )
            return

        # A front-page title split across doc_title regions continues the
        # title instead of opening a stray level-1 section: still on the
        # title section, nothing emitted since, vertically adjacent, the
        # captured part is not a journal masthead, and the new region is not
        # a byline.
        if (
            label == "doc_title"
            and self._is_front_page(page_number)
            and self._detected_title is not None
            and not _SPLIT_TITLE_MASTHEAD_RE.search(self._detected_title)
            and self._title_section_id is not None
            and self._current_section_id == self._title_section_id
            and len(self.assembler) == self._title_assembler_len
            and self._title_bbox is not None
            and self._is_bbox_nearby(self._title_bbox, self._title_page, bbox, page_number)
            and not self._is_byline_continuation(text)
        ):
            continuation = _TITLE_BADGE_GLYPH_RE.sub("", text)
            # As within a region (``repair_heading_artifacts``): a slash set
            # against its word binds it to the next line.
            joint = "" if re.search(r"\S/$", self._detected_title) else " "
            self._detected_title = f"{self._detected_title}{joint}{continuation}".strip()
            for section in self.sections:
                if section.section_id == self._title_section_id:
                    section.header = self._detected_title
                    section.provenance.append(
                        Provenance(page_no=page_number, bbox=bbox_to_tuple(bbox))
                    )
                    break
            self._title_bbox = self._merge_bboxes(self._title_bbox, bbox_to_tuple(bbox))
            logger.debug("Extended split doc_title on page 1: %s", self._detected_title[:80])
            return

        # If a section hint already created a section with the same name,
        # reuse it instead of creating a duplicate (e.g., "reference" hint
        # creates "References" section, then a "References" heading appears).
        # A printed alias ("5 References", "Literature Cited") reuses it too,
        # but only while the hint section is still current: the heading then
        # belongs to the hint region just before it. Anywhere else it is a
        # separate printed section.
        text_lower = text.lower().strip()
        hint_section_id = self._hint_section_lookup.get(text_lower)
        if hint_section_id is None and self._current_section_id in self._hint_section_ids:
            for hint_key, section_id in self._hint_section_lookup.items():
                if section_id == self._current_section_id and _is_hint_alias(
                    text, hint_key, _HINT_REUSE_ALIASES.get(hint_key, frozenset())
                ):
                    hint_section_id = section_id
                    break
        if hint_section_id is not None:
            self._current_section_id = hint_section_id
            for section in self.sections:
                if section.section_id == hint_section_id:
                    section.header_is_synthetic = False
                    break
            logger.debug(
                "Heading '%s' matches existing hint section (id=%d), reusing",
                text,
                hint_section_id,
            )
            return

        # Default level from layout label; adjust paragraph_title level via
        # numbering patterns so multi-level nesting is preserved.  Numbering
        # depth maps to level as depth+1 (doc_title occupies level 1):
        #   "3 Methods"       → depth 1 → level 2
        #   "3.1 Encoder"     → depth 2 → level 3
        #   "3.2.1 Subsection"→ depth 3 → level 4
        level = _HEADING_LEVELS.get(label, 2)
        if label == "paragraph_title":
            inferred = infer_level_from_numbering(text)
            if inferred is not None:
                level = inferred + 1
        self._section_counter += 1

        # Determine parent section (closest section with lower level).
        # Skip sections created by section hints (Abstract, References) —
        # they are standalone and should not become parents of later headings.
        parent_id = 0
        for sec in reversed(self.sections):
            if sec.section_id in self._hint_section_ids:
                continue
            if sec.level < level and sec.level > 0:
                parent_id = sec.section_id
                break

        bbox_tuple = bbox_to_tuple(bbox)
        section = PaperSection(
            section_id=self._section_counter,
            header=text,
            level=level,
            parent_section_id=parent_id,
            print_style=print_style,
            provenance=[Provenance(page_no=page_number, bbox=bbox_tuple)],
        )
        self.sections.append(section)
        self._current_section_id = self._section_counter
        if label == "doc_title":
            self._doc_title_ids.add(section.section_id)
        if captured_title:
            self._title_section_id = section.section_id
            self._title_bbox = bbox_to_tuple(bbox)
            self._title_page = page_number
            self._title_assembler_len = len(self.assembler)

    def _is_byline_continuation(self, text: str) -> bool:
        """Whether a doc_title row after the title is a byline, not more title.

        A title that stops on a function word or a hyphen ("... Replication
        of") still continues whatever follows. Otherwise a name-shaped row is
        a byline and keeps its own section, as before split titles were
        joined; a Title-Case last line of bare nouns ("Interference Effect")
        is lexically the same shape and also stays apart. Line geometry does
        not separate the two: bylines sit as close to the title as wrapped
        lines do.
        """
        if not _looks_like_byline_row(text):
            return False
        title = (self._detected_title or "").rstrip()
        last_word = title.rsplit(None, 1)[-1].casefold() if title else ""
        return not (title.endswith("-") or last_word in _TITLE_FUNCTION_WORDS | {"and"})

    def _classify_heading_disposition(
        self, label: str, text: str, print_style: "Sequence | None" = None
    ) -> HeadingDisposition:
        """Classify a heading region exactly once into its terminal treatment."""
        if self._is_publisher_noise(text):
            return HeadingDisposition.DROP_PUBLISHER_NOISE
        if label != "paragraph_title":
            return HeadingDisposition.SECTION_HEADING
        # A ``paragraph_title`` is not a caption label. The loose
        # discriminators below exist for figure_title/chart_title regions,
        # where a missing separator is normal; here they stole ordinary prose.
        # BODY_TEXT keeps the sentence, which caption ownership would not.
        if _FLOAT_PROSE_CONTINUATION_RE.match(text):
            return HeadingDisposition.BODY_TEXT
        if self._LOOSE_TABLE_CAPTION_RE.match(text):
            return HeadingDisposition.TABLE_CAPTION
        if _LOOSE_FIGURE_CAPTION_RE.match(text):
            return HeadingDisposition.FIGURE_CAPTION
        if self._is_implausible_heading(text, print_style):
            return HeadingDisposition.BODY_TEXT
        return HeadingDisposition.SECTION_HEADING

    def _is_pull_quote(self, text: str, page_number: int) -> bool:
        """Whether a body row of the page already prints this whole sentence.

        A pull quote repeats a sentence of the article in display type; kept,
        it would stand in the text twice. One that shortens or rewords its
        sentence is text of its own and stays. So does a question or a numbered
        statement ("Hypothesis 2: ..."), which says what the text under it is about.
        """
        if (
            len(text.split()) <= _HEADING_MAX_SENTENCE_WORDS
            or text.rstrip().endswith("?")
            or _NUMBERED_STATEMENT_RE.match(text)
        ):
            return False
        key = alnum_key(text)
        return any(
            key in alnum_key(region.content or "")
            for region in self.json_result[page_number - 1]
            if (region.native_label or region.label) in ("text", "content")
        )

    def _is_printed_as_heading(self, print_style: "Sequence | None") -> bool:
        """Is it set in a type that other headings have, but not the text?"""
        from bibr.structure.printed_headings import letter_type, types_of_headings

        if self._heading_types is None:
            self._heading_types = types_of_headings(self.json_result)
        return letter_type(print_style) in self._heading_types

    def _is_implausible_heading(self, text: str, print_style: "Sequence | None" = None) -> bool:
        """Return True when a ``paragraph_title`` candidate should be demoted to
        content instead of opening a section.

        Conservative — each clause targets a distinct, verified false-positive
        class. The caller routes every rejection to ``_handle_content`` so the
        text is never dropped. A candidate in the type of the other headings
        (*print_style*) may end like a sentence.
        """
        stripped = text.strip()
        if not stripped:
            return False

        # (a) Table/figure captions the layout model mislabelled as a heading.
        if (
            self._TABLE_CAPTION_RE.match(stripped)
            or self._FIGURE_CAPTION_RE.match(stripped)
            or self._LOOSE_TABLE_CAPTION_RE.match(stripped)
        ):
            return True

        # (b) Reference-list lead-in ("Breiman [2001]:"), or the web address of an entry,
        # which would end the list.
        if _REF_LEADIN_RE.match(stripped) or _WEB_ADDRESS_RE.match(stripped):
            return True

        # (c) Alphabetic-char ratio < 0.4 — kills numeric OCR garbage
        # ("111115555557799991111") while real headers stay well above, short ones
        # ("3.1.4 | EEG") without their number.
        name = _HEADING_NUMBER_RE.sub("", stripped, count=1)
        non_space = sum(1 for c in name if not c.isspace())
        if non_space:
            alpha = sum(1 for c in name if c.isalpha())
            if alpha / non_space < 0.4:
                return True

        words = stripped.split()

        # (d) 1-3-word period-terminated fragment that is NOT a canonical alias,
        # NOT a standalone study marker ("Study 1.", "Experiment 2."), and has
        # no numbering prefix — kills "Best case." / "Data access." /
        # "Study 2 replicated." while keeping "Conclusion." (a DISCUSSION alias)
        # and standalone study markers.
        if (
            stripped.endswith(".")
            and 1 <= len(words) <= 3
            and infer_level_from_numbering(stripped) is None
            and STUDY_MARKER_RE.fullmatch(stripped[:-1].rstrip()) is None
        ):
            from bibr.structure.section_classifier import _classify_lookup

            section, _score = _classify_lookup(normalize_text(stripped))
            if section == CanonicalSection.UNKNOWN and not self._is_printed_as_heading(print_style):
                return True

        # (e) A copyright line ("© The Author(s) 2026"), which would take the
        # rows printed after it out of their section; an answer with a box to tick.
        if stripped.startswith(("©", "☐", "☑", "☒", "❏")):
            return True

        # (f) Long sentence-like candidate: >12 words ending in sentence
        # punctuation is prose, not a heading. In the type of the headings it can
        # have more words, and a question any number, but not as an item of a list.
        if self._is_printed_as_heading(print_style) and not _LIST_ITEM_RE.match(stripped):
            return len(words) > _PRINTED_HEADING_MAX_WORDS and stripped[-1] in ".!"
        return len(words) > _HEADING_MAX_SENTENCE_WORDS and stripped[-1] in ".!?"

    def _handle_section_hint(
        self,
        label: str,
        content: str,
        page_number: int,
        bbox: list | None = None,
        region_meta: dict | None = None,
        *,
        from_ocr: bool = True,
    ) -> None:
        """Handle regions like 'abstract' or 'reference' that imply a section."""
        self._expire_pending_table_label_fragment()
        hint_name = _SECTION_HINT_NAMES.get(label, "")

        if hint_name == "References":
            text = content.strip()
            self._start_terminal_back_matter(text, page_number, bbox)
            if self._terminal_reference_tail_section_id is not None:
                self._current_section_id = self._terminal_reference_tail_section_id
                if text:
                    self._emit_content_without_promotion(
                        text,
                        page_number,
                        bbox,
                        region_meta=region_meta,
                        from_ocr=from_ocr,
                    )
                return

        if hint_name == "References" and self._reference_region_is_section_text(content):
            text = content.strip()
            if text:
                self._handle_content(
                    text, page_number, bbox, region_meta=region_meta, from_ocr=from_ocr
                )
            return

        # Explicit Endnotes/Footnotes headings own their rows; layout hints must not create an
        # early References section that captures the later printed heading.
        if (
            hint_name == "References"
            and self._current_section_id not in self._hint_section_ids
            and self._current_section_id != 0
        ):
            current = next(
                (
                    section
                    for section in reversed(self.sections)
                    if section.section_id == self._current_section_id
                ),
                None,
            )
            if current is not None:
                from bibr.structure.section_classifier import _classify_lookup

                current_type, _score = _classify_lookup(normalize_text(current.header))
                if current_type == CanonicalSection.FOOTNOTE:
                    text = content.strip()
                    if text:
                        self._flush_carry_over()
                        self.assembler.append(
                            text,
                            page_number,
                            self._current_section_id,
                            needs_segmentation=False,
                            is_formula=False,
                            provenance=[Provenance(page_no=page_number, bbox=bbox_to_tuple(bbox))],
                            region_meta=region_meta,
                            from_ocr=from_ocr,
                        )
                    return

        # Create an implicit section if we haven't already for this label group;
        # otherwise restore _current_section_id so subsequent regions stay in
        # the correct section (e.g. references spanning multiple pages).
        if hint_name == "Abstract" and self._in_key_message_box():
            # A key-messages box beside the abstract: PP-DocLayoutV4 labels a
            # point in it abstract, and filing that under the abstract
            # appended the box to it. It stays in the box's section.
            text = content.strip()
            if text:
                self._handle_content(
                    text, page_number, bbox, region_meta=region_meta, from_ocr=from_ocr
                )
            return
        if hint_name and hint_name in self._created_hint_sections:
            last_page = self._hint_section_last_page.get(hint_name.lower())
            if (
                hint_name == "Abstract"
                and last_page is not None
                and (page_number > last_page + 1 or self._has_opened_text(last_page))
            ):
                # An abstract continues onto the next page at most, and not
                # below the heading of the introduction. A region labelled
                # abstract further on is body text the layout model mislabelled
                # (PP-DocLayoutV4 did so on page 3 of a paper with its abstract
                # on page 1), and filing it under the abstract appended a body
                # paragraph to it.
                text = content.strip()
                if text:
                    self._handle_content(
                        text, page_number, bbox, region_meta=region_meta, from_ocr=from_ocr
                    )
                return
            stored_id = self._hint_section_lookup.get(hint_name.lower())
            if stored_id is not None:
                self._current_section_id = stored_id
                self._hint_section_last_page[hint_name.lower()] = page_number
        elif hint_name:
            # Check if a heading-created section with the same name already
            # exists (heading came before the hint region).  If so, reuse it
            # instead of creating a duplicate. A printed alias of the hint
            # name ("Literature Cited", "5 References", "Abstract:") owns the
            # hint's entries too, instead of standing empty beside a
            # synthetic section, but only when it is the current section:
            # the heading immediately precedes the hint region.
            hint_lower = hint_name.lower()
            existing = None
            aliases = _HINT_REUSE_ALIASES.get(hint_lower, frozenset())
            if hint_lower == "abstract" and self._is_front_page(page_number):
                aliases = _FRONT_ABSTRACT_HEADING_ALIASES
            current_section = next(
                (
                    sec
                    for sec in reversed(self.sections)
                    if sec.section_id == self._current_section_id
                ),
                None,
            )
            if (
                current_section is not None
                and current_section.level > 0
                and current_section.section_id not in self._hint_section_ids
                and _is_hint_alias(current_section.header, hint_lower, aliases)
            ):
                existing = current_section
            if existing is None:
                for sec in self.sections:
                    if sec.header.lower() == hint_lower and sec.level > 0:
                        existing = sec
                        break

            if existing is not None:
                self._current_section_id = existing.section_id
                self._hint_section_ids.add(existing.section_id)
                logger.debug(
                    "Section hint '%s' matches existing heading section (id=%d), reusing",
                    hint_name,
                    existing.section_id,
                )
            else:
                self._section_counter += 1
                section = PaperSection(
                    section_id=self._section_counter,
                    header=hint_name,
                    level=1,
                    parent_section_id=0,
                    header_is_synthetic=True,
                )
                self.sections.append(section)
                self._current_section_id = self._section_counter
                self._hint_section_ids.add(self._section_counter)

            self._created_hint_sections.add(hint_name)
            self._hint_section_lookup[hint_name.lower()] = self._current_section_id
            self._hint_section_last_page[hint_name.lower()] = page_number

        # Process the text content itself
        text = content.strip()
        if text:
            if hint_name == "References":
                # Reference text: emit directly without sentence segmentation.
                # The extractor's reference segmenter handles splitting.
                self._flush_carry_over()
                # Defer so it gets a text_id in document order.
                # needs_segmentation=False: emit as-is, skip the segmenter.
                self.assembler.append(
                    text,
                    page_number,
                    self._current_section_id,
                    needs_segmentation=False,
                    is_formula=False,
                    provenance=[Provenance(page_no=page_number, bbox=bbox_to_tuple(bbox))],
                    region_meta=region_meta,
                    from_ocr=from_ocr,
                )
            else:
                self._handle_content(
                    text, page_number, bbox, region_meta=region_meta, from_ocr=from_ocr
                )

    def _in_key_message_box(self) -> bool:
        """Is the current section a key-messages box (its printed heading)?"""
        current = next(
            (s for s in reversed(self.sections) if s.section_id == self._current_section_id),
            None,
        )
        return (
            current is not None
            and current.level > 0
            and not current.header_is_synthetic
            and bool(_KEY_MESSAGE_HEADING_RE.match(" ".join(current.header.split())))
        )

    def _printed_reference_heading_positions(self) -> list[int]:
        """Reading-order positions of the printed references headings.

        A position counts regions in dispatch order, as
        ``_source_region_index`` does. Running heads are left out.
        """
        if self._reference_heading_positions is None:
            positions: list[int] = []
            position = 0
            reference_names = _HINT_REUSE_ALIASES["references"]
            for page_idx, regions in enumerate(self.json_result):
                for region_idx, region in enumerate(regions):
                    if (region.native_label or region.label) in _HEADING_LEVELS and (
                        page_idx,
                        region_idx,
                    ) not in self._running_header_regions:
                        text = re.sub(r"^#{1,6}\s*", "", (region.content or "").strip())
                        if _hint_alias_key(strip_markdown_emphasis(text)) in reference_names:
                            positions.append(position)
                    position += 1
            self._reference_heading_positions = positions
            if positions and self._source_region_index < positions[0]:
                self._early_reference_limit = self._body_before_bibliography(positions[0])
        return self._reference_heading_positions

    def _printed_reference_heading_follows(self) -> bool:
        """Whether a printed references heading is still to come in reading order."""
        here = self._source_region_index
        return any(position > here for position in self._printed_reference_heading_positions())

    def _body_before_bibliography(self, heading: int) -> int:
        """Find strong evidence of article prose before the first bibliography.

        A preferred citation, taxonomic synonym or source in a footnote
        can look exactly like a bibliography entry. Don't open the list
        there if two pages of prose and another main article heading still
        intervene. A supplement may have its own methods and bibliography.
        """
        from bibr.structure.section_classifier import _classify_lookup

        position = 0
        prose_pages: list[int] = []
        body_heading = -1
        for page_idx, regions in enumerate(self.json_result):
            page_start = position
            prose = 0
            has_refs = False
            for region_idx, region in enumerate(regions):
                if position >= heading:
                    return min(body_heading, prose_pages[-2]) if len(prose_pages) >= 2 else -1
                here = position
                position += 1
                if (page_idx, region_idx) in self._running_header_regions:
                    continue
                label = region.native_label or region.label
                text = (region.content or "").strip()
                if label in {"reference", "reference_content"}:
                    has_refs = True
                elif label in {"text", "content"} and len(text) >= 80:
                    prose += 1
                elif label in _HEADING_LEVELS:
                    key = _hint_alias_key(strip_markdown_emphasis(text))
                    if re.match(r"(?:appendix|appendices|supplement\w*)\b", key):
                        return -1
                    kind, _ = _classify_lookup(key)
                    if kind in {
                        CanonicalSection.INTRODUCTION,
                        CanonicalSection.METHODS,
                        CanonicalSection.RESULTS,
                        CanonicalSection.DISCUSSION,
                    }:
                        body_heading = here
            if prose >= 2 and not has_refs:
                prose_pages.append(page_start)
        return -1

    def _has_opened_text(self, abstract_page: int) -> bool:
        """Whether a heading on a page behind the abstract opens the text of the paper.

        It reads "Introduction", or it is the title a second time, as in a manuscript.
        The layout model labels this one and a title over the text of a box "doc_title".
        The "Background" of an abstract stands on the page of the abstract.
        """
        from bibr.structure.implicit_sections import _names_introduction
        from bibr.structure.page_labels import is_title_again

        return any(
            section.provenance
            and section.provenance[0].page_no > abstract_page
            and (
                section.section_id in self._doc_title_ids
                or _names_introduction(section.header)
                or is_title_again(section.header, self._detected_title)
            )
            for section in self.sections
        )

    def _reference_region_is_section_text(self, content: str) -> bool:
        """Whether a ``reference`` region is prose of the printed section it follows.

        The layout model sometimes labels a back-matter paragraph
        ``reference`` (a Lancet "Contributors" statement). Opening the
        References section there made the paragraph a bibliography entry,
        moved the reference list ahead of the remaining back matter and left
        the printed heading empty. The region stays in the current section
        when no reference hint section exists yet, the current section opened
        at a printed heading that does not name the references, a printed
        references heading follows later in reading order, and the text has
        no year, "et al." or DOI that a reference entry would carry, or
        the article body still intervenes before its first list. A singular
        "Reference" heading names the references: an empty region after it
        opens the section on the next page of the list (osf_p736e).
        """
        if "References" in self._created_hint_sections:
            return False
        current_id = self._current_section_id
        if not current_id:
            # Above the first heading: a manuscript can open with its own citation.
            return (
                self._printed_reference_heading_follows()
                and self._source_region_index < self._early_reference_limit
            )
        if current_id in self._hint_section_ids:
            return False
        current = next(
            (section for section in reversed(self.sections) if section.section_id == current_id),
            None,
        )
        if current is None or current.level <= 0 or current.header_is_synthetic:
            return False
        from bibr.structure.section_classifier import _classify_lookup

        current_type, _score = _classify_lookup(normalize_text(current.header))
        if current_type == CanonicalSection.REFERENCES:
            return False
        if _hint_alias_key(current.header) in _SINGULAR_REFERENCE_HEADINGS:
            return False
        if not self._printed_reference_heading_follows():
            return False
        is_before_the_body = self._source_region_index < self._early_reference_limit
        return is_before_the_body or not has_reference_signal(content)

    def _promotable_content_heading(self, text: str, region_meta: dict | None = None) -> str | None:
        """Return repaired heading text when a body row is a trusted section.

        Native PDF text can occasionally preserve heading glyphs as ordinary
        ``text`` regions. Promotion is deliberately narrow: short single-line
        rows that are study markers, trusted canonical aliases, or — when the
        region's font metadata says the whole row is bold — arbitrary heading
        text (the rescue for novel or OCR-corrupted headings no alias covers).
        """
        raw = text.strip()
        if not raw:
            return None
        if raw[-1] in ".!?":
            return None
        if "[" in raw or "]" in raw:
            return None

        candidate = repair_heading_artifacts(text)
        if not candidate or "\n" in candidate:
            return None
        if len(candidate) > _CONTENT_HEADING_MAX_CHARS:
            return None

        stripped = candidate.strip()
        words = stripped.split()
        if not words or len(words) > _CONTENT_HEADING_MAX_WORDS:
            return None
        non_space = sum(1 for c in stripped if not c.isspace())
        if non_space:
            alpha = sum(1 for c in stripped if c.isalpha())
            if alpha / non_space < 0.4:
                return None

        if STUDY_MARKER_RE.match(stripped):
            return stripped

        from bibr.structure.section_classifier import _classify_lookup_full

        section, _score, trusted = _classify_lookup_full(normalize_text(stripped))
        if section != CanonicalSection.UNKNOWN and trusted:
            return stripped

        # Font-signal rescue. Tighter word cap than the alias paths — without
        # an alias match, longer bold rows are more often sentence fragments
        # than headings. ``_is_implausible_heading`` vetoes anything the
        # plausibility gate would bounce straight back to content (captions,
        # reference lead-ins) — promotion and gate must never disagree, or a
        # promoted heading would oscillate between the two handlers.
        if (
            region_meta is not None
            and region_meta.get("font_bold")
            and len(stripped) >= 3
            and len(words) <= _BOLD_HEADING_MAX_WORDS
            and _BULLET_ROW_RE.match(stripped) is None
            and not self._is_implausible_heading(stripped)
        ):
            return stripped
        return None

    def _split_run_in_subheading(
        self,
        text: str,
        styled: str | None,
        *,
        page_number: int,
        from_ocr: bool,
    ) -> _RunIn | None:
        """Split a formatted run-in subheading (``<b>Participants.</b> We recruited...``).

        Returns the parts when a body paragraph inside a regular body section opens
        with a bold/italic canonical subheading (or numbered subsection) followed by
        ``.`` or ``:`` and substantial regular prose. Behind such a subheading, any label
        in the same type is the next one ("Lyric Recall Task." after "Questionnaires.");
        a label in another type belongs to the subsection. Never splits
        title/front-matter, structured abstracts or reference lists.
        """
        if self._current_section_id <= 0:
            return None
        if self._is_reference_list_section(self._current_section_id):
            return None
        by_id = {s.section_id: s for s in self.sections}
        current = by_id.get(self._current_section_id)
        if current is None or current.header_is_synthetic:
            return None
        if (
            current.section_id == self._title_section_id
            or current.section_id in self._doc_title_ids
            or current.section_id in self._hint_section_ids
        ):
            return None
        from bibr.structure.section_classifier import _classify_lookup

        # Walk the ancestor chain: reject anything inside Abstract/References/Keywords
        # (including structured abstract subsections such as "Abstract -> Methods")
        # and require an enclosing printed Methods or Results section. Note that top-level
        # body headings (level 2) have the doc_title (level 1) as parent_section_id, so
        # _title_section_id / _doc_title_ids are checked on ``current`` above, not ancestors.
        in_allowed = False
        node: PaperSection | None = current
        seen: set[int] = set()
        while node is not None and node.section_id not in seen:
            seen.add(node.section_id)
            if node.section_id in self._hint_section_ids:
                return None
            node_type, _score = _classify_lookup(normalize_text(node.header))
            if node_type in (
                CanonicalSection.ABSTRACT,
                CanonicalSection.REFERENCES,
                CanonicalSection.KEYWORDS,
            ):
                return None
            if node.section_id not in self._run_in_types and node_type in _RUN_IN_ALLOWED_SECTIONS:
                in_allowed = True
            parent_id = node.parent_section_id
            node = by_id.get(parent_id) if parent_id else None
        if not in_allowed:
            return None
        # Also block structured-abstract subsections on page 1 ("Abstract" -> "Methods"
        # before any "Introduction" has opened).
        if page_number == 1:
            seen_abstract = False
            seen_intro = False
            for sec in self.sections:
                sec_type, _ = _classify_lookup(normalize_text(sec.header))
                if sec_type == CanonicalSection.ABSTRACT:
                    seen_abstract = True
                elif sec_type == CanonicalSection.INTRODUCTION:
                    seen_intro = True
            if seen_abstract and not seen_intro:
                return None

        rest_styled: str | None = None
        if styled:
            m = _RUN_IN_STYLED_RE.match(styled)
            if m is None:
                return None
            printed = html_lib.unescape(m.group("label")).strip()
            rest_styled = m.group("rest").strip()
        elif from_ocr:
            m = _RUN_IN_MD_RE.match(text)
            if m is None:
                return None
            printed = m.group("label").strip()
        else:
            return None

        # Must terminate the run-in heading with '.' or ':' (either inside or right after tags).
        mark = m.group("punct") or printed[-1:]
        if mark not in (".", ":"):
            return None
        parted = _cut_label(text, printed)
        if parted is None:
            return None
        label, body_text = parted
        if not label or "\n" in label:
            return None
        if "[" in label or "]" in label or _BULLET_ROW_RE.match(label):
            return None

        print_type = m.group("open") + mark
        is_numbered = bool(_RUN_IN_NUMBERED_RE.match(label))
        is_next = self._run_in_types.get(
            self._current_section_id
        ) == print_type and not _RUN_IN_NOTE_RE.match(label)
        if not (is_numbered or is_next or normalize_text(label) in _RUN_IN_SUBHEADINGS):
            return None
        most_words = _RUN_IN_NUMBERED_MAX_WORDS if is_numbered else _RUN_IN_MAX_LABEL_WORDS
        if len(label.split()) > most_words:
            return None
        if not (label[0].isupper() or is_numbered):
            return None
        if (
            self._classify_heading_disposition("paragraph_title", label)
            != HeadingDisposition.SECTION_HEADING
        ):
            return None

        # Require substantial unstyled body prose after the run-in label.
        if (
            len(body_text) < _RUN_IN_MIN_BODY_CHARS
            or len(body_text.split()) < _RUN_IN_MIN_BODY_WORDS
        ):
            return None
        if rest_styled and re.fullmatch(r"(?:<(?:b|i)>)+.*(?:</(?:b|i)>)+", rest_styled, re.DOTALL):
            return None
        return _RunIn(label, body_text, rest_styled, print_type)

    def _apply_outline_hierarchy(self) -> None:
        """Override heading levels from the PDF outline (bookmarks) when enabled.

        The outline is the document's own declared section tree — the most
        authoritative hierarchy signal. Bookmark titles are fuzzily matched
        (title + page) to the detected headings; a confidently matched heading
        takes the bookmark's compressed 1-based level, overriding the
        numbering-derived level from :meth:`_handle_heading`. Matched sections
        are flagged ``outline_level_authoritative`` so the later
        ``assign_hierarchy_from_top_level`` pass leaves their level/parent
        intact (the same protection numbered headings already enjoy). Unmatched
        headings keep their existing level/parent.

        Inert unless an outline was threaded in AND
        ``Settings.pipeline.outline_headings`` is on.
        """
        if not self._outline:
            return
        if not self._settings.pipeline.outline_headings:
            return

        from bibr.input.pdf_outline import HeadingRef, match_outline_to_headings

        # Candidate headings: real sections only — skip Root and standalone
        # hint sections (Abstract/References), which never carry outline levels
        # and must not become parents.
        candidates = [
            s for s in self.sections if s.level > 0 and s.section_id not in self._hint_section_ids
        ]
        if not candidates:
            return

        def _heading_ref(sec: PaperSection) -> HeadingRef:
            page_no: int | None = None
            y_top: float | None = None
            if sec.provenance:
                prov = sec.provenance[0]
                page_no = prov.page_no
                if prov.bbox is not None:
                    # bbox y1 is glmocr-normalized 0..1000, top-origin; scale to
                    # the 0..1 page-height fraction the matcher expects.
                    y_top = prov.bbox[1] / 1000.0
            return HeadingRef(text=sec.header, page_no=page_no, y_top=y_top)

        refs = [_heading_ref(s) for s in candidates]
        matched = match_outline_to_headings(self._outline, refs)
        if not matched:
            return

        for idx, level in matched.items():
            sec = candidates[idx]
            sec.level = level
            sec.outline_level_authoritative = True

        # Recompute parents for matched sections against the NEW levels, using
        # the same nearest-preceding-lower-level rule as _handle_heading. Other
        # sections keep their parents; the later hierarchy pass owns those.
        matched_ids = {candidates[idx].section_id for idx in matched}
        for i, sec in enumerate(self.sections):
            if sec.section_id not in matched_ids:
                continue
            parent_id = 0
            for prev in reversed(self.sections[:i]):
                if prev.section_id in self._hint_section_ids:
                    continue
                if 0 < prev.level < sec.level:
                    parent_id = prev.section_id
                    break
            sec.parent_section_id = parent_id
