"""Locating metadata and reference rows in the parsed sentence stream.

``RefLocator`` owns everything about WHERE the paper's front matter and
reference list live in ``sentences_df`` — canonical-section mapping, the
metadata cutoff, reference-section discovery (header-alias override →
canonical map → header-text → layout-hint fallbacks), and boundary-orphan
reclaim. It never calls an LLM and never parses reference contents; those
belong to ``bibr.extract.core_metadata`` and ``bibr.extract.ref_extractor``.
"""

import logging
import re
import unicodedata
from typing import SupportsIndex, SupportsInt

import pandas as pd

from bibr.config import GlobalSettings, snapshot_settings
from bibr.extract.author_email_harvester import _CORRESPONDING_MARKER_RE
from bibr.ocr.ref_patterns import (
    _AUTHOR_DATE_COMMA_LEAD,
    SOURCE_LOCATOR_RE,
    _looks_like_author_date_start,
)
from bibr.ocr.ref_patterns import _REF_HEADER_RE as _WHOLE_REF_HEADER_RE
from bibr.paper_contents import CanonicalSection, PaperContents
from bibr.structure.reference_boundaries import TERMINAL_REFERENCE_BOUNDARY_RE
from bibr.utils.text import YEARISH_RE, normalize_text

logger = logging.getLogger(__name__)

# A printed section header that literally IS a references heading (optionally
# numbered). Used to pre-empt the classifier-assigned canonical map in
# collect_reference_rows — start-anchored so headers merely mentioning
# references mid-string do not match.
_REF_HEADER_RE = re.compile(
    r"^\s*(?:\d{1,2}[.)]?\s+)?"
    r"(?:references|bibliography|works cited|literature cited|reference list)\b",
    re.IGNORECASE,
)


# The plural reference-list words anywhere in a heading, as whole words:
# "Selected References", "Appendix B. References", "Annotated Bibliography".
_REF_HEADER_WORD_RE = re.compile(
    r"\b(?:references|bibliography|works cited|literature cited|reference list)\b",
    re.IGNORECASE,
)


def _is_printed_reference_heading(header: str) -> bool:
    """True when *header* opens on an English references word or is, as a
    whole, a references heading in any language the grammar lists."""
    text = header.strip()
    return bool(_REF_HEADER_RE.match(text) or _WHOLE_REF_HEADER_RE.match(text))


def _is_reference_heading(header: str) -> bool:
    """True when *header* reads as a references heading.

    A reference-list word as a whole word anywhere in it, or the multilingual
    grammar in ``bibr.ocr.ref_patterns`` spanning the whole heading (optional
    numbering and decoration only). A heading that only contains the letters
    or the singular, such as "Revealed Preferences", "Reference standard",
    "Reference values" or "Self-reference effects", never qualifies.
    """
    text = header.strip()
    return bool(_REF_HEADER_WORD_RE.search(text) or _WHOLE_REF_HEADER_RE.match(text))


# Recognize parenthesized, dash-delimited, whitespace-separated, and period-delimited reference
# numbers, including non-Latin and CJK/Hangul author text.
_ENTRY_NUMBERING_RE = re.compile(
    r"^\s*(?:"
    r"\[\d{1,3}\]\s*"
    r"|\(\d{1,3}\)\s*"
    r"|\d{1,3}\s*[-–—]\s+"
    r"|\d{1,3}[.)](?:\s+|(?=[^\d\s]))"
    r"|\d{1,3}\s+(?=[A-ZÀ-ÖØ-ÞЀ-ЯҊ-Ҿ\uAC00-\uD7AF\u4E00-\u9FFF\u3400-\u4DBF\u3040-\u30FF])"
    r")"
)


def _printed_entry_number(text: str) -> int | None:
    """Return the printed list number of a reference row, when present."""
    match = _ENTRY_NUMBERING_RE.match(text)
    if match is None:
        return None
    digits = re.search(r"\d{1,3}", match.group(0))
    return int(digits.group(0)) if digits else None


def _numbered_bibliography(texts: list[str]) -> bool:
    """Some journals print the entire bibliography under 'Notes'.

    Require a continuous list from 1, nearly all entries dated and at
    least half with a source locator. Ordinary prose notes and short-form
    citations still go through the separate footnote-citation path.
    """
    entries: list[str] = []
    for text in texts:
        number = _printed_entry_number(text)
        if number is not None:
            if number != len(entries) + 1:
                return False
            entries.append(text)
    if len(entries) < 5 or len(entries) * 4 < len(texts) * 3:
        return False
    dated = [entry for entry in entries if YEARISH_RE.search(entry)]
    return len(dated) * 5 >= len(entries) * 4 and (
        sum(bool(SOURCE_LOCATOR_RE.search(entry)) for entry in dated) * 2 >= len(entries)
    )


# Boundary-only evidence that a row opens an unnumbered author/byline entry.
# Deliberately narrower than ``_looks_like_complete_entry_start``: journal and
# container continuations can be capitalized and carry a later online year.
_AUTHOR_BYLINE_ONSET_RE = re.compile(
    r"^\s*[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'’`-]+"
    r"(?:,\s*(?:[A-Z]\.?\s*){1,4}|(?:\s+[A-Z]\.?){1,4})"
    r"(?:\s*[,;&]|\s+et al\b|\s*\()"
)

# A bare ORCID printed inline in a front-matter footnote (no orcid.org URL),
# e.g. "… University of Zagreb 0000-0002-5438-0665". De Gruyter prints ORCIDs
# this way, so the orcid.org text mask in collect_core_metadata_rows misses
# them; this inline form lets the page-1 footnote rescue pull those rows in.
_ORCID_BARE_INLINE_RE = re.compile(r"\b\d{4}-\d{4}-\d{4}-\d{3}[\dX]\b")


def _is_cjk_char(ch: str) -> bool:
    """Whether *ch* is a caseless CJK ideograph, Hangul syllable, or Japanese kana."""
    code = ord(ch)
    return (
        0xAC00 <= code <= 0xD7AF
        or 0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3040 <= code <= 0x30FF
        or ch == "々"
    )


def _is_entry_start_char(ch: str) -> bool:
    """Whether *ch* can open a reference entry (uppercase letter or caseless CJK/Hangul)."""
    return bool(ch) and (ch.isupper() or _is_cjk_char(ch))


# Unnumbered CJK/Hangul/Kana reference onset: caseless East Asian script
# followed by a plausible publication year within the opening clause.
_CJK_ENTRY_ONSET_RE = re.compile(
    r"^\s*[\"'“「『]?"
    r"[々\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF]"
    r".{0,80}?(?:1[6-9]|20)\d{2}"
)


def _looks_like_complete_entry_start(text: str) -> bool:
    s = _ENTRY_NUMBERING_RE.sub("", text.lstrip(), count=1).lstrip("*∗†‡•▪◦ ")
    return bool(s) and _is_entry_start_char(s[0]) and bool(YEARISH_RE.search(text))


def _opens_first_numbered_entry(text: str) -> bool:
    """Whether *text* opens entry 1 of a numbered list: "1. Schyver Grace. A History …".

    The number must be 1 and the entry must go on in a capital, CJK/Hangul
    character, or a quote, so a continuation such as "(1), 35-43." is not
    taken for an entry start.
    """
    match = _ENTRY_NUMBERING_RE.match(text)
    if match is None or _printed_entry_number(text) != 1:
        return False
    rest = text[match.end() :].lstrip(" .)\t\r\n")
    return bool(rest) and (_is_entry_start_char(rest[0]) or rest[0] in "\"'“‘«「『")


# A row that opens on a year: "1974:", "(1974)". A hanging-indent author-year
# list can print the name on one line and the year on the next.
_YEAR_LEAD_RE = re.compile(r"^\s*\(?(?:1[5-9]|20)\d{2}[a-z]?\b")


def _is_name_only_row(text: str) -> bool:
    """Whether *text* is a bare "Family, Given" name, as in "Rischel, Jørgen"."""
    match = _AUTHOR_DATE_COMMA_LEAD.fullmatch(text.strip())
    return match is not None and not match.group("tail").strip(" .,;:")


def _looks_like_terminal_reference_start(text: str) -> bool:
    """High-precision onset evidence used only for terminal spill trimming."""
    if _ENTRY_NUMBERING_RE.match(text):
        return True
    return bool(
        (_AUTHOR_BYLINE_ONSET_RE.match(text) and YEARISH_RE.search(text))
        or _looks_like_author_date_start(text)
        or _CJK_ENTRY_ONSET_RE.match(text)
    )


# Layout labels of a region the layout model read as part of a reference list.
_REFERENCE_REGION_LABELS = frozenset({"reference", "reference_content"})

# How a finished reference entry ends: a full stop, a page, year or identifier
# digit, or a closing bracket ("… Food Control 4;189-201.", "… [cited 2024].").
# An entry that breaks off mid-title ("… used by the Codex") does not.
_FINISHED_ENTRY_END_RE = re.compile(r"[.\d)\]。．]\s*$")

# The heading of a part appended after the article with a list of its own: an
# appendix or supplement, or a reference list named as the supplement's.
_APPENDED_PART_HEADING_RE = re.compile(
    r"^\s*(?:(?:online|electronic)\s+)?"
    r"(?:supplement(?:ary|al)?\b|supporting\s+(?:information|material)|appendi(?:x|ces)\b"
    r"|annex(?:e|es)?\b|SI\s+(?:references|bibliography|appendix)\b)",
    re.IGNORECASE,
)


def _later_page(page: object, than: object) -> bool:
    """Whether *page* is a later page than *than* (False when either is unknown)."""
    current, previous = _page_index(page), _page_index(than)
    return current is not None and previous is not None and current > previous


# The head of a list filed outside the reference section. Between two entry
# starts of a reclaimed head lie the other rows of one entry (its title, its
# publisher) or the "——" repeats of its author: at most this many.
_HEAD_MAX_CONTINUATION_ROWS = 4
# Entry starts read at the top of the list for its order and name style, and
# how many of them the list must show.
_HEAD_LIST_SAMPLE = 8
_HEAD_MIN_LIST_STARTS = 4
_HEAD_LIST_SAMPLE_ROWS = 60


# The initials after a family name: "A.", "A. B.", "J.-P.", or "AB" before a
# separator.
_INITIALS_RUN_RE = re.compile(r"(?:[A-ZÀ-ÖØ-Þ]{1,2}(?:\.|(?=[\s,;:(&]|$))[\s\-\u2010]*)+")
_BYLINE_CONNECTORS = ("and ", "et ", "und ", "y ", "e ")


def _family_lead(text: str) -> tuple[str, str] | None:
    """The family name a row opens on, as a sort key, and how the name is written.

    The style is "given" for a given name in full ("Chakraborty, Aishika. …")
    and, for initials, says what follows them: "initials+byline" when the
    byline goes on or closes on its year ("Bechtel, W., Abrahamsen, A. …",
    "Bechtel, W. (2009). …"), "initials+colon" ("Adams, A. B.: …"),
    "initials+end" for a bare name and "initials+text" otherwise. None when
    the row does not open on "Family, Given".
    """
    collapsed = " ".join(text.split())
    match = _AUTHOR_DATE_COMMA_LEAD.match(collapsed)
    if match is None:
        return None
    family = unicodedata.normalize("NFKD", match.group("family")).casefold()
    key = "".join(char for char in family if char.isalpha())
    if not key:
        return None
    after_family = collapsed[match.end("family") :].lstrip(", ")
    initials = _INITIALS_RUN_RE.match(after_family)
    if initials is None:
        return key, "given"
    rest = after_family[initials.end() :].lstrip()
    if not rest:
        return key, "initials+end"
    if rest[0] in ",;(&" or rest.startswith(_BYLINE_CONNECTORS):
        return key, "initials+byline"
    return key, "initials+colon" if rest[0] == ":" else "initials+text"


def _number_shape(text: str) -> str | None:
    """How a row prints its list number: "[#]", "#.", "(#)" or "#"."""
    match = _ENTRY_NUMBERING_RE.match(text)
    if match is None:
        return None
    return re.sub(r"\d+", "#", "".join(match.group(0).split()))


def _page_index(page: object) -> int | None:
    if not isinstance(page, (str, bytes, bytearray, SupportsInt, SupportsIndex)):
        return None
    try:
        return int(page)
    except (TypeError, ValueError, OverflowError):
        return None


# A four-digit year, compared entry by entry between two printings of a list.
_LIST_YEAR_RE = re.compile(r"\b(?:1[6-9]|20)\d{2}\b")

# A row holding only a list number ("2.", "[3]"): old journals print the
# number on its own line before the entry.
_BARE_ENTRY_NUMBER_RE = re.compile(r"^\s*(?:\[\d{1,3}\]|\(\d{1,3}\)|\d{1,3}\.?)\s*$")

# A references heading printed run-in at the start of a row and closed by a
# period, colon or dash: "Bibliography.—1.", "REFERENCES: 1. Abel, …".
_RUN_IN_REF_HEADING_RE = re.compile(
    r"^\s*(?:references|bibliography|literature cited|works cited)"
    r"\s*(?:[.:]\s*(?:[-–—]|&[mn]dash;)?|[-–—]|&[mn]dash;)\s*",
    re.IGNORECASE,
)


# Reference-list headings in Latin script, as lowercase letters without
# accents, that a heading row the OCR misread is compared against.
_REF_HEADING_SPELLINGS = (
    "bibliography",
    "bibliographie",
    "bibliografia",
    "references",
    "referencias",
    "referenzen",
    "literaturverzeichnis",
)


def _reads_as_misread_reference_heading(text: str) -> bool:
    """Whether a row on its own is a references heading the OCR misread.

    "BIBLIOGRfU'HIE." and "BIBLIOGRAPHI€." for "BIBLIOGRAPHIE.": one word of at
    least eight letters, at most two other characters, at least three in four
    letters capitals, and its letters (accents dropped) within two edits of a
    known heading that begins with the same letter and is at most one letter
    longer or shorter. "BIOGRAPHIE" (three edits), "PREFERENCES" (another
    first letter) and "BIBLIOGRAPHIQUE" (two letters longer) do not qualify.
    """
    word = text.strip().rstrip(".:;,")
    if not word or any(char.isspace() for char in word):
        return False
    letters = [char for char in word if char.isalpha()]
    if len(letters) < 8 or len(word) - len(letters) > 2:
        return False
    if 4 * sum(char.isupper() for char in letters) < 3 * len(letters):
        return False
    folded = "".join(
        char
        for char in unicodedata.normalize("NFKD", "".join(letters).lower())
        if not unicodedata.combining(char)
    )
    from rapidfuzz.distance import Levenshtein

    return any(
        folded[0] == heading[0]
        and abs(len(folded) - len(heading)) <= 1
        and Levenshtein.distance(folded, heading, score_cutoff=2) <= 2
        for heading in _REF_HEADING_SPELLINGS
    )


# Back-matter statement sections that never hold a reference list of their own.
_STATEMENT_SECTION_TYPES = frozenset(
    {
        CanonicalSection.ENDNOTE,
        CanonicalSection.COI,
        CanonicalSection.FUNDING,
        CanonicalSection.ACKNOWLEDGMENT,
        CanonicalSection.OPEN_DATA,
        CanonicalSection.ETHICS,
        CanonicalSection.AUTHOR_CONTRIBUTIONS,
        CanonicalSection.UNKNOWN,
    }
)

# A references heading holding fewer dated entries than this counts as empty.
_DISPLACED_HEADING_MAX_ENTRIES = 3
# A statement section must hold at least this many dated entries to be the list.
_DISPLACED_MIN_ENTRIES = 5


# "Please cite as:" / "Cite as:" at the foot of a list, and the label a Spanish
# journal sets there in capitals with no colon ("FORMA DE CITAR Farrell MD. …").
# The labels that name the article ("To cite this article:", "Cite this paper
# as:", …) come from bibr.extract.self_citation, which reads the same block on
# the first page.
_CITE_AS_CUE_RE = re.compile(
    r"^\W*(?:(?:please\s+)?cite\s+as\s*:|forma\s+de\s+citar\b)", re.IGNORECASE
)
# The citation after the cue opens like an entry; with more dated entry starts
# after it than this, the block sits inside the list (a sidebar read early).
_OWN_CITATION_MAX_ENTRY_STARTS = 2


def _opens_own_citation(text: str) -> bool:
    """Whether a row opens the article's own citation block."""
    from bibr.extract.self_citation import _cue

    if _CITE_AS_CUE_RE.match(text):
        return True
    match, names_this_article = _cue(text)
    return match is not None and names_this_article


def _own_citation_ends_list(texts: list[str], position: int) -> bool:
    """Whether the row at *position* is the article's own citation printed below the list.

    Journals print "To cite this article: …" or "Please cite as: …" with the
    dates and the licence under the last reference; read on, the block became
    one more entry or ran into the last one. It ends the list when nothing
    after it continues the list: no numbered row and at most the citation's
    own entry start(s).
    """
    if not _opens_own_citation(texts[position]):
        return False
    after = texts[position + 1 :]
    if any(_printed_entry_number(text) is not None for text in after):
        return False
    return sum(map(_is_dated_entry_start, after)) <= _OWN_CITATION_MAX_ENTRY_STARTS


def _is_dated_entry_start(text: str) -> bool:
    """Whether a row opens a reference entry and carries a year."""
    return _looks_like_terminal_reference_start(text) and bool(YEARISH_RE.search(text))


def _reads_as_list_row(text: str) -> bool:
    """Whether a row continues a reference list: a list number, an entry onset or a year."""
    return bool(
        _BARE_ENTRY_NUMBER_RE.match(text)
        or _ENTRY_NUMBERING_RE.match(text)
        or _AUTHOR_BYLINE_ONSET_RE.match(text)
        or _LIST_YEAR_RE.search(text)
    )


class RefLocator:
    """Finds the metadata/reference row ranges in a paper's sentence stream."""

    # Priority order to find the "split" point in the paper
    CUTOFF_PRIORITY = (
        CanonicalSection.INTRODUCTION,
        CanonicalSection.METHODS,
        CanonicalSection.RESULTS,
        CanonicalSection.DISCUSSION,
    )

    def __init__(
        self,
        contents: PaperContents,
        *,
        settings: GlobalSettings | None = None,
    ):
        self.contents = contents
        self.sentences_df = contents.sentences_df
        self._settings = settings if settings is not None else snapshot_settings()

        # Cache for section mapping: Canonical Enum -> First matching Raw String
        self._canonical_map: dict[CanonicalSection, str] = {}
        self._is_mapped = False

    def map_canonical_sections(self) -> None:
        """
        Maps raw section names to canonical types using pre-classified sections.
        Only runs once per instance.
        """
        if self._is_mapped:
            return

        for section in self.contents.sections:
            if (
                section.section_type
                and section.section_type != CanonicalSection.UNKNOWN
                and section.section_type not in self._canonical_map
            ):
                self._canonical_map[section.section_type] = section.header
                logger.debug(f"Mapped '{section.header}' to {section.section_type}")

        self._is_mapped = True

    def get_cutoff_index(self) -> int:
        """
        Returns the integer index (iloc) where the metadata ends.
        """
        self.map_canonical_sections()

        cap = self._settings.llm.core_cutoff_max_sentences

        has_section_col = "section_name" in self.sentences_df.columns
        for section_type in self.CUTOFF_PRIORITY:
            if has_section_col and section_type in self._canonical_map:
                raw_name = self._canonical_map[section_type]

                # Create a boolean mask for where this section appears
                mask = self.sentences_df["section_name"] == raw_name

                if mask.any():
                    # argmax returns the index of the first True value
                    # This gives us the integer position for iloc
                    import numpy as np

                    cutoff = int(np.asarray(mask.values).argmax())
                    if cap > 0 and cutoff > cap:
                        # A late cutoff means the earlier IMRaD headers were
                        # misclassified: the first-matching type is deep in the
                        # body. Cap the front-matter slice and note it (``-v``) — this
                        # is the observability signal for early-section
                        # classification failure.
                        logger.info(
                            "Core-metadata cutoff for %s at iloc %d exceeds cap; "
                            "capping to %d (early section classification likely failed).",
                            section_type.name,
                            cutoff,
                            cap,
                        )
                        return cap
                    return cutoff

        # No IMRaD-style section break — common for short comments,
        # editorials, and brief reports. Use a sentence-count heuristic
        # for the metadata cutoff. INFO-level: this is a normal outcome,
        # not a failure.
        fallback = cap if cap > 0 else 250
        logger.info(
            "No IMRaD section header found; using leading %d sentences for metadata extraction.",
            fallback,
        )
        return fallback

    def collect_core_metadata_rows(
        self,
        cutoff_iloc: int,
        *,
        allowed_text_ids: frozenset[int] | None = None,
    ) -> pd.DataFrame:
        """
        Collects all rows considered part of the metadata.
        This includes all rows before the cutoff, plus any rows in the document
        that contain "ORCID".
        """
        # 1. Select all rows up to the cutoff
        metadata_df = self.sentences_df.iloc[:cutoff_iloc].copy()

        # 2. Find rows with "ORCID" throughout the ENTIRE document.
        # Only include the individual rows containing "orcid.org", not entire
        # sections — expanding to full sections can pull in reference text
        # whose DOIs then get mistakenly used as the paper's own DOI.
        text = self.sentences_df["text"]
        rescue_mask = text.str.contains("orcid.org", case=False, na=False)

        # 2b. Front-matter affiliation/ORCID footnotes that the page-flattened
        # stream pushes BELOW the cutoff (De Gruyter house style): page-1 rows
        # carrying a corresponding-author marker or a BARE ORCID (no orcid.org
        # URL). Without this the metadata LLM never sees them and emits null
        # affiliation/ORCID. Scoped to page 1 to avoid dragging body/reference
        # text into the metadata context. DOI selection is unaffected — it reads
        # the separate iloc[:cutoff] slice (see extract_core_metadata), so no
        # reference DOI leaks in here.
        if "page_number" in self.sentences_df.columns:
            page1 = self.sentences_df["page_number"] == 1
            footnote = page1 & (
                text.str.contains(_CORRESPONDING_MARKER_RE, na=False)
                | text.str.contains(_ORCID_BARE_INLINE_RE, na=False)
            )
            rescue_mask = rescue_mask | footnote

        orcid_df = self.sentences_df[rescue_mask].copy()

        # 3. Combine and drop duplicates (by index)
        # Using concat and checking indices is cleaner than manual numpy array manipulation
        combined_df = pd.concat([metadata_df, orcid_df])

        # Remove duplicate indices (rows that are both before cutoff and contain ORCID)
        combined_df = combined_df[~combined_df.index.duplicated(keep="first")]

        # 4. Sort by index to maintain document flow
        combined_df = combined_df.sort_index()

        if allowed_text_ids is not None:
            if "text_id" not in combined_df.columns:
                return combined_df.iloc[0:0]
            combined_df = combined_df[combined_df["text_id"].isin(allowed_text_ids)]

        return combined_df

    def _model_reference_header(self, threshold: float = 0.5) -> str | None:
        """Header of the last section whose heading region the front-role model
        calls ``ref_header`` with probability >= ``threshold``, else None."""
        from bibr.extract.front_role import FrontRolePredictions

        predictions = getattr(self.contents, "front_role_predictions", None)
        if not isinstance(predictions, FrontRolePredictions):
            return None
        summaries = getattr(self.contents, "region_summaries", None) or []
        by_section: dict[int, list] = {}
        for summary in summaries:
            if summary.section_id is not None and summary.label in ("paragraph_title", "doc_title"):
                by_section.setdefault(summary.section_id, []).append(summary)
        for section in reversed(self.contents.sections):
            header = (section.header or "").strip()
            if section.level <= 0 or not header:
                continue
            for summary in by_section.get(section.section_id, ()):
                scores = predictions.get(summary.page, summary.index)
                if scores is not None and scores.get("ref_header") >= threshold:
                    return section.header
        return None

    def collect_reference_rows(self) -> pd.DataFrame:
        """Collects all rows considered part of the reference list.

        A section whose printed header IS a references heading takes
        precedence over the classifier-assigned canonical map: the classifier
        occasionally types a body section as REFERENCES while the literal
        "References" header gets UNKNOWN (exp #2: 09567976241258149), and the
        canonical-map path would then short-circuit on the wrong section.
        Falls back to the canonical map, then to header-text and layout-hint
        heuristics.
        """
        self.contents.reference_boundary_reason_flags = []
        self.map_canonical_sections()

        displaced = self._collect_displaced_entry_rows()
        if displaced is not None:
            heading, displaced_df = displaced
            self._demote_overridden_references(heading)
            self._reclassify_as_references(displaced_df)
            return self._trim_terminal_boundary(displaced_df)

        has_section_col = "section_name" in self.sentences_df.columns

        # Step 0: trust what is printed — a literal references heading wins,
        # in any language the heading grammar lists. English-only, a German
        # "Literatur" list lost to a two-row body section the front-role model
        # or the layout fallback offered first (EXCITE dev 40753, 32265). An
        # English heading still goes first: with "References" and "13 Literatur"
        # both printed over halves of one list, the later German one took the
        # shorter half (EXCITE dev 32707).
        section_names = (
            list(reversed(self.sentences_df["section_name"].dropna().unique()))
            if has_section_col
            else []
        )
        printed = [str(name) for name in section_names if _REF_HEADER_RE.match(str(name).strip())]
        printed += [
            str(name)
            for name in section_names
            if str(name) not in printed and _is_printed_reference_heading(str(name))
        ]
        if not printed:
            for name in section_names:
                if str(name).strip().casefold() not in {"notes", "endnotes"}:
                    continue
                rows = self.sentences_df.loc[self.sentences_df["section_name"] == name, "text"]
                if _numbered_bibliography(rows.astype(str).tolist()) and not any(
                    _is_reference_heading(str(other)) for other in section_names
                ):
                    printed.append(str(name))
                    self._add_boundary_flag("numbered_bibliography_in_notes")
                    break
        if has_section_col:
            for section_name in printed:
                mask = self.sentences_df["section_name"] == section_name
                if not mask.any():
                    continue
                header_df: pd.DataFrame = self._drop_preceding_article_rows(
                    self.sentences_df[mask].copy()
                )
                if header_df.empty:
                    continue
                mapped = self._canonical_map.get(CanonicalSection.REFERENCES)
                if mapped is not None and mapped != section_name:
                    logger.info(
                        f"Header-alias override: using section '{section_name}' over "
                        f"canonical-map REFERENCES section '{mapped}'"
                    )
                self._demote_overridden_references(section_name)
                self._reclassify_as_references(header_df)
                reclaimed = self._reclaim_boundary_orphans(header_df, section_name)
                return self._trim_terminal_boundary(reclaimed)

        # Step 0b: a heading the front-role classifier scores as a reference
        # header (any language/script) is as good as the printed English one.
        # The regex above is English-only and misses ~19% of val120 headers
        # (Literaturverzeichnis, Bibliografía, Список литературы, 参考文献),
        # which silently disabled the geometry segmenter tier.
        if has_section_col:
            model_header = self._model_reference_header()
            if model_header is not None:
                mask = self.sentences_df["section_name"] == model_header
                header_df = self._drop_preceding_article_rows(self.sentences_df[mask].copy())
                if (
                    not header_df.empty
                    and not header_df["text"].astype(str).str.contains(YEARISH_RE).any()
                ):
                    # A list without a single year is a body heading the model
                    # misread ("Auswertung" above two sentences of results).
                    logger.info(
                        f"Front-role model header: section '{model_header}' holds no "
                        "dated row; not taking it as the reference section"
                    )
                elif not header_df.empty:
                    logger.info(
                        f"Front-role model header: using section '{model_header}' "
                        "as the reference section"
                    )
                    self.contents.reference_boundary_reason_flags.append("front_role_ref_header")
                    self._demote_overridden_references(model_header)
                    self._reclassify_as_references(header_df)
                    reclaimed = self._reclaim_boundary_orphans(header_df, model_header)
                    return self._trim_terminal_boundary(reclaimed)

        if has_section_col and CanonicalSection.REFERENCES in self._canonical_map:
            ref_section_name = self._canonical_map[CanonicalSection.REFERENCES]

            # Create a boolean mask for where this section appears
            mask = self.sentences_df["section_name"] == ref_section_name

            ref_df: pd.DataFrame = self._drop_preceding_article_rows(self.sentences_df[mask].copy())
            if not ref_df.empty:
                ref_df = self._reclaim_boundary_orphans(ref_df, ref_section_name)
                return self._trim_terminal_boundary(ref_df)

        # Fallback 1: a section whose whole heading reads as a references
        # heading (any listed language) that the classifier did not type
        # REFERENCES. The heading must match as a whole: a substring test took
        # "Revealed Preferences" or "Reference standard" for the bibliography.
        # A printed heading beats the layout guess below, which takes the last
        # unclassified section whatever it holds.
        if not has_section_col:
            raise ValueError("No section_name column in sentences_df (OCR may have failed)")
        for section_name in reversed(self.sentences_df["section_name"].dropna().unique()):
            if _is_reference_heading(str(section_name)):
                mask = self.sentences_df["section_name"] == section_name
                fallback_df: pd.DataFrame = self._drop_preceding_article_rows(
                    self.sentences_df[mask].copy()
                )
                if not fallback_df.empty:
                    logger.info(
                        f"Header-text fallback: using section '{section_name}' "
                        f"as reference section ({len(fallback_df)} rows)"
                    )
                    self._reclassify_as_references(fallback_df)
                    return self._trim_terminal_boundary(fallback_df)

        # Fallback 2: layout detection found reference regions but section
        # classification didn't identify a REFERENCES section (e.g., unusual
        # or non-English header that didn't match aliases or zero-shot NLI).
        layout_fallback_err: ValueError | None = None
        if self.contents.layout_hints:
            hint_labels = {label for label, _ in self.contents.layout_hints}
            if "reference" in hint_labels or "reference_content" in hint_labels:
                try:
                    ref_df = self._drop_preceding_article_rows(
                        self._collect_last_unknown_section_rows()
                    )
                except ValueError as exc:
                    layout_fallback_err = exc
                    ref_df = self.sentences_df.iloc[0:0].copy()
                if not ref_df.empty:
                    self._reclassify_as_references(ref_df)
                    self._record_inferred_section(len(ref_df))
                    return self._trim_terminal_boundary(ref_df)

        # Last resorts, reached only when no section holds the list: a heading
        # printed run-in at the start of a body row (its section stays a body
        # section), then a references heading whose list the layout read as
        # tables, then a heading row the OCR misread.
        run_in_df = self._drop_preceding_article_rows(self._collect_run_in_heading_rows())
        if not run_in_df.empty:
            return self._trim_terminal_boundary(run_in_df)
        table_df = self._drop_preceding_article_rows(self._collect_reference_table_rows())
        if not table_df.empty:
            self._reclassify_as_references(table_df)
            return self._trim_terminal_boundary(table_df)
        misread_df = self._drop_preceding_article_rows(self._collect_misread_heading_rows())
        if not misread_df.empty:
            return self._trim_terminal_boundary(misread_df)

        if layout_fallback_err is not None:
            raise layout_fallback_err
        raise ValueError("No reference section found.")

    def _collect_displaced_entry_rows(self) -> tuple[str, pd.DataFrame] | None:
        """The list the reading order filed under a statement section after its heading.

        Frontiers prints its statements (Funding, Conflict of interest,
        Generative AI statement, Publisher's note) in a column above a
        full-width References heading. The layout reading order can put that
        heading before the statements, so it heads one statement or nothing,
        and every entry lands under "Publisher's note" after it. Only then,
        when the last printed references heading holds fewer than three dated
        entries and a statement section after it holds at least five (and at
        least twice as many as the heading has rows) that make up at least half
        of its rows from the first one on, are those rows the list. Rows under the heading stay only when they open a dated entry.
        Returns the heading and the rows, or None.
        """
        df = self.sentences_df
        if df.empty or not {"section_id", "text", "text_id"}.issubset(df.columns):
            return None
        sections = self.contents.sections
        heading_at = next(
            (
                index
                for index in range(len(sections) - 1, -1, -1)
                if sections[index].level > 0
                and _REF_HEADER_RE.match(str(sections[index].header or "").strip())
            ),
            None,
        )
        if heading_at is None:
            return None
        heading = sections[heading_at]
        texts_by_section = df.groupby("section_id", sort=False)
        held = (
            texts_by_section.get_group(heading.section_id)
            if heading.section_id in texts_by_section.groups
            else df.iloc[0:0]
        )
        held_texts = held["text"].astype(str)
        if sum(map(_is_dated_entry_start, held_texts)) >= _DISPLACED_HEADING_MAX_ENTRIES:
            return None
        for section in sections[heading_at + 1 :]:
            if section.section_type not in _STATEMENT_SECTION_TYPES or _is_reference_heading(
                str(section.header or "")
            ):
                return None
            if section.section_id not in texts_by_section.groups:
                continue
            rows = texts_by_section.get_group(section.section_id).sort_values("text_id")
            texts = rows["text"].astype(str).tolist()
            first = next((i for i, text in enumerate(texts) if _is_dated_entry_start(text)), None)
            if first is None:
                continue
            entries = sum(map(_is_dated_entry_start, texts[first:]))
            if (
                entries < max(_DISPLACED_MIN_ENTRIES, 2 * len(held))
                or 2 * entries < len(texts) - first
            ):
                continue
            kept = held[held_texts.map(_is_dated_entry_start)]
            logger.info(
                "Reference entries filed under %r after the %r heading: taking %d rows",
                section.header,
                heading.header,
                len(texts) - first,
            )
            self._add_boundary_flag("displaced_reference_entries")
            return heading.header, pd.concat([kept, rows.iloc[first:]]).sort_values("text_id")
        return None

    def _record_inferred_section(self, rows: int) -> None:
        """Say that the reference list was inferred rather than found by its heading."""
        from bibr.processing_warnings import ProcessingWarning, WarningCode

        warning = ProcessingWarning(
            WarningCode.REF_SECTION_INFERRED,
            f"took the last unclassified section ({rows} rows) as the reference list",
        )
        warnings = getattr(self.contents, "processing_warnings", None)
        if isinstance(warnings, list) and warning not in warnings:
            warnings.append(warning)

    def _add_boundary_flag(self, flag: str) -> None:
        flags = getattr(self.contents, "reference_boundary_reason_flags", None)
        if not isinstance(flags, list):
            flags = []
            self.contents.reference_boundary_reason_flags = flags
        if flag not in flags:
            flags.append(flag)

    def _article_opening(self) -> tuple[object, int] | None:
        """Page and text id of the title section's first row, when it is on the first page."""
        df = self.sentences_df
        if df.empty or not {"section_id", "text_id", "page_number"}.issubset(df.columns):
            return None
        title_ids = {
            section.section_id
            for section in self.contents.sections
            if section.section_type == CanonicalSection.TITLE
        }
        title_rows = df[df["section_id"].isin(title_ids) & df["page_number"].notna()]
        if title_rows.empty:
            return None
        first = title_rows.iloc[title_rows["text_id"].argmin()]
        if first["page_number"] != df["page_number"].dropna().min():
            return None
        return first["page_number"], int(first["text_id"])

    def _drop_preceding_article_rows(self, ref_df: pd.DataFrame) -> pd.DataFrame:
        """Drop rows printed above this paper's title on its first page.

        A scanned journal page can open with the end of the previous article,
        whose reference list then sits above this paper's title and gets the
        same heading. Rows before the title section's first row on that page
        belong to the other article. Nothing changes when the title section
        does not start on the document's first page.
        """
        if ref_df.empty or not {"text_id", "page_number"}.issubset(ref_df.columns):
            return ref_df
        opening = self._article_opening()
        if opening is None:
            return ref_df
        page, first_text_id = opening
        before = (ref_df["page_number"] == page) & (ref_df["text_id"] < first_text_id)
        if not before.any():
            return ref_df
        logger.info(
            "Dropped %d reference row(s) printed above the title on page %s",
            int(before.sum()),
            page,
        )
        self._add_boundary_flag("preceding_article_rows_dropped")
        return ref_df[~before].copy()

    def _collect_run_in_heading_rows(self) -> pd.DataFrame:
        """Rows opened by a references heading printed run-in at the start of a body row.

        An old journal prints "Bibliography.—1." inside the closing section, so
        no section is headed by it. The list is that row, without the heading,
        and the rows after it in the same section while they read as list rows
        (a list number, an entry onset or a year); the first row that does not
        (the next item on the page) ends it. The last such heading with at
        least three dated rows is taken.
        """
        df = self.sentences_df
        if df.empty or not {"text", "section_id"}.issubset(df.columns):
            return df.iloc[0:0]
        texts = df["text"].astype(str).tolist()
        sections = df["section_id"].tolist()
        for position in range(len(texts) - 1, -1, -1):
            text = texts[position]
            match = _RUN_IN_REF_HEADING_RE.match(text)
            if match is None or not text.lstrip()[:1].isupper():
                continue
            rest = text[match.end() :].strip()
            if rest and not (
                _BARE_ENTRY_NUMBER_RE.match(rest) or _looks_like_terminal_reference_start(rest)
            ):
                continue
            rows = [position]
            dated = int(bool(_LIST_YEAR_RE.search(rest)))
            for later in range(position + 1, len(texts)):
                if sections[later] != sections[position] or not _reads_as_list_row(texts[later]):
                    break
                rows.append(later)
                dated += int(bool(_LIST_YEAR_RE.search(texts[later])))
            if dated < 3:
                continue
            ref_df = df.iloc[rows].copy()
            ref_df.iat[0, list(ref_df.columns).index("text")] = rest
            if not rest:
                ref_df = ref_df.iloc[1:]
            logger.info(
                "Run-in heading fallback: %d rows after %r",
                len(ref_df),
                text[: match.end()],
            )
            self._add_boundary_flag("run_in_reference_heading")
            return ref_df
        return df.iloc[0:0]

    def _collect_misread_heading_rows(self) -> pd.DataFrame:
        """Rows after a body row that is a references heading the OCR misread.

        A scan prints "BIBLIOGRAPHIE." on a line of its own inside the closing
        section and the OCR reads it as "BIBLIOGRfU'HIE.", so no heading
        pattern finds the list. The list is the rows after that heading row in
        the same section while they read as list rows (a list number, an entry
        onset or a year); the first row that does not (the next item on the
        page) ends it. The last such heading followed by at least three dated
        rows is taken.
        """
        df = self.sentences_df
        if df.empty or not {"text", "section_id"}.issubset(df.columns):
            return df.iloc[0:0]
        texts = df["text"].astype(str).tolist()
        sections = df["section_id"].tolist()
        for position in range(len(texts) - 1, -1, -1):
            if not _reads_as_misread_reference_heading(texts[position]):
                continue
            rows: list[int] = []
            for later in range(position + 1, len(texts)):
                if sections[later] != sections[position] or not _reads_as_list_row(texts[later]):
                    break
                rows.append(later)
            if sum(bool(_LIST_YEAR_RE.search(texts[row])) for row in rows) < 3:
                continue
            logger.info(
                "Misread heading fallback: %d rows after %r", len(rows), texts[position][:40]
            )
            self._add_boundary_flag("misread_reference_heading")
            return df.iloc[rows].copy()
        return df.iloc[0:0]

    def _collect_reference_table_rows(self) -> pd.DataFrame:
        """Rows rebuilt from tables declared under a references heading that heads no rows.

        The layout model can read a hanging-indent list ("Abramson, A. S.
        1962:" in one column, the rest of the entry in the next) as a table.
        The heading then heads no sentence and the list lives only in those
        tables. Each table row becomes one row, its cells joined by spaces,
        when at least half of all rows carry a year.
        """
        df = self.sentences_df
        tables = list(getattr(self.contents, "tables", None) or [])
        if not tables or "section_id" not in df.columns:
            return df.iloc[0:0]
        headed = set(df["section_id"].dropna().unique())
        ref_sections = {
            section.section_id: section
            for section in self.contents.sections
            if section.section_id not in headed
            and (
                section.section_type == CanonicalSection.REFERENCES
                or _is_reference_heading(str(section.header or ""))
            )
        }
        next_id = int(df["text_id"].max()) + 1 if "text_id" in df.columns and len(df) else 1
        records: list[dict] = []
        for table in sorted(tables, key=lambda t: (t.page_number or 0, t.table_id)):
            section_id = getattr(table, "_body_section_id", None)
            if section_id is None:
                continue
            section = ref_sections.get(section_id)
            if section is None:
                continue
            for cells in table.contents:
                # ``contents`` stringifies an empty pandas cell as "nan".
                text = " ".join(
                    " ".join(str(cell).split())
                    for cell in cells
                    if str(cell).strip() and str(cell) not in {"nan", "None"}
                )
                if not text:
                    continue
                records.append(
                    {
                        "text_id": next_id + len(records),
                        "section_id": section.section_id,
                        "paragraph_id": -1,
                        "text": text,
                        "section_name": section.header,
                        "section_type": section.section_type,
                        "page_number": table.page_number,
                    }
                )
        dated = sum(bool(_LIST_YEAR_RE.search(record["text"])) for record in records)
        if len(records) < 3 or 2 * dated < len(records):
            return df.iloc[0:0]
        logger.info("Reference-table fallback: %d rows from tables", len(records))
        self._add_boundary_flag("reference_table_rows")
        return pd.DataFrame(records, columns=list(df.columns) or None)

    def _trim_terminal_boundary(self, ref_df: pd.DataFrame) -> pd.DataFrame:
        """Trim only a strong terminal transition after genuine ref rows.

        The cut is row-initial and heading-specific. It never searches for
        keywords inside citation text and requires at least two preceding rows,
        so a leading publisher note cannot erase the entire candidate section.
        """
        if ref_df.empty or "text" not in ref_df.columns:
            return ref_df
        credible_starts = 0
        texts = ref_df["text"].astype(str).tolist()
        for position, text in enumerate(texts):
            if _looks_like_terminal_reference_start(text):
                credible_starts += 1
            if position < 2 or _ENTRY_NUMBERING_RE.match(text):
                continue
            if not TERMINAL_REFERENCE_BOUNDARY_RE.match(text) and not _own_citation_ends_list(
                texts, position
            ):
                continue
            if credible_starts < 2:
                continue
            logger.info("Trimmed terminal reference spill at row %d: %s", position, text[:80])
            flags = getattr(self.contents, "reference_boundary_reason_flags", None)
            if not isinstance(flags, list):
                flags = []
                self.contents.reference_boundary_reason_flags = flags
            if "terminal_boundary_trimmed" not in flags:
                flags.append("terminal_boundary_trimmed")
            ref_df = ref_df.iloc[:position].copy()
            break
        return self._trim_after_complete_numbered_list(self._trim_appended_numbered_list(ref_df))

    def _appended_part_follows(self, ref_df: pd.DataFrame) -> bool:
        """Whether a section headed as an appendix or supplement follows the reference section."""
        if "section_id" not in ref_df.columns:
            return False
        section_ids = ref_df["section_id"].dropna()
        if section_ids.empty:
            return False
        last_reference_section = section_ids.max()
        for section in self.contents.sections:
            if section.section_id is None or section.section_id <= last_reference_section:
                continue
            if section.section_type == CanonicalSection.APPENDIX or _APPENDED_PART_HEADING_RE.match(
                str(section.header or "")
            ):
                return True
        return False

    def _trim_appended_numbered_list(self, ref_df: pd.DataFrame) -> pd.DataFrame:
        """Drop the numbered list an appendix or supplement prints after the article's own.

        A review lists the publications it screened under "Appendix 1", and a
        preprint carries its supplement with "SI References"; both number
        their entries from 1 again. The layout model reads those entries as
        references too, so their rows arrive in the reference section behind
        the article's list. They are cut when the printed numbers open at 1
        and reach at least 5, a row on a later page is numbered 1 again and
        the next numbered rows count on (2, 3), and a section headed as an
        appendix or supplement follows the references heading. Without that
        heading a restart is kept: a bibliography printed in two scripts
        (the original and its transliteration) or in numbered parts is one
        list. The cut starts at the first row on a later page than the last
        entry of the article's list, so that entry keeps its own tail and the
        appended part's title rows go with its list.
        """
        if len(ref_df) < 8 or not {"text", "page_number"} <= set(ref_df.columns):
            return ref_df
        texts = ref_df["text"].astype(str).tolist()
        pages = ref_df["page_number"].tolist()
        numbered = [
            (position, number)
            for position, number in enumerate(_printed_entry_number(text) for text in texts)
            if number is not None
        ]
        if len(numbered) < 8 or numbered[0][1] != 1:
            return ref_df
        highest = 1
        for index in range(1, len(numbered) - 2):
            position, number = numbered[index]
            last_position = numbered[index - 1][0]
            if (
                number == 1
                and highest >= 5
                and [n for _, n in numbered[index + 1 : index + 3]] == [2, 3]
                and _later_page(pages[position], pages[last_position])
            ):
                break
            highest = max(highest, number)
        else:
            return ref_df
        if not self._appended_part_follows(ref_df):
            return ref_df
        cut = next(
            row
            for row in range(last_position + 1, position + 1)
            if _later_page(pages[row], pages[last_position])
        )
        logger.info(
            "Trimmed %d row(s) of a numbered list appended after entry %d: %s",
            len(texts) - cut,
            highest,
            texts[cut][:80],
        )
        self._add_boundary_flag("appended_numbered_list_trimmed")
        return ref_df.iloc[:cut].copy()

    def _row_regions(self, ref_df: pd.DataFrame) -> list[tuple[object, object, object] | None]:
        """The layout region (page, index, label) each row was read from, when known."""
        if "text_id" not in ref_df.columns:
            return [None] * len(ref_df)
        by_id = {
            sentence.text_id: sentence.region_meta
            for sentence in getattr(self.contents, "sentences", None) or ()
            if isinstance(getattr(sentence, "region_meta", None), dict)
        }
        regions: list[tuple[object, object, object] | None] = []
        for text_id in ref_df["text_id"]:
            meta = by_id.get(text_id)
            if meta is None or meta.get("region_index") is None:
                regions.append(None)
            else:
                regions.append(
                    (meta.get("region_page"), meta.get("region_index"), meta.get("region_type"))
                )
        return regions

    def _trim_after_complete_numbered_list(self, ref_df: pd.DataFrame) -> pd.DataFrame:
        """Drop what follows the last entry of a complete numbered list.

        A scanned newsletter prints the next item ("November 13, 1998 Consent
        Decree Entered in …") right below the list, under the same heading,
        and born-digital papers print author biographies, addresses or a
        licence there; the reference section runs into them. The rows after
        the last numbered entry are cut when the printed numbers are exactly
        1 to n, the layout model read the last entry as a reference region,
        the last entry reads as finished (it ends on a full stop, a digit or a
        closing bracket), and the rest is at least two unnumbered rows, all
        from other regions it did not read as references, the first opening in
        a capital on the last entry's page. Those checks keep the last entry's
        own tail: a lowercase row after a column break, the rest of a title
        that broke off ("… used by the Codex" / "Alimentarius Commission …"),
        or a journal name printed over the page. Any numbered or
        reference-region row keeps the rows too.
        """
        if len(ref_df) < 5 or "text" not in ref_df.columns:
            return ref_df
        texts = ref_df["text"].astype(str).tolist()
        numbered = [
            (position, number)
            for position, number in enumerate(_printed_entry_number(text) for text in texts)
            if number is not None
        ]
        if len(numbered) < 3:
            return ref_df
        if sorted(number for _, number in numbered) != list(range(1, len(numbered) + 1)):
            return ref_df
        last = max(position for position, _ in numbered)
        if len(texts) - last - 1 < 2 or not _is_entry_start_char(texts[last + 1].lstrip()[:1]):
            return ref_df
        if not _FINISHED_ENTRY_END_RE.search(texts[last]):
            return ref_df
        regions = self._row_regions(ref_df)
        last_region = regions[last]
        if last_region is None or last_region[2] not in _REFERENCE_REGION_LABELS:
            return ref_df
        first_after = regions[last + 1]
        if first_after is not None and first_after[0] != last_region[0]:
            return ref_df
        for region in regions[last + 1 :]:
            if region is None or region[2] in _REFERENCE_REGION_LABELS:
                return ref_df
            if region[:2] == last_region[:2]:
                return ref_df
        logger.info(
            "Trimmed %d row(s) after the last numbered entry: %s",
            len(texts) - last - 1,
            texts[last + 1][:80],
        )
        self._add_boundary_flag("numbered_list_end_trimmed")
        return ref_df.iloc[: last + 1].copy()

    def _reclaim_boundary_orphans(
        self, ref_df: pd.DataFrame, ref_section_name: str
    ) -> pd.DataFrame:
        """Include reference fragments orphaned at page boundaries.

        When the start of the first reference entry is attributed to the
        preceding section (the OCR region arrived before the reference section
        marker), the head must be reclaimed from the last non-reference
        sentence on the same page.

        Gated on the first reference row NOT already being a complete entry
        start: reclaiming unconditionally pulled whole acknowledgment
        sentences, numbered footnotes, and the paper's own byline into
        ref_text, where the segmenter emitted them as phantom bib stubs
        (exp #2 / B″ re-gate judged failures).

        A first row that opens entry 1 of a numbered list ("1. Schyver Grace.
        A History of Illinois.", its year on a later line), or a bare "Family,
        Given" name whose year opens the next row, starts the list too: the row
        above it ends the previous section (a closing sentence, the
        acknowledgements) and is never the head of an entry. Above a bare
        name, a row that itself opens on a "Family, Given" name is still taken
        as the head of the first entry: "Fortescue, Michael, and" above
        "Rischel, Jørgen" / "1974:", or "Jespersen, Otto. The Philosophy of
        Grammar." above "London, George Allen" / "1924.".
        """
        if ref_df.empty or "page_number" not in self.sentences_df.columns:
            return ref_df

        with_head = self._reclaim_list_head(ref_df)
        if with_head is not None:
            return with_head

        first_text = str(ref_df.iloc[0]["text"])
        if _looks_like_complete_entry_start(first_text) or _opens_first_numbered_entry(first_text):
            return ref_df
        opens_on_a_bare_name = (
            len(ref_df) > 1
            and _is_name_only_row(first_text)
            and bool(_YEAR_LEAD_RE.match(str(ref_df.iloc[1]["text"])))
        )

        first_ref_page = ref_df.iloc[0]["page_number"]
        first_ref_text_id = ref_df.iloc[0]["text_id"]

        preceding = self.sentences_df[
            (self.sentences_df["text_id"] < first_ref_text_id)
            & (self.sentences_df["page_number"] == first_ref_page)
            & (self.sentences_df["section_name"] != ref_section_name)
        ]
        if preceding.empty:
            return ref_df

        # Take only the last row — the one immediately preceding references.
        orphan: pd.DataFrame = preceding.iloc[[-1]]
        if opens_on_a_bare_name and not _AUTHOR_DATE_COMMA_LEAD.match(
            str(orphan.iloc[0]["text"]).strip()
        ):
            return ref_df
        logger.info(
            "Reclaimed orphaned reference fragment: %s",
            orphan.iloc[0]["text"][:80],
        )
        return pd.concat([orphan, ref_df]).sort_values("text_id")

    def _reclaim_list_head(self, ref_df: pd.DataFrame) -> pd.DataFrame | None:
        """Put back the first entries of a list that were filed outside its section.

        The reference section can open after the list does: the layout model
        labels the list's first column (or its first page) as footnotes or as
        body text, and the section starts where the labelled entries start.
        Two structures show that the collected rows are a list without its
        head, and where the head is:

        * a numbered list whose first printed number is above 1, with every
          lower number on a footnote of the same or the previous page;
        * an alphabetical list ("Family, Given …" entries in order) with an
          unbroken run of entries in the same order and name style directly
          above its first row.

        Returns None when neither holds.
        """
        if "text_id" not in ref_df.columns or "text_id" not in self.sentences_df.columns:
            return None
        first_text = str(ref_df.iloc[0]["text"])
        if _printed_entry_number(first_text) is not None:
            head = self._numbered_head_rows(ref_df)
        else:
            head = self._alphabetical_head_rows(ref_df)
        if head is None or head.empty:
            return None
        logger.info(
            "Reclaimed %d rows of the reference list's head, from %s",
            len(head),
            str(head.iloc[0]["text"])[:80],
        )
        self._add_boundary_flag("list_head_reclaimed")
        return pd.concat([head, ref_df])

    def _numbered_head_rows(self, ref_df: pd.DataFrame) -> pd.DataFrame | None:
        """Footnotes numbered 1 to k-1 before a list that opens at k."""
        frame = self.sentences_df
        if not {"section_id", "section_type", "page_number"} <= set(frame.columns):
            return None
        texts = ref_df["text"].astype(str).tolist()[:12]
        numbers = [number for number in map(_printed_entry_number, texts) if number is not None]
        first = numbers[0]
        if first < 2 or numbers[1:3] != [first + 1, first + 2]:
            return None
        shape = _number_shape(texts[0])
        first_page = _page_index(ref_df.iloc[0]["page_number"])
        if first_page is None:
            return None
        notes = frame[
            (frame["section_type"] == CanonicalSection.FOOTNOTE)
            & ~frame["text_id"].isin(ref_df["text_id"])
        ]
        by_number: dict[int, pd.DataFrame] = {}
        for _, rows in notes.groupby("section_id", sort=False):
            opening = str(rows.iloc[0]["text"])
            number = _printed_entry_number(opening)
            page = _page_index(rows.iloc[0]["page_number"])
            if (
                number is None
                or not 1 <= number < first
                or _number_shape(opening) != shape
                or page is None
                or not first_page - 1 <= page <= first_page
            ):
                continue
            if number in by_number:
                return None
            by_number[number] = rows
        if sorted(by_number) != list(range(1, first)):
            return None
        dated = sum(
            bool(YEARISH_RE.search(" ".join(rows["text"].astype(str))))
            for rows in by_number.values()
        )
        if dated * 5 < len(by_number) * 4:
            return None
        return pd.concat([by_number[number] for number in range(1, first)])

    def _alphabetical_head_rows(self, ref_df: pd.DataFrame) -> pd.DataFrame | None:
        """The run of entries directly above an alphabetical list that continues it upwards.

        Walking up from the list's first row, a row that opens a paragraph on
        "Family, Given" is an entry start when its family name sorts at or
        before the entry below it, its name is written the way the list's
        entries write theirs (in full, or initials followed by the rest of
        the byline) and the entry carries a year; other rows are the rest of
        an entry. The run ends at a start that breaks the order or the style,
        or after more rows than one entry has. Prose above the list
        ("Additionally, Puyvelde and colleagues (2014) …") and a contribution
        statement ("Adams, A. B.: analysis") are no such run: not directly
        above, not in order, or not written as the list's entries are. A
        single reclaimed entry must print its year on its first row.
        """
        frame = self.sentences_df
        texts = ref_df["text"].astype(str).tolist()
        sample = [
            lead
            for lead in (
                self._entry_lead(ref_df, position)
                for position in range(min(len(ref_df), _HEAD_LIST_SAMPLE_ROWS))
            )
            if lead is not None
        ][:_HEAD_LIST_SAMPLE]
        first = _family_lead(texts[0])
        if first is None or len(sample) < _HEAD_MIN_LIST_STARTS or sample[0] != first:
            return None
        keys = [key for key, _ in sample]
        if any(upper > lower for upper, lower in zip(keys, keys[1:], strict=False)):
            return None
        styles = {style for _, style in sample}

        above: pd.DataFrame = frame[frame["text_id"] < ref_df.iloc[0]["text_id"]]
        if "section_type" in above.columns:
            above = above[
                ~above["section_type"].isin(
                    [CanonicalSection.FOOTNOTE, CanonicalSection.FIGURE, CanonicalSection.TABLE]
                )
            ]
        bound = first[0]
        start: int | None = None
        entries = 0
        pending: list[str] = []
        for position in range(len(above) - 1, -1, -1):
            text = str(above.iloc[position]["text"])
            lead = self._entry_lead(above, position)
            if lead is None:
                pending.append(text)
                if len(pending) > _HEAD_MAX_CONTINUATION_ROWS:
                    break
                continue
            key, style = lead
            if key > bound or style not in styles:
                break
            if not YEARISH_RE.search(" ".join([text, *pending])):
                break
            start, bound, pending = position, key, []
            entries += 1
        if start is None:
            return None
        if entries == 1 and not YEARISH_RE.search(str(above.iloc[start]["text"])):
            return None
        return above.iloc[start:].copy()

    @staticmethod
    def _entry_lead(rows: pd.DataFrame, position: int) -> tuple[str, str] | None:
        """The family lead of the row at *position* when it opens its paragraph."""
        if position > 0 and "paragraph_id" in rows.columns:
            paragraph = rows.iloc[position]["paragraph_id"]
            if pd.notna(paragraph) and paragraph == rows.iloc[position - 1]["paragraph_id"]:
                return None
        return _family_lead(str(rows.iloc[position]["text"]))

    def _demote_overridden_references(self, chosen: str) -> None:
        """Retype the classifier's REFERENCES sections when a heading overrides them.

        Steps 0 and 0b take the printed (or model-scored) references heading
        over the classifier. A body section the classifier typed REFERENCES
        would otherwise keep that type, and everything that trusts
        ``section_type`` (``_map_bib_text_ids``, the citation linker's
        printed-number scan, the exported section types) reads its sentences
        as bibliography. Every such section gets its heading-lookup type
        instead (UNKNOWN when no alias matches). A section keeps REFERENCES
        when its heading names references or looks up to them, or when most of
        its rows read as reference entries, as in a second list headed
        "Studies Included in the Meta-Analysis".
        """
        from bibr.structure.section_classifier import _classify_lookup

        demoted: list[str] = []
        for section in self.contents.sections:
            if section.section_type != CanonicalSection.REFERENCES:
                continue
            header = str(section.header or "")
            if header == chosen or _is_reference_heading(header):
                continue
            section_type, score = _classify_lookup(normalize_text(header))
            if section_type == CanonicalSection.REFERENCES:
                continue
            if self._rows_read_as_reference_entries(section.section_id):
                continue
            section.section_type = section_type
            section.classification_score = score
            if section_type == CanonicalSection.UNKNOWN:
                section.classification_source = None
            else:
                section.classification_source = "exact_alias" if score >= 1.0 else "substring_alias"
            demoted.append(f"{header!r} -> {section_type.name}")
        if not demoted:
            return
        logger.info(
            "Retyped %d section(s) from REFERENCES after the heading override: %s",
            len(demoted),
            ", ".join(demoted),
        )
        self.contents.reference_boundary_reason_flags.append("classifier_references_demoted")

    def _rows_read_as_reference_entries(self, section_id: int) -> bool:
        """Whether at least half of a section's rows open like a dated reference entry."""
        if "section_id" not in self.sentences_df.columns:
            return False
        rows = self.sentences_df.loc[self.sentences_df["section_id"] == section_id, "text"]
        texts = [str(text) for text in rows if isinstance(text, str) and text.strip()]
        if not texts:
            return False
        entries = sum(
            1
            for text in texts
            if _looks_like_terminal_reference_start(text) and YEARISH_RE.search(text)
        )
        return 2 * entries >= len(texts)

    def _reclassify_as_references(self, ref_df: pd.DataFrame) -> None:
        """Promote sections covered by *ref_df* to REFERENCES in contents.sections.

        This ensures downstream helpers like ``_map_bib_text_ids`` can locate
        reference sentences even when the section was found via a fallback path.
        A promoted section's diagnostics say why: its heading's alias tier, or
        ``positional`` when the heading names no reference list. Any other
        REFERENCES section that holds no rows is the empty duplicate of the
        promoted one (a printed "BIBLIOGRAFIA" beside the layout hint's
        "References") and is reset the way IMRaD dedup resets duplicates, so
        the export carries one references section.
        """
        if "section_id" not in ref_df.columns:
            return
        from bibr.structure.section_classifier import _classify_lookup

        fallback_ids = set(ref_df["section_id"].dropna().unique())
        for section in self.contents.sections:
            if section.section_id not in fallback_ids:
                continue
            if section.section_type != CanonicalSection.REFERENCES or (
                section.classification_source == "imrad_dedup"
            ):
                section_type, score = _classify_lookup(normalize_text(str(section.header or "")))
                if section_type == CanonicalSection.REFERENCES:
                    section.classification_score = score
                    section.classification_source = (
                        "exact_alias" if score >= 1.0 else "substring_alias"
                    )
                else:
                    section.classification_score = None
                    section.classification_source = "positional"
            section.section_type = CanonicalSection.REFERENCES

        if "section_id" not in self.sentences_df.columns:
            return
        holding_rows = set(self.sentences_df["section_id"].dropna().unique())
        for section in self.contents.sections:
            if (
                section.section_type == CanonicalSection.REFERENCES
                and section.section_id not in fallback_ids
                and section.section_id not in holding_rows
            ):
                section.section_type = CanonicalSection.UNKNOWN
                section.classification_score = 0.0
                section.classification_source = "imrad_dedup"

    def _collect_last_unknown_section_rows(self) -> pd.DataFrame:
        """Collect rows from the last UNKNOWN-typed section as a reference fallback.

        When layout detection confirms references exist but no section was classified
        as REFERENCES, the last unclassified section is the most likely candidate
        (references are almost always the last major section in a paper).

        Returns:
            DataFrame of rows from the last UNKNOWN section.

        Raises:
            ValueError: If no suitable fallback section is found.
        """
        # Build a header → section_type lookup from pre-classified PaperSection objects
        header_to_type: dict[str, CanonicalSection] = {}
        for section in self.contents.sections:
            if section.header and section.header not in header_to_type:
                header_to_type[section.header] = section.section_type or CanonicalSection.UNKNOWN

        if "section_name" not in self.sentences_df.columns:
            raise ValueError("No section_name column in sentences_df")
        sections = self.sentences_df["section_name"].dropna().unique()

        for section_name in reversed(sections):
            classified_type = header_to_type.get(section_name, CanonicalSection.UNKNOWN)
            if classified_type == CanonicalSection.UNKNOWN:
                mask = self.sentences_df["section_name"] == section_name
                ref_df: pd.DataFrame = self.sentences_df[mask].copy()
                logger.info(
                    f"Layout-hint fallback: using last UNKNOWN section "
                    f"'{section_name}' as reference section ({len(ref_df)} rows)"
                )
                return ref_df

        raise ValueError(
            "No reference section found (layout hints indicate references "
            "but no UNKNOWN sections available for fallback)."
        )
