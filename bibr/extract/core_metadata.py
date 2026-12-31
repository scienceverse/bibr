"""Core paper metadata extraction (title, authors, abstract, keywords).

``CoreMetadataExtractor`` builds the metadata LLM context from the rows a
:class:`bibr.extract.ref_locator.RefLocator` selects, calls the LLM, and
applies the post-LLM guards (correction-notice suppression,
commentary-abstract fabrication guard, author sanitisation, OECD/paper-type
validation). The paper's DOI is chosen later, by the identity stage alone.
"""

from __future__ import annotations

import difflib
import logging
import re
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from itertools import chain, zip_longest
from typing import TYPE_CHECKING

import pandas as pd
from rapidfuzz.fuzz import partial_ratio

from bibr.clients.skipped import is_skipped
from bibr.config import snapshot_settings
from bibr.exceptions import ModelOverrideError, ProcessingError, UpstreamServiceError
from bibr.extract.affiliation_rules import _KNOWN_ORG, parse_affiliation
from bibr.extract.archive_cover import reground_title_off_archive_cover
from bibr.extract.author_email_harvester import (
    _CORRESPONDENCE_PHRASE_RE,
    _CORRESPONDING_MARKER_RE,
    AuthorEmailHarvester,
    _author_initial_codes,
    _authors_named,
    _fold,
    _index_authors_by_family,
    has_correspondence_cue,
)
from bibr.extract.author_orcid_harvester import AuthorOrcidHarvester, collect_printed_orcid_lines
from bibr.extract.contact_block import opens_contact_block
from bibr.extract.copied_label import without_copied_label
from bibr.extract.field_decisions import (
    Classification,
    FieldCandidate,
    FieldDecision,
    apply_decision,
    decide_authors,
    decide_classification,
    decide_value,
    with_transforms,
)
from bibr.extract.front_matter import AFFILIATION_MARKER_RE, BYLINE_PROBATION_ROLE
from bibr.extract.letter_affiliations import (
    AFFILIATIONS_LABEL_RE,
    LETTERED_BYLINE,
    reconcile_letter_byline,
)
from bibr.extract.listed_affiliations import listed_addresses, shared_address
from bibr.extract.metadata_precision import (
    refine_creator_given_names,
    refine_publication_date,
    repair_author_partitions,
)
from bibr.extract.printed_names import PrintedRow, printed_rows, restore_printed_surnames
from bibr.extract.ref_locator import _ORCID_BARE_INLINE_RE, RefLocator
from bibr.extract.research_integrity import affiliation_key
from bibr.extract.title_marks import drop_title_note_marker
from bibr.extract.title_subtitle import drop_parallel_title, fold_printed_subtitle
from bibr.input.consolidate_text import strip_affiliation_markers
from bibr.models import ORGANIZATION_ROLE, ErrorCode
from bibr.paper import PaperAuthor, PaperMetadata
from bibr.paper_contents import (
    FRONT_MATTER_FURNITURE_LABELS,
    TITLE_NAME_LABELS,
    CanonicalSection,
    PaperContents,
    PaperSentence,
)
from bibr.processing_warnings import ProcessingWarning, WarningCode
from bibr.schemas import AuthorsLLM, CoreMetadataLLM, PaperClassificationLLM, TitleKeywordsLLM
from bibr.utils.metadata import EXACT_GENERIC_ARTICLE_LABELS
from bibr.utils.model_overrides import note_inference_failure, note_inference_success
from bibr.validation import IssueSeverity, ValidationIssue

if TYPE_CHECKING:
    from collections.abc import Mapping

    from bibr.config import GlobalSettings
    from bibr.extract.front_matter import FrontMatterCandidate, FrontMatterResolution
    from bibr.pipeline.classifier_resources import ClassifierResources
    from bibr.structure.paper_classifier_common import PaperClassifierOptions


logger = logging.getLogger(__name__)

# Codes that say how a field was read, not that one is missing: logged for ``-v``.
_REMARKS = frozenset({WarningCode.FRONT_TAGGER_FLAGGED, WarningCode.LLM_RESPONSE_REPAIRED})

# Above this incoming author count the list is treated as a model degeneration
# and trimmed to the leading distinct run. Real bylines in bibr's domain
# (psych/econ/MDPI) sit well under it; the 40-author consortium gold cases pass.
_MAX_LLM_AUTHORS = 64

# Drop/collapse count above which the sanitizer records a summary warning. A
# lone stray blank/duplicate is trivial noise; two or more signals an anomaly.
_AUTHOR_ANOMALY_MIN_DROP = 2

# ``CoreMetadataLLM`` field -> the export's name for it, where they differ.
_EXPORT_FIELD_NAMES = {
    "authors": "author",
    "oecd_domain": "oecd_l1",
    "oecd_subdomain": "oecd_l2",
}

# Correction-notice title prefix — matches Psychological Science (and most
# journals) corrigendum / erratum / correction / retraction front-matter.
# The trailing-character class disambiguates real notices ("Corrigendum: ...",
# 'Erratum to "..."') from research-paper titles that coincidentally start
# with one of the prefix words. See
# docs/superpowers/specs/2026-05-07-corrigendum-erratum-guard-design.md
# for the failure mode this guards against.
# The trailing requirement must carry information: with ``\s`` inside the
# character class it added nothing beyond the preceding ``\b``, so any title
# opening with the bare word matched — "Correction for attenuation in
# meta-analysis: a simulation study" classified as a corrigendum and had its
# authors, abstract and keywords wiped. Require notice punctuation, the
# preposition, or the "Note"/"Notice" form journals print.
_CORRECTION_NOTICE_TITLE_RE = re.compile(
    r"^\s*(?P<kind>corrigendum|erratum|correction|retraction)"
    r"\b(?:\s*[:.\-—–]|\s+to\b|\s+(?:note|notice)\b|\s*[\"\u201c\u2018'])",
    re.IGNORECASE,
)

# An institution can open with a figure of its own: "2nd Department of Medicine",
# "3R Imaging Network". "2 3rd Ring Road" is a street.
_FIGURE_IN_NAME = (
    r"\d{1,2}(?:st|nd|rd|th)\s(?=[^,]*(?:Department|Facult|Clinic|Hospital|Institut|School|Universit))"
    r"|\d[A-Z]+\s"
)
# A house number like "10-3 Midori" is part of an address, never marker 3.
_NUMBERED_AFFILIATION_RE = re.compile(
    r"(?<![\w,/\-\u2010-\u2015])(?P<number>\d{1,2})\s+"
    rf"(?=(?:{_FIGURE_IN_NAME})?[A-Z\u00c0-\u00d6\u00d8-\u00de])"
)
# What follows a glued marker: a capitalised word or a dotted acronym
# ("5E.T.S. de Ingenieria"), never a bare capital ("3D Printing", "3M").
_GLUED_MARKER_FOLLOW = r"(?=[A-Z\u00c0-\u00d6\u00d8-\u00de](?:[a-z\u00df-\u00f6\u00f8-\u00ff]|\.[A-Z\u00c0-\u00d6\u00d8-\u00de]))"
# A marker glued to its institution ("..., 2University of Example, 3Example
# Tech"). Only taken for numbers the byline uses.
_GLUED_AFFILIATION_MARKER_RE = re.compile(
    r"(?<![\w,./\-\u2010-\u2015])(?P<number>\d{1,2})" + _GLUED_MARKER_FOLLOW
)
# A marker still inside a captured definition, spaced or glued: the value then
# runs into the next definition.
_EMBEDDED_AFFILIATION_MARKER_RE = re.compile(r"(?<!\w)\d{1,2}\s*" + _GLUED_MARKER_FOLLOW)
# Contact details on page 1 are not searched for byline markers:
# "*Correspondence: Jane Doe ,2 Main Street" is an address, not marker 2. A line
# is cut where "correspond..." or "e-mail" starts, since OCR often appends
# "*Corresponding author" to the byline itself, and a line that still holds an
# e-mail address is skipped.
_CONTACT_DETAILS_RE = re.compile(r"correspond|e-?mail", re.IGNORECASE)
# A late-tier line has to open with its marker ("3 Nord University", "3Nord"),
# as an end-of-article affiliation list does. Acknowledgment and funding prose
# ("We thank the 2 University hospitals in Oslo") mentions numbers mid-sentence.
# Rows without one are read only in a list that is known as one (``_late_definition_lines``).
_LATE_DEFINITION_LINE_RE = re.compile(
    rf"\s*(?P<number>\d{{1,2}})(?:\s*|\s+(?:{_FIGURE_IN_NAME}))[A-Z\u00c0-\u00de]"
)
# "A full list of affiliations appears at the end of the paper", "For numbered affiliations
# see end of article", "Extended author information available on the last page of the article".
_END_AFFILIATIONS_RE = re.compile(
    r"\b(?:affiliations?|author\s+information)\s+(?:see|appears?|(?:(?:are|is)\s+)?"
    r"(?:given|available|listed|provided))\s+(?:(?:at|on)\s+)?(?:the\s+)?(?:end|last\s+page)"
    r"\s+of\s+(?:(?:this|the)\s+)?(?:paper|article)\b",
    re.IGNORECASE,
)
_EQUAL_CONTRIBUTION_RE = re.compile(r"These authors contributed equally\b", re.IGNORECASE)
# What the LLM remarks about a page without affiliations: "(Note: Paper just says '1' ...".
_MODEL_REMARK_RE = re.compile(r"\(?\s*Note\s*:", re.IGNORECASE)
# What a byline may print between an author's name and their affiliation
# numbers: degrees ("Doe MSci1,2", "Roe, MD,1"), one comma ("Poe ,1,2,3" where an
# ORCID icon was dropped) and symbol markers ("Moe#*1", "Hale*,\u2020,1").
_BYLINE_DEGREE_PATTERN = (
    r"(?:Ph\.?D|M\.?D|MSci|MSc|MPH|MBBS|MBChB|DPhil|DrPH|PharmD|BSc|BA|MA|MS|RN|"
    r"BS|BSN|DNP|DO|DVM|EdD|JD|MBA|MEd|MHA|MHS|MPhil|MPP|MSN|MSPH|MSW|RD|ScD|"
    r"FRCP\w*|MRCP\w*)\.?"
)
# One character class for the symbols, spaces and commas: a nested repetition
# here backtracked exponentially on a run of "* * * ...".
_BYLINE_MARKER_GAP_PATTERN = (
    rf"(?:\s*,?\s*\b{_BYLINE_DEGREE_PATTERN}){{0,3}}"
    r"[*\u2217\u2020\u2021\u00a7\u00b6#%\u2709\s,]*"
)
_AFFILIATION_MATCH_TRANSLATION = str.maketrans(
    {
        "\u00a0": " ",
        "\u00ad": "",
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
    }
)
# Back-matter section types an end-of-article affiliation list is typed as
# when the classifier does not call it author_contributions. Unknown (the body
# fallback), footnote and endnote are left out: body prose such as "In
# Experiment 2 University students ..." reads like a definition. Lines must
# also open with their marker (``_LATE_DEFINITION_LINE_RE``). Two exceptions are
# made where they are read: a footnote on the page of a headed list, and the rows
# behind the references when page 1 says that the list is at the end.
_LATE_AFFILIATION_SECTION_TYPES = (
    CanonicalSection.ACKNOWLEDGMENT,
    CanonicalSection.FUNDING,
    CanonicalSection.COI,
    CanonicalSection.ETHICS,
    CanonicalSection.OPEN_DATA,
)
# The heading an end-of-article affiliation list is printed under: "Author
# details" in BMC journals, "Affiliations" and "Authors and Affiliations" in
# Springer's, "Author information" and "Information about the authors"
# elsewhere. No canonical section type stands for it, so a
# classifier with no opinion calls the section unknown and the type list above
# never admits it. The heading does, whatever the type. The same heading also
# opens biographical notes ("KS is professor at ..."), which the marker-first
# rule for late lines keeps out.
_LATE_AFFILIATION_HEADING_RE = re.compile(
    r"\s*(?:authors?['\u2019]?s?['\u2019]?\s+(?:and\s+)?(?:details|information|affiliations?)"
    r"|affiliations?|information\s+about\s+the\s+authors?)\s*[:.]?\s*",
    re.IGNORECASE,
)
_AUTHORS_HEADING_RE = re.compile(
    r"\s*(?:(?:corresponding\s+)?authors?|correspondence)\s*[:.]?\s*", re.IGNORECASE
)
_NOTES_ORCID_RE = re.compile(r"(?:https?://)?orcid\.org/(?:\d{4}-\s*){3}\d{3}[\dX]", re.IGNORECASE)
# "*Author affiliations can be found in the back matter of this article" (Ubiquity Press).
_BACK_MATTER_AFFILIATIONS_RE = re.compile(
    r"\baffiliations?\s+can\s+be\s+found\s+in\s+the\s+back\s+matter\b", re.IGNORECASE
)
_AFFILIATION_INITIALS_RE = re.compile(
    r"\((?P<codes>[A-Z][A-Z.]{1,6}(?:,\s*[A-Z][A-Z.]{1,6})*)\)\s*(?P<end>[.;]|$)"
)
_DISCLOSURE_RE = re.compile(
    r"\b(?:grant\w*|funding|funded|supported|disclosure\w*|thanks?|equal(?:ly)?|contributed"
    r"|conflicts?|interest|patent\w*|reports?|received)\b",
    re.IGNORECASE,
)
_AFFILIATION_ORG_RE = re.compile(
    r"\b(?:department|faculty|institute|university|college|school|hospital|"
    r"centre|center|clinic|laborator(?:y|ies))\b",
    re.IGNORECASE,
)
# A front-page footnote that is publication furniture or a contact line, not
# an affiliation, unless an institution word comes before the match.
_NON_AFFILIATION_FOOTNOTE_RE = re.compile(
    r"(?:\u00a9|copyright|\breceived\b|\baccepted\b|\bpublished\b|\bcitation\b|"
    r"homepage|journal|licen[cs]e|\bdoi\b|https?://|www\.|all rights reserved|"
    r"to whom correspondence|corresponding author|correspondence to|e-?mail\s*:)",
    re.IGNORECASE,
)
# A publisher sidebar item printed beside the abstract (PLOS, PeerJ): its
# label opens the row. Dates need a digit or a month after the verb, so prose
# that opens with "Published work" or "Accepted models" is not one.
_SIDEBAR_STATEMENT_RE = re.compile(
    r"(?:open\s+access\b|citation\s*:|(?:academic\s+|handling\s+)?editor\s*:"
    r"|reviewed\s+by\s*:|(?:received|submitted|accepted|published)\s*:?\s*"
    r"(?:\d|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
    r"|copyright\b|\u00a9|distributed\s+under\b|data\s+availability(?:\s+statement)?\s*:"
    r"|funding\s*:|competing\s+interests?\s*:|conflicts?\s+of\s+interests?\s*:"
    r"|corresponding\s+author|additional\s+information\s+and\s+declarations)",
    re.IGNORECASE,
)
# Upper bound on the footnote text added to the author LLM's context.
_FOOTNOTE_AFFILIATION_BUDGET = 2000
_CORRESPONDENCE_BOILERPLATE_RE = re.compile(
    r"©|\bcopyright\b|\bcreative commons\b|\bopen access\b|\bfull list of author information\b",
    re.IGNORECASE,
)

# Positive evidence that a captured ``<number> <Capital…>`` run really is an
# institution. Without it the numbered-affiliation reconciler accepted any
# page-1 line of that shape, so a figure or table caption ("Figure 1 Study
# design and participant flow") or a publication-history line overwrote a
# correctly-extracted affiliation. Wider than ``_AFFILIATION_ORG_RE`` above,
# which gates a different, already name-anchored path.
_AFFILIATION_ORG_EVIDENCE_RE = re.compile(
    r"\b(?:"
    r"depart[ae]ment\w*|d[ée]partement\w*|dept"
    r"|facult\w*"
    r"|institut\w*"
    r"|universit\w*|universida\w*|univ"
    r"|college\w*|school\w*|academ(?:y|ia|ie)"
    r"|hospital\w*|h[ôo]pital|clinic\w*|klinik\w*|infirmary"
    r"|cent(?:re|er)\w*|centro|zentrum"
    r"|laborator\w*|laboratoire"
    r"|ministry|minist[èe]re|foundation|fondation|fundac[ií][óo]n"
    r"|corporation|inc|ltd|llc|gmbh|plc"
    r"|nhs|cnrs|inserm|cdc|nih"
    r")\b",
    re.IGNORECASE,
)

# Postal-address shape, for institutions the keyword list cannot name — Dutch
# "Stichting Mindfit, Thubble, Deventer, The Netherlands" carries no English
# organisational word but is unmistakably an address. Requires a place-like
# final segment, which is what separates it from a comma-bearing caption
# ("Baseline characteristics, by group, for all participants").
_AFFILIATION_PLACE_TAIL_RE = re.compile(
    r"^(?:[A-Z\u00c0-\u00de][\w.'\u2019-]*)(?:\s+[A-Za-z\u00c0-\u00ff][\w.'\u2019-]*){0,3}$"
)


def _looks_like_affiliation(value: str) -> bool:
    """Positive evidence that *value* is an institution, not caption prose."""
    if _AFFILIATION_ORG_EVIDENCE_RE.search(value):
        return True
    segments = [segment.strip() for segment in value.split(",")]
    return len(segments) >= 3 and bool(_AFFILIATION_PLACE_TAIL_RE.match(segments[-1]))


def _front_page(df) -> int:
    """Lowest page number present in ``df`` — the paper's front page here.

    Page numbers are absolute so export provenance stays honest, so under page
    slicing (``--pages 5-12``, ``chew(pages=…)``, serve ``start_page``) nothing
    carries page 1. A literal ``== 1`` then fails closed (byline slices come
    out empty, affiliation reconcilers no-op) while ``> 1`` fails *open* —
    front-matter rows become affiliation candidates. Anchoring on the minimum
    keeps both honest; unsliced it is 1, so the default is unchanged.
    """
    if "page_number" not in getattr(df, "columns", ()):
        return 1
    pages = df["page_number"].dropna()
    return int(pages.min()) if not pages.empty else 1


def _selected_block_candidates(
    resolution: FrontMatterResolution,
) -> tuple[FrontMatterCandidate, ...]:
    if resolution.selected_block_id is None:
        return ()
    block = next(
        (block for block in resolution.blocks if block.block_id == resolution.selected_block_id),
        None,
    )
    if block is None:
        return ()
    candidate_by_id = {candidate.candidate_id: candidate for candidate in resolution.candidates}
    return tuple(
        candidate_by_id[candidate_id]
        for candidate_id in block.candidate_ids
        if candidate_id in candidate_by_id
    )


def _is_sidebar_statement(text: str) -> bool:
    """Whether a front-matter row is a publisher sidebar item, not prose."""
    return bool(_SIDEBAR_STATEMENT_RE.match(text.strip()))


def _abstract_without_sidebar_breaks(
    candidates: tuple[FrontMatterCandidate, ...],
) -> tuple[FrontMatterCandidate, ...]:
    """Move sidebar items printed inside the abstract to just after it.

    PLOS and PeerJ print a sidebar (Citation, Editor, Received, Funding,
    Copyright, OPEN ACCESS) beside the abstract, and the layout model's
    reading order can put it between two parts of the abstract. The metadata
    LLM reads the first sidebar item as the end of the abstract and drops the
    rest. Sidebar items between the first and the last abstract row are moved,
    in order, to follow the last one; nothing else moves.
    """
    pieces = [
        index
        for index, candidate in enumerate(candidates)
        if "abstract" in candidate.roles and not _is_sidebar_statement(candidate.raw_text)
    ]
    if len(pieces) < 2:
        return candidates
    first, last = pieces[0], pieces[-1]
    inside = [
        index
        for index in range(first + 1, last)
        if _is_sidebar_statement(candidates[index].raw_text)
    ]
    if not inside:
        return candidates
    moved = set(inside)
    kept = [
        candidate for index, candidate in enumerate(candidates[: last + 1]) if index not in moved
    ]
    return (
        *kept,
        *(candidates[index] for index in inside),
        *candidates[last + 1 :],
    )


def render_block_context(
    resolution: FrontMatterResolution,
    *,
    roles=None,
) -> str:
    """Render authoritative text from the selected front-matter block only."""

    wanted = frozenset(roles) if roles is not None else None
    candidates = _abstract_without_sidebar_breaks(_selected_block_candidates(resolution))
    return "\n".join(
        candidate.raw_text.strip()
        for candidate in candidates
        if candidate.raw_text.strip() and (wanted is None or not candidate.roles.isdisjoint(wanted))
    )


def _single_record_front_page(resolution: FrontMatterResolution | None) -> int | None:
    """Return the front-page number when the selected block owns that page alone."""
    if resolution is None or resolution.selected_block_id is None:
        return None
    candidates = _selected_block_candidates(resolution)
    pages = [candidate.page for candidate in candidates if candidate.page is not None]
    if not pages:
        return None
    front_page = min(pages)
    by_id = {candidate.candidate_id: candidate for candidate in resolution.candidates}
    for block in resolution.blocks:
        if block.block_id == resolution.selected_block_id:
            continue
        other_pages = {
            by_id[candidate_id].page
            for candidate_id in block.candidate_ids
            if candidate_id in by_id
        }
        if not other_pages or None in other_pages or front_page in other_pages:
            return None
    return front_page


def _is_author_contact_rescue_text(text: str) -> bool:
    """Whether an out-of-slice front-matter candidate carries correspondence or ORCID evidence."""
    if not text:
        return False
    if has_correspondence_cue(text) or "@" in text:
        return True
    return "orcid.org" in text.lower() or bool(_ORCID_BARE_INLINE_RE.search(text))


def render_author_context(
    resolution: FrontMatterResolution,
    *,
    full_text: str,
) -> str:
    """Render a contiguous selected-record author zone without losing evidence."""

    selected = _selected_block_candidates(resolution)
    byline_indices = [
        index for index, candidate in enumerate(selected) if "byline" in candidate.roles
    ]
    if not byline_indices:
        return full_text
    title_indices = [
        index for index, candidate in enumerate(selected) if "title" in candidate.roles
    ]
    if len(title_indices) != 1:
        return full_text

    title_index = title_indices[0]
    # A title can resemble a byline lexically. When it is the only byline
    # candidate, narrowing to it hides actual authors in the surrounding rows.
    if byline_indices == [title_index]:
        return full_text
    first_byline = byline_indices[0]
    last_byline = byline_indices[-1]
    if title_index > first_byline:
        return full_text
    if any(
        not candidate.roles.isdisjoint({"abstract", "doi"})
        for candidate in selected[title_index + 1 : last_byline + 1]
    ):
        return full_text

    start = title_index if "byline" in selected[title_index].roles else title_index + 1
    end = next(
        (
            index
            for index in range(last_byline + 1, len(selected))
            if not selected[index].roles.isdisjoint({"abstract", "title"})
        ),
        len(selected),
    )
    author_parts = [
        candidate.raw_text.strip()
        for candidate in selected[start:end]
        if candidate.raw_text.strip()
    ]
    # Keep selected-block correspondence/contact/ORCID rows that sit before the
    # title (e.g. Frontiers left sidebar) or after the abstract (e.g. Cambridge /
    # Ubiquity "Corresponding authors:" blocks).
    outside_indices = [idx for idx in range(len(selected)) if idx < start or idx >= end]
    non_contact_section_ids = {
        candidate.section_id
        for candidate in selected
        if candidate.section_id is not None
        and not candidate.roles.isdisjoint({"title", "abstract"})
    }
    cue_section_ids = {
        selected[idx].section_id
        for idx in outside_indices
        if selected[idx].section_id is not None
        and selected[idx].section_id not in non_contact_section_ids
        and selected[idx].roles.isdisjoint({"title", "abstract"})
        and has_correspondence_cue(selected[idx].raw_text)
    }
    rescue_budget = _FOOTNOTE_AFFILIATION_BUDGET
    for idx in outside_indices:
        candidate = selected[idx]
        if not candidate.roles.isdisjoint({"title", "abstract"}):
            continue
        raw = candidate.raw_text.strip()
        if not raw:
            continue
        in_cue_section = (
            candidate.section_id is not None and candidate.section_id in cue_section_ids
        )
        if not in_cue_section and not _is_author_contact_rescue_text(raw):
            continue
        if len(raw) > rescue_budget:
            continue
        rescue_budget -= len(raw)
        author_parts.append(raw)
    author_zone = "\n".join(author_parts)
    return author_zone or full_text


def author_table_context(contents: PaperContents, resolution: FrontMatterResolution | None) -> str:
    """Read explicitly labelled author-information tables on a single-record front page.

    These boxes are excluded from the sentence stream. Page membership alone
    cannot assign one on a multi-record page, so that case stays out of scope.
    """
    front_page = _single_record_front_page(resolution)
    if front_page is None:
        return ""

    labels = {
        "author information",
        "author details",
        "info penulis",
        "informasi penulis",
    }
    texts = []
    for table in getattr(contents, "tables", None) or ():
        if table.page_number != front_page or table.caption:
            continue
        rows = table.contents
        if not any(" ".join(cell.casefold().split()) in labels for row in rows[:2] for cell in row):
            continue
        text = "\n".join(" | ".join(cell.strip() for cell in row if cell.strip()) for row in rows)
        if text and len(text) <= 12_000:
            texts.append(text)
    return "\n".join(texts)


def _framed_contact_notes(contents: PaperContents, front_page: int | None) -> list[PaperSentence]:
    """The front page's correspondence notes that the layout took for a table.

    A frame around "Address for correspondence: ..." looks like a table, and the cells of a
    table are in no sentence.
    """
    return [
        PaperSentence(text_id=-1, text=cell, section_id=-1, paragraph_id=-1, page_number=front_page)
        for table in getattr(contents, "tables", None) or ()
        if front_page is not None and table.page_number == front_page and not table.caption
        for row in table.contents
        for cell in row
        if _CORRESPONDENCE_PHRASE_RE.match(cell)
    ]


@dataclass(frozen=True)
class BylineGroup:
    """Selected-block byline evidence used to assess extracted authors."""

    candidate_ids: tuple[str, ...]
    text_ids: tuple[int, ...]
    raw_texts: tuple[str, ...]
    missing_inference_raw_texts: tuple[str, ...]
    title_candidate_ids: tuple[str, ...]
    title_candidate_indices: tuple[int, ...]
    title_bounded_raw_texts: tuple[str | None, ...]
    # Composite title+byline records, verbatim — recovery evidence ONLY. They
    # are deliberately absent from ``missing_inference_raw_texts``: see
    # ``_composite_recovery_text``.
    composite_recovery_raw_texts: tuple[str, ...] = ()
    # Rows absent from there because the names share them with affiliations, and where the
    # names end is not known.
    unbounded_raw_texts: tuple[str, ...] = ()


def build_byline_group(resolution: FrontMatterResolution) -> BylineGroup:
    """Collect byline candidates from the selected block, including headings."""

    # A row that only probation reads as a byline can be a contact line ("E-mail:
    # a.smith@uni.edu, Alice Smith"): it names one author, not all of them.
    candidates = tuple(
        candidate
        for candidate in _selected_block_candidates(resolution)
        if "byline" in candidate.roles
        and not (
            BYLINE_PROBATION_ROLE in candidate.roles
            and _CONTACT_DETAILS_RE.match(candidate.raw_text.lstrip("*\u2217\u2709 "))
        )
    )
    return BylineGroup(
        candidate_ids=tuple(candidate.candidate_id for candidate in candidates),
        text_ids=tuple(text_id for candidate in candidates for text_id in candidate.text_ids),
        raw_texts=tuple(candidate.raw_text for candidate in candidates),
        missing_inference_raw_texts=tuple(
            bounded
            for candidate in candidates
            if (bounded := _missing_inference_text(candidate.raw_text, candidate.roles))
        ),
        title_candidate_ids=tuple(
            candidate.candidate_id for candidate in candidates if "title" in candidate.roles
        ),
        title_candidate_indices=tuple(
            index for index, candidate in enumerate(candidates) if "title" in candidate.roles
        ),
        title_bounded_raw_texts=tuple(
            _bounded_byline_text(candidate.raw_text, candidate.roles)
            if "title" in candidate.roles
            else None
            for candidate in candidates
        ),
        composite_recovery_raw_texts=tuple(
            composite
            for candidate in candidates
            if (composite := _composite_recovery_text(candidate.raw_text, candidate.roles))
        ),
        unbounded_raw_texts=tuple(
            candidate.raw_text
            for candidate in candidates
            if "title" not in candidate.roles
            and _missing_inference_text(candidate.raw_text, candidate.roles) is None
        ),
    )


_NAME_TOKEN_RE = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*", re.UNICODE)
# A translator credit printed under the byline ("Traducido del inglés por …",
# "Translated by …", "Übersetzt von …") names someone who is not an author.
# Folded tokens, as ``_name_tokens`` emits them.
_TRANSLATOR_CREDIT_WORDS = frozenset(
    {
        "translated",
        "translation",
        "translator",
        "traduccion",
        "traducido",
        "traducida",
        "traductor",
        "traductora",
        "traduit",
        "traduite",
        "traduction",
        "traducteur",
        "traductrice",
        "ubersetzt",
        "ubersetzung",
        "ubersetzer",
        "ubersetzerin",
        "traducao",
        "traduzido",
        "traduzida",
        "tradutor",
        "tradutora",
        "vertaald",
        "vertaling",
        "vertaler",
        "tradotto",
        "tradotta",
        "traduzione",
        "traduttore",
        "traduttrice",
    }
)
# The word that hands the credit to the translator's name: "… by", "… de",
# "… por", "… par", "… von", "… door", "… da", "… di".
_TRANSLATOR_CREDIT_PREPOSITIONS = frozenset(
    {"by", "de", "del", "por", "par", "von", "door", "da", "di", "dal"}
)
# How far back from a name the credit word may sit: "translated from the
# original French by" is six tokens.
_TRANSLATOR_CREDIT_WINDOW = 8
_BYLINE_SUFFIX_STOP_WORDS = _TRANSLATOR_CREDIT_WORDS | frozenset(
    {
        "abstract",
        "academic",
        "accepted",
        "affiliation",
        "akademia",
        "associate",
        "author",
        "authors",
        "abteilung",
        "citation",
        "college",
        "copyright",
        "correspondence",
        "corresponding",
        "department",
        "doi",
        "edited",
        "editor",
        "editors",
        "email",
        "facultad",
        "faculdade",
        "faculte",
        "faculty",
        "fakultat",
        "forschungszentrum",
        "gmbh",
        "guest",
        "handling",
        "health",
        "hospital",
        "institut",
        "institute",
        "instytut",
        "katedra",
        "klinik",
        "klinikum",
        "laboratory",
        "lehrstuhl",
        "national",
        "nhs",
        "online",
        "orcid",
        "politechnika",
        "published",
        "received",
        "reviewed",
        "revised",
        "school",
        "service",
        "submitted",
        "universidad",
        "universidade",
        "universita",
        "universitat",
        "universite",
        "university",
        "uniwersytet",
        "wydzial",
        "zentrum",
    }
)
_NAME_PUNCTUATION_TRANSLATION = str.maketrans(
    {
        "’": "'",
        "‘": "'",
        "`": "'",
        "ʼ": "'",
        "‐": "-",
        "‑": "-",
        "‒": "-",
        "–": "-",
        "—": "-",
        "−": "-",
    }
)
# A spacing diacritic, optionally followed by the single space the PDF inserts
# to give it width. Both go: the accent belongs to the letter before it.
# U+0060 is absent on purpose — `_NAME_PUNCTUATION_TRANSLATION` has already
# turned it into an apostrophe by the time this runs.
_SPACING_ACCENT_RE = re.compile("[¨¯´ˆ-˛˝] ?")
# Letters NFKD leaves alone because their accent is not a separable mark. Only
# the ones a broken text layer actually emits for an accented Latin letter.
_LATIN_BASE_TRANSLATION = str.maketrans(
    {
        "ı": "i",
        "ȷ": "j",
        "ł": "l",
        "Ł": "L",
        "ø": "o",
        "Ø": "O",
        "đ": "d",
        "Đ": "D",
        "ħ": "h",
        "ŧ": "t",
    }
)
_CONSORTIUM_NAME_RE = re.compile(
    r"\b(?:association|collaborat(?:ion|ive|ors?)|collective|committee|consortium|"
    r"contributors|group|investigators?|network|society|study\s+group|team|trialists?)\b",
    re.IGNORECASE,
)
# A byline's group tail: "..., for the ABC/1234 Study Collaborators",
# "on behalf of the EXAMPLE Trial Group".
_CONSORTIUM_TAIL_RE = re.compile(
    r"\b(?:for|on\s+behalf\s+of)\s+(?:the\s+)?"
    r"(?P<span>[^,;:.\n]{0,100}?\b(?:collaborat(?:ion|ive|ors?)|collective|committee|"
    r"consortium|contributors|group|investigators?|network|society|team|trialists?))\b",
    re.IGNORECASE,
)
_CONSORTIUM_PREFIX_RE = re.compile(r"^(?:for|on\s+behalf\s+of)\s+(?:the\s+)?", re.IGNORECASE)
_NUMBERED_AFFILIATION_BOUNDARY_RE = re.compile(r"\s+\d+[.)]\s+")
_ABSTRACT_BYLINE_BOUNDARY_RE = re.compile(r"\babstract\b", re.IGNORECASE)
_EMAIL_FRAGMENT_RE = re.compile(r"\S*@\S*")


def _strip_email_fragments(value: str) -> str:
    """Remove an email address from a name field.

    A correspondence block can cause email addresses to be emitted as author names. Addresses belong in the email field: an address-only name becomes empty, while a real name joined to an address keeps its name portion.
    """

    if "@" not in value:
        return value
    return " ".join(_EMAIL_FRAGMENT_RE.sub(" ", value).split()).strip(" ,;")


# Printed affiliation markers ride the name as superscripts; NFKC folds them
# into trailing ASCII digits ("Kian Jafari¹" -> "Jafari1"). Strip only digits
# directly attached to letters, or a range of them ("Jun Lv1–3"), so standalone
# numbers stay untouched.
_ATTACHED_MARKER_DIGITS_RE = re.compile(r"(?<=[^\W\d_])\d+(?:[-–]\d+)?", re.UNICODE)
_ATTACHED_MARKER_LIST_RE = re.compile(
    r"(?<=[^\W\d_])[a-z](?:\s*,\s*[a-z])+(?![^\W\d_])", re.UNICODE
)
# Letter superscripts fold the same way ("Htin Aung^A" -> "AungA") and leave no
# punctuation to tokenize on. Strip a word-final capital riding a lowercase stem
# only: requiring the preceding letter to be lowercase keeps an all-caps printed
# surname ("NIKOLAI DINEV") whole, and the word-final lookahead keeps an interior
# capital ("McDonald") whole. A word-final capital after a lowercase letter
# matches no given/family value across the 193 gold files.
_ATTACHED_MARKER_LETTER_RE = re.compile(r"(?<=[^\W\d_])([^\W\d_])(?![^\W\d_])", re.UNICODE)


def _drop_letter_marker(match: re.Match[str]) -> str:
    letter = match.group(1)
    if not letter.isupper():
        return letter
    return "" if match.string[match.start(1) - 1].islower() else letter


def _drop_attached_marker_list(match: re.Match[str]) -> str:
    """Keep the surname's final letter when a single marker follows a comma ("Xiao Li,a").

    Glued multi-letter superscript lists ("Yeea,b,c", "Tana,b,d,e") carry strictly
    ascending single-letter markers and are stripped in full; otherwise the character
    before the first comma is the surname's own final letter ("Li,a" -> "Li").
    """
    text = match.group(0)
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) >= 2 and all(a < b for a, b in zip(letters, letters[1:], strict=False)):
        return ""
    return text[0]


def _strip_attached_markers(value: str) -> str:
    """Remove printed affiliation markers glued to a name by OCR/NFKC folding."""

    return _ATTACHED_MARKER_LETTER_RE.sub(
        _drop_letter_marker,
        _ATTACHED_MARKER_DIGITS_RE.sub(
            "", _ATTACHED_MARKER_LIST_RE.sub(_drop_attached_marker_list, value)
        ),
    )


def _fold_broken_diacritics(value: str) -> str:
    """Repair PDF text layers that render an accent as a separate glyph.

    Type-1 fonts routinely encode ``í`` as dotless-i plus a *spacing* acute, and
    ``Á`` as ``A`` plus a spacing acute followed by a space — so a byline that
    prints ``María Ángeles`` extracts as ``Marı´a A´ ngeles``. NFKC cannot undo
    it: U+00B4 is a compatibility character whose decomposition is *space* plus
    a combining acute, so the accent binds to the space rather than to the
    letter before it.

    Broken font encodings can prevent correct accented names from matching source text. Normalize that encoding damage before grounding so a correctly extracted author list is not discarded in favor of mangled recovery text.

    Folding is comparison-only. Emitted values keep their original spelling, and
    both sides of every comparison run through here, so it stays symmetric.

    The spacing accents have to go **before** NFKC, not after: NFKC is precisely
    what turns U+00B4 into space-plus-combining-acute, so running it first
    destroys the evidence this needs.
    """
    stripped = _SPACING_ACCENT_RE.sub("", value)
    decomposed = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", stripped))
    without_marks = "".join(
        char for char in decomposed if unicodedata.category(char) not in {"Mn", "Sk"}
    )
    return without_marks.translate(_LATIN_BASE_TRANSLATION)


# Surname prefixes printed with an inner capital ("McDonald", "DeKay",
# "VanderWeele", "AlQahtani"). Any other lower-to-upper step inside a word is
# two words whose space the PDF text layer never emitted: it positions the
# next word instead of printing a space glyph, so "Selin Deniz Aksoy"
# extracts as "Selin DenizAksoy".
_CASE_JOIN_PREFIXES = frozenset(
    {
        "abd",
        "abdel",
        "abdul",
        "abu",
        "al",
        "ben",
        "bin",
        "da",
        "dal",
        "das",
        "de",
        "del",
        "della",
        "des",
        "di",
        "do",
        "dos",
        "du",
        "el",
        "fitz",
        "ibn",
        "la",
        "le",
        "lo",
        "mac",
        "mc",
        "ni",
        "st",
        "te",
        "ten",
        "ter",
        "van",
        "vande",
        "vanden",
        "vander",
        "von",
    }
)
_LETTER_RUN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def _case_join_words(word: str) -> list[str]:
    """Split *word* at every lower-to-upper step not owned by a surname prefix."""

    words: list[str] = []
    start = 0
    for index in range(1, len(word) - 1):
        if not (word[index - 1].islower() and word[index].isupper() and word[index + 1].islower()):
            continue
        if word[start:index].casefold() in _CASE_JOIN_PREFIXES:
            continue
        words.append(word[start:index])
        start = index
    words.append(word[start:])
    return words


def _split_case_joins(value: str) -> str:
    return _LETTER_RUN_RE.sub(lambda match: " ".join(_case_join_words(match.group(0))), value)


# Han, kana and Hangul, plus the ideographic iteration and closing marks and
# the ideographic zero (々 in "佐々木"). A name in these scripts prints as one
# unspaced token ("奥山正司", "王伟") or letter-spaced, one character per token
# ("奥　山　正　司"), while the extracted author splits it into family and given
# name.
_CJK_NAME_RE = re.compile(
    "[\u3005-\u3007\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]+"
)


def _rewrite_consortium_authors(authors: list[PaperAuthor], context: str) -> list[PaperAuthor]:
    """Turn a group byline tail the model returned as a person into a group author.

    "..., for the ABC/1234 Study Collaborators" came back as a person named
    "ABC/1234". An author is rewritten only when its name looks like no
    person's (a digit or "/", or a leading "for the" / "on behalf of") and
    every token of it is inside a group tail printed in ``context``; the tail
    becomes the group's name. A name that only starts with "for the" and has
    no printed tail loses the prefix. A group already in the list is not
    added twice. Persons are never touched.
    """
    tails = [
        " ".join(match.group("span").split()) for match in _CONSORTIUM_TAIL_RE.finditer(context)
    ]
    kept: list[PaperAuthor] = []
    groups = {
        author.family.casefold()
        for author in authors
        if ORGANIZATION_ROLE in (author.role or []) and author.family
    }
    changed = False
    for author in authors:
        name = " ".join(part for part in (author.given, author.family) if part).strip()
        prefixed = bool(_CONSORTIUM_PREFIX_RE.match(name))
        if ORGANIZATION_ROLE in (author.role or []) or not (prefixed or re.search(r"[\d/]", name)):
            kept.append(author)
            continue
        tokens = set(re.findall(r"[^\W_]+", _CONSORTIUM_PREFIX_RE.sub("", name).casefold()))
        span = next(
            (
                tail
                for tail in tails
                if tokens and tokens <= set(re.findall(r"[^\W_]+", tail.casefold()))
            ),
            None,
        )
        if span is None and prefixed:
            span = _CONSORTIUM_PREFIX_RE.sub("", name).strip()
        if not span:
            kept.append(author)
            continue
        changed = True
        if span.casefold() in groups:
            continue
        groups.add(span.casefold())
        kept.append(
            author.model_copy(
                update={
                    "given": "",
                    "family": span,
                    "affiliation": "",
                    "role": [*(author.role or []), ORGANIZATION_ROLE],
                }
            )
        )
    if not changed:
        return authors
    for author_id, author in enumerate(kept, start=1):
        author.author_id = author_id
    return kept


# A list separator at the edge of a printed byline line: ", Bea Moss" or "Ada Kell1,".
_LINE_OPENS_WITH_SEPARATOR_RE = re.compile(r"^\s*(?:[,;&]|and\b)", re.IGNORECASE)
_LINE_CLOSES_WITH_SEPARATOR_RE = re.compile(r"(?:[,;&]|\band)\s*$", re.IGNORECASE)


def _wraps_inside_separated_list(
    raw_lines: list[str],
    lines: list[tuple[str, ...]],
    first: tuple[str, ...],
    second: tuple[str, ...],
) -> bool:
    """Whether two name halves on consecutive lines are one item of a separated list.

    A byline whose names are set apart by commas, semicolons or "and" says where
    each name ends: ", Ada Mae" / "Kell Dora2" / ", Bea Moss3" breaks the second
    name at the line end with no separator, so the two lines print one name. A
    byline with one name per line and no separators gives no such evidence.
    Only the separators right around the two lines count: the line before the
    pair closing with one, the first half opening with one, the second half
    closing with one, or the line after the pair opening with one.
    """

    for index in range(len(lines) - 1):
        if lines[index] != first or lines[index + 1] != second:
            continue
        if _LINE_CLOSES_WITH_SEPARATOR_RE.search(raw_lines[index]):
            # "Ada Kell," / "Bea Moss": the first line ends its own item.
            continue
        if (
            _LINE_OPENS_WITH_SEPARATOR_RE.match(raw_lines[index])
            or (index > 0 and _LINE_CLOSES_WITH_SEPARATOR_RE.search(raw_lines[index - 1]))
            or _LINE_CLOSES_WITH_SEPARATOR_RE.search(raw_lines[index + 1])
            or (
                index + 2 < len(lines) and _LINE_OPENS_WITH_SEPARATOR_RE.match(raw_lines[index + 2])
            )
        ):
            return True
    return False


def _split_line_merged_authors(authors: list[PaperAuthor], context: str) -> list[PaperAuthor]:
    """Split a person the model built from two names printed on separate lines.

    Developmental Science prints one author per line; the 4B student read
    "Cyann Bernard" and "Adeline Depierreux" as one person "Cyann Bernard
    Adeline Depierreux". A person is split only when no line prints their
    whole name and two lines print exactly its two halves, two or more tokens
    each. Each half takes its last word as the family name. Email, ORCID and
    the corresponding flag were attached to someone who does not exist, so
    they are cleared for the printed contact lines to fill in again.
    """
    raw_lines = [line for line in context.splitlines() if _name_tokens(line)]
    lines = [_name_tokens(line) for line in raw_lines]
    printed = set(lines)
    kept: list[PaperAuthor] = []
    changed = False
    for author in authors:
        words = " ".join(part for part in (author.given, author.family) if part).split()
        tokens = _name_tokens(" ".join(words))
        split = None
        if (
            ORGANIZATION_ROLE not in (author.role or [])
            and len(words) >= 4
            and len(tokens) == len(words)
            and not any(
                line[i : i + len(tokens)] == tokens
                for line in lines
                for i in range(len(line) - len(tokens) + 1)
            )
        ):
            split = next(
                (
                    k
                    for k in range(2, len(tokens) - 1)
                    if tokens[:k] in printed
                    and tokens[k:] in printed
                    # Never split a name wrapped between middle initials ("Angus I." / "G. Ramsay")
                    # where the first half's last token would become a 1-letter initial surname.
                    and len(tokens[k - 1]) >= 2
                    and not words[k - 1].endswith(".")
                    and not _wraps_inside_separated_list(raw_lines, lines, tokens[:k], tokens[k:])
                ),
                None,
            )
        if split is None:
            kept.append(author)
            continue
        changed = True
        for half in (words[:split], words[split:]):
            kept.append(
                author.model_copy(
                    update={
                        "given": " ".join(half[:-1]),
                        "family": half[-1],
                        "email": None,
                        "orcid": None,
                        "corresponding": False,
                    }
                )
            )
    if not changed:
        return authors
    for author_id, author in enumerate(kept, start=1):
        author.author_id = author_id
    return kept


# The last word of a group author's name ("MChart Expert Panel").
_GROUP_HEAD_RE = re.compile(
    r"\b(?:collaborat(?:ion|ive|ors?)|collective|committee|consortium|contributors|group|"
    r"investigators?|network|panel|society|team|trialists?)$",
    re.IGNORECASE,
)


def _rejoin_wrapped_group_names(authors: list[PaperAuthor], context: str) -> list[PaperAuthor]:
    """Restore the head of a group name the byline wrapped onto the line above.

    JMIR's byline ends "...; Amir Aryani1,5, PhD; MChart" with "Expert Panel6"
    on the next line, and the model kept only "Expert Panel". A group author
    (no given name, a group word last) takes the one word that follows the
    last ";" and ends the line printed right before its name. A comma is not
    enough: "..., PhD" before a line break is a degree, not a name.
    """
    for author in authors:
        if author.given or not author.family or not _GROUP_HEAD_RE.search(author.family):
            continue
        match = re.search(
            r";[ \t]*(?P<head>[^\W\d_][^\s,;]*)[ \t]*\n\s*"
            + re.escape(author.family)
            + r"(?![^\W\d_])",
            context,
        )
        if match is None:
            continue
        head = match.group("head")
        others = {
            token
            for other in authors
            if other is not author
            for token in _name_tokens(f"{other.given} {other.family}")
        }
        if not set(_name_tokens(head)).isdisjoint(others):
            continue
        author.family = f"{head} {author.family}"
    return authors


def _name_text(value: str) -> str:
    """*value* as names are compared: without markers glued to a name, in one spelling."""
    # Marker stripping happens here, before casefolding, so that every name
    # comparison in this module is symmetric: printed byline text and extracted
    # author values are folded the same way, whichever side carries the marker.
    # Case joins split after it, once "Aksoy1" has lost its marker.
    return _split_case_joins(
        _strip_attached_markers(
            _fold_broken_diacritics(value).translate(_NAME_PUNCTUATION_TRANSLATION)
        )
    )


def _name_tokens(value: str) -> tuple[str, ...]:
    return tuple(token.casefold() for token in _NAME_TOKEN_RE.findall(_name_text(value)))


def _bounded_byline_text(value: str, roles: frozenset[str]) -> str | None:
    if roles.issubset({"byline", "heading"}):
        return value

    boundary_matches: list[re.Match[str]] = []
    if "abstract" in roles:
        boundary_matches.extend(_ABSTRACT_BYLINE_BOUNDARY_RE.finditer(value))
    if "affiliation" in roles:
        boundary_matches.extend(_NUMBERED_AFFILIATION_BOUNDARY_RE.finditer(value))
        boundary_matches.extend(AFFILIATION_MARKER_RE.finditer(value))
    if not boundary_matches:
        return None

    boundary = min(boundary_matches, key=lambda match: match.start())
    return value[: boundary.start()].strip(" ,;")


def _missing_inference_text(value: str, roles: frozenset[str]) -> str | None:
    if "title" in roles:
        return None
    return _bounded_byline_text(value, roles)


# A composite record must split into at least this many name-like entries before
# it counts as byline evidence. One entry is indistinguishable from the title
# chunk itself; two or more is a printed author list.
_COMPOSITE_MIN_NAME_ENTRIES = 2


def _composite_recovery_text(value: str, roles: frozenset[str]) -> str | None:
    """Recovery evidence from a record carrying BOTH the title and byline roles.

    _missing_inference_text must refuse composite title/byline records because the title would be mistaken for a missing author. Recovery still needs their printed byline evidence: reusing the same wide context as the failed primary call provides no focused correction.

    Returned verbatim rather than title-stripped, because the strip cannot be
    positioned safely — composites print the byline before the title as often as
    after it, and a mis-positioned cut deletes the first or last author. Handing
    the model the whole record instead makes this "pick the authors out of this
    line", and the recovered list is grounded against this same text, so title
    prose can neither be invented into a name nor survive as one.
    """

    if "title" not in roles:
        return None
    bounded = _bounded_byline_text(value, roles) or value
    entries = [entry for entry in _split_byline_entries(bounded) if _has_name_like_residual(entry)]
    if len(entries) < _COMPOSITE_MIN_NAME_ENTRIES:
        return None
    return bounded.strip()


def _author_token_variants(author: PaperAuthor) -> tuple[tuple[str, ...], ...]:
    given = (author.given or "").strip()
    family = (author.family or "").strip()
    values: list[str] = []
    if given and family:
        values.extend((f"{given} {family}", f"{family} {given}"))
        joined_given, joined_family = "".join(given.split()), "".join(family.split())
        if _CJK_NAME_RE.fullmatch(joined_given) and _CJK_NAME_RE.fullmatch(joined_family):
            # Printed unspaced, the name is one token; letter-spaced, one token
            # per character.
            for name in (joined_family + joined_given, joined_given + joined_family):
                values.extend((name, " ".join(name)))
    elif given:
        values.append(given)
    elif family and "organization" in (author.role or []):
        values.append(given or family)
    return tuple(dict.fromkeys(tokens for value in values if (tokens := _name_tokens(value))))


# The most letters a byline glues to a name as affiliation keys ("Kella", "Marnab").
_MAX_GLUED_KEY_LETTERS = 2


def _find_token_sequences(
    haystack: tuple[str, ...],
    needle: tuple[str, ...],
    *,
    glued_keys: bool = False,
) -> tuple[tuple[int, int], ...]:
    """Where *needle* stands in *haystack*; with ``glued_keys`` also under a letter key.

    A key is one or two letters printed tight behind the last of several words ("Ada Kella").
    """
    if not needle or len(needle) > len(haystack):
        return ()
    head, last = needle[:-1], needle[-1]
    matches = []
    start = -1
    with suppress(ValueError):  # A byline of 3,000 authors: go from first word to first word.
        while True:
            start = haystack.index(needle[0], start + 1, len(haystack) - len(needle) + 1)
            end = start + len(needle)
            printed = haystack[end - 1]
            if haystack[start : end - 1] == head and (
                printed == last
                or (
                    glued_keys
                    and head
                    and printed.startswith(last)
                    and len(printed) - len(last) <= _MAX_GLUED_KEY_LETTERS
                    and printed[len(last) :].isalpha()
                )
            ):
                matches.append((start, end))
    return tuple(matches)


def _locate_author(
    author: PaperAuthor,
    byline_tokens: tuple[tuple[str, ...], ...],
    byline_texts: tuple[str, ...],
    *,
    after: tuple[int, int, int] | None,
    used: set[tuple[int, int, int]],
    glued_keys: bool = False,
) -> tuple[int, int, int] | None:
    matches: list[tuple[int, int, int]] = []
    for candidate_index, tokens in enumerate(byline_tokens):
        for variant in _author_token_variants(author):
            if "organization" in (author.role or []):
                entries = tuple(
                    _name_tokens(entry)
                    for entry in re.split(
                        r"\s*(?:[;,&]|\band\b)\s*",
                        byline_texts[candidate_index],
                        flags=re.IGNORECASE,
                    )
                    if entry.strip()
                )
                if variant not in entries:
                    continue
            for match in _find_token_sequences(tokens, variant, glued_keys=glued_keys):
                location = (candidate_index, *match)
                overlaps_previous = bool(
                    after is not None
                    and (
                        candidate_index < after[0]
                        or (candidate_index == after[0] and match[0] < after[2])
                    )
                )
                if location in used or overlaps_previous:
                    continue
                matches.append(location)
    return min(matches) if matches else None


def grounded_authors_in_context(
    authors: list[PaperAuthor],
    context: str,
) -> tuple[list[PaperAuthor], list[PaperAuthor]]:
    """Split recovered authors into context-grounded and ungrounded lists.

    One token stream, one-to-one span reservation: a printed name grounds at
    most one recovered author, and input order is preserved on both sides.
    """

    context_tokens = (_name_tokens(context),)
    context_texts = (context,)
    used: set[tuple[int, int, int]] = set()
    grounded: list[PaperAuthor] = []
    rejected: list[PaperAuthor] = []
    for author in authors:
        location = _locate_author(
            author,
            context_tokens,
            context_texts,
            after=None,
            used=used,
        )
        if location is None:
            rejected.append(author)
        else:
            used.add(location)
            grounded.append(author)
    return grounded, rejected


def tagged_authors_printed_with_keys(authors: list[PaperAuthor], context: str) -> bool:
    """Whether every tagged author is printed in *context* under glued letter keys.

    A byline keyed by letters prints them tight against the names ("Ada Kella*,
    Ivo Marnb"). The tagger rules split the key off the name they return, so the
    exact token match fails on every author although each is printed: the given
    names in full, then the family name with one or two letters after it in the
    same printed token. All authors must be found this way (or exactly).
    """

    haystack = _name_tokens(context)
    return bool(authors) and all(
        any(
            len(variant) > 1 and _find_token_sequences(haystack, variant, glued_keys=True)
            for variant in _author_token_variants(author)
        )
        for author in authors
    )


def _follows_translator_credit(preceding: tuple[str, ...]) -> bool:
    window = preceding[-_TRANSLATOR_CREDIT_WINDOW:]
    return bool(
        window
        and window[-1] in _TRANSLATOR_CREDIT_PREPOSITIONS
        and not _TRANSLATOR_CREDIT_WORDS.isdisjoint(window[:-1])
    )


def _is_translator_credit(author: PaperAuthor, context_tokens: tuple[str, ...]) -> bool:
    """Whether *author* is printed only as the name a translator credit hands off to.

    A translator who is also an author is printed in the byline as well, and
    that occurrence keeps them.
    """

    starts = [
        start
        for variant in _author_token_variants(author)
        for start, _ in _find_token_sequences(context_tokens, variant)
    ]
    return bool(starts) and all(
        _follows_translator_credit(context_tokens[:start]) for start in starts
    )


# Initials the text layer glued to the surname after them: "Kerem B.Yalcin"
# comes back as given "Kerem", family "B.Yalcin".
_GLUED_INITIALS_RE = re.compile(r"((?:[^\W\d_]\.)+)(?=[^\W\d_]{2})", re.UNICODE)


def _unglue_leading_initials(given: str, family: str) -> tuple[str, str] | None:
    match = _GLUED_INITIALS_RE.match(family)
    if match is None or not family[match.end()].isupper():
        return None
    initials = match.group(1)
    if not all(char.isupper() for char in initials if char != "."):
        return None
    return f"{given} {initials}".strip(), family[match.end() :]


# Email addresses, URLs and their labels in a byline row are Latin whatever
# script the names are printed in.
_ADDRESS_FRAGMENT_RE = re.compile(r"\S*(?:@|://|www\.)\S*|\b(?:e-?mail|orcid)\b", re.IGNORECASE)
# A script with less of the byline's letters than this is not the script the
# byline prints its names in.
_BYLINE_SCRIPT_MIN_SHARE = 0.2


def _letter_scripts(value: str) -> dict[str, int]:
    """Count the letters of *value* by Unicode script ("LATIN", "CYRILLIC", "CJK")."""

    counts: dict[str, int] = {}
    for char in value:
        if not char.isalpha():
            continue
        script = unicodedata.name(char, "").split(" ", 1)[0]
        if script and script != "MODIFIER":
            counts[script] = counts.get(script, 0) + 1
    return counts


def _has_name_like_residual(tokens: list[str] | tuple[str, ...]) -> bool:
    residual = list(tokens)
    while residual and (residual[0] in _BYLINE_CONJUNCTION_TOKENS or residual[0].isdigit()):
        residual.pop(0)
    bounded: list[str] = []
    for token in residual:
        if token in _BYLINE_SUFFIX_STOP_WORDS:
            break
        if not token.isdigit():
            bounded.append(token)
    return len(bounded) >= 2


# The word a byline joins its last two names with: "and", French "et", Dutch
# "en", German "und", Danish/Norwegian "og", Swedish "och", Indonesian "dan".
# The new words match in lower or upper case only, so a capitalised given name
# ("Dan", "En") is never taken for one.
_BYLINE_CONJUNCTION_RE = re.compile(
    r"\s*(?:;|&|[•·⋅・|]|\b(?i:and)\b|\b(?:et|en|und|og|och|dan|ET|EN|UND|OG|OCH)\b)\s*"
)
# Spanish "y", Portuguese/Italian "e" and Catalan/Polish "i" also join one
# person's two surnames ("Ramón y Cajal", "Puig i Cadafalch"). They split only
# in lower case (an upper-case letter is an initial) and only between two
# names of at least two words each.
_BYLINE_SURNAME_JOINER_RE = re.compile(r"(\s+[yei]\s+)")
_BYLINE_CONJUNCTION_TOKENS = frozenset(
    {"and", "et", "en", "und", "og", "och", "dan", "y", "e", "i"}
)


def _split_surname_joiners(chunk: str) -> list[str]:
    pieces = _BYLINE_SURNAME_JOINER_RE.split(chunk)
    merged = [pieces[0]]
    for joiner, piece in zip(pieces[1::2], pieces[2::2], strict=True):
        left_name = merged[-1].rsplit(",", 1)[-1]
        right_name = piece.split(",", 1)[0]
        if len(_name_tokens(left_name)) >= 2 and len(_name_tokens(right_name)) >= 2:
            merged.append(piece)
        else:
            merged[-1] += joiner + piece
    return merged


def _split_byline_entries(value: str) -> tuple[tuple[str, ...], ...]:
    chunks = [
        piece.strip()
        for chunk in _BYLINE_CONJUNCTION_RE.split(value)
        for piece in _split_surname_joiners(chunk)
        if piece.strip()
    ]
    entries: list[tuple[str, ...]] = []
    for chunk in chunks:
        comma_parts = [part.strip() for part in chunk.split(",") if part.strip()]
        comma_tokens = [_name_tokens(part) for part in comma_parts]
        if len(comma_parts) >= 2 and all(len(tokens) >= 2 for tokens in comma_tokens):
            entries.extend(comma_tokens)
        else:
            entries.append(_name_tokens(chunk))
    return tuple(entry for entry in entries if entry)


def _expected_byline_entries(byline: BylineGroup) -> tuple[tuple[str, ...], ...]:
    entries: list[tuple[str, ...]] = []
    for text in byline.missing_inference_raw_texts:
        for entry in _split_byline_entries(text):
            if _has_name_like_residual(entry):
                entries.append(entry)
    return tuple(entries)


def byline_recovery_context(resolution: FrontMatterResolution | None) -> str | None:
    """The selected byline verbatim, to reground an empty-author recovery.

    The retry otherwise re-asks with the same wide evidence the failing call
    already saw. But when the selected block's byline parses into at least one
    name-like entry, bibr already knows the authors are there — that entry count
    is exactly what ``VAL_AUTHOR_MISSING`` reports. Handing the model just the
    byline turns "find the authors" into "split these names", and narrows
    grounding to the byline itself so a name from elsewhere on the page cannot
    slip in.

    A composite title+byline row contributes its whole record instead (see
    ``_composite_recovery_text``). Returns None when neither source parses into
    name-like entries, leaving the caller's existing context untouched.
    """
    if resolution is None:
        return None
    byline = build_byline_group(resolution)
    # Bounded raw text, not _name_tokens: tokens are casefolded, and the model
    # should see the printed form.
    texts: list[str] = []
    if _expected_byline_entries(byline):
        texts.extend(text.strip() for text in byline.missing_inference_raw_texts if text.strip())
    texts.extend(text.strip() for text in byline.composite_recovery_raw_texts if text.strip())
    if not texts:
        return None
    return "\n".join(dict.fromkeys(texts))


# A rewrite worth repairing is a near-copy: same title, a word or two altered.
# Below this the two strings are different titles and the printed one must not
# be substituted.
_TITLE_GROUNDING_MIN_RATIO = 0.90
# The printed form must not be materially shorter than what was extracted. A
# correct title assembled from a title + subtitle region pair can score well
# against the title region alone; requiring near-equal length keeps the repair
# from truncating it.
_TITLE_GROUNDING_LENGTH_BAND = (0.95, 1.10)
# Short strings hit high similarity ratios by accident.
_TITLE_GROUNDING_MIN_LENGTH = 12
_GROUNDING_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


def _normalize_for_grounding(value: str) -> str:
    """Casefold, strip punctuation and collapse whitespace for verbatim tests."""

    folded = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(_GROUNDING_PUNCT_RE.sub(" ", folded).split())


def _grounding_sources(
    candidates: tuple[FrontMatterCandidate, ...],
    printed_rows: Mapping[int, str] | None,
) -> list[str]:
    """Printed strings the repair may substitute, longest granularity first.

    Candidates are paragraph-granular, so a title may be joined to a preceding affiliation line and fall outside the substitution length band. The rows behind each candidate restore line granularity.

    Only rows a candidate already owns are eligible: the same paper prints its
    own title inside a "how to cite" line and inside reference entries, and
    those must never become a substitution source.
    """

    sources = [candidate.raw_text for candidate in candidates]
    if printed_rows:
        for candidate in candidates:
            sources.extend(
                printed_rows[text_id] for text_id in candidate.text_ids if text_id in printed_rows
            )
    return sources


# A parenthetical opening a printed title row: "(Rural) Clinics as layered civic
# organizations", or fused as in "(Re)thinking ...". Models read it as an
# annotation and return only the rest, which is still printed verbatim.
_LEADING_PARENTHETICAL_RE = re.compile(r"\(([^()]{1,40})\)\s*")
# List or section numbering: "(1)", "(2.1)", "(b)", "(iv)". A bare year is not
# title text either: a citation line wrapped after its author list starts with
# "(2020)" and then the title.
_ENUMERATOR_RE = re.compile(r"\d+(?:\.\d+)*|[a-z]|x{0,3}(?:ix|iv|v?i{0,3})", re.IGNORECASE)


def _labels_title_row(parenthetical: str) -> bool:
    """Whether a leading parenthetical labels the title row instead of belonging to it.

    Numbering and article-type labels ("(Review)", "(Original Article)") are
    furniture the model is right to drop. Anything else is printed title text.
    """

    from bibr.structure.paper_classifier import PAPER_TYPE_LABELS

    if _ENUMERATOR_RE.fullmatch(parenthetical.strip()):
        return True
    labels = (*PAPER_TYPE_LABELS, *EXACT_GENERIC_ARTICLE_LABELS, *FRONT_MATTER_FURNITURE_LABELS)
    return _normalize_for_grounding(parenthetical) in {
        _normalize_for_grounding(label) for label in labels
    }


def _restore_leading_parenthetical(
    title: str,
    resolution: FrontMatterResolution,
    printed_rows: Mapping[int, str] | None,
) -> tuple[str, str] | None:
    """Put back a leading parenthetical the model dropped from the printed title.

    The truncated title still occurs verbatim on the page, so the verbatim test
    alone accepts it. Only the selected record's title rows are eligible, and
    the model title must start exactly where a row continues after its
    parenthetical; a subtitle printed on another row may follow. Returns the
    restored title and the candidate it came from, or None when no row fits or
    rows disagree on the parenthetical.
    """

    normalized = _normalize_for_grounding(title)
    restorations: dict[str, tuple[str, str]] = {}
    for candidate in _selected_block_candidates(resolution):
        if "title" not in candidate.roles:
            continue
        for source in _grounding_sources((candidate,), printed_rows):
            printed = source.strip()
            match = _LEADING_PARENTHETICAL_RE.match(printed)
            if match is None or _labels_title_row(match.group(1)):
                continue
            rest = _normalize_for_grounding(printed[match.end() :])
            if len(rest) < _TITLE_GROUNDING_MIN_LENGTH or not (
                normalized == rest or normalized.startswith(f"{rest} ")
            ):
                continue
            parenthetical = match.group(0).strip()
            # "(Rural) Clinics" keeps its space; "(Re)thinking" stays fused.
            separator = " " if match.group(0) != parenthetical else ""
            restorations.setdefault(
                parenthetical.casefold(),
                (f"{parenthetical}{separator}{title.strip()}", candidate.candidate_id),
            )
    return next(iter(restorations.values())) if len(restorations) == 1 else None


# A short label set off from the rest of a printed title row by a colon, full
# stop or dash: "Research Report: ...", "Case report. ...", "FIELD NOTES – ...".
# A full stop counts only before a space, so "e.g." and decimals do not split a
# row.
_TITLE_LABEL_SEPARATOR_RE = re.compile(r"\s*[:.]\s+|\s*[–—]\s*|\s+-\s+")
# The same label printed as a row of its own above the title: "Review:". Only a
# colon marks such a row as continuing into the next one; an article-type kicker
# ("ORIGINAL PAPER", "Case report") prints no colon.
_TITLE_LABEL_ROW_RE = re.compile(r"(?P<label>[^:]+?)\s*:")
_TITLE_LABEL_MAX_CHARS = 40
_TITLE_LABEL_MAX_WORDS = 5
# A comma, bracket, quote, slash, year or "et al." makes a prefix a citation or
# a running head ("Smith, J. (2020).", "Zhao et al.:"), and so does a word that
# introduces one ("To cite this version:", "Cómo citar:", "Для цитирования:").
_NOT_A_TITLE_LABEL_RE = re.compile(
    r"[,;()\[\]{}\"“”„‘’«»|/]|\d{4}|\bet\.?\s+al\b"
    r"|\b(?:cite|citation|citer|citar|citare|zitier\w*|cytow\w*|цитир\w*|цитат\w*)\b",
    re.IGNORECASE,
)
# Field labels name the row instead of belonging to it: "Title: ...".
_TITLE_FIELD_LABELS = TITLE_NAME_LABELS | frozenset(
    {
        "short title",
        "running title",
        "running head",
        "abstract",
        "summary",
        "highlights",
        "key points",
        "keywords",
        "key words",
        "doi",
        "source",
        "article type",
        "special issue",
    }
)


def _is_title_label(label: str) -> bool:
    """Whether a short prefix of the printed title row is title text.

    The title is what the heading prints, so a label printed inside the title
    heading ("Research Report:", "Case report.", "Opinion:") belongs to it even
    when it names the article type. Numbering, citation and running-head
    prefixes, field labels and page furniture ("Open access") do not.
    """

    stripped = label.strip()
    if (
        not stripped
        or len(stripped) > _TITLE_LABEL_MAX_CHARS
        or len(stripped.split()) > _TITLE_LABEL_MAX_WORDS
        or not any(character.isalpha() for character in stripped)
        or _NOT_A_TITLE_LABEL_RE.search(stripped)
        or _ENUMERATOR_RE.fullmatch(stripped)
    ):
        return False
    normalized = _normalize_for_grounding(stripped)
    return normalized not in _TITLE_FIELD_LABELS and normalized not in FRONT_MATTER_FURNITURE_LABELS


def _continues_into_title(normalized_title: str, printed: str) -> bool:
    """Whether the model title is exactly *printed*, or *printed* then a subtitle row."""

    rest = _normalize_for_grounding(printed)
    return len(rest) >= _TITLE_GROUNDING_MIN_LENGTH and (
        normalized_title == rest or normalized_title.startswith(f"{rest} ")
    )


def _restore_leading_label(
    title: str,
    resolution: FrontMatterResolution,
    printed_rows: Mapping[int, str] | None,
) -> tuple[str, str] | None:
    """Put back a leading label the model dropped from the printed title.

    Two printed shapes: the label opens the title row ("Research Report: ...")
    or is a row of its own ending in a colon, directly above the row where the
    model title starts ("Review:" over the rest). Only the selected record's
    title rows can supply a label. Abstains when rows
    disagree on the label, or when another title row of the record prints the
    title without it: then the label may be a kicker the model was right to
    drop. Returns the restored title and the candidate the label came from.
    """

    normalized = _normalize_for_grounding(title)
    selected = _selected_block_candidates(resolution)
    restorations: dict[str, tuple[str, str]] = {}
    label_sources: set[str] = set()
    for index, candidate in enumerate(selected):
        if "title" not in candidate.roles:
            continue
        for source in _grounding_sources((candidate,), printed_rows):
            printed = source.strip()
            for separator in _TITLE_LABEL_SEPARATOR_RE.finditer(printed):
                if separator.start() > _TITLE_LABEL_MAX_CHARS:
                    break
                if not _continues_into_title(normalized, printed[separator.end() :]):
                    continue
                if _is_title_label(printed[: separator.start()]):
                    label = printed[: separator.end()].strip()
                    # A dash fused to the next word stays fused.
                    space = " " if printed[separator.end() - 1].isspace() else ""
                    restorations.setdefault(
                        _normalize_for_grounding(label),
                        (f"{label}{space}{title.strip()}", candidate.candidate_id),
                    )
                    label_sources.add(candidate.candidate_id)
                break
        row = _TITLE_LABEL_ROW_RE.fullmatch(candidate.raw_text.strip())
        if (
            row is not None
            and index + 1 < len(selected)
            and _is_title_label(row.group("label"))
            and _continues_into_title(normalized, selected[index + 1].raw_text)
        ):
            label = candidate.raw_text.strip()
            restorations.setdefault(
                _normalize_for_grounding(label),
                (f"{label} {title.strip()}", candidate.candidate_id),
            )
            label_sources.update((candidate.candidate_id, selected[index + 1].candidate_id))
    if len(restorations) != 1:
        return None
    for candidate in selected:
        if "title" not in candidate.roles or candidate.candidate_id in label_sources:
            continue
        if any(
            _normalize_for_grounding(source) == normalized
            for source in _grounding_sources((candidate,), printed_rows)
        ):
            return None
    return next(iter(restorations.values()))


def ground_title_to_printed_text(
    title: str,
    resolution: FrontMatterResolution | None,
    printed_text: str,
    *,
    printed_rows: Mapping[int, str] | None = None,
) -> tuple[str, ValidationIssue | None]:
    """Prefer the printed title over a model's silent rewrite of it.

    The source of truth is the printed title, including grammatical errors. A model may silently correct a word to one absent from the page; grounding checks the extracted title against the actual front-matter text.

    Returns the title to use and an optional issue. The substitution is
    deliberately narrow — it fires only on a near-copy of a single printed row —
    because the model legitimately joins a title split across regions, and a
    loose rule would truncate those. Everything ungrounded that is not a
    near-copy is reported and left alone. The exceptions are a leading
    parenthetical such as "(Rural)" and a leading label such as "Research
    Report:", which a model drops as if they were annotations: the rest still
    occurs verbatim, so they are restored from the selected title rows unless
    they are numbering, a field label or page furniture (a parenthetical
    article type such as "(Review)" stays dropped too).
    """

    normalized = _normalize_for_grounding(title)
    if len(normalized) < _TITLE_GROUNDING_MIN_LENGTH:
        return title, None

    for restore, what in (
        (_restore_leading_parenthetical, "parenthetical"),
        (_restore_leading_label, "label"),
    ):
        if resolution is None:
            break
        restored = restore(title, resolution, printed_rows)
        if restored is None:
            continue
        restored_title, candidate_id = restored
        logger.info(
            "Title regrounded to its printed leading %s: %r -> %r",
            what,
            title[:80],
            restored_title[:80],
        )
        return restored_title, ValidationIssue(
            code="VAL_TITLE_REGROUNDED",
            severity=IssueSeverity.WARNING,
            message=(
                f"Extracted title dropped the leading {what} printed in the "
                "selected title row; restored it"
            ),
            origin_stage="extract",
            evidence_ids=(candidate_id, f"reason:title_leading_{what}_dropped"),
            count=1,
        )

    candidates: tuple[FrontMatterCandidate, ...] = (
        _selected_block_candidates(resolution)
        if resolution is not None and resolution.selected_block_id is not None
        else (resolution.candidates if resolution is not None else ())
    )
    haystack = _normalize_for_grounding(
        " ".join((printed_text, *(candidate.raw_text for candidate in candidates)))
    )
    if normalized in haystack:
        return title, None

    low, high = _TITLE_GROUNDING_LENGTH_BAND
    best: tuple[float, str] | None = None
    for source in _grounding_sources(candidates, printed_rows):
        printed = source.strip()
        candidate_normalized = _normalize_for_grounding(printed)
        if not candidate_normalized:
            continue
        if not low <= len(candidate_normalized) / len(normalized) <= high:
            continue
        ratio = difflib.SequenceMatcher(None, normalized, candidate_normalized).ratio()
        if ratio >= _TITLE_GROUNDING_MIN_RATIO and (best is None or ratio > best[0]):
            best = (ratio, printed)

    if best is not None:
        logger.info(
            "Title regrounded to printed front matter (similarity %.3f): %r -> %r",
            best[0],
            title[:80],
            best[1][:80],
        )
        return best[1], ValidationIssue(
            code="VAL_TITLE_REGROUNDED",
            severity=IssueSeverity.WARNING,
            message=(
                "Extracted title did not occur in the printed page text; replaced "
                "with the near-identical printed row"
            ),
            origin_stage="extract",
            evidence_ids=("reason:title_not_printed_verbatim",),
            count=1,
        )

    return title, ValidationIssue(
        code="VAL_TITLE_UNGROUNDED",
        severity=IssueSeverity.WARNING,
        message="Extracted title does not occur verbatim in the printed page text",
        origin_stage="extract",
        evidence_ids=("reason:title_not_printed_verbatim",),
        count=1,
    )


def _printed_authors(authors: Sequence[PaperAuthor], *texts: tuple[str, ...]) -> list[PaperAuthor]:
    """Those of the authors whose name stands in the words of one of the texts."""
    return [
        author
        for author in authors
        if any(
            _find_token_sequences(text, variant, glued_keys=True)
            for variant in _author_token_variants(author)
            for text in texts
        )
    ]


def _authors_in_paper(authors: Sequence[PaperAuthor], paper_text: str) -> list[PaperAuthor]:
    if not authors:
        return []
    as_printed = _fold_broken_diacritics(paper_text).translate(_NAME_PUNCTUATION_TRANSLATION)
    return _printed_authors(
        authors,
        _name_tokens(paper_text),
        # "Gloria Balboa,b": the reading above takes "a,b" for two affiliation keys.
        tuple(token.casefold() for token in _NAME_TOKEN_RE.findall(as_printed)),
    )


def _is_printed_by_one_name(author: PaperAuthor, byline_texts: tuple[str, ...]) -> bool:
    """Whether a person or a group without a given name is an entry of the byline.

    "Ada Kell | Fardous | Bo Lee", "... on behalf of the ATLAS Working Group".
    """
    name = _name_tokens(author.family or "")
    if author.given or not name:
        return False
    return any(
        _find_token_sequences(_name_tokens(text), ("the", *name))
        or name in map(_name_tokens, re.split(r"[;,&|•·\n]|\band\b", text))
        for text in byline_texts
    )


def assess_author_grounding(
    authors: list[PaperAuthor],
    byline: BylineGroup,
    paper_text: str = "",
    title: str = "",
) -> tuple[ValidationIssue, ...]:
    """Report selected-byline omissions and hallucinations without mutating authors.

    An author the byline rows lack is looked up in ``paper_text``: the byline can stand in more
    rows than those taken for it, and a letter can print its authors at the end. A name in the
    ``title`` is no author's.
    """

    if not byline.raw_texts:
        # No byline reached the selected block. Returning silently here made the
        # detector no-op in exactly the case where fabrication is most likely:
        # an author list asserted against a page that prints no byline at all.
        if not authors:
            # Nothing printed and nothing extracted: expose a validation issue as well as the
            # existing processing warning so validation-only consumers see the missing metadata.
            return (
                ValidationIssue(
                    code="VAL_AUTHOR_MISSING",
                    severity=IssueSeverity.WARNING,
                    message=(
                        "Metadata contains no authors and the selected front matter "
                        "prints no byline to check against"
                    ),
                    origin_stage="extract",
                    evidence_ids=("reason:no_front_matter_byline",),
                    count=1,
                ),
            )
        # No byline reached the selected block, so this is missing evidence rather than a
        # contradiction of the extracted author list. Report the scope limitation separately.
        if len(_authors_in_paper(authors, paper_text)) == len(authors):
            return ()
        return (
            ValidationIssue(
                code="VAL_AUTHOR_UNCHECKED",
                severity=IssueSeverity.WARNING,
                message=(
                    f"{len(authors)} extracted author(s) could not be checked: the selected "
                    "front matter carries no byline row"
                ),
                origin_stage="extract",
                evidence_ids=(
                    "reason:no_printed_byline",
                    *(f"author:{author.author_id}" for author in authors),
                ),
                count=len(authors),
            ),
        )
    expected_entries = _expected_byline_entries(byline)
    if not authors:
        if expected_entries:
            missing_count = len(expected_entries)
            evidence_ids = byline.candidate_ids
        elif byline.title_candidate_ids:
            missing_count = 1
            evidence_ids = (
                "reason:byline_present_authors_empty",
                *byline.title_candidate_ids,
            )
        elif byline.missing_inference_raw_texts:
            missing_count = 1
            evidence_ids = byline.candidate_ids
        else:
            return ()
        return (
            ValidationIssue(
                code="VAL_AUTHOR_MISSING",
                severity=IssueSeverity.WARNING,
                message="Selected front-matter byline exists but metadata contains no authors",
                origin_stage="extract",
                evidence_ids=evidence_ids,
                count=missing_count,
            ),
        )

    title_candidate_indices = frozenset(byline.title_candidate_indices)
    grounding_texts = tuple(
        (
            bounded
            if index in title_candidate_indices
            and (bounded := byline.title_bounded_raw_texts[index]) is not None
            else text
        )
        for index, text in enumerate(byline.raw_texts)
    )
    byline_tokens = tuple(_name_tokens(text) for text in grounding_texts)
    locations: list[tuple[int, int, int] | None] = []
    used_locations: set[tuple[int, int, int]] = set()
    previous: tuple[int, int, int] | None = None
    for author in authors:
        location = _locate_author(
            author,
            byline_tokens,
            grounding_texts,
            after=previous,
            used=used_locations,
            glued_keys=True,
        )
        locations.append(location)
        if location is not None:
            used_locations.add(location)
            previous = location
    ungrounded = [
        author
        for author, location in zip(authors, locations, strict=True)
        if not location and not _is_printed_by_one_name(author, grounding_texts)
    ]
    # One row prints the authors in their order. Several rows can stand in another one.
    misplaced = _printed_authors(ungrounded, *byline_tokens) if len(byline_tokens) == 1 else []
    elsewhere = _authors_in_paper(ungrounded, paper_text)
    ungrounded = [author for author in ungrounded if author in misplaced or author not in elsewhere]
    issues: list[ValidationIssue] = []
    if ungrounded:
        issues.append(
            ValidationIssue(
                code="VAL_AUTHOR_UNGROUNDED",
                severity=IssueSeverity.WARNING,
                message=(
                    "The byline does not print these authors at their place in the list: "
                    + "; ".join(
                        f"{author.given or ''} {author.family or ''}".strip()
                        for author in ungrounded
                    )
                ),
                origin_stage="extract",
                evidence_ids=(
                    *(f"author:{author.author_id}" for author in ungrounded),
                    *byline.candidate_ids,
                ),
                count=len(ungrounded),
            )
        )

    grounded_authors = [
        author for author, location in zip(authors, locations, strict=True) if location is not None
    ]
    from bibr.extract.unlisted_authors import unlisted_names

    names = unlisted_names(byline, authors, title)
    if names:
        strict_prefix = set(names.values()) == {"behind"} and not ungrounded
        if strict_prefix:
            reason = "reason:strict_prefix_or_truncation"
        elif "title" in names.values():
            reason = "reason:anchored_byline_gap"
        else:
            reason = "reason:byline_omission"
        issues.append(
            ValidationIssue(
                code="VAL_AUTHOR_MISSING",
                severity=IssueSeverity.WARNING,
                message=(
                    f"The byline prints names that the list of authors lacks: {'; '.join(names)}"
                    + ("; this may be a strict prefix or truncation" if strict_prefix else "")
                ),
                origin_stage="extract",
                evidence_ids=(
                    reason,
                    *(f"author:{author.author_id}" for author in grounded_authors),
                    *byline.candidate_ids,
                ),
                count=len(names),
            )
        )
    return tuple(issues)


# CRediT role vocabulary plus the section's own boilerplate. A contribution line
# printed role-first ("Conceptualization: D.Z.") must never be read as a byline.
_CREDIT_ROLE_TERMS = frozenset(
    {
        "acquisition",
        "administration",
        "all",
        "analysis",
        "and",
        "author",
        "authors",
        "conceptualization",
        "contributed",
        "contribution",
        "contributions",
        "curation",
        "data",
        "draft",
        "editing",
        "equally",
        "formal",
        "funding",
        "investigation",
        "methodology",
        "original",
        "project",
        "resources",
        "review",
        "software",
        "statement",
        "supervision",
        "validation",
        "visualization",
        "writing",
    }
)
_NAME_PARTICLES = frozenset(
    {
        "al",
        "bin",
        "binti",
        "da",
        "das",
        "de",
        "del",
        "della",
        "den",
        "der",
        "di",
        "dos",
        "du",
        "el",
        "ibn",
        "la",
        "le",
        "ten",
        "ter",
        "van",
        "von",
    }
)
_CREDIT_NAME_MAX_TOKENS = 5
_NAME_SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv"})


def _is_credit_name(value: str) -> bool:
    if any(character.isdigit() or character == "@" for character in value):
        return False
    tokens = value.split()
    if not 2 <= len(tokens) <= _CREDIT_NAME_MAX_TOKENS:
        return False
    folded = [token.casefold().strip(".,") for token in tokens]
    if any(token in _CREDIT_ROLE_TERMS for token in folded):
        return False
    return all(
        token[:1].isupper() or folded_token in _NAME_PARTICLES
        for token, folded_token in zip(tokens, folded, strict=True)
    )


def _split_person_name(value: str) -> tuple[str, str] | None:
    """Split a printed full name into (given, family), carrying particles and a suffix."""

    tokens = value.split()
    if len(tokens) < 2:
        return None
    # "Kim II" is a family and a given name; only a third token makes a suffix.
    suffix = (
        [tokens.pop()]
        if len(tokens) > 2 and tokens[-1].casefold().rstrip(".") in _NAME_SUFFIXES
        else []
    )
    start = len(tokens) - 1
    while start > 1 and tokens[start - 1].casefold().strip(".") in _NAME_PARTICLES:
        start -= 1
    given = " ".join(tokens[:start])
    family = " ".join(tokens[start:] + suffix)
    if not given or not family:
        return None
    return given, family


def credit_statement_authors(contents) -> list[tuple[str, str]]:
    """Names printed at the head of CRediT contribution lines, in printed order.

    A byline may fall outside page-one front matter while its names remain in a contribution statement. Each accepted line contributes the span before its first colon only when that span reads as a person name. Role-first lines and general prose are rejected by the contribution vocabulary and token-shape test.
    """

    section_ids = {
        section.section_id
        for section in getattr(contents, "sections", None) or ()
        if getattr(section, "section_type", None) == CanonicalSection.AUTHOR_CONTRIBUTIONS
    }
    if not section_ids:
        return []
    names: list[tuple[str, str]] = []
    groups: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for sentence in getattr(contents, "sentences", None) or ():
        if sentence.section_id not in section_ids or ":" not in sentence.text:
            continue
        prefix = sentence.text.split(":", 1)[0].strip()
        parts = re.split(r",\s*(?:and\s+)?|\s+and\s+", prefix)
        if len(parts) > 1 and all(_is_credit_name(part) for part in parts):
            groups.extend(name for part in parts if (name := _split_person_name(part)))
            continue
        if not _is_credit_name(prefix):
            continue
        split = _split_person_name(prefix)
        if split is None or split in seen:
            continue
        seen.add(split)
        names.append(split)
    if groups and len(names) >= 2:
        # A shared role can name several people in a different order. Only
        # accept them when the names account for a whole printed byline,
        # and retain the order of that byline. The layout row may have been
        # omitted from the paper's sentences as repeated page furniture.
        candidates = list(dict.fromkeys([*names, *groups]))
        rows = getattr(contents, "region_summaries", ()) or ()
        front = min((row.page for row in rows), default=1)
        for row in rows:
            if row.page != front or row.label != "text" or not row.content:
                continue
            line = " ".join(row.content.split())
            ordered = sorted(candidates, key=lambda pair: line.find(" ".join(pair)))
            if " ".join(" ".join(pair) for pair in ordered) == line:
                return ordered
    return names


def _split_credited_names(authors: list[PaperAuthor], contents: PaperContents) -> list[PaperAuthor]:
    """Confirm boundaries in a run of names printed without separators.

    Two unchanged names must anchor the same ordered list. Only split a
    tagger span into its own words, with a shared address and independently
    credited halves. Contacts on a merged span are re-read after the split.
    """
    if (
        len(authors) < 3
        or any(a.role or not a.given or not a.family for a in authors)
        or len({a.affiliation for a in authors}) != 1
        or not any(len(a.given.split()) + len(a.family.split()) >= 4 for a in authors)
    ):
        return []
    names = credit_statement_authors(contents)
    if len(names) <= len(authors) or len(set(names) & {(a.given, a.family) for a in authors}) < 2:
        return []
    # The line splitter renumbers its result. Leave even the original IDs
    # alone if one contribution disagrees with the printed name sequence.
    lines = "\n".join(" ".join(name) for name in names)
    split = _split_line_merged_authors([a.model_copy() for a in authors], lines)
    return split if [(a.given, a.family) for a in split] == names else []


def _normalize_affiliation_match_text(value: str) -> str:
    translated = value.translate(_AFFILIATION_MATCH_TRANSLATION)
    return re.sub(r"\s+", " ", translated).strip()


# A keyword list the layout boxed as first-page footnotes ("Key words" over
# "- Choroid plexus tumors" / "- Intraventricular", as in Elsevier's side
# column). Footnote sections never join the front-matter record, so without
# this block the title/keywords call never sees the list.
_KEYWORD_FOOTNOTE_LABEL_RE = re.compile(r"^\W*(?:key\s*-?\s*words?|index\s+terms)\b", re.IGNORECASE)
_KEYWORD_FOOTNOTE_ITEMS = 15
_KEYWORD_FOOTNOTE_ITEM_CHARS = 80
_KEYWORD_FOOTNOTE_CHARS = 600
# A first-page footnote row that is no keyword: one opening with a footnote
# marker, a numeric marker or a copyright sign ("* These authors contributed
# equally.", "1 Department of …", "© 2020 …"), a funding line, or one ending a
# sentence. A keyword may open with a digit ("5-HT receptors").
_NOT_A_KEYWORD_ROW_RE = re.compile(
    r"^(?:[*\u2020\u2021\u00a7\u00b6\u00a9]|\d+\s|(?:funded|supported)\s+by\b)|[.!?]$",
    re.IGNORECASE,
)


# Affiliation value hygiene. A reconciler copies the printed definition and the
# LLM copies what it reads, so both carry what the page prints around the
# institution: line breaks, the list's own marker, a contact line, the list's
# connectives and trailing punctuation.
#
# A contact field needs its colon or period ("Tel Aviv" is a city); a bare
# address cuts from the start of its word on.
#
# The tail patterns run on printed lines and LLM values of any length, so each
# starts only where its leftmost match can: not inside a run of what it opens
# with, and an address only at the start of its word, read up to its first
# "@". Retried from every position, a run of "," or "@." took seconds.
_AFFILIATION_CONTACT_TAIL_RE = re.compile(
    r"(?<![\s,;.])[\s,;.]*(?:"
    r"\b(?:e-?mails?(?:\s+address(?:es)?)?|tel(?:ephone)?|phone|fax|mob(?:ile)?"
    r"|correspondence(?:\s+to)?|corresponding\s+author)\s*[:.]+(?:\s|$)"
    r"|\be-?mail\s+(?=\S+@)"
    r"|(?<!\S)\S[^\s@]*@\S+\.\w"
    r").*$",
    re.IGNORECASE | re.DOTALL,
)
# BMC and Springer print a pointer to the end-of-article list after the last
# page-1 definition, and it is captured with it; PLOS prints "\u262f These authors
# contributed equally to this work." there.
_AFFILIATION_BOILERPLATE_TAIL_RE = re.compile(
    r"(?<![\s,;.])[\s,;.]*\b(?:full\s+list\s+of\s+author\s+information\s+is\s+available"
    r"|extended\s+author\s+information\s+(?:is\s+)?available"
    r"|(?<=.)(?:these|the|both)\s+authors\s+(?:also\s+)?contributed\s+equally)\b.*$",
    re.IGNORECASE | re.DOTALL,
)
# The connective a numbered list prints between two definitions ("...,
# Houston, Texas; and 2Department of ..."), at either edge of a value. This
# takes a bare one and leading ones; trailing ones go with the trailing
# punctuation below.
_AFFILIATION_EDGE_CONNECTIVE_RE = re.compile(r"^(?:and|&|und|et|y|e)$|^(?:(?:and|&)\s+)+")
# A printed marker the LLM kept at the start of a value: "1 Department",
# "2. NIHR", "1Department", "a School", "* Institute". "3M Company" survives:
# a glued digit is a marker only before a capitalised word.
_AFFILIATION_LEADING_MARKER_RE = re.compile(
    r"^(?:\d{1,2}(?:\s*[.)]\s*|\s+(?=[A-Z\u00c0-\u00de]))|\d{1,2}(?=[A-Z\u00c0-\u00de][a-z])|[a-h]\s+(?=[A-Z])"
    r"|[*\u2217\u2020\u2021\u00a7\u00b6#%]+\s*(?=[A-Z]))"
)
# Trailing punctuation, marker symbols, the "|" some publishers print between
# affiliations and connectives after a separator ("; and", ", et."), in any
# mix. A final "." after a single capital ("U.S.A.") stays. One pass takes the
# whole tail and starts only where it does, after neither a character nor a
# connective it takes; stripping punctuation and connectives in turns took a
# pass per ";e." of a long run.
_AFFILIATION_TRAILING_CHAR = r"[\s,;:|*\u2217\u2020\u2021\u00a7\u00b6#%\u2709\u262f]|(?<!\b[A-Z])\."
_AFFILIATION_TRAILING_RE = re.compile(
    rf"(?<!{_AFFILIATION_TRAILING_CHAR})(?<![\s,;][&ye])(?<![\s,;]et)(?<![\s,;](?:and|und))"
    rf"(?:{_AFFILIATION_TRAILING_CHAR}|(?<=[\s,;])(?:and|&|und|et|y|e))+$"
)
# Two letters in a row: a part without them is a bare marker ("1", "2; 3").
_AFFILIATION_ALPHA_RUN_RE = re.compile(r"[^\W\d_]{2}")


# A component of an affiliation that names an organisation must be printed in
# the paper. OCR'd text the LLM silently corrected ("Universily") passes the
# fuzzy floor; an institution from world knowledge does not.
_AFFILIATION_GROUNDING_MIN_KEY = 6
_AFFILIATION_GROUNDING_FUZZY_FLOOR = 90


# Abbreviations folded to one form on both sides before grounding, so an LLM
# that expands "Dept. of Psychology, Univ. of Toronto" is still grounded.
_AFFILIATION_ABBREVIATIONS = {
    "department": "dept",
    "departments": "dept",
    "depts": "dept",
    "university": "univ",
    "institute": "inst",
    "hospital": "hosp",
    "laboratory": "lab",
    "laboratories": "lab",
    "labs": "lab",
    "national": "natl",
    "science": "sci",
    "sciences": "sci",
    "medicine": "med",
    "medical": "med",
    "college": "coll",
    "center": "ctr",
    "centre": "ctr",
    "cent": "ctr",
    "cntr": "ctr",
    "saint": "st",
    "street": "st",
}
_AFFILIATION_ABBREVIATION_RE = re.compile(
    r"\b(?:" + "|".join(sorted(_AFFILIATION_ABBREVIATIONS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
# An ignore-case pattern also takes "İ" and "ı" for "i" and "ſ" for "s", which
# lower() keeps apart from the ASCII spelling a table is keyed by
# ("Unıversity").
_IGNORECASE_I_TRANSLATION = str.maketrans({"İ": "i", "ı": "i"})


# The fields a run with the tagger alone leaves empty: against the Crossref record
# of papers with a DOI, fewer than nine in ten of its readings of them are right.
_TAGGER_WITHHELD_FIELDS = ("issue", "publisher")
# A run with the tagger alone warns about an answer the tagger holds for more likely wrong than
# right. The bar at which it asks a language model instead (``front_tagger_min_confidence``) is
# far higher: of the names read below that bar, all but a few are right.
_DOUBTFUL_CONFIDENCE = 0.5
# What the tagger's authors are kept with where it goes first (``front_tagger_mode="first"``): a
# word of the byline without a tag, a mark that no affiliation carries. The names are there all
# the same, and bibr's own models read them no better.
_KEPT_IN_DOUBT = frozenset({"untagged_byline_word", "affiliation_mark_unresolved"})


def _ignorecase_key(word: str) -> str:
    """The lowercase ASCII key of a word an ignore-case pattern matched."""
    return word.translate(_IGNORECASE_I_TRANSLATION).casefold()


def first_page_keyword_footnote(contents) -> str:
    """The first-page footnote rows that print the keyword list, as a labelled block, or "".

    The list starts at a footnote that opens with a keyword label. A label row
    with keywords of its own ("Keywords: a; b; c") is the whole list. A bare
    label ("Key words") runs through the short keyword rows printed right
    after it, and ends at a row from elsewhere in the text, a long or
    labelled row ("Abbreviations: ..."), or one that reads as another
    footnote (a marker, a digit or "©" first, or a full sentence). Nothing
    is returned when the paper has a keywords section or no page numbers,
    or when a bare label has no keyword rows after it.
    """
    sections = {section.section_id: section for section in getattr(contents, "sections", ()) or ()}
    if any(section.section_type == CanonicalSection.KEYWORDS for section in sections.values()):
        return ""
    sentences = list(getattr(contents, "sentences", ()) or ())
    first_page = min(
        (sentence.page_number for sentence in sentences if sentence.page_number is not None),
        default=None,
    )
    if first_page is None:
        return ""
    notes = [
        (sentence.text_id, " ".join(sentence.text.split()))
        for sentence in sorted(sentences, key=lambda sentence: sentence.text_id)
        if sentence.page_number == first_page
        and getattr(sections.get(sentence.section_id), "section_type", None)
        == CanonicalSection.FOOTNOTE
    ]
    start = next(
        (i for i, (_, note) in enumerate(notes) if _KEYWORD_FOOTNOTE_LABEL_RE.match(note)), None
    )
    if start is None:
        return ""
    previous_id, label = notes[start]
    lines = [label]
    if _KEYWORD_FOOTNOTE_LABEL_RE.sub("", label).strip(" \t:;,.-\u2013\u2014") == "":
        for text_id, note in notes[start + 1 : start + 1 + _KEYWORD_FOOTNOTE_ITEMS]:
            if (
                text_id != previous_id + 1
                or not note
                or len(note) > _KEYWORD_FOOTNOTE_ITEM_CHARS
                or ":" in note
                or _NOT_A_KEYWORD_ROW_RE.search(note)
            ):
                break
            lines.append(note)
            previous_id = text_id
        if len(lines) == 1:
            return ""
    block = "\n".join(lines)[:_KEYWORD_FOOTNOTE_CHARS]
    return "[Keywords printed in a first-page footnote]\n" + block


def _grounding_key(text: str) -> str:
    """:func:`affiliation_key` after folding common abbreviations."""
    return affiliation_key(
        _AFFILIATION_ABBREVIATION_RE.sub(
            lambda match: _AFFILIATION_ABBREVIATIONS.get(
                _ignorecase_key(match.group(0)), match.group(0)
            ),
            text,
        )
    )


def _ungrounded_affiliation_components(
    part: str,
    document_key: str,
    folded_document_key: str | Callable[[], str] = "",
) -> tuple[int, list[str]]:
    """(organisation components of *part*, those the document does not print).

    Both sides are compared as :func:`affiliation_key` folds, and again with abbreviations
    folded (:func:`_grounding_key`), so line breaks, "Dept."/"Department",
    hyphenation spaces, punctuation, accents and "&"/"and" cannot cause a miss.
    Components with no organisation word, or too short to test, are not counted.
    """
    total = 0
    missing: list[str] = []
    resolved_folded: str | None = (
        folded_document_key if isinstance(folded_document_key, str) else None
    )
    for component in part.split(","):
        component = component.strip()
        if not _AFFILIATION_ORG_RE.search(component):
            continue
        key = affiliation_key(component)
        if len(key) < _AFFILIATION_GROUNDING_MIN_KEY:
            continue
        total += 1
        if key in document_key:
            continue
        if resolved_folded is None:
            resolved_folded = folded_document_key() if callable(folded_document_key) else ""
        if resolved_folded and _grounding_key(component) in resolved_folded:
            continue
        if partial_ratio(key, document_key, score_cutoff=_AFFILIATION_GROUNDING_FUZZY_FLOOR):
            continue
        missing.append(component)
    return total, missing


def _without_house_numbers(line: str, markers: list[re.Match[str]]) -> list[re.Match[str]]:
    """The markers of a list, without a number of an address: "Level 1, 8 Verdun Street".

    "1 Lake University, 2 Hill College" prints its markers after a comma as well, but those
    count up by one. The number before can be printed without being recognised ("1 Lake
    University, 2 icddr,b, 3 Hill College").
    """
    kept: list[re.Match[str]] = []
    printed: set[str] = set()  # the numbers from the last kept marker on
    end = 0
    for marker in markers:
        between = line[end : marker.start()]
        end = marker.end()
        printed.update(re.findall(r"\d+", between))
        before = str(int(marker["number"]) - 1)
        if kept and between.rstrip().endswith(",") and before not in printed:
            printed.add(marker["number"])
            continue
        kept.append(marker)
        printed = {marker["number"]}
    return kept


def _names_country(value: str) -> bool:
    """Whether an affiliation ends in a country, as a reference or a sentence seldom does."""
    return parse_affiliation(value)["country"] is not None


def _late_definition_lines(rows: Iterable[str]) -> list[str]:
    """The definitions of an end-of-article list, one per line, from its rows.

    Narrow columns break such a list up: a definition runs over two rows, or a marker is lost.
    The list counts up by one, so a row without a marker is the rest of definition n when n+1
    follows it, and definition n+1 itself when it stands alone between a complete n and n+2.
    After the last definition only a row that ends in a country belongs to it, and only behind
    a comma. A row that fits none of these is left out, and so are all but the first three
    behind a marker.
    """
    entries: list[tuple[int, str, list[str]]] = []
    for row in rows:
        text = " ".join(row.split())
        if marker := _LATE_DEFINITION_LINE_RE.match(text):
            number = int(marker["number"])
            rest = text[marker.end("number") :].lstrip()
            if entries and entries[-1][0] == number - 1 and re.match(r"[A-Z]{2,}\b", rest):
                # The count vouches for a marker glued to an acronym: "15CAS Key Laboratory".
                text = f"{number} {rest}"
            entries.append((number, text, []))
        elif entries and len(entries[-1][2]) < 3 and any(char.isalpha() for char in text):
            entries[-1][2].append(text)
    lines: list[str] = []
    for (number, line, loose), following in zip_longest(entries, entries[1:]):
        after = following[0] if following else None
        while loose and not _names_country(line):
            if after == number + 1:
                goes_on = line.endswith(",") or not _looks_like_affiliation(line)
            else:
                goes_on = line.endswith(",") and _names_country(loose[0])
            if not goes_on:
                break
            line = f"{line} {loose.pop(0)}"
        lines.append(line)
        if (
            after == number + 2
            and len(loose) == 1
            and _names_country(line)
            and _names_country(loose[0])
        ):
            lines.append(f"{number + 1} {loose[0]}")
    return lines


def _numbered_runs(rows: Iterable[str]) -> list[list[str]]:
    """Runs of rows that open with ascending markers from 1 on.

    An affiliation list under no heading of its own looks like that. One row between two
    markers may have lost its own.
    """
    runs: list[list[str]] = []
    last = 0  # the marker the current run has come to; 0 outside a run
    gap = False
    for row in rows:
        marker = _LATE_DEFINITION_LINE_RE.match(row)
        number = int(marker["number"]) if marker else None
        if number == 1:
            runs.append([])
        elif not last or (gap if number is None else number <= last):
            last = 0
            continue
        runs[-1].append(row)
        gap = number is None
        last = number or last
    return runs


def _runs_into_another_definition(value: str) -> bool:
    """True when a captured definition still holds a marker with an institution
    on both sides of it: two definitions read as one, which must not replace
    the LLM's per-author value."""
    pieces = _EMBEDDED_AFFILIATION_MARKER_RE.split(value)
    return sum(bool(_AFFILIATION_ORG_EVIDENCE_RE.search(piece)) for piece in pieces) > 1


def _ungrounded_affiliation_issue(dropped: list[tuple[int, str]]) -> ValidationIssue:
    """VAL_AFFILIATION_UNGROUNDED for affiliation text the paper does not print."""
    shown = "; ".join(dict.fromkeys(text for _, text in dropped))
    if len(shown) > 200:
        shown = shown[:199].rstrip() + "\u2026"
    return ValidationIssue(
        code="VAL_AFFILIATION_UNGROUNDED",
        severity=IssueSeverity.WARNING,
        message=(
            f"{len(dropped)} affiliation part(s) name an organisation printed nowhere in the "
            f"paper and were dropped: {shown}"
        ),
        origin_stage="extract",
        evidence_ids=tuple(dict.fromkeys(f"author:{author_id}" for author_id, _ in dropped)),
        count=len(dropped),
    )


def _clean_affiliation_value(value: str) -> str:
    """One affiliation without line breaks, its printed marker, a contact or
    end-of-article pointer tail, edge connectives and trailing punctuation."""
    text = _normalize_affiliation_match_text(value or "")
    text = _AFFILIATION_LEADING_MARKER_RE.sub("", text, count=1)
    text = _AFFILIATION_BOILERPLATE_TAIL_RE.sub("", text)
    text = _AFFILIATION_CONTACT_TAIL_RE.sub("", text)
    previous = None
    while previous != text:
        previous = text
        text = _AFFILIATION_TRAILING_RE.sub("", text)
        text = _AFFILIATION_EDGE_CONNECTIVE_RE.sub("", text).strip()
    return text


def _without_orcid_debris(text: str) -> str:
    """``text`` without what an ORCID link leaves before the address: words without a capital
    letter (".g Faculty of ...", "uy urarorc.org--- Centre ...")."""
    words = text.split()
    while words and not (
        "," in words[0] or words[0] in _NAME_PARTICLES or any(char.isupper() for char in words[0])
    ):
        del words[0]
    return " ".join(words)


def _note_institution(text: str) -> str:
    """Keep postal institutions and exclude disclosure and contribution prose."""
    value = _clean_affiliation_value(text)
    if (
        not value[:1].isupper()
        or "," not in value
        or not (_AFFILIATION_ORG_EVIDENCE_RE.search(value) or _KNOWN_ORG.search(value))
        or re.search(r"\b(?:is|are|was|were|has|have)\b", value)
        or _DISCLOSURE_RE.search(value)
        or _NON_AFFILIATION_FOOTNOTE_RE.search(value)
        or "@" in value
    ):
        return ""
    return value


def _named_affiliation_note(text: str, names: dict[str, int]) -> list[tuple[int, str]]:
    """Read 'Ada Lee, Bo Smith and Cy Ho, Example University, Town' or 'Name – ...'."""
    text = re.sub(r"^[*†‡\s]*(?:corresponding author\s*:\s*)?", "", text, flags=re.I)
    start = 0
    owners: list[int] = []
    for boundary in re.finditer(r",\s+|\s+-\s+", text):
        prefix = text[start : boundary.start()].casefold().removeprefix("and ")
        people = re.split(r"\s+(?:and|&)\s+", prefix)
        if not all(name in names for name in people):
            break
        owners.extend(names[name] for name in people)
        start = boundary.end()
    institution = _note_institution(text[start:]) if owners else ""
    return [(owner, institution) for owner in owners] if institution else []


def _initialled_affiliation_note(text: str, codes: dict[str, int]) -> list[tuple[int, str]]:
    """Each parenthesis closes a group, which may contain several institutions."""
    text = re.sub(r"^doi\s*:\s*10\.\d{4,9}/\S+\s+", "", text, flags=re.I)
    text = re.sub(r"^From (?:the )?(?=[A-Z])", "", text)
    assignments: dict[int, list[str]] = {}
    start = 0
    for group in _AFFILIATION_INITIALS_RE.finditer(text):
        initials = [s.strip().replace(".", "") for s in group["codes"].split(",")]
        institution = _note_institution(text[start : group.start()])
        if not institution or not all(code in codes for code in initials):
            return []
        for code in initials:
            assignments.setdefault(codes[code], []).append(institution)
        if group["end"] != ";":
            break
        start = group.end()
    # One list can assign several institutions to the same person. Separate
    # notes still have to agree before any of their links are accepted.
    return [(owner, "; ".join(dict.fromkeys(values))) for owner, values in assignments.items()]


def _orcid_note_owner(line: str, names: dict[str, int]) -> int | None:
    """A standalone full name followed by its ORCID in an address directory."""
    if "orcid.org/" not in line.casefold():
        return None
    match = _NOTES_ORCID_RE.search(line)
    if match and match.end() == len(line):
        name = _normalize_affiliation_match_text(line[: match.start()])
        return names.get(unicodedata.normalize("NFC", name).casefold())
    return None


def _reconcile_back_matter_affiliations(authors: list[PaperAuthor], frame: pd.DataFrame) -> None:
    """Give each author the affiliation that the back matter lists under their name.

    Where page 1 refers to that list, the one address it prints is the corresponding
    author's, but every author had been given it. An author the list does not name keeps it
    only when they are the corresponding one. Nothing changes when the list cannot be read.
    """
    if len(authors) < 2 or not {"text", "page_number", "section_name"} <= set(frame.columns):
        return
    front = _front_page(frame)
    page_1 = frame.loc[frame["page_number"] == front, "text"]
    if not any(isinstance(x, str) and _BACK_MATTER_AFFILIATIONS_RE.search(x) for x in page_1):
        return
    families = _index_authors_by_family(authors)
    full_names = [(a, {_fold(a.given + a.family), _fold(a.family + a.given)}) for a in authors]

    def printed_in_full(name: str) -> list[PaperAuthor]:
        key = _fold(name)
        return [a for a, names in full_names if key and key in names]

    def named(text: str) -> PaperAuthor | None:
        name = text.split(",")[0]  # "Ada Lee, MD"
        fits = printed_in_full(name) or _authors_named(name, families)
        return fits[0] if len(fits) == 1 else None

    found: dict[int, str] = {}
    heading = ""
    owner: PaperAuthor | None = None
    in_list = False
    for row in frame.itertuples(index=False):
        if not isinstance(row.text, str) or row.page_number == front:
            continue
        if row.section_name != heading:
            heading = row.section_name if isinstance(row.section_name, str) else ""
            # A name in the list may itself have been read as a heading.
            owner = named(_NOTES_ORCID_RE.sub("", heading))
            in_list = bool(owner or _LATE_AFFILIATION_HEADING_RE.fullmatch(heading))
        if not in_list:
            continue
        *people, rest = _NOTES_ORCID_RE.split(_normalize_affiliation_match_text(row.text))
        if not people:
            # "Ada Lee Hill College, London, UK": a name without an ORCID before its address.
            words = rest.split()
            for n in range(2, min(len(words), 7)):
                if words[n][0].isupper() and printed_in_full(" ".join(words[:n])):
                    people, rest = [" ".join(words[:n])], " ".join(words[n:])
                    break
        for person in people:
            owner = named(person)
        if institution := _note_institution(_without_orcid_debris(rest)):
            if owner:
                found.setdefault(owner.author_id, institution)
            owner = None  # the name above the next address was not read
        elif not people and (_is_credit_name(rest) or named(rest)):
            owner = named(rest)
    if not found:
        return
    shared = len({author.affiliation for author in authors}) == 1
    for author in authors:
        page_1_address = _clean_affiliation_value(author.affiliation)
        if listed := found.get(author.author_id):
            # "Professor and Director, <the address on page 1>" adds a job title only.
            title = listed.removesuffix(page_1_address)
            if title == listed or _AFFILIATION_ORG_EVIDENCE_RE.search(title):
                author.affiliation = listed
        elif shared and not author.corresponding:
            author.affiliation = ""


def _reconcile_address_list(authors: list[PaperAuthor], frame: pd.DataFrame) -> None:
    """Give each author the addresses of a list that names the people of each in brackets.

    It outranks what was read from page 1: some journals print only the address of the
    corresponding author there, which can have gone to everybody.
    """
    if not authors or "text" not in frame or "page_number" not in frame:
        return
    pages = pd.to_numeric(frame["page_number"], errors="coerce")
    rows = [
        (page, _normalize_affiliation_match_text(text))
        for page, text in zip(pages, frame["text"], strict=True)
        if isinstance(text, str) and not pd.isna(page)
    ]
    # A note outside the sections stands behind them, also behind those of the next page.
    rows.sort(key=lambda row: row[0])

    def is_institution(address: str) -> bool:
        return bool(_note_institution(address))

    listed = {
        n: [part for address in own if (part := _clean_affiliation_value(address))]
        for n, own in listed_addresses(rows, authors, is_institution).items()
    }
    nobody = not listed and not any(author.affiliation for author in authors)
    if nobody and (address := shared_address((text for _, text in rows), is_institution)):
        listed = dict.fromkeys(range(len(authors)), [_clean_affiliation_value(address)])
    shared = len({author.affiliation for author in authors}) == 1
    opened = {f"{part.casefold()} (" for own in listed.values() for part in own}
    for n, author in enumerate(authors):
        if n in listed or (listed and shared):
            own = listed.get(n, [])
            known = _normalize_affiliation_match_text(author.affiliation or "").casefold()
            # A list can be read in part: it takes nothing from an answer that says it all and
            # more, unless that has a piece of the list itself ("West University (Kell); ...").
            says_more = all(part.casefold() in known for part in own)
            if shared or not says_more or any(address in known for address in opened):
                author.affiliation = "; ".join(own)


def _reconcile_affiliation_notes(authors: list[PaperAuthor], frame: pd.DataFrame) -> None:
    """Recover an unlinked byline from author notes that identify their owners.

    An isolated correspondence address or an acronym in a funding sentence
    is insufficient. Require two different, unambiguous byline matches.
    """
    if len(authors) < 2 or any(a.affiliation for a in authors) or "text" not in frame:
        return
    front = _front_page(frame)
    index: dict[str, set[int]] = {}
    for author in authors:
        if author.given and author.family:
            name = _normalize_affiliation_match_text(f"{author.given} {author.family}")
            index.setdefault(unicodedata.normalize("NFC", name).casefold(), set()).add(
                author.author_id
            )
            for code in _author_initial_codes(author):
                index.setdefault(code, set()).add(author.author_id)
    unique = {key: next(iter(ids)) for key, ids in index.items() if len(ids) == 1}
    found: dict[int, set[str]] = {}
    pending: tuple[str, int] | None = None
    for row in frame.itertuples(index=False):
        previous, pending = pending, None
        if not isinstance(row.text, str):
            continue
        heading = getattr(row, "section_name", None)
        # Some directories print a name and ORCID above the address. The
        # first name may itself have been read as the section's heading.
        if isinstance(heading, str):
            if previous and heading == previous[0] and (value := _note_institution(row.text)):
                found.setdefault(previous[1], set()).add(value)
            if (owner := _orcid_note_owner(row.text, unique)) is not None and (
                _LATE_AFFILIATION_HEADING_RE.fullmatch(heading)
                or _orcid_note_owner(heading, unique) is not None
            ):
                pending = (heading, owner)
        labelled = AFFILIATIONS_LABEL_RE.match(row.text) or (
            isinstance(heading, str)
            and (
                _AUTHORS_HEADING_RE.fullmatch(heading)
                or _LATE_AFFILIATION_HEADING_RE.fullmatch(heading)
            )
        )
        page = getattr(row, "page_number", None)
        kind = getattr(row, "section_type", None)
        footnote = isinstance(kind, str) and kind == CanonicalSection.FOOTNOTE and not pd.isna(page)
        named = labelled or (footnote and page == front)
        # A complete initials directory can also follow the opening page or
        # appear under the more general article information heading.
        if not (
            named
            or (footnote and page == front + 1)
            or (isinstance(heading, str) and heading.strip().casefold() == "article information")
        ):
            continue
        line = _normalize_affiliation_match_text(AFFILIATIONS_LABEL_RE.sub("", row.text))
        for part in _NOTES_ORCID_RE.split(unicodedata.normalize("NFC", line)):
            part = part.strip()
            entries = _named_affiliation_note(part, unique) if named else []
            if not entries:
                entries = _initialled_affiliation_note(part, unique)
                # Without an author heading, only a list accounting for the
                # whole byline distinguishes initials from other acronyms.
                if not labelled and len({owner for owner, _ in entries}) != len(authors):
                    continue
            for owner, value in entries:
                found.setdefault(owner, set()).add(value)
    resolved = {owner: next(iter(values)) for owner, values in found.items() if len(values) == 1}
    if len(resolved) >= 2:
        for author in authors:
            if author.author_id in resolved:
                author.affiliation = resolved[author.author_id]


@dataclass
class _AuthorProposal:
    """An author list the extractor produced, with what it did to it."""

    source: str
    value: list[PaperAuthor]
    transforms: list[str]
    veto: str | None = None

    def candidate(self) -> FieldCandidate:
        return FieldCandidate(
            "author", self.source, self.value, transforms=tuple(self.transforms), veto=self.veto
        )


class CoreMetadataExtractor:
    """Extracts the paper's own metadata (not references) via the LLM."""

    def __init__(
        self,
        contents: PaperContents,
        file_hash: str = "unknown",
        llm_client=None,
        locator: RefLocator | None = None,
        email_harvester: AuthorEmailHarvester | None = None,
        settings: GlobalSettings | None = None,
        classifier_resources: ClassifierResources | None = None,
        front_matter_resolution: FrontMatterResolution | None = None,
    ):
        self.contents = contents
        self.sentences_df = contents.sentences_df
        self.file_hash = file_hash
        self.llm_client = llm_client
        self._settings = settings if settings is not None else snapshot_settings()
        self._classifier_resources = classifier_resources
        self._explicit_classifier_runtime = settings is not None or classifier_resources is not None
        self._front_matter_resolution = front_matter_resolution
        self.validation_issues: list[ValidationIssue] = []
        # Which step classified the paper, and the trained classifier's
        # prediction when the LLM relabelled its low-confidence paper type.
        self._paper_type_source = "llm"
        self._classifier_prediction: Classification | None = None
        self.locator = locator or RefLocator(contents, settings=self._settings)
        self._orcid_harvester = AuthorOrcidHarvester(contents)
        if email_harvester is not None:
            self._email_harvester = email_harvester
        elif (
            front_matter_resolution is None
            or front_matter_resolution.selection_method == "tagged_title_page"
        ):
            self._email_harvester = AuthorEmailHarvester(contents)
        else:
            selected = _selected_block_candidates(front_matter_resolution)
            allowed_text_ids = front_matter_resolution.allowed_text_ids
            selected_section_ids = {
                candidate.section_id for candidate in selected if candidate.section_id is not None
            }
            single_front_page = _single_record_front_page(front_matter_resolution)
            extra_footnote_section_ids: set[int] = set()
            if single_front_page is not None:
                footnote_section_ids = {
                    section.section_id
                    for section in contents.sections
                    if section.section_type == CanonicalSection.FOOTNOTE
                }
                for sentence in contents.sentences:
                    if sentence.section_id not in footnote_section_ids:
                        continue
                    sentence_page = getattr(sentence, "page_number", None)
                    on_front_page = sentence_page == single_front_page or any(
                        p.page_no == single_front_page
                        for p in (getattr(sentence, "provenance", None) or ())
                    )
                    if not on_front_page:
                        continue
                    sentence_text = getattr(sentence, "text", None) or ""
                    if has_correspondence_cue(sentence_text) or "@" in sentence_text:
                        extra_footnote_section_ids.add(sentence.section_id)
                for section in contents.sections:
                    if (
                        section.section_id in footnote_section_ids
                        and has_correspondence_cue(section.header or "")
                        and any(
                            s.section_id == section.section_id
                            and (
                                getattr(s, "page_number", None) == single_front_page
                                or any(
                                    p.page_no == single_front_page
                                    for p in (getattr(s, "provenance", None) or ())
                                )
                            )
                            for s in contents.sentences
                        )
                    ):
                        extra_footnote_section_ids.add(section.section_id)

            unselected = {
                text_id
                for candidate in front_matter_resolution.candidates
                for text_id in candidate.text_ids
            } - set(allowed_text_ids)
            scoped_sentences = [
                sentence
                for sentence in contents.sentences
                if sentence.text_id in allowed_text_ids
                # A contact note in a column beside the text is in any section.
                or (
                    single_front_page is not None
                    and getattr(sentence, "page_number", None) == single_front_page
                    and sentence.text_id not in unselected
                    and opens_contact_block(sentence.text or "")
                )
                or (
                    single_front_page is not None
                    and sentence.section_id in extra_footnote_section_ids
                    and (
                        getattr(sentence, "page_number", None) == single_front_page
                        or any(
                            p.page_no == single_front_page
                            for p in (getattr(sentence, "provenance", None) or ())
                        )
                    )
                )
            ]
            scoped_section_ids = selected_section_ids | extra_footnote_section_ids
            scoped_contents = PaperContents(
                sentences=scoped_sentences,
                sections=[
                    section
                    for section in contents.sections
                    if section.section_id in scoped_section_ids
                ],
                tables=[],
                links=[],
                sections_text={},
            )
            scoped_contents.sentences += _framed_contact_notes(contents, single_front_page)
            self._email_harvester = AuthorEmailHarvester(scoped_contents, document=contents)

    async def extract(self) -> PaperMetadata:
        """Extract metadata from text before the cutoff section and ORCID lines."""
        try:
            self.validation_issues.clear()
            resolution = self._front_matter_resolution
            if resolution is not None and resolution.selected_block_id is None:
                logger.warning(
                    "Front-matter selection abstained; skipping core metadata extraction."
                )
                return self._undecided(
                    PaperMetadata(doi="", title="", keywords=[], authors=[]), "abstained"
                )

            cutoff_iloc = self.locator.get_cutoff_index()
            allowed_text_ids = resolution.allowed_text_ids if resolution is not None else None
            meta_df = self.locator.collect_core_metadata_rows(
                cutoff_iloc,
                allowed_text_ids=allowed_text_ids,
            )

            if resolution is not None:
                selected_record_text = render_block_context(resolution)
                full_text = selected_record_text
            else:
                selected_record_text = self._format_meta_text(meta_df) if not meta_df.empty else ""
                full_text = selected_record_text
            # What the tagger read in a Word file is checked against the pages it
            # read: a title page in a table or a text box is in none of the rows.
            # Authors printed behind the text are checked against their own rows.
            tagged = getattr(self.contents, "front_tagger_result", None)
            raw_opening = getattr(tagged, "opening_text", "")
            raw_closing = getattr(tagged, "closing_text", "")
            opening_text = raw_opening if isinstance(raw_opening, str) else ""
            closing_text = raw_closing if isinstance(raw_closing, str) else ""
            for text in (opening_text, closing_text):
                if text and text not in full_text:
                    full_text = f"{full_text}\n{text}".strip()

            if not full_text:
                logger.warning("No metadata text available to extract.")
                return self._undecided(
                    PaperMetadata(doi="", title="", keywords=[], authors=[]), "no_front_matter_text"
                )

            table_text = author_table_context(self.contents, resolution)
            if table_text:
                full_text += "\n" + table_text

            # Dedicated selected-record grounding text: keeps opening/closing
            # text in full_text for author sanitization/recovery/XL prompts while
            # preventing foreign opening titles from self-approving the tagger.
            tagger_grounding_text = (
                "\n".join(part for part in (selected_record_text, table_text) if part)
                if resolution is not None
                else full_text
            )

            hf_lines = (
                self.contents.detected_headers + self.contents.detected_footers
                if resolution is None
                else []
            )
            if hf_lines:
                full_text += "\n\n[Page headers/footers]\n" + "\n".join(hf_lines)
            logger.info(f"Extracted {len(meta_df)} sentences for metadata.")
            logger.debug(f"Constructed input text of length {len(full_text)}")

            # Per-task context slices (LLM_PER_TASK_CONTEXT): the authors and
            # classification calls get narrower, task-specific text; title/
            # keywords keeps the full blob. Off => None => client uses full text.
            authors_text = None
            classification_text = None
            if self._settings.llm.per_task_context:
                if resolution is not None:
                    authors_text = render_author_context(
                        resolution,
                        full_text=full_text,
                    )
                    classification_text = (
                        render_block_context(
                            resolution,
                            roles={"title", "abstract"},
                        )
                        or full_text
                    )
                else:
                    authors_text = self._build_authors_text(meta_df, full_text)
                    classification_text = self._build_classification_text(meta_df)

            if table_text and authors_text is not None and table_text not in authors_text:
                authors_text += "\n" + table_text

            # Only the title/keywords call reads the full blob: the per-task
            # slices above are already cut, and the checks below keep reading
            # the front matter alone.
            keyword_footnote = first_page_keyword_footnote(self.contents)
            llm_text = f"{full_text}\n\n{keyword_footnote}" if keyword_footnote else full_text

            # Affiliations printed as a first-page footnote are not front-matter
            # candidates, so neither the author zone nor the block context
            # carries them and the model returned empty affiliations (or filled
            # them in from general knowledge). Give it them as a labelled block.
            if authors_text is not None:
                footnote_affiliations = self._front_page_footnote_affiliations(authors_text)
                if footnote_affiliations:
                    authors_text += (
                        "\n\n[Affiliation footnotes printed on the first page]\n"
                        + "\n".join(footnote_affiliations)
                    )
                correspondence_footnotes = self._front_page_correspondence_footnotes(authors_text)
                if correspondence_footnotes:
                    authors_text += (
                        "\n\n[Correspondence footnotes printed on the first page]\n"
                        + "\n".join(correspondence_footnotes)
                    )
                orcid_lines = collect_printed_orcid_lines(self.contents, already=authors_text)
                if orcid_lines:
                    authors_text += "\n\n[ORCID identifiers]\n" + "\n".join(orcid_lines)

            llm_metadata = await self._call_core_llm(
                llm_text,
                authors_text=authors_text,
                classification_text=classification_text,
                tagger_grounding_text=tagger_grounding_text,
            )
            if llm_metadata is None:
                # ``_call_core_llm`` degraded (see its broad-except branch). The
                # empty record below is the correct fail-closed value, but on its
                # own it is byte-identical to a model that read the front matter
                # and found nothing — mark the difference.
                self._record_degraded(
                    "VAL_CORE_METADATA_DEGRADED",
                    "core_metadata_call_failed",
                    "The core-metadata call did not complete; the empty record is not a refusal",
                )
                return self._undecided(
                    PaperMetadata(doi="", title="", keywords=[], authors=[]),
                    "core_metadata_failed",
                )
            recorded = getattr(llm_metadata, "_field_failures", None)
            field_failures = dict(recorded) if isinstance(recorded, dict) else {}
            title_call_failed = "title" in field_failures
            # The trained classifier reads the title and abstract; after a failed
            # title/keywords call it would classify empty input, so its fields
            # fail with that call.
            skip_classifier = bool(
                title_call_failed and self._settings.ml.paper_classifier_model_id
            )
            if skip_classifier:
                for field in ("paper_type", "oecd_domain", "oecd_subdomain"):
                    field_failures.setdefault(field, field_failures["title"])
            if title_call_failed:
                self._record_field_failures(field_failures)
            else:
                # The fan-out degraded these calls silently; say so.
                if "authors" in field_failures:
                    self._record_metadata_warning(
                        WarningCode.AUTHORS_LLM_FAILED,
                        f"{field_failures['authors']}: the author LLM call failed",
                    )
                if "paper_type" in field_failures:
                    self._record_metadata_warning(
                        WarningCode.PAPER_CLASSIFICATION_FAILED,
                        f"{field_failures['paper_type']}: the paper classification LLM call failed",
                    )
            self._record_author_salvage(
                getattr(llm_metadata, "_authors_salvaged_after", None), len(llm_metadata.authors)
            )
            repair_note = getattr(llm_metadata, "_repair_note", None)
            if isinstance(repair_note, str):
                self._record_metadata_warning(WarningCode.LLM_RESPONSE_REPAIRED, repair_note)

            # Only an empty list can be replaced by recovery or CRediT.
            # Contributions can also confirm the tagger's own printed words.
            tagger_parts: frozenset[str] = getattr(llm_metadata, "_front_tagger_parts", frozenset())
            # The tagger labels printed tokens and cannot loop: its byline is
            # not trimmed like a model's.
            cap = None if "authors" in tagger_parts else _MAX_LLM_AUTHORS
            authors = self._convert_llm_authors(
                llm_metadata.authors, cap=cap, tagged="authors" in tagger_parts
            )
            self._record_author_anomaly(llm_metadata.authors, authors, cap=cap)
            # The tagger copies the printed words. An LLM can end a surname in the wrong
            # place where a raised key follows it.
            rows = [] if "authors" in tagger_parts else self._front_rows()
            authors, transforms = self._sanitize_authors(authors, full_text, rows)
            author_context = full_text
            printed_byline = None
            if (
                "authors" in tagger_parts
                and len(authors) >= 2
                and getattr(self._settings, "FRONT_TAGGER_RULES", False)
            ):
                frame = self.sentences_df
                front = _front_page(frame)
                if linked := reconcile_letter_byline(authors, frame, front):
                    if len(authors) == len(linked) and any(
                        a.family != b.family for a, b in zip(authors, linked, strict=True)
                    ):
                        printed_byline = authors
                    authors = linked
                    transforms.append(LETTERED_BYLINE)
                    # Check the recovered byline against the page it came from.
                    # The selected context may omit the corroborating footnotes.
                    author_context += "\n" + "\n".join(
                        frame.loc[frame["page_number"] == front, "text"].dropna().astype(str)
                    )
                elif split := _split_credited_names(authors, self.contents):
                    authors = split
                    transforms.append("credited_names_split")
            veto = None
            if resolution is not None:
                kept = self._drop_fabricated_authors(
                    authors, author_context, resolution, tagged="authors" in tagger_parts
                )
                if authors and not kept:
                    veto = "fabricated: absent from the extraction context"
                elif authors and not self._drop_transliterated_authors(
                    kept, full_text, resolution, tagged="authors" in tagger_parts
                ):
                    veto = "romanised: written in a script the byline does not print"
            author_source = "front_tagger" if "authors" in tagger_parts else "llm"
            author_trail = [_AuthorProposal(author_source, authors, transforms, veto)]
            usable = authors if veto is None else []
            # Gate recovery on the sanitized author list: a nonempty raw response may contain no
            # usable names. Prefer the selected byline over repeating the same wide context.
            # A standard run has no recovery to try, so it leaves no trace of one.
            if not usable and not is_skipped(self.llm_client):
                recovered = await self._recover_empty_authors(
                    context=byline_recovery_context(resolution) or authors_text or full_text,
                )
                if recovered:
                    llm_metadata = llm_metadata.model_copy(update={"authors": recovered})
                    usable, transforms = self._sanitize_authors(
                        self._convert_llm_authors(llm_metadata.authors),
                        full_text,
                        self._front_rows(),
                    )
                    author_trail.append(_AuthorProposal("llm_recovery", usable, transforms))
                else:
                    author_trail.append(
                        _AuthorProposal(
                            "llm_recovery",
                            [],
                            [],
                            None if recovered is not None else "recovery did not complete",
                        )
                    )
            # Last resort, strictly inside the empty-author branch so it cannot
            # replace or reorder anything the extraction already found.
            if not usable:
                usable = self._harvest_credit_authors()
                author_trail.append(_AuthorProposal("credit_statement", usable, []))
            # Keep the complete frame so affiliation footnotes and repeated-name reconciliation
            # can inspect evidence on later pages.
            affiliations_before = [author.affiliation for author in usable]
            self._reconcile_numbered_affiliations(
                usable, self.sentences_df, getattr(self.contents, "detected_footers", None) or ()
            )
            self._reconcile_repeated_name_affiliations(usable, self.sentences_df)
            _reconcile_back_matter_affiliations(usable, self.sentences_df)
            _reconcile_address_list(usable, self.sentences_df)
            _reconcile_affiliation_notes(usable, self.sentences_df)
            if [author.affiliation for author in usable] != affiliations_before:
                author_trail[-1].transforms.append("affiliations_reconciled")
            affiliations_reconciled = [author.affiliation for author in usable]
            ungrounded = self._normalize_author_affiliations(
                usable,
                self.sentences_df,
                context_text="\n".join(text for text in (full_text, authors_text) if text),
            )
            if [author.affiliation for author in usable] != affiliations_reconciled:
                author_trail[-1].transforms.append("affiliations_cleaned")
            if ungrounded:
                self.validation_issues.append(_ungrounded_affiliation_issue(ungrounded))
            self._email_harvester.demote_implausible_flags(usable)

            # Title/abstract must resolve BEFORE classification: the trained
            # classifier consumes them as input. Order is behavior-neutral for
            # the LLM-validation path (which ignores title/abstract). Post-parse
            # decides the title after its fallbacks; the classifier and the
            # correction-notice guard see the extracted one.
            model_title = strip_affiliation_markers(llm_metadata.title or "")
            title, title_issue = ground_title_to_printed_text(
                model_title,
                resolution,
                tagger_grounding_text,
                printed_rows=self._printed_rows(),
            )
            title_transforms: list[str] = []
            title_evidence: list[str] = []
            if title_issue is not None:
                self.validation_issues.append(title_issue)
                if title != model_title:
                    title_transforms.append("regrounded")
                    title_evidence.extend(title_issue.evidence_ids)
            title, cover_issue = reground_title_off_archive_cover(title, resolution, self.contents)
            if cover_issue is not None:
                self.validation_issues.append(cover_issue)
                title_transforms.append("regrounded")
                title_evidence.extend(cover_issue.evidence_ids)
            title, parallel_issue = drop_parallel_title(title, full_text)
            if parallel_issue is not None:
                self.validation_issues.append(parallel_issue)
                title_transforms.append("parallel_version_dropped")
                title_evidence.extend(parallel_issue.evidence_ids)
            title, subtitle_issue = fold_printed_subtitle(title, resolution, authors=usable)
            if subtitle_issue is not None:
                self.validation_issues.append(subtitle_issue)
                title_transforms.append("subtitle_folded")
                title_evidence.extend(subtitle_issue.evidence_ids)
            title, mark_issue = drop_title_note_marker(title, resolution, self.contents)
            if mark_issue is not None:
                self.validation_issues.append(mark_issue)
                title_transforms.append("note_marker_dropped")
                title_evidence.extend(mark_issue.evidence_ids)
            abstract = (llm_metadata.abstract or "").strip()
            if abstract and "title_keywords" not in tagger_parts:
                if resolution is not None and resolution.selected_block_id is not None:
                    abstract_label_rows = [
                        row.text
                        for row in self.contents.sentences
                        if row.text and row.text_id in resolution.allowed_text_ids
                    ]
                    if not abstract_label_rows:
                        abstract_label_rows = [
                            cand.raw_text
                            for cand in _selected_block_candidates(resolution)
                            if cand.raw_text
                        ]
                else:
                    abstract_label_rows = [row.text for row in self.contents.sentences if row.text]
                abstract = without_copied_label(abstract, abstract_label_rows)
            keywords = llm_metadata.keywords
            classification_context = classification_text or full_text

            classifications: list[FieldCandidate] = []
            if not skip_classifier:
                (
                    paper_type,
                    oecd_l1,
                    oecd_l2,
                    paper_type_confidence,
                    oecd_confidence,
                ) = await self._classify_paper(
                    title,
                    abstract,
                    llm_metadata,
                    classification_context,
                    front_matter_resolution=resolution,
                )
                classifications.append(
                    FieldCandidate(
                        "paper_type",
                        self._paper_type_source,
                        Classification(
                            paper_type, paper_type_confidence, oecd_l1, oecd_l2, oecd_confidence
                        ),
                    )
                )
                if self._paper_type_source == "llm_label" and self._classifier_prediction:
                    classifications.append(
                        FieldCandidate(
                            "paper_type",
                            "classifier",
                            self._classifier_prediction,
                            veto="paper type below the confidence threshold; relabelled",
                        )
                    )

            is_notice, notice_type = self._apply_correction_notice_guard(title)
            notice = notice_type if is_notice else None
            notice_veto = f"correction notice ({notice_type})" if is_notice else None
            if is_notice:
                logger.info(
                    "Correction-notice guard fired (kind=%s); "
                    "suppressing fabricated authors/abstract/keywords/oecd",
                    notice_type,
                )

            # Refinements see only owned front matter. Supplemental tables and
            # unowned headers can contain another publication's dates/names.
            precision_context = render_block_context(resolution) if resolution is not None else ""
            published = refine_publication_date(llm_metadata.published, precision_context)
            if published != llm_metadata.published:
                self.contents.processing_warnings.append(
                    ProcessingWarning(
                        WarningCode.PUBLICATION_DATE_COMPLETED,
                        f"publication date {llm_metadata.published} completed to {published}, "
                        "as the title page prints it",
                    )
                )

            author_decision = decide_authors(
                [proposal.candidate() for proposal in author_trail], notice=notice
            )
            final_authors = author_decision.value
            if not final_authors and not is_notice:
                from bibr.extract.deferred_authors import extract_deferred_authors

                deferred = extract_deferred_authors(self.contents)
                if deferred:
                    author_trail.append(
                        _AuthorProposal(
                            "deferred_authors",
                            deferred,
                            ["deferred_authors_recovered"],
                            None,
                        )
                    )
                    author_decision = decide_authors(
                        [proposal.candidate() for proposal in author_trail], notice=notice
                    )
                    final_authors = author_decision.value
            contacts_before = [(author.email, author.corresponding) for author in final_authors]
            self._email_harvester.harvest(final_authors)
            orcids_before = [author.orcid for author in final_authors]
            if printed_byline and final_authors is authors:
                # The PDF link geometry still carries the surname's letter.
                # These lists were verified one-to-one before removing it.
                self._orcid_harvester.harvest(printed_byline)
                for raw, clean in zip(printed_byline, final_authors, strict=True):
                    clean.orcid = raw.orcid
            self._orcid_harvester.harvest(final_authors)
            partition_issues = repair_author_partitions(final_authors, precision_context)
            self.validation_issues.extend(partition_issues)
            author_decision = with_transforms(
                author_decision,
                *(
                    ["emails_harvested"]
                    if [(author.email, author.corresponding) for author in final_authors]
                    != contacts_before
                    else []
                ),
                *(
                    ["orcids_harvested"]
                    if [author.orcid for author in final_authors] != orcids_before
                    else []
                ),
                *(["partitions_repaired"] if partition_issues else []),
            )

            if resolution is not None and not is_notice:
                selected_cands = _selected_block_candidates(resolution)
                has_unselected_front_matter = len(resolution.blocks) > 1 or len(
                    selected_cands
                ) < len(resolution.candidates)
                grounding_parts: list[str] = [
                    precision_context,
                    table_text,
                    *self._printed_rows().values(),
                ]
                # DOCX title pages in tables/text boxes carry justified opening_text
                # only when no competing front-matter record exists.
                if opening_text and not has_unselected_front_matter:
                    grounding_parts.append(opening_text)
                # Closing bylines read behind the text by front_tagger are justified
                # only for a single-record tagger byline.
                if (
                    closing_text
                    and not has_unselected_front_matter
                    and author_decision.source == "front_tagger"
                ):
                    grounding_parts.append(closing_text)
                grounding_context = "\n".join(part for part in grounding_parts if part)
                self.validation_issues.extend(
                    assess_author_grounding(
                        final_authors,
                        build_byline_group(resolution),
                        grounding_context,
                        title,
                    )
                )

            creators = getattr(self.contents, "pdf_creator_names", ())
            if (
                isinstance(creators, tuple)
                and creators
                and "authors" in tagger_parts
                and not is_notice
            ):
                people = [
                    author
                    for author in final_authors
                    if ORGANIZATION_ROLE not in (author.role or [])
                    and (author.given or not _CONSORTIUM_NAME_RE.search(author.family or ""))
                ]
                if refine_creator_given_names(people, creators):
                    author_decision = with_transforms(author_decision, "pdf_creator_given_names")

            # Observability: a 0-author result on a non-notice paper is a likely
            # silent author-drop (the byline is normally in the input and the LLM
            # client already re-rolled once, and the grounded free-JSON recovery
            # found nothing either). Surface it so eval/monitoring can see it
            # instead of shipping an empty author list quietly. A notice
            # legitimately has no authors — the guard handles that, don't warn.
            if not final_authors and not is_notice:
                self._record_metadata_warning(
                    WarningCode.AUTHORS_EMPTY, f"0 authors extracted (title={title[:60]!r})"
                )

            # The record carries the title, abstract and keywords as proposals
            # for post-parse to decide; the fields only this extractor produces
            # are decided here.
            metadata = PaperMetadata(
                doi="",
                title=title,
                abstract="" if is_notice else abstract,
                keywords=[] if is_notice else keywords,
                volume=llm_metadata.volume,
                issue=llm_metadata.issue,
                first_page=llm_metadata.first_page,
                last_page=llm_metadata.last_page,
                issn=llm_metadata.issn,
                license=llm_metadata.license,
            )
            metadata._abstract_explicitly_absent = llm_metadata._abstract_explicitly_absent
            ledger = metadata._field_decisions
            # The title/keywords call's fields, or the tagger's answer in its place.
            source = "front_tagger" if "title_keywords" in tagger_parts else "llm"
            title_source = "front_tagger" if "title" in tagger_parts else source
            ledger.propose(
                FieldCandidate(
                    "title",
                    title_source if title == model_title else "title_grounding",
                    title,
                    evidence_ids=tuple(title_evidence),
                    transforms=tuple(title_transforms),
                )
            )
            ledger.propose(FieldCandidate("abstract", source, abstract, veto=notice_veto))
            ledger.propose(FieldCandidate("keywords", source, keywords, veto=notice_veto))
            for decision in (
                author_decision,
                decide_value(
                    "published",
                    FieldCandidate(
                        "published",
                        source,
                        published,
                        transforms=(
                            ("precision_refined",) if published != llm_metadata.published else ()
                        ),
                    ),
                ),
                decide_value("journal", FieldCandidate("journal", source, llm_metadata.journal)),
                decide_value(
                    "publisher", FieldCandidate("publisher", source, llm_metadata.publisher)
                ),
                decide_classification(classifications, notice=notice),
            ):
                apply_decision(metadata, decision)
            return metadata

        except ValueError as e:
            logger.error(f"Metadata extraction failed: {e}")
            raise

    @staticmethod
    def _undecided(metadata: PaperMetadata, rule: str) -> PaperMetadata:
        """Record that the fields only this extractor produces got no candidate."""

        for decision in (
            FieldDecision("author", [], None, rule),
            FieldDecision("published", None, None, rule),
            FieldDecision("journal", None, None, rule),
            FieldDecision("publisher", None, None, rule),
            FieldDecision("paper_type", Classification(), None, rule),
        ):
            apply_decision(metadata, decision)
        return metadata

    def _record_metadata_warning(self, code: WarningCode, message: str) -> None:
        """Log and persist a metadata-extraction warning onto
        ``PaperContents.processing_warnings`` so it reaches the export instead
        of failing silently."""
        level = logging.INFO if code in _REMARKS else logging.WARNING
        logger.log(level, "%s (%s)", message, code)
        if not hasattr(self.contents, "processing_warnings"):
            self.contents.processing_warnings = []
        self.contents.processing_warnings.append(ProcessingWarning(code, message))

    def _harvest_credit_authors(self) -> list[PaperAuthor]:
        """Build an author list from the CRediT contribution statement.

        Only ever called with an already-empty author list, so it cannot delete
        or reorder an extracted author. Every name is printed in the document,
        so the result is grounded by construction.
        """

        names = credit_statement_authors(self.contents)[:_MAX_LLM_AUTHORS]
        if not names:
            return []
        self.validation_issues.append(
            ValidationIssue(
                code="VAL_AUTHOR_CREDIT_RECOVERED",
                severity=IssueSeverity.WARNING,
                message=(
                    f"Recovered {len(names)} author(s) from the CRediT contribution "
                    "statement; no byline reached the extraction context"
                ),
                origin_stage="extract",
                evidence_ids=("reason:credit_statement_fallback",),
                count=len(names),
            )
        )
        return [
            PaperAuthor(
                author_id=index,
                given=given,
                family=family,
                affiliation="",
            )
            for index, (given, family) in enumerate(names, start=1)
        ]

    def _drop_fabricated_authors(
        self,
        authors: list[PaperAuthor],
        context: str,
        resolution: FrontMatterResolution,
        *,
        tagged: bool = False,
    ) -> list[PaperAuthor]:
        """Delete an author list that was invented rather than read off the page.

        All three conditions are required: a failed text match alone does not prove fabrication. Single-token names in non-Latin scripts and names joined to affiliation letters can be correct despite failing a given/family comparison. Deleting on that signal alone would discard valid metadata.

        What separates the real case is that **no byline record reached the
        selected block at all** — bibr found nothing byline-shaped to read names
        off, and the model still returned four. The two false positives both
        carry byline candidates (and already report ``VAL_AUTHOR_UNGROUNDED``
        against them), so this gate excludes both and fires on exactly the one
        paper that shipped the prompt's illustrative names.

        Also skipped unless every author is comparable: a family-only,
        non-organization author yields no token variant and is permanently
        "ungrounded", which must not be read as fabrication. Dropping only
        clears the field — the empty-author recovery downstream still gets its
        grounded attempt, and the CRediT harvest after it.
        """

        if not authors or not all(_author_token_variants(author) for author in authors):
            return authors
        if build_byline_group(resolution).raw_texts:
            # A byline was printed: a name that fails to match it is a grounding
            # failure (script, OCR, glued marker), not evidence of invention.
            return authors
        grounded, _ = grounded_authors_in_context(authors, context)
        if grounded:
            return authors
        # The same rows without the raised keys that are glued to the names.
        names = "\n".join(row.names for row in self._front_rows(context))
        grounded, _ = grounded_authors_in_context(authors, names)
        if grounded:
            return authors
        # Letter markers fused to surnames can defeat every token match.
        # Keep the tagger's links when the whole ordered byline is independently
        # printed again in the contribution statement.
        if (
            tagged
            and len(authors) >= 2
            and credit_statement_authors(self.contents) == [(a.given, a.family) for a in authors]
        ):
            return authors
        # The tagger copies printed words: names it split from their glued keys
        # are in the context, key and all. A contribution statement that names
        # other people outranks that reading.
        if (
            tagged
            and not credit_statement_authors(self.contents)
            and tagged_authors_printed_with_keys(authors, context)
        ):
            return authors
        self.validation_issues.append(
            ValidationIssue(
                code="VAL_AUTHOR_FABRICATED",
                severity=IssueSeverity.WARNING,
                message=(
                    f"Discarded {len(authors)} extracted author(s): none appear in the "
                    "front-matter text the extraction was given"
                ),
                origin_stage="extract",
                evidence_ids=(
                    "reason:authors_absent_from_context",
                    *(f"author:{author.author_id}" for author in authors),
                ),
                count=len(authors),
            )
        )
        # None of the extracted names appears in the supplied text.
        self._record_metadata_warning(
            WarningCode.AUTHORS_FABRICATED,
            f"discarded {len(authors)} author(s) absent from the extraction context",
        )
        return []

    def _front_page_text(self) -> str:
        """The text of the paper's front page, whichever block was selected."""

        frame = self.sentences_df
        if frame.empty or not {"text", "page_number"}.issubset(frame.columns):
            return ""
        rows = frame.loc[frame["page_number"] == _front_page(frame), "text"]
        return "\n".join(rows.dropna().astype(str))

    def _drop_transliterated_authors(
        self,
        authors: list[PaperAuthor],
        context: str,
        resolution: FrontMatterResolution,
        *,
        tagged: bool = False,
    ) -> list[PaperAuthor]:
        """Delete an author list the model romanised instead of copying.

        A byline printed in Cyrillic came back as "N. O. Petrova". The
        fabrication guard stands aside once a byline is printed, because a name
        that fails to match it is usually a script, OCR or marker difference.
        This case has positive evidence instead: each name is written in a
        script the byline hardly uses, and none of them is printed in the
        extraction context, where a paper that prints both forms carries the
        romanised one. All-or-nothing, like the fabrication guard; the
        empty-author recovery then retries against the byline alone.
        """

        if not authors:
            return authors
        byline = build_byline_group(resolution)
        printed = _letter_scripts(_ADDRESS_FRAGMENT_RE.sub(" ", " ".join(byline.raw_texts)))
        total = sum(printed.values())
        if not total:
            return authors
        for author in authors:
            scripts = _letter_scripts(f"{author.given} {author.family}")
            if len(scripts) != 1:
                return authors
            (script,) = scripts
            if printed.get(script, 0) / total >= _BYLINE_SCRIPT_MIN_SHARE:
                return authors
        grounded, _ = grounded_authors_in_context(authors, context)
        if grounded:
            return authors
        # The tagger copies the words it labels. Names it read on the front
        # page are printed there in that script: no one romanised them, and the
        # selected block is the record presented again in another language.
        if tagged:
            on_page, missing = grounded_authors_in_context(authors, self._front_page_text())
            if on_page and not missing:
                return authors
        self.validation_issues.append(
            ValidationIssue(
                code="VAL_AUTHOR_FABRICATED",
                severity=IssueSeverity.WARNING,
                message=(
                    f"Discarded {len(authors)} extracted author(s): written in a script the "
                    "selected byline does not print them in"
                ),
                origin_stage="extract",
                evidence_ids=(
                    "reason:authors_script_mismatch",
                    *(f"author:{author.author_id}" for author in authors),
                    *byline.candidate_ids,
                ),
                count=len(authors),
            )
        )
        self._record_metadata_warning(
            WarningCode.AUTHORS_FABRICATED,
            f"discarded {len(authors)} author(s) romanised from the printed byline",
        )
        return []

    def _drop_translator_credits(
        self,
        authors: list[PaperAuthor],
        context: str,
    ) -> list[PaperAuthor]:
        """Remove people the front matter credits only as the translator.

        A "Traducido del inglés por …" line under the byline made the
        translator a second author.
        """

        context_tokens = _name_tokens(context)
        kept: list[PaperAuthor] = []
        dropped: list[PaperAuthor] = []
        for author in authors:
            (dropped if _is_translator_credit(author, context_tokens) else kept).append(author)
        if not dropped:
            return authors
        self.validation_issues.append(
            ValidationIssue(
                code="VAL_AUTHOR_TRANSLATOR_DROPPED",
                severity=IssueSeverity.WARNING,
                message=(
                    f"Discarded {len(dropped)} extracted author(s) printed only as the translator"
                ),
                origin_stage="extract",
                evidence_ids=(
                    "reason:translator_credit",
                    *(f"author:{author.author_id}" for author in dropped),
                ),
                count=len(dropped),
            )
        )
        for author_id, author in enumerate(kept, start=1):
            author.author_id = author_id
        return kept

    def _repair_glued_names(self, authors: list[PaperAuthor]) -> None:
        """Split a family name glued to the word printed before it.

        PDFs often position the next word instead of printing a space glyph,
        and the text layer then reads "Kerem B.Yalcin1, Selin DenizAksoy1".
        The model copies that verbatim, so the given name loses its initial or
        middle name to the family name. Glued initials move back to the given
        name unconditionally: an initial is never part of a surname. A
        lower-to-upper join splits only when the paper prints the spaced form
        somewhere, such as a contribution statement; otherwise the join may be
        the printed spelling, as in "DeLaCruz".
        """

        printed: str | None = None
        for author in authors:
            if not author.family or "organization" in (author.role or []):
                continue
            repaired = _unglue_leading_initials(author.given, author.family)
            if repaired is None and _LETTER_RUN_RE.fullmatch(author.family):
                words = _case_join_words(author.family)
                if len(words) > 1:
                    if printed is None:
                        printed = " ".join(self.sentences_df["text"].dropna().astype(str))
                    spaced = r"\s+".join(re.escape(word) for word in words)
                    if re.search(rf"(?<![^\W\d_]){spaced}(?![^\W\d_])", printed):
                        repaired = (f"{author.given} {' '.join(words[:-1])}".strip(), words[-1])
            if repaired is None:
                continue
            author.given, author.family = repaired
            self.validation_issues.append(
                ValidationIssue(
                    code="VAL_AUTHOR_PARTITION_REPAIRED",
                    severity=IssueSeverity.WARNING,
                    message="Split a family name glued to the given name printed before it",
                    origin_stage="extract",
                    evidence_ids=(f"author:{author.author_id}", "reason:glued_family_name"),
                )
            )

    def _front_rows(self, context: str | None = None) -> list[PrintedRow]:
        """The first rows of the paper, or those of them whose text is in *context*."""

        return printed_rows(
            sentence
            for sentence in self.contents.sentences
            if context is None or (sentence.text and sentence.text in context)
        )

    def _sanitize_authors(
        self, authors: list[PaperAuthor], context: str, rows: Sequence[PrintedRow] = ()
    ) -> tuple[list[PaperAuthor], list[str]]:
        """Drop translator credits and split glued names; say which repairs applied.

        With *rows*, the surnames also end where the paper prints their end.
        """

        kept = self._drop_translator_credits(authors, context)
        dropped_translators = len(kept) != len(authors)
        before_groups = [(author.given, author.family) for author in kept]
        kept = _rewrite_consortium_authors(kept, context)
        before_split = len(kept)
        kept = _rejoin_wrapped_group_names(_split_line_merged_authors(kept, context), context)
        repairs = len(self.validation_issues)
        self._repair_glued_names(kept)
        transforms = []
        if dropped_translators:
            transforms.append("translator_credits_dropped")
        if len(kept) != before_split:
            transforms.append("line_merged_authors_split")
        if [(author.given, author.family) for author in kept] != before_groups:
            transforms.append("group_authors_rewritten")
        if len(self.validation_issues) != repairs:
            transforms.append("glued_names_split")
        if restored := restore_printed_surnames(kept, rows):
            transforms.append("printed_surnames_restored")
            self.validation_issues.append(
                ValidationIssue(
                    code="VAL_AUTHOR_PARTITION_REPAIRED",
                    severity=IssueSeverity.WARNING,
                    message="Ended a family name where the paper prints its end",
                    origin_stage="extract",
                    evidence_ids=(
                        *(f"author:{author.author_id}" for author in restored),
                        "reason:raised_key_behind_family_name",
                    ),
                    count=len(restored),
                )
            )
        return kept, transforms

    def _record_author_anomaly(
        self, llm_authors, cleaned: list[PaperAuthor], *, cap: int | None = _MAX_LLM_AUTHORS
    ) -> None:
        """Record ONE ``AUTHORS_ANOMALY`` warning when the author sanitizer had
        to intervene beyond trivially — a runaway repetition loop (incoming over
        the cap, e.g. NuExtract3-FP8 emitting the same fragment to the token
        cap) or a non-trivial number of dropped/collapsed entries (blanks,
        affiliation fragments mislabeled as organization authors, duplicates).
        See :meth:`_convert_llm_authors`."""
        incoming = len(llm_authors)
        kept = len(cleaned)
        if cap is not None and incoming > cap:
            self._record_metadata_warning(
                WarningCode.AUTHORS_ANOMALY,
                f"{incoming} LLM authors exceeds cap {cap}; kept leading {kept}",
            )
        elif incoming and not kept:
            # Total wipeout is always worth a warning even below the drop
            # threshold: a single dropped entry used to ship zero authors in
            # complete silence. Name the clause that fired — production exports
            # carry no other trace of the raw model output.
            blank = sum(
                1
                for a in llm_authors
                if not (a.given or "").strip() and not (a.family or "").strip()
            )
            organization = sum(
                1
                for a in llm_authors
                if list(getattr(a, "role", None) or []) == ["organization"]
                and not (a.given or "").strip()
            )
            email = sum(1 for a in llm_authors if "@" in (a.given or "") or "@" in (a.family or ""))
            self._record_metadata_warning(
                WarningCode.AUTHORS_ANOMALY,
                f"sanitizer dropped all {incoming} LLM author entries "
                f"(blank_name={blank}, organization_fragment={organization}, email={email})",
            )
        elif incoming - kept >= _AUTHOR_ANOMALY_MIN_DROP:
            self._record_metadata_warning(
                WarningCode.AUTHORS_ANOMALY,
                f"dropped {incoming - kept} of {incoming} LLM author entries "
                "(blank/organization-fragment/duplicate)",
            )

    @staticmethod
    def _format_meta_text(meta_df) -> str:
        """Concatenate metadata sentences with section-name headers."""
        selected_sections = meta_df["section_name"].values
        selected_text = meta_df["text"].values
        parts: list[str] = []
        current_section = None
        for section, text in zip(selected_sections, selected_text, strict=True):
            if pd.notna(section) and section != current_section:
                parts.append(f"\n\n{section}")
                current_section = section
            parts.append(str(text))
        return "\n".join(parts)

    async def _recover_empty_authors(self, *, context: str) -> list[PaperAuthor] | None:
        """One extractor-owned free-JSON recovery for schema-valid empty authors.

        Returns the grounded recovered authors, or ``None`` when recovery
        degraded (upstream failure or invalid structured output — both optional
        branches). Any other typed processing failure propagates.
        """
        if not self.llm_client.json_mode_reroll_is_distinct():
            # The free-JSON client is only actually free-JSON for the openai
            # provider; elsewhere this would re-send an identical request at
            # temperature 0 and get the identical empty result back, for the
            # price of a second call on every affected paper.
            logger.debug("Skipping empty-author recovery: provider has no distinct JSON mode")
            self._record_recovery_degraded("json_mode_unavailable")
            return None

        try:
            recovered = await self.llm_client.extract_authors(
                context,
                file_hash=self.file_hash,
                json_mode=True,
            )
        except UpstreamServiceError as exc:
            logger.warning("Empty-author recovery failed (hash=%s): %s", self.file_hash, exc)
            self._record_recovery_degraded("upstream_failure")
            return None
        except ProcessingError as exc:
            if exc.error_code != ErrorCode.LLM_INVALID_OUTPUT.value:
                raise
            logger.warning(
                "Empty-author recovery returned invalid output (hash=%s)", self.file_hash
            )
            self._record_recovery_degraded("invalid_output")
            return None
        self._record_author_salvage(
            getattr(recovered, "_salvaged_after", None), len(recovered.authors)
        )
        grounded, rejected = grounded_authors_in_context(recovered.authors, context)
        if rejected:
            self.validation_issues.append(
                ValidationIssue(
                    code="VAL_AUTHOR_RECOVERY_UNGROUNDED",
                    severity=IssueSeverity.WARNING,
                    message="Discarded ungrounded authors from empty-author recovery",
                    origin_stage="extract",
                    evidence_ids=("reason:authors_empty_recovery",),
                    count=len(rejected),
                )
            )
        return grounded

    def _record_recovery_degraded(self, reason: str) -> None:
        """Mark an empty-author recovery that never got a usable answer."""

        self._record_degraded(
            "VAL_AUTHOR_RECOVERY_DEGRADED",
            reason,
            "Empty-author recovery did not complete; the empty author list is not a refusal",
        )

    def _record_author_salvage(self, salvaged_after: object, count: int) -> None:
        """Say that an author list is the salvaged head of a failed response."""

        if not isinstance(salvaged_after, str) or not count:
            return
        self._record_metadata_warning(
            WarningCode.AUTHORS_TRUNCATED
            if salvaged_after == ErrorCode.LLM_TRUNCATED.value
            else WarningCode.AUTHORS_PARTIAL,
            f"{salvaged_after}: kept the {count} leading author(s) of an unfinished response",
        )

    def _record_field_failures(self, field_failures: dict[str, str]) -> None:
        """Mark metadata fields whose LLM call failed while the rest was kept.

        Raised for a failed title/keywords call (or the merged core call), which
        used to fail the whole paper. Blocking like ``VAL_REFERENCES_INCOMPLETE``:
        the record is written but not promotable, so a checkpointed run routes it
        to quarantine and keeps it retryable.
        """

        codes = sorted(set(field_failures.values()))
        self.validation_issues.append(
            ValidationIssue(
                code="VAL_METADATA_FIELD_FAILED",
                severity=IssueSeverity.ERROR,
                message=(
                    f"A metadata LLM call failed ({', '.join(codes)}); its fields are empty "
                    "and the independently extracted metadata and references were kept"
                ),
                origin_stage="extract",
                evidence_ids=tuple(f"reason:{code}" for code in codes)
                + tuple(
                    f"field:{_EXPORT_FIELD_NAMES.get(name, name)}"
                    for name in sorted(field_failures)
                ),
                blocking=True,
            )
        )

    def _record_degraded(self, code: str, reason: str, message: str) -> None:
        """Mark an extraction path that returned empty because a call failed.

        An extraction failure and a valid empty result can otherwise produce identical exports. Record degradation so consumers can distinguish a completed search with no byline from a provider call that never completed.
        """

        self.validation_issues.append(
            ValidationIssue(
                code=code,
                severity=IssueSeverity.WARNING,
                message=f"{message} ({reason})",
                origin_stage="extract",
                evidence_ids=(f"reason:{reason}",),
            )
        )

    def _accepted_front_tagger(self, block_text: str):
        """The parts of the front-matter tagger's answer that may replace LLM calls.

        The tagger must be on (``ML_FRONT_TAGGER_MODE`` ``first`` or ``primary``)
        and its title printed in the front-matter record the resolver selected,
        so the tagger and the LLM context read the same article on a
        multi-article page. Each part (title/keywords, authors) must then be
        complete on its own; a part that is not goes to its LLM call, so a
        paper whose affiliations are printed past page 2 still saves the
        title/keywords call. So do the authors when the byline prints a name
        the tagger left out. ``primary`` also gives up a part the tagger is not
        confident of, ``first`` only one it holds for more likely wrong than right.
        ``first`` also keeps the title where only the abstract is in doubt: one
        call returns both, and the model's title is no better there.
        """
        ml = self._settings.ml
        result = getattr(self.contents, "front_tagger_result", None)
        mode = getattr(ml, "front_tagger_mode", "off")
        if result is None or mode not in ("first", "primary"):
            return None
        threshold = float(getattr(ml, "front_tagger_min_confidence", 0.9))
        kept_in_doubt: frozenset[str] = frozenset()
        if mode == "first":
            threshold, kept_in_doubt = _DOUBTFUL_CONFIDENCE, _KEPT_IN_DOUBT
        title = (result.title_keywords.title if result.title_keywords else None) or ""
        if not title or _normalize_for_grounding(title) not in _normalize_for_grounding(block_text):
            reasons = result.title_reasons(threshold) or ["title_outside_selected_record"]
            logger.info(
                "Front-matter tagger not used (hash=%s): %s", self.file_hash, ", ".join(reasons)
            )
            return None
        title_reasons = result.title_reasons(threshold)
        keeps_title = mode == "first" and result.doubts_only_the_abstract(threshold)
        byline_reasons = [r for r in result.byline_reasons(threshold) if r not in kept_in_doubt]
        is_sure = result.byline is not None and not byline_reasons
        if is_sure and self._leaves_out_a_name(result.byline, title):
            byline_reasons = ["name_left_out"]
        if title_reasons and byline_reasons and not keeps_title:
            logger.info(
                "Front-matter tagger not used (hash=%s): %s",
                self.file_hash,
                ", ".join(title_reasons + byline_reasons),
            )
            return None
        logger.info(
            "Front-matter tagger answer used for %s (hash=%s)%s",
            " and ".join(
                part
                for part, is_used in (
                    ("title/keywords", not title_reasons),
                    ("title", keeps_title),
                    ("authors", not byline_reasons),
                )
                if is_used
            ),
            self.file_hash,
            f"; LLM asked for the rest: {', '.join(title_reasons + byline_reasons)}"
            if title_reasons or byline_reasons
            else "",
        )
        return replace(
            result,
            title_keywords=None if title_reasons else result.title_keywords,
            byline=None if byline_reasons else result.byline,
            sure_title=title if keeps_title else None,
        )

    def _leaves_out_a_name(self, byline: AuthorsLLM, title: str) -> bool:
        """Whether the selected byline prints a name that the tagger's authors lack."""
        if (resolution := self._front_matter_resolution) is None:
            return False
        from bibr.extract.unlisted_authors import unlisted_names

        authors = self._convert_llm_authors(byline.authors, tagged=True)
        return bool(unlisted_names(build_byline_group(resolution), authors, title))

    def _tagged_core_metadata(self) -> CoreMetadataLLM:
        """The front-matter tagger's answer as the core-metadata record.

        What ``ML_FRONT_TAGGER_MODE=only`` (standard mode) puts in place of the LLM
        calls. The tagger's whole answer is taken whatever its confidence, and
        the problems it reports become one ``FRONT_TAGGER_FLAGGED`` warning
        rather than a reason to ask a model, so the author sanitising, the
        fabrication vetoes and the field decisions run on it as they do on an
        LLM answer. The "title printed in the selected record" check of
        ``primary`` mode is not applied: with no LLM to defer to, the tagger's
        reading is the best there is. Its issue and publisher are left out
        (``_TAGGER_WITHHELD_FIELDS``).

        With no answer the record is empty, and the warning says why: the tagger
        did not answer (a PDF or a Word file: its model did not load, or it
        failed on this paper), or the input has no page layout for it to read.
        """
        parts = frozenset({"title_keywords", "authors"})
        result = getattr(self.contents, "front_tagger_result", None)
        if result is None:
            if getattr(self.contents, "region_summaries", None) or getattr(
                self.contents, "front_tagger_asked", False
            ):
                logger.warning(
                    "Front-matter tagger gave no answer (hash=%s); the front matter is empty",
                    self.file_hash,
                )
                self._record_metadata_warning(
                    WarningCode.FRONT_TAGGER_UNAVAILABLE,
                    "the front-matter tagger did not answer (its model could not be loaded, or "
                    "it failed on this paper); the title, authors and abstract were not read",
                )
            else:
                logger.info(
                    "No page layout for the front-matter tagger (hash=%s); front matter not read",
                    self.file_hash,
                )
                self._record_metadata_warning(
                    WarningCode.FRONT_MATTER_NOT_READ,
                    "the input has no page layout for the front-matter tagger to read; the "
                    "title and abstract come from the document's headings and sections where "
                    "it has them, and the authors were not read",
                )
            return CoreMetadataLLM.from_calls(
                TitleKeywordsLLM(),
                AuthorsLLM(authors=[]),
                PaperClassificationLLM(),
                front_tagger_parts=parts,
            )
        # No model reads the page again, so the bar for a warning is a tagger that doubts its
        # own answer. That no abstract was found is told by the field's state.
        flags = [
            reason
            for reason in result.rejection_reasons(_DOUBTFUL_CONFIDENCE)
            if reason != "no_abstract"
        ]
        if flags:
            logger.info(
                "Front-matter tagger answer taken despite %s (hash=%s)",
                ", ".join(flags),
                self.file_hash,
            )
            self._record_metadata_warning(
                WarningCode.FRONT_TAGGER_FLAGGED,
                "the front-matter tagger's answer was taken despite: " + ", ".join(flags),
            )
        title_keywords = result.title_keywords or TitleKeywordsLLM()
        # The tagger read the record's translated title (see
        # front_matter._select_tagger_record): print the record's own.
        from bibr.extract.front_matter import title_in_body_language, translated_record_title

        own_title = translated_record_title(
            getattr(self, "_front_matter_resolution", None), getattr(self, "contents", None)
        ) or title_in_body_language(title_keywords.title, getattr(self, "contents", None))
        if own_title:
            title_keywords = title_keywords.model_copy(update={"title": own_title})
        return CoreMetadataLLM.from_calls(
            title_keywords.model_copy(update=dict.fromkeys(_TAGGER_WITHHELD_FIELDS)),
            result.byline or AuthorsLLM(authors=[]),
            PaperClassificationLLM(),
            front_tagger_parts=parts,
        )

    async def _call_core_llm(
        self,
        full_text: str,
        *,
        authors_text: str | None = None,
        classification_text: str | None = None,
        tagger_grounding_text: str | None = None,
    ):
        """Call the core-metadata LLM.

        ``UpstreamServiceError`` propagates; non-systemic compatibility failures return ``None``.
        With the front-matter tagger alone (``ML_FRONT_TAGGER_MODE=only``) no LLM is called.
        """
        if getattr(self._settings.ml, "front_tagger_mode", "off") == "only":
            return self._tagged_core_metadata()
        try:
            return await self.llm_client.extract_core_metadata(
                full_text,
                file_hash=self.file_hash,
                authors_text=authors_text,
                classification_text=classification_text,
                include_classification=not bool(self._settings.ml.paper_classifier_model_id),
                tagged=self._accepted_front_tagger(
                    full_text if tagger_grounding_text is None else tagger_grounding_text
                ),
            )
        except (ProcessingError, UpstreamServiceError):
            raise
        except Exception as e:  # noqa: BLE001 — LLM exceptions are heterogeneous
            logger.warning(f"LLM core metadata extraction failed: {e}")
            return None

    @staticmethod
    def _build_authors_text(meta_df: pd.DataFrame, full_text: str) -> str:
        """Authors-call context slice: page-1 rows plus the ORCID/correspondence
        rescue rows (orcid.org URL, corresponding-author marker, or a bare inline
        ORCID). No headers/footers appended. Falls back to ``full_text`` when
        ``meta_df`` has no ``page_number`` column or the slice comes out empty."""
        if "page_number" not in meta_df.columns:
            return full_text
        text = meta_df["text"]
        mask = (
            (meta_df["page_number"] == _front_page(meta_df))
            | text.str.contains("orcid.org", na=False)
            | text.str.contains(_CORRESPONDING_MARKER_RE, na=False)
            | text.str.contains(_ORCID_BARE_INLINE_RE, na=False)
        )
        sliced = meta_df[mask]
        if sliced.empty:
            return full_text
        return CoreMetadataExtractor._format_meta_text(sliced)

    def _build_classification_text(self, meta_df: pd.DataFrame) -> str:
        """Classification-call context slice: front matter through the last row of
        the first abstract-typed section. Abstract-typed sections are the
        ``self.contents.sections`` entries with ``section_type == ABSTRACT``,
        matched to ``meta_df`` via their header. When no abstract section has
        rows in ``meta_df`` (commentaries/editorials print no abstract), fall
        back to the first 30 rows — the opening rows carry the topical signal.
        No headers/footers appended."""
        abstract_headers = [
            s.header
            for s in self.contents.sections
            if getattr(s, "section_type", None) == CanonicalSection.ABSTRACT and s.header
        ]
        if abstract_headers and "section_name" in meta_df.columns:
            section_names = list(meta_df["section_name"].values)
            for header in abstract_headers:
                positions = [i for i, name in enumerate(section_names) if name == header]
                if positions:
                    return self._format_meta_text(meta_df.iloc[: positions[-1] + 1])
        return self._format_meta_text(meta_df.iloc[:30])

    @staticmethod
    def _convert_llm_authors(
        llm_authors, *, cap: int | None = _MAX_LLM_AUTHORS, tagged: bool = False
    ) -> list[PaperAuthor]:
        """Convert LLM author models to PaperAuthor; strip affiliation markers,
        collapse same-name given/family pairs (consortium echoes), and sanitise
        degenerate output provider-independently.

        ``tagged`` says the authors are the front tagger's, read off the print:
        a given name equal to the family name is then a real name printed so
        ("Lin Lin"), not a model echoing one field into the other, and is kept.
        The tagger's assembler has already blanked the given name of one name
        printed twice in two places (``assemble._given_text``).

        AuthorLLM IS A PaperAuthor (subclass), so we promote via model_validate
        on the LLM dump with the sanitisation transforms applied. Post-transform
        the list is cleaned so a repetition-loop / affiliation-fragment storm
        (e.g. NuExtract3-FP8 emitting hundreds of ``role=["organization"]``
        fragments) can't ship as a byline:

        (a) drop entries with no name at all (both given and family blank);
        (b) drop affiliation fragments the model mislabeled as organization
            authors (``role == ["organization"]`` with an empty given);
        (c) collapse exact-duplicate ``(given, family)`` pairs, order-preserving;
        (d) trim a runaway list to the leading distinct run at ``_MAX_LLM_AUTHORS``.

        ``author_id`` is assigned after cleaning so the surviving authors stay
        contiguously numbered. Anomaly *warnings* are recorded by the caller
        (:meth:`extract`), which has the ``PaperContents`` handle.
        """
        authors: list[PaperAuthor] = []
        seen: dict[tuple[str, str], PaperAuthor] = {}
        for a in llm_authors:
            given = _strip_email_fragments(strip_affiliation_markers(a.given))
            family = _strip_email_fragments(strip_affiliation_markers(a.family))
            # The LLM sometimes echoes the full "First M. Surname Suffix" into
            # given while family already holds "Surname Suffix" — trim the
            # duplicated trailing token(s). The leading-space boundary check
            # keeps substrings safe ("Jonson"/"son" is not trimmed).
            if given and family:
                g, f = given.rstrip(" .,"), family.rstrip(" .,")
                if len(g) > len(f) and g.lower().endswith(" " + f.lower()):
                    # Keep a trailing initial period ("John J.") — only space/
                    # comma are noise here.
                    trimmed = g[: len(g) - len(f)].rstrip(" ,")
                    if trimmed:
                        given = trimmed
            if given and given.strip() == family.strip() and not tagged:
                given = ""

            given_s = (given or "").strip()
            family_s = (family or "").strip()
            # (a) no name at all — drop. An entry that was nothing but an email
            # address lands here, since the address was stripped above.
            if not given_s and not family_s:
                continue
            # (b) affiliation fragment mislabeled as an organization author.
            role = list(getattr(a, "role", None) or [])
            if (
                role == ["organization"]
                and not given_s
                and not _CONSORTIUM_NAME_RE.search(family_s)
            ):
                continue
            # (c) exact-duplicate (given, family) pair — collapse, keep first. A byline
            # printed twice can have its affiliations under the second copy only.
            key = (given_s.casefold(), family_s.casefold())
            if key in seen:
                seen[key].affiliation = seen[key].affiliation or a.affiliation or ""
                continue

            authors.append(
                PaperAuthor.model_validate(
                    {
                        **a.model_dump(),
                        "author_id": len(authors) + 1,
                        "given": given,
                        "family": family,
                        "affiliation": a.affiliation or "",
                    }
                )
            )
            seen[key] = authors[-1]

        # (d) runaway repetition loop — keep the leading distinct run.
        if cap is not None and len(authors) > cap:
            authors = authors[:cap]
        return authors

    def _printed_rows(self) -> dict[int, str]:
        """``text_id`` -> printed row text, scoped to the selected record when resolved."""
        df = self.sentences_df
        if not {"text_id", "text"}.issubset(df.columns):
            return {}
        resolution = self._front_matter_resolution
        allowed_text_ids = (
            resolution.allowed_text_ids
            if resolution is not None and resolution.selected_block_id is not None
            else None
        )
        return {
            int(text_id): str(text)
            for text_id, text in zip(df["text_id"].values, df["text"].values, strict=True)
            if pd.notna(text_id)
            and pd.notna(text)
            and (allowed_text_ids is None or int(text_id) in allowed_text_ids)
        }

    @staticmethod
    def _reconcile_numbered_affiliations(
        authors: list[PaperAuthor], meta_df: pd.DataFrame, footers: Iterable[str] = ()
    ) -> None:
        """Resolve page-one numeric bylines against eligible affiliation blocks.

        *footers* are the page footers, which are no rows of the frame: Nature's journals
        print their pointer to the list there.
        """
        required = {"text", "page_number"}
        if not authors or not required.issubset(meta_df.columns):
            return

        page1_rows = meta_df.loc[meta_df["page_number"] == _front_page(meta_df)]
        marker_lines = [str(value) for value in page1_rows["text"].values if pd.notna(value)]
        if not marker_lines:
            return

        byline_lines = []
        for line in marker_lines:
            text = _normalize_affiliation_match_text(line)
            contact = _CONTACT_DETAILS_RE.search(text)
            text = text[: contact.start()] if contact else text
            if "@" not in text:
                byline_lines.append(text)

        names: dict[int, re.Pattern[str]] = {}
        for author in authors:
            full_name = " ".join(part.strip() for part in (author.given, author.family) if part)
            normalized_name = _normalize_affiliation_match_text(full_name)
            tokens = [token.rstrip(".") for token in normalized_name.split() if token.rstrip(".")]
            if not tokens:
                continue
            # A period may follow any token when a space follows it ("St. John",
            # "Th. Muller", "J.-P. Martin"), and a one-letter initial also without
            # the space ("J.A"): the LLM's "Robyn A Frankel" is the printed
            # "Robyn A. Frankel". A bare period between longer tokens would match
            # an e-mail address ("jane.doe2@...").
            name_pattern = "".join(
                re.escape(token)
                + (
                    ""
                    if index == len(tokens) - 1
                    else r"(?:\.\s*|\s+)"
                    if len(token.rsplit(".", 1)[-1]) == 1
                    else r"\.?\s+"
                )
                for index, token in enumerate(tokens)
            )
            # The numbers never follow ", " (a comma and a space): that is a
            # contact line ("Jane Doe, 77 Massachusetts Avenue"), while the
            # stray comma of a byline is glued to the numbers ("Poe ,1,2,3",
            # "Roe, MD,1", "Hale*,\u2020,1").
            names[author.author_id] = re.compile(
                rf"(?<!\w){name_pattern}\.?{_BYLINE_MARKER_GAP_PATTERN}"
                r"(?<!,\s)(?P<numbers>\d{1,2}(?:\s*[,;]\s*\d{1,2})*)(?![\d@])",
                re.IGNORECASE,
            )

        def _markers(lines: list[str]) -> dict[int, list[int]]:
            found: dict[int, list[int]] = {}
            for author_id, marker_re in names.items():
                if match := next(filter(None, map(marker_re.search, lines)), None):
                    found[author_id] = [int(n) for n in re.findall(r"\d{1,2}", match["numbers"])]
            return found

        author_numbers = _markers(byline_lines)
        nothing = pd.Series(None, index=meta_df.index, dtype=object)
        texts = meta_df["text"].map(lambda text: text if isinstance(text, str) else "")
        kinds = meta_df.get("section_type", nothing)
        headings = meta_df.get("section_name", nothing)
        later = meta_df["page_number"] > _front_page(meta_df)
        # A comment prints its byline without markers and repeats it, with them, over the
        # addresses at its end, where it is read as a heading.
        closing_byline = None
        if not author_numbers:
            for name in headings[later].dropna().unique():
                closing = _markers([_normalize_affiliation_match_text(str(name))])
                if closing and len(closing) == len(authors):
                    author_numbers, closing_byline = closing, name
                    break

        wanted = {number for numbers in author_numbers.values() for number in numbers}
        if not wanted:
            return

        # Two tiers, deliberately kept apart. The page-1 tier is where the
        # affiliation is usually printed, and the back-matter "Author
        # information" tier restates it in a cleaner, article-scoped form.
        # Back-matter wins on disagreement — that is a *refinement* of the same
        # institution, not a conflict — so the tiers must not be flattened into
        # one list before the ambiguity check below.
        backmatter_lines: list[str] = []
        if "section_type" in meta_df.columns:
            backmatter_rows = meta_df.loc[
                meta_df["section_type"] == CanonicalSection.AUTHOR_CONTRIBUTIONS
            ]
            backmatter_lines = [
                str(value) for value in backmatter_rows["text"].values if pd.notna(value)
            ]

        def _definitions(
            lines: list[str], *, contribution_notes: set[int] | None = None
        ) -> dict[int, list[str]]:
            found: dict[int, list[str]] = {}
            for line in lines:
                # A glued marker ("2University") bounds a definition like a
                # spaced one; without it "1 A, 2University B, 3Example C" was
                # read as one definition 1 running to the end of the line.
                matches = sorted(
                    [
                        *_NUMBERED_AFFILIATION_RE.finditer(line),
                        *(
                            glued
                            for glued in _GLUED_AFFILIATION_MARKER_RE.finditer(line)
                            if int(glued.group("number")) in wanted
                        ),
                    ],
                    key=lambda found_match: found_match.start(),
                )
                matches = _without_house_numbers(line, matches)
                for index, match in enumerate(matches):
                    number = int(match.group("number"))
                    if number not in wanted:
                        continue
                    end = matches[index + 1].start() if index + 1 < len(matches) else len(line)
                    value = _clean_affiliation_value(line[match.end() : end])
                    if _EQUAL_CONTRIBUTION_RE.match(value):
                        if contribution_notes is not None:
                            contribution_notes.add(number)
                        continue
                    # "<digit> <Capital>" is also the shape of a figure or
                    # table caption and of a publication-history line, so the
                    # captured run has to look like an institution before it
                    # can define a marker. Abstaining makes the
                    # ``len(resolved) == len(numbers)`` guard below drop the
                    # author, which is the fail-closed answer.
                    if (
                        value
                        and _looks_like_affiliation(value)
                        and not _runs_into_another_definition(value)
                    ):
                        found.setdefault(number, []).append(value)
            return found

        def _unambiguous(values: list[str]) -> str | None:
            """The single institution these definitions agree on, else nothing.

            Within one tier a marker number is only a valid key while it means
            one thing. Page 1 of an abstract book or a combined-issue PDF
            carries several articles, each restarting its affiliation list at 1,
            so ``1`` can be defined more than once with genuinely different
            text. Taking the last definition would assign a *neighbouring
            article's* institution to this article's author — the ownership leak
            the removed ``meta_df`` scoping was reaching for, except that
            scoping also deleted the page-1 footnote this reconciler exists to
            read. Abstaining here instead makes the ``len(resolved) ==
            len(numbers)`` guard below drop the author, which is the fail-closed
            answer. Repeated identical rows (duplicated OCR lines, a header
            echoed per column) collapse and are not an ambiguity.
            """
            distinct = list(dict.fromkeys(_normalize_affiliation_match_text(v) for v in values))
            return values[0] if len(distinct) == 1 else None

        page1_definitions = _definitions(marker_lines)
        backmatter_definitions = _definitions(backmatter_lines)
        # BMC and Springer print "Full list of author information is available
        # at the end of the article" and define most markers there, and the
        # section classifier types that block acknowledgment or funding as
        # often as author_contributions. This third tier is read only for
        # numbers neither of the first two defines, even ambiguously, so the
        # page-1 and author-contributions behaviour is unchanged.
        # The block's own heading ("Author details") admits it as well: a run
        # with no LLM types that section unknown.
        headed = later & headings.map(
            lambda name: (
                isinstance(name, str)
                and (name == closing_byline or bool(_LATE_AFFILIATION_HEADING_RE.fullmatch(name)))
            )
        ).astype(bool)
        typed = later & ~headed & kinds.isin(_LATE_AFFILIATION_SECTION_TYPES)
        late_definitions = _definitions(
            [
                *(row for row in texts[typed] if _LATE_DEFINITION_LINE_RE.match(row)),
                *_late_definition_lines(texts[headed]),
            ]
        )
        # The layout model takes single definitions of the list for footnotes. A note of the
        # text can stand on the same page, so they fill only what the list leaves open.
        footnotes = later & (kinds == CanonicalSection.FOOTNOTE)
        beside = footnotes & meta_df["page_number"].isin(meta_df.loc[headed, "page_number"])
        single = _definitions([row for row in texts[beside] if _LATE_DEFINITION_LINE_RE.match(row)])
        for number, entries in single.items():
            if all(_note_institution(entry) and _names_country(entry) for entry in entries):
                late_definitions.setdefault(number, entries)
        # A deferred list may be typeset as a single footnote on the final page. Only follow an
        # explicit front-page pointer to such a list. Require the block itself to account for
        # every byline marker, including any numbered equal-contribution note after the
        # addresses. Behind the references the list may also stand in rows under no heading of
        # its own: under none at all, or under "Additional information" in Nature's journals.
        # There one row may be unreadable, but every definition has to end in a country, which
        # keeps references out.
        note_numbers: set[int] = set()
        defined = {*page1_definitions, *backmatter_definitions, *late_definitions}
        if any(_END_AFFILIATIONS_RE.search(line) for line in (*marker_lines, *footers)):
            # The rows of each block, and how many of its definitions may be unreadable.
            blocks = [([row], 0) for row in texts[footnotes]]
            if not headed.any():
                references = kinds == CanonicalSection.REFERENCES
                untyped = kinds.isna() | kinds.isin(
                    (CanonicalSection.UNKNOWN, CanonicalSection.ENDNOTE)
                )
                unheaded = references.cummax() & (references | untyped)
                # The layout model can take the list's own heading for a loose line. The list
                # is then in the section that ends on that page.
                label = later & texts.map(
                    lambda text: bool(_LATE_AFFILIATION_HEADING_RE.fullmatch(text))
                ).astype(bool)
                unheaded |= meta_df["page_number"].isin(meta_df.loc[label, "page_number"])
                closing_rows = texts[later & unheaded]
                blocks += [(run, 1) for run in _numbered_runs(closing_rows)]
            for rows, unreadable in blocks:
                notes: set[int] = set()
                block = _definitions(_late_definition_lines(rows), contribution_notes=notes)
                missing = wanted - block.keys() - notes
                if len(block) < 2 or len(missing) > unreadable or {1, max(wanted)} & missing:
                    continue
                if unreadable and not all(map(_names_country, chain.from_iterable(block.values()))):
                    continue
                for number in block.keys() - defined:
                    late_definitions.setdefault(number, []).extend(block[number])
                note_numbers.update(notes)
            note_numbers.difference_update(
                page1_definitions, backmatter_definitions, late_definitions
            )

        affiliations: dict[int, str] = {}
        for number in wanted:
            # Back-matter first: it is the article's own restatement, so it both
            # outranks the page-1 form and can rescue a number the page-1 tier
            # defines ambiguously.
            for tier in (backmatter_definitions, page1_definitions, late_definitions):
                # A number page 1 or the back matter defines, even ambiguously
                # (a combined issue restarting at 1), is not open: the late
                # tier must not break the fail-closed answer.
                if tier is late_definitions and (
                    number in backmatter_definitions or number in page1_definitions
                ):
                    break
                values = tier.get(number)
                if not values:
                    continue
                resolved_value = _unambiguous(values)
                if resolved_value is not None:
                    affiliations[number] = resolved_value
                    break

        for author in authors:
            numbers = [n for n in author_numbers.get(author.author_id, []) if n not in note_numbers]
            resolved = [affiliations[number] for number in numbers if number in affiliations]
            if resolved and len(resolved) == len(numbers):
                author.affiliation = "; ".join(dict.fromkeys(resolved))

    @staticmethod
    def _reconcile_repeated_name_affiliations(
        authors: list[PaperAuthor], meta_df: pd.DataFrame
    ) -> None:
        """Resolve semicolon-delimited full-name affiliation blocks."""
        required = {"text", "page_number"}
        if len(authors) < 2 or not required.issubset(meta_df.columns):
            return

        authors_by_name = {}
        for author in authors:
            full_name = " ".join(part.strip() for part in (author.given, author.family) if part)
            normalized = _normalize_affiliation_match_text(full_name).casefold()
            if normalized:
                authors_by_name[normalized] = author

        candidate_rows = meta_df.loc[meta_df["page_number"] > _front_page(meta_df), "text"]
        for raw_line in candidate_rows.values:
            if pd.isna(raw_line):
                continue
            entries = [entry.strip() for entry in str(raw_line).split(";") if entry.strip()]
            resolved: dict[int, tuple[PaperAuthor, str]] = {}
            for entry in entries:
                name_text, separator, affiliation = entry.partition(",")
                affiliation = affiliation.strip(" ,;")
                if not separator or not affiliation or not _AFFILIATION_ORG_RE.search(affiliation):
                    continue
                normalized_name = _normalize_affiliation_match_text(name_text).casefold()
                matched_author = authors_by_name.get(normalized_name)
                if matched_author is not None:
                    resolved[matched_author.author_id] = (matched_author, affiliation)

            if len(resolved) < 2:
                continue
            for author, affiliation in resolved.values():
                author.affiliation = affiliation
            return

    @staticmethod
    def _normalize_author_affiliations(
        authors: list[PaperAuthor], meta_df: pd.DataFrame, *, context_text: str = ""
    ) -> list[tuple[int, str]]:
        """Clean every author's "; "-joined affiliations, whatever produced them.

        Runs after both reconcilers, so LLM values and printed definitions get
        the same treatment. Each part loses what the page prints around the
        institution (``_clean_affiliation_value``); a part with no two letters
        in a row ("1", "2; 3") is dropped. "; " is both the join and a printed
        character, so one printed affiliation with an inner ";" ("...,
        Cambridge, MA, USA; Basel, Switzerland") arrives as two parts: a part
        that is not an institution on its own is glued back to the previous one
        with ", ", but only when the two were printed as one run ("prev; part"
        occurs in the paper's text). Two affiliations printed separately never
        occur that way, so an author's second institution stays separate.
        Duplicates collapse on the folded key.

        Grounding: author names have a fabrication veto, affiliations had none,
        and when the definitions are outside its context the LLM fills them in
        from world knowledge. A part none of whose organisation components is
        printed in the paper (``meta_df`` plus ``context_text``, the text the
        LLM was given) is dropped, so the value is empty rather than invented;
        unprinted components of a part that is otherwise printed are removed.
        Reconciler values are printed text and always pass. Returns
        ``(author_id, dropped text)`` for each removal.
        """
        if not authors or not any(author.affiliation for author in authors):
            return []
        document = ""
        if "text" in meta_df.columns:
            document = " ".join(str(value) for value in meta_df["text"].values if pd.notna(value))
        printed: str | None = None
        full_source = f"{document} {context_text}"
        document_key = affiliation_key(full_source)
        folded_cache: list[str] = []

        def _get_folded_document_key() -> str:
            if not folded_cache:
                folded_cache.append(_grounding_key(full_source))
            return folded_cache[0]

        dropped: list[tuple[int, str]] = []
        grounding_cache: dict[str, tuple[int, list[str]]] = {}
        for author in authors:
            parts: list[str] = []
            previous: str | None = None
            for raw in (author.affiliation or "").split("; "):
                part = _clean_affiliation_value(raw)
                if (
                    not _AFFILIATION_ALPHA_RUN_RE.search(part)
                    or _EQUAL_CONTRIBUTION_RE.match(part)
                    or _MODEL_REMARK_RE.match(part)
                ):
                    previous = None
                    continue
                if previous is not None and not _looks_like_affiliation(part):
                    if printed is None:
                        printed = _normalize_affiliation_match_text(document).casefold()
                    if f"{previous}; {part}".casefold() in printed:
                        parts[-1] = f"{parts[-1]}, {part}"
                    else:
                        parts.append(part)
                else:
                    parts.append(part)
                previous = part
            seen: set[str] = set()
            kept: list[str] = []
            for part in parts:
                if document_key:
                    cached = grounding_cache.get(part)
                    if cached is None:
                        cached = _ungrounded_affiliation_components(
                            part, document_key, _get_folded_document_key
                        )
                        grounding_cache[part] = cached
                    total, missing = cached
                    if missing and len(missing) == total:
                        dropped.append((author.author_id, part))
                        continue
                    if missing:
                        dropped.extend((author.author_id, component) for component in missing)
                        part = ", ".join(
                            component.strip()
                            for component in part.split(",")
                            if component.strip() not in missing
                        )
                key = affiliation_key(part)
                if key and key not in seen:
                    seen.add(key)
                    kept.append(part)
            author.affiliation = "; ".join(kept)
        return dropped

    def _front_page_footnote_affiliations(self, already: str) -> list[str]:
        """Front-page footnote rows that read as an affiliation and are not in
        ``already`` (the author context built so far), within a 2,000-character
        budget. Copyright, publication-history, licence and correspondence
        footnotes are skipped unless an institution word comes first."""
        df = self.sentences_df
        if df.empty or not {"text", "page_number", "section_type"}.issubset(df.columns):
            return []
        rows = df.loc[
            (df["page_number"] == _front_page(df))
            & (df["section_type"] == CanonicalSection.FOOTNOTE),
            "text",
        ]
        normalized_already = _normalize_affiliation_match_text(already)
        found: list[str] = []
        budget = _FOOTNOTE_AFFILIATION_BUDGET
        for value in rows.values:
            if pd.isna(value):
                continue
            text = _normalize_affiliation_match_text(str(value))
            if not text or text in normalized_already or not _looks_like_affiliation(text):
                continue
            if _NON_AFFILIATION_FOOTNOTE_RE.search(text) and not _AFFILIATION_ORG_RE.search(
                _NON_AFFILIATION_FOOTNOTE_RE.split(text, maxsplit=1)[0]
            ):
                continue
            if len(text) > budget:
                break
            budget -= len(text)
            found.append(text)
        return found

    def _front_page_correspondence_footnotes(self, already: str) -> list[str]:
        """Front-page footnote rows carrying correspondence cues or emails not in ``already``."""
        df = self.sentences_df
        if df.empty or not {"text", "page_number", "section_type"}.issubset(df.columns):
            return []
        resolution = self._front_matter_resolution
        if resolution is not None:
            front_page = _single_record_front_page(resolution)
            if front_page is None:
                return []
        else:
            front_page = _front_page(df)
        mask = (df["page_number"] == front_page) & (df["section_type"] == CanonicalSection.FOOTNOTE)
        cols = ["text", "section_id"] if "section_id" in df.columns else ["text"]
        rows = df.loc[mask, cols]
        normalized_already = _normalize_affiliation_match_text(already)
        found: list[str] = []
        budget = _FOOTNOTE_AFFILIATION_BUDGET
        prev_cue_section: int | None = None
        for row in rows.itertuples(index=False):
            value = row[0]
            section_id = row[1] if len(row) > 1 else None
            if pd.isna(value):
                continue
            text = _normalize_affiliation_match_text(str(value))
            if not text:
                continue
            has_cue = has_correspondence_cue(text)
            is_follow_up = prev_cue_section is not None and section_id == prev_cue_section
            if is_follow_up and _CORRESPONDENCE_BOILERPLATE_RE.search(text):
                is_follow_up = False
            if not (has_cue or "@" in text or is_follow_up):
                prev_cue_section = None
                continue
            prev_cue_section = (
                section_id if (has_cue and "@" not in text and section_id is not None) else None
            )
            if text in normalized_already:
                continue
            if len(text) > budget:
                break
            budget -= len(text)
            found.append(text)
        return found

    async def _classify_paper(
        self,
        title: str,
        abstract: str,
        llm_metadata,
        classification_text: str,
        *,
        front_matter_resolution=None,
    ) -> tuple[str, str, str, float | None, float | None]:
        """Resolve ``(paper_type, oecd_l1, oecd_l2, paper_type_conf, oecd_conf)``.

        When the trained multitask classifier is configured
        (``ML_PAPER_CLASSIFIER_MODEL_ID``, set by default), it predicts OECD
        L1/L2 + paper_type from document context (rich ``doc_context_v2`` for
        v2 bundles, title+abstract for legacy v1 bundles), with a
        confidence-gated LLM escalation for paper_type ONLY; OECD predictions
        are never escalated. With the model id set to null, the LLM validation
        path runs verbatim and confidences stay ``None``.
        """
        self._paper_type_source = "llm"
        self._classifier_prediction = None
        if not self._settings.ml.paper_classifier_model_id:
            pt, l1, l2 = self._validate_classification(
                oecd_domain=llm_metadata.oecd_domain,
                oecd_subdomain=llm_metadata.oecd_subdomain,
                paper_type=llm_metadata.paper_type,
            )
            return pt, l1, l2, None, None

        import inspect

        from bibr.structure import paper_classifier
        from bibr.structure.paper_classifier_common import (
            _build_input_text,
            extract_paper_classification_input,
        )

        degraded_reason: str | None = None
        result = None
        # Empty title+abstract carries no signal — the model would return a
        # training-prior artifact — so skip it and let the LLM classify from
        # the full text. This is missing input, not a classifier outage, so
        # no PAPER_CLASSIFIER_DEGRADED warning is recorded below.
        empty_input = not _build_input_text(title, abstract)
        if empty_input:
            logger.info(
                "Skipping trained paper classifier on empty title+abstract; using LLM fallback"
            )
        else:
            paper_input = extract_paper_classification_input(
                self.contents,
                title=title,
                abstract=abstract,
                keywords=getattr(llm_metadata, "keywords", None),
                journal=getattr(llm_metadata, "journal", None),
                front_matter_resolution=front_matter_resolution,
            )
            fn = paper_classifier.classify_paper_async
            try:
                params = inspect.signature(fn).parameters
                accepts_paper_input = "paper_input" in params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                accepts_paper_input = False

            try:
                options: PaperClassifierOptions = {}
                if self._explicit_classifier_runtime:
                    options["classifier_resources"] = self._classifier_resources
                    options["settings"] = self._settings
                if accepts_paper_input:
                    options["paper_input"] = paper_input
                result = await fn(title, abstract, **options)
            except (ProcessingError, ModelOverrideError):
                raise
            except Exception as exc:
                logger.warning("Trained paper classifier unavailable; using LLM fallback: %s", exc)
                result = None
                degraded_reason = type(exc).__name__
                # An overridden classifier's error is recorded on the paper too, and
                # several papers in a row stop the run (bibr.utils.model_overrides).
                override_warning = note_inference_failure(
                    self._settings, "ML_PAPER_CLASSIFIER_MODEL_ID", exc, paper=self.file_hash
                )
                if override_warning is not None:
                    self._record_metadata_warning(
                        WarningCode(override_warning.code), override_warning.message
                    )
            else:
                note_inference_success(
                    self._settings, "ML_PAPER_CLASSIFIER_MODEL_ID", paper=self.file_hash
                )
        if result is None:
            fallback_failure: str | None = None
            skipped = is_skipped(self.llm_client)
            no_fallback = False
            if self._settings.llm.merged_core_metadata:
                fallback = llm_metadata
            elif skipped:
                # Standard mode has no LLM to fall back on: the class stays empty.
                fallback = PaperClassificationLLM()
                no_fallback = True
            else:
                try:
                    fallback = await self.llm_client.extract_paper_classification(
                        classification_text,
                        file_hash=self.file_hash,
                    )
                except ProcessingError:
                    raise
                except Exception as exc:
                    from bibr.clients.llm import llm_failure_code

                    logger.warning("Broad paper-classification LLM fallback failed: %s", exc)
                    fallback = PaperClassificationLLM()
                    fallback_failure = llm_failure_code(exc)
            # The exception type only — never its message, which can quote
            # document text. Recorded once the fallback's outcome is known.
            # Empty input skips it: the model was never run, so nothing degraded.
            if not empty_input:
                self._record_metadata_warning(
                    WarningCode.PAPER_CLASSIFIER_DEGRADED,
                    (
                        f"trained classifier raised {degraded_reason}"
                        if degraded_reason
                        else "trained classifier unavailable"
                    )
                    + (
                        f"; the LLM fallback failed too ({fallback_failure})"
                        if fallback_failure
                        else "; standard mode has no LLM fallback"
                        if skipped
                        else "; the LLM classified the paper"
                    ),
                )
            if fallback_failure:
                self._record_metadata_warning(
                    WarningCode.PAPER_CLASSIFICATION_FAILED,
                    f"{fallback_failure}: neither the trained classifier nor the LLM fallback "
                    "answered",
                )
            elif no_fallback and not empty_input:
                # The classifier was set up and had a paper to read, so an empty class is an
                # outage, not an answer: with no LLM to cover it the export is not final.
                self._record_metadata_warning(
                    WarningCode.PAPER_CLASSIFICATION_FAILED,
                    "the trained classifier did not answer and standard mode has no LLM fallback",
                )
            pt, l1, l2 = self._validate_classification(
                oecd_domain=fallback.oecd_domain,
                oecd_subdomain=fallback.oecd_subdomain,
                paper_type=fallback.paper_type,
            )
            return pt, l1, l2, None, None

        from bibr.structure.paper_classifier_common import apply_paper_classification_gates

        oecd_l1, l1_score, oecd_l2, l2_score, paper_type, pt_score = result
        self._paper_type_source = "classifier"
        (
            paper_type,
            oecd_l1,
            oecd_l2,
            paper_type_confidence,
            oecd_confidence,
        ) = apply_paper_classification_gates(
            oecd_l1,
            l1_score,
            oecd_l2,
            l2_score,
            paper_type,
            pt_score,
            l1_min_confidence=float(self._settings.ml.paper_classifier_l1_min_confidence),
            l2_min_confidence=float(self._settings.ml.paper_classifier_l2_min_confidence),
        )

        threshold = float(self._settings.ml.paper_classifier_min_confidence)
        if (
            pt_score < threshold
            and self._settings.ml.paper_classifier_llm_escalation
            and not is_skipped(self.llm_client)
        ):
            try:
                label = await self.llm_client.label_paper_type(
                    title, abstract, file_hash=self.file_hash
                )
            except ProcessingError:
                raise
            except Exception as e:  # noqa: BLE001 — escalation is best-effort
                logger.warning("paper_type LLM escalation failed: %s", e)
                label = None
            if label is not None and getattr(label, "paper_type", None):
                self._classifier_prediction = Classification(
                    paper_type, paper_type_confidence, oecd_l1, oecd_l2, oecd_confidence
                )
                paper_type = label.paper_type
                paper_type_confidence = label.confidence
                self._paper_type_source = "llm_label"

        return paper_type, oecd_l1, oecd_l2, paper_type_confidence, oecd_confidence

    @staticmethod
    def _validate_classification(
        *,
        oecd_domain: str | None,
        oecd_subdomain: str | None,
        paper_type: str | None,
    ) -> tuple[str, str, str]:
        """Validate LLM classification fields. Returns ``(paper_type, oecd_l1, oecd_l2)``.

        When the subdomain doesn't validate under the model's L1 (or L1 is
        empty), it is canonicalized against ALL L2 labels; a hit yields a
        parent L1 (each L2 belongs to exactly one L1), which flips/backfills
        the L1. This rescues real cross-L1 mislabels — e.g. OECD files
        Computer Science under Natural Sciences, not Engineering.
        """
        from bibr.structure.paper_classifier import (
            OECD_L2_TO_L1,
            PAPER_TYPE_LABELS,
            canonicalize_oecd_l2_any,
            validate_oecd_l1,
            validate_oecd_l2,
        )

        _VALID_PAPER_TYPES = set(PAPER_TYPE_LABELS)
        pt = paper_type or ""
        if pt and pt not in _VALID_PAPER_TYPES:
            logger.warning("LLM returned unknown paper_type '%s', discarding", pt)
            pt = ""

        l1 = validate_oecd_l1(oecd_domain)
        l2 = ""
        if oecd_subdomain:
            if l1:
                l2 = validate_oecd_l2(l1, oecd_subdomain)
            if not l2:
                # Within-L1 miss (or empty L1): canonicalize L1-agnostically and
                # adopt the canonical label's parent L1.
                canon = canonicalize_oecd_l2_any(oecd_subdomain)
                if canon:
                    parent = OECD_L2_TO_L1[canon]
                    if parent != l1:
                        logger.info(
                            "reassigned OECD L1 '%s' → '%s' based on subdomain '%s'",
                            l1,
                            parent,
                            canon,
                        )
                    l1, l2 = parent, canon
                else:
                    logger.warning(
                        "LLM returned oecd_subdomain '%s' not valid for L1 '%s', discarding",
                        oecd_subdomain,
                        l1,
                    )
        return pt, l1, l2

    @staticmethod
    def _apply_correction_notice_guard(title: str | None) -> tuple[bool, str]:
        """Detect correction-notice titles and return the suppression decision.

        Returns ``(is_notice, notice_paper_type)``. When ``is_notice`` is
        True, the caller MUST clear fabricated content fields (authors,
        abstract, keywords, OECD classification) and overwrite ``paper_type``
        with ``notice_paper_type``. When False, ``notice_paper_type`` is
        the empty string.

        Mapping:
          - corrigendum, correction → "corrigendum"
          - erratum                 → "erratum"
          - retraction              → "retraction"

        ``correction`` collapses into ``corrigendum`` because they're the
        same publisher concept under two names. ``retraction`` keeps its
        own value because retractions are semantically distinct (the
        article is being withdrawn, not amended).

        Title sanitization (``strip_affiliation_markers``) is expected to
        have run before this guard — the regex's ``^\\s*`` anchor would be
        defeated by a leading superscript affiliation marker.
        """
        if not title:
            return False, ""
        m = _CORRECTION_NOTICE_TITLE_RE.match(title)
        if not m:
            return False, ""
        notice_type = {
            "corrigendum": "corrigendum",
            "correction": "corrigendum",
            "erratum": "erratum",
            "retraction": "retraction",
        }.get(_ignorecase_key(m.group("kind")))
        if notice_type is None:
            return False, ""
        return True, notice_type
