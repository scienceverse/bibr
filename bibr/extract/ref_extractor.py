"""Reference segmentation and parsing.

``ReferenceExtractor`` turns a located references DataFrame into
``PaperReference`` objects: segmentation (geom GBM → region anchors → LLM
anchor-emit → CRF cascade, plus marker-split last resort) followed by parsing
(batched LLM or local encoder-CRF NER, dispatched through
``REF_PARSE_STRATEGIES``).
Module-level helpers cover the strategy-independent finalize steps (DOI/author
rescue, vol/issue normalization, bib_type inference, bib_id sequencing).

Shared model loading lives in ``bibr.extract.ref_models``.
Locating the reference rows lives in ``bibr.extract.ref_locator``; training
capture in ``bibr.extract.training_capture``.
"""

import asyncio
import bisect
import contextlib
import copy
import dataclasses
import logging
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence
from itertools import groupby
from typing import Any
from urllib.parse import unquote

import pandas as pd
from pydantic import ValidationError

from bibr.clients.llm import LLMClient, incomplete_output_text
from bibr.clients.llm_protocol import LlmClient
from bibr.clients.skipped import is_skipped
from bibr.config import GlobalSettings, snapshot_settings
from bibr.exceptions import (
    ModelOverrideError,
    ProcessingError,
    UpstreamServiceError,
)
from bibr.extract.anchor_snap import ANCHOR_LEN, find_anchor_starts, segment_by_anchors
from bibr.extract.footnote_citations import (
    MAX_LISTED_REFERENCES,
    NoteCitations,
    assign_note_text_ids,
    classical_work,
    collapse_repeats,
    legal_decision,
    note_citations,
    notes_replace_list,
    quoted_title,
    usable_reference,
    year_led_title,
)
from bibr.extract.merge_split import (
    _entries_by_marker,
    _onset_finder_for_bibliography,
    _unnumbered_entries,
    kept_pieces,
    split_merged_refs,
)
from bibr.extract.ref_field_repair import (
    _IN_PRESS_RE,
    drop_container_stops,
    lone_container_as_title,
    repair_ner_reference_fields,
)
from bibr.extract.ref_line_stream import (
    StreamSegmentation,
    _match_key,
    _roman_value,
    build_line_stream,
    has_full_numbering,
    link_dois_for_segments,
    segment_line_stream,
    segmentation_quality,
    stream_probabilities,
    typical_entry_length,
)
from bibr.extract.ref_locator import _ENTRY_NUMBERING_RE, _printed_entry_number
from bibr.extract.ref_models import (
    _get_geom_segmenter,
    _get_geom_tagger,
    _get_ner_parser,
    _get_ner_segmenter,
    _get_text_segmenter,
)
from bibr.extract.ref_models import (
    ner_parser_loaded as ner_parser_loaded,
)
from bibr.extract.ref_models import (
    resolve_ner_device as resolve_ner_device,
)
from bibr.extract.ref_models import (
    unload_ner_parser as unload_ner_parser,
)
from bibr.extract.region_seg import (
    _CHUNK_TARGET_CHARS,
    region_anchor_texts,
    region_chunks,
    segment_by_region_anchors,
)
from bibr.extract.segment_filter import drop_non_reference_segments, is_non_reference_segment
from bibr.extract.training_capture import save_ref_training_data, save_seg_training_data
from bibr.paper import BibType, PaperReference, migrate_bib_type
from bibr.paper_contents import (
    CanonicalSection,
    PaperContents,
    ReferenceSegmentationAttempt,
    ReferenceYieldReceipt,
)
from bibr.processing_warnings import ProcessingWarning, WarningCode
from bibr.run_mode import resolve_ref_strategies as _resolve_ref_strategies
from bibr.schemas import PaperReferenceLLM
from bibr.utils.json_salvage import salvage_array_objects
from bibr.utils.locks import LOCAL_INFERENCE_LOCK, inference_lock_for
from bibr.utils.model_overrides import (
    note_inference_failure,
    note_inference_success,
)
from bibr.utils.printed_locator import read_prefixed_locator
from bibr.utils.text import collapse_ws, normalize_doi
from bibr.validation import IssueSeverity, ValidationIssue

try:
    # Raised by instructor when the model hits its output-token cap mid-object.
    from instructor.core.exceptions import IncompleteOutputException
except ImportError:  # pragma: no cover — instructor is always present on LLM paths

    class IncompleteOutputException(Exception):  # type: ignore[no-redef]
        """Fallback stand-in so isinstance() checks degrade to False if
        instructor's exception module path changes."""


logger = logging.getLogger(__name__)

# Every fallback, recovery and loss in reference segmentation and parsing is
# recorded as a coded warning (``_record_warning``) that reaches the exported
# ``extraction.warnings``, not just a log line, so eval tooling can count each
# tier's events across a corpus. ``--refs llm`` promises full-precision LLM
# parsing, so a surviving fallback to the NER parser must be visible; and a
# populated references region that ends with 0 references (``REF_SEG_FAILED``)
# or references lost to a failed parse (``REF_PARSE_LOST``) must never look like
# a paper that printed fewer.

# Geom segment-count sanity gate: reject a confident geom result whose span
# count is below this fraction of the independent layout reference-onset count.
# A GBM that confidently under-segments an OOD reference style (arXiv/ACL
# bare-year) clears the confidence and align-yield gates, so this ratio is the
# backstop. Module constant on purpose — not a tunable in config.py.
# Errors no tier turns into a fallback: a typed processing failure, and an
# overridden model that cannot load (bibr.utils.model_overrides).
_PASS_THROUGH = (ProcessingError, ModelOverrideError)
GEOM_MIN_REGION_RATIO = 0.6
# When nearly every filtered layout onset aligns back to the exact reference
# text, the layout denominator is much stronger than a raw label count.  In
# that case, reject a geom result that loses more than 10% of those starts.
GEOM_STRONG_REGION_RATIO = 0.9
GEOM_STRONG_REGION_ALIGN_FRACTION = 0.9

# A references region shorter than this is too small for "0 segments" to count
# as a hard failure (avoids crying wolf on tiny/empty regions).
_REF_REGION_NONEMPTY_MIN_CHARS = 200

# Line-start reference numbering markers ("[1] ", "12. ", "3) ") for the
# zero-LLM last-resort splitter used when the whole cascade yields nothing.
_MARKER_LINE_RE = re.compile(r"(?m)^\s*(?:\[\d{1,3}\]|\d{1,3}[.)])\s+")

# Reference line stream selection (``bibr.extract.ref_line_stream``). Its
# segmentation replaces the cascade's when the cascade fell back to region
# recovery, the CRF or the marker split, found nothing, took most of its
# segments from the merged-reference splitter, or under-yielded against its
# credible starts, provided the stream's quality is at least the cascade's;
# it replaces a selected geom or LLM-anchor result only when its quality is
# higher by the override margin, or at least as high with more entries that
# print the numbers from 1 to their count. It never replaces a non-empty result with
# fewer entries than that result has distinct ones, nor on a paper whose
# reference page shows its text sideways. Quality is ``segmentation_quality``: section
# coverage times the share of entries that look like one complete reference,
# scored alike for both. Module constants on purpose, like the geom gates
# above.
_STREAM_FALLBACK_TIERS = frozenset({"region", "crf", "text_tagger", "marker_split"})
_STREAM_OVERRIDE_MARGIN = 0.15
# Pre-parse form of the receipt's credible-start check: segments below this
# share of the section's credible entry starts.
_STREAM_CREDIBLE_START_YIELD = 0.6
_STREAM_MIN_EVIDENCE = 5
# A tagger answer is final unless one of its segments reads as a run of
# entries: far longer than the list's typical entry and holding several years.
# The stream then stands in when it resolves the run into more entries.
_RUN_ON_MIN_CHARS = 900
_RUN_ON_MEDIAN_FACTOR = 4
_RUN_ON_MIN_YEARS = 3
_RUN_ON_YEAR_RE = re.compile(r"(?<!\d)(?:1[6-9]|20)\d{2}(?!\d)")
# One work prints its year and perhaps a few more (an access date, a period in
# the title). A section with this many distinct years is a list.
_ONE_SPAN_LIST_YEARS = 5
# The cascade's segments outnumber its selected tier's spans by this factor
# when the merged-reference splitter made most of them.
_STREAM_SPLIT_REPAIR_RATIO = 1.5


def _build_ref_text(row_texts: list[str]) -> str:
    """Join reference rows into segmenter input, collapsing intra-row whitespace.

    OCR of wide-letter-spaced reference sections emits pathological inter-token whitespace — tabs, carriage
    returns, and non-breaking spaces between every word
    (``"1.\\t\\r \\xa0Example,\\t\\r \\xa0B."``). The whitespace-normalizing
    cleanup (``PaperContents.finalize_text``) runs only AFTER extraction, so the
    segmenter would otherwise receive the raw spacing. Anchor snapping then
    fails its exact match and the rapidfuzz fallback mis-locates the boundary,
    dropping or mangling the leading reference (Example → ``ample``).

    Collapsing each row to single spaces and joining with newlines yields clean
    anchor-snappable text while preserving the one-reference-per-line structure
    that boundary detection relies on. A no-op on already-clean rows.

    Layout boxes can overlap. The line they share stands in both rows and would
    double the volume or the authors of its reference; it is read once.
    """
    cleaned: list[str] = []
    before: list[str] = []
    for text in row_texts:
        lines = [line for line in map(collapse_ws, text.splitlines()) if line]
        # A line that continues the row before opens no reference.
        if len(before) > 1 and lines and lines[0] == before[-1] and len(lines[0]) >= ANCHOR_LEN:
            del lines[0]
        if lines:
            cleaned.append(" ".join(lines))
            before = lines
    return "\n".join(cleaned)


def _marker_split_refs(ref_text: str) -> list[str]:
    """Zero-LLM last-resort split of a numbered references block.

    Splits on a run of ≥3 line-start numbering markers; declines otherwise so a
    stray "1." in prose never fabricates segments. Recovers e.g. a Vancouver
    "[1]…[118]" list when geom, LLM, and CRF all failed (the LIGO 0-ref case).
    """
    starts = [m.start() for m in _MARKER_LINE_RE.finditer(ref_text)]
    if len(starts) < 3:
        return []
    spans: list[str] = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(ref_text)
        seg = ref_text[start:end].strip()
        if seg:
            spans.append(seg)
    return spans


def _strip_enum_markers(ref_strings: list[str]) -> list[str]:
    """Strip printed list-numbering ("12. ", "[3] ") for NER parser input.

    The v4 GIANT checkpoint never learned bare dot-markers as O — it absorbs
    them into the adjacent field span ("1." → authors, "42." → title). Gated
    at the bibliography level: a numbered style numbers every entry, so only
    a marker on the majority of segments triggers stripping; a lone
    number-leading segment in an unnumbered bibliography stays verbatim.
    The LLM parse path keeps the markers — its prompt is built around a
    numbered-list contract (see ``ReferenceExtractor._parse_references_llm``).
    """
    marked = sum(1 for s in ref_strings if _ENTRY_NUMBERING_RE.match(s))
    if marked * 2 <= len(ref_strings):
        return _strip_roman_markers(ref_strings)
    # One entry is no evidence of a numbered list: an unpunctuated number is
    # its list number only as entry 1, else it opens the title ("24 Hours in
    # A&E (2011)").
    bare = _BARE_NUMBER_RE.match(ref_strings[0]) if len(ref_strings) == 1 else None
    if bare and int(bare.group(1)) != 1:
        return ref_strings
    return [
        _ENTRY_NUMBERING_RE.sub("", s, count=1)
        if _ENTRY_NUMBERING_RE.match(s)
        else _PARTICLE_NUMBERING_RE.sub("", s, count=1)
        for s in ref_strings
    ]


# A space-separated list number before a family name that opens on a lowercase
# particle ("11 van Nieuwenhuizen D, …", "4 de la Cruz M, …"). The shared
# numbering pattern takes "N " off only before a capital, so in a numbered
# bibliography the number would stay in front of the byline.
_PARTICLE_NUMBERING_RE = re.compile(
    r"^\s*\d{1,3}\s+(?=(?:(?:van|von|de|der|den|del|della|di|da|das|dos|du|la|le|ten|ter|al|el)"
    r"\s+)+[A-ZÀ-ÖØ-Þ])"
)


# A list number set off by a space alone ("12 Smith J"), not by "[ ]", "( )", "." or a dash.
_BARE_NUMBER_RE = re.compile(r"^\s*(\d{1,3})\s+(?![-–—])")

# A roman list number opening a reference ("IV. Bergasa, L.M., ...").
_ROMAN_ENTRY_RE = re.compile(r"^\s*([IVXLC]{1,7}|[ivxlc]{1,7})[.)]\s+")


def _strip_roman_markers(ref_strings: list[str]) -> list[str]:
    """Strip roman list numbering ("I.", "II.", ...) for NER parser input.

    Only for a bibliography numbered that way: a majority of segments open
    with a roman numeral and those numerals count up from I, so a lone author
    initial ("V. Lal") in an unnumbered list stays.
    """
    values = []
    for segment in ref_strings:
        match = _ROMAN_ENTRY_RE.match(segment)
        values.append(_roman_value(match.group(1)) if match else None)
    numbered = [value for value in values if value is not None]
    if len(numbered) * 2 <= len(ref_strings) or 1 not in numbered:
        return ref_strings
    steps = sum(1 for a, b in zip(numbered, numbered[1:], strict=False) if b == a + 1)
    if steps * 5 < (len(numbered) - 1) * 4:
        return ref_strings
    return [
        _ROMAN_ENTRY_RE.sub("", segment, count=1) if value is not None else segment
        for segment, value in zip(ref_strings, values, strict=True)
    ]


def _normalized_reference_identity(text: str) -> str:
    """Conservative exact-identity form; never used for title/fuzzy matching."""
    normalized = collapse_ws(unicodedata.normalize("NFKC", text)).strip()
    return _ENTRY_NUMBERING_RE.sub("", normalized, count=1).casefold()


def _locate_segment_spans(ref_text: str, segments: list[str]) -> tuple[tuple[int, int] | None, ...]:
    """Recover each exact source span independently, preserving partial evidence."""
    spans: list[tuple[int, int] | None] = []
    cursor = 0
    for segment in segments:
        start = ref_text.find(segment, cursor)
        if start < 0:
            # A duplicated tier can replay a span already passed. Preserve that
            # provenance when it is exactly locatable; otherwise abstain.
            start = ref_text.find(segment)
        if start < 0:
            spans.append(None)
            continue
        end = start + len(segment)
        spans.append((start, end))
        cursor = max(cursor, end)
    return tuple(spans)


def _segments_to_spans(ref_text: str, segments: list[str]) -> tuple[tuple[int, int], ...]:
    """Return every exact source offset available for *segments*, in order."""
    return tuple(span for span in _locate_segment_spans(ref_text, segments) if span is not None)


def _prepare_segment_candidates(
    ref_text: str,
    segments: list[str],
    located_spans: tuple[tuple[int, int] | None, ...],
    *,
    authoritative: bool = False,
) -> tuple[list[str], tuple[tuple[int, int], ...], float, tuple[str, ...]]:
    """Deduplicate identical source spans unless markup establishes distinct entries."""
    if len(segments) != len(located_spans):
        raise ValueError("segments and located_spans must stay positionally aligned")
    kept_segments: list[str] = []
    kept_spans: list[tuple[int, int]] = []
    reasons: set[str] = set()
    seen_spans: set[tuple[tuple[int, int], str]] = set()
    duplicate_count = 0
    located_count = 0
    for segment, span in zip(segments, located_spans, strict=True):
        if span is None:
            kept_segments.append(segment)
            continue
        start, end = span
        if start < 0 or end <= start or end > len(ref_text):
            kept_segments.append(segment)
            continue
        located_count += 1
        identity = _normalized_reference_identity(ref_text[start:end])
        key = (span, identity)
        if not authoritative and key in seen_spans:
            duplicate_count += 1
            reasons.add("duplicate_source_span")
            continue
        seen_spans.add(key)
        kept_segments.append(segment)
        kept_spans.append(span)

    if located_count == 0 and segments:
        reasons.add("source_offsets_unavailable")
    elif located_count < len(segments):
        reasons.add("source_offsets_partially_unavailable")
    duplicate_rate = duplicate_count / len(segments) if segments else 0.0
    return kept_segments, tuple(kept_spans), duplicate_rate, tuple(sorted(reasons))


def _source_character_coverage(ref_text: str, spans: tuple[tuple[int, int], ...]) -> float | None:
    if not ref_text:
        return None
    source_chars = len("".join(ref_text.split()))
    if not source_chars:
        return None
    if not spans:
        return 0.0
    n = len(ref_text)
    intervals = sorted(
        (max(0, start), min(n, end))
        for start, end in spans
        if start < end and end > 0 and start < n
    )
    if not intervals:
        return 0.0
    covered = 0
    cur_s, cur_e = intervals[0]
    for start, end in intervals[1:]:
        if start <= cur_e:
            if end > cur_e:
                cur_e = end
        else:
            covered += len("".join(ref_text[cur_s:cur_e].split()))
            cur_s, cur_e = start, end
    covered += len("".join(ref_text[cur_s:cur_e].split()))
    return min(1.0, covered / source_chars)


# A printed DOI marker followed by its identifier token. Used to deterministically
# recover a DOI the batched LLM parser under-emitted (residual #4) from the
# reference's OWN segment. The captured ``\S+`` stops at the first whitespace, so
# an OCR-damaged DOI (space inside the identifier, e.g. "10.1126/ science...")
# yields an invalid token that ``normalize_doi`` rejects. Line-wrapped DOIs are
# recovered by ``_rescue_wrapped_doi`` below, but only after this strict form
# has already failed.
_DOI_RESCUE_MARKER_RE = re.compile(
    r"(?:doi:|doi\.org/|https?://(?:dx\.)?doi\.org/)\s*(\S+)",
    re.IGNORECASE,
)

# Characters a printed DOI is built from. Anything else terminates the scan.
_DOI_BODY_CHAR_RE = re.compile(r"[-._;()/:A-Za-z0-9]")
# A DOI broken over two printed lines yields at most one gap; three tolerates a
# narrow column plus an OCR word-split without letting the scan run into the
# rest of the entry.
_DOI_WRAP_MAX_GAPS = 3


def _rescue_wrapped_doi(tail: str) -> str | None:
    """Rejoin a DOI broken across an OCR line wrap.

    Consulted only after the whitespace-free token fails normalize_doi, this rescue cannot change an already successful normalization; it can only recover a previously declined token.

    A wrap continues an identifier mid-token, so a gap is bridged only when the
    next character could continue the DOI (a digit or a lowercase letter). A
    capital, bracket, or punctuation starts a new field — author initials, a
    year, "In:" — and ends the scan.
    """

    pieces: list[str] = []
    gaps = 0
    index = 0
    length = len(tail)
    while index < length:
        char = tail[index]
        if _DOI_BODY_CHAR_RE.fullmatch(char):
            pieces.append(char)
            index += 1
            continue
        if not char.isspace():
            break
        gap_end = index
        while gap_end < length and tail[gap_end].isspace():
            gap_end += 1
        if gaps >= _DOI_WRAP_MAX_GAPS or gap_end >= length:
            break
        following = tail[gap_end]
        if not (following.isdigit() or (following.isalpha() and following.islower())):
            break
        gaps += 1
        index = gap_end
    if not gaps:
        return None
    return _clean_url_doi_token("".join(pieces))


# "Available online:" entries (MDPI/DG house style) print the DOI only inside a
# publisher URL path — degruyter.com/document/doi/<doi>/pdf,
# tandfonline.com/doi/full/<doi>, legacy Wiley /doi/<doi>/abstract. Requires an
# explicit /doi/ path marker; a bare 10.x token in an arbitrary URL (JSTOR
# stable ids) is never harvested.
_DOI_RESCUE_URL_PATH_RE = re.compile(
    r"/doi/(?:(?:abs|full|pdf|epdf|epub|html|document)/)?(10\.\d{4,9}/\S+)",
    re.IGNORECASE,
)

# Trailing render-format path segments after the DOI in publisher URLs.
_DOI_URL_PATH_SUFFIX_RE = re.compile(
    r"(?:/(?:abstract|full|pdf|epdf|epub|html|summary))+$",
    re.IGNORECASE,
)


def _clean_url_doi_token(token: str | None) -> str | None:
    """Strip URL fragment/query, render suffixes, and %-encoding from *token*."""
    if not token or not isinstance(token, str):
        return None
    cleaned = token.strip()
    # Strip URL #fragment unless it is a SICI check character ("...CO;2-#").
    if "#" in cleaned and not cleaned.endswith("-#"):
        cleaned = re.sub(r"(?<!-)#\S*$", "", cleaned)
    # Strip URL ?key=val query before checking render-format path suffixes; leave
    # non-query "?" (e.g. "10.1000/abc?def") intact.
    cleaned = re.sub(r"\?[A-Za-z_][\w.%-]*(?:=|%3D).*$", "", cleaned, flags=re.DOTALL)
    # Trim trailing prose punctuation before matching "$"-anchored format suffixes
    # (so "10.3389/fpsyg.2020.481176/full." strips "/full").
    cleaned = cleaned.rstrip(".,;:")
    cleaned = _DOI_URL_PATH_SUFFIX_RE.sub("", cleaned)
    return normalize_doi(unquote(cleaned))


# Bare printed DOI ("10.1038/s41586-020-2649-2") without an explicit "doi:" or
# "doi.org/" prefix, used as a last-resort fallback when neither the explicit
# marker nor a /doi/ URL path matched.
_DOI_RESCUE_BARE_RE = re.compile(r"(?<![\w/])(10\.\d{4,9}/\S+)")


def _rescue_doi_from_segment(segment: str | None) -> str | None:
    """Recover a DOI from a clean printed token in *segment*.

    Fires on a ``doi:``/doi.org marker, an explicit ``/doi/`` publisher URL
    path, or a bare ``10.xxxx/...`` identifier (validated through
    :func:`normalize_doi`), falling back to :func:`_rescue_wrapped_doi` when the
    printed DOI is broken across a line; never invents or repairs a damaged DOI
    otherwise. Intended as a last-resort fill when the parser returned
    ``doi=None`` or truncated a DOI despite a full DOI being printed — scoped
    to the single reference's own text so it cannot borrow a neighbour's DOI.
    """
    if not segment:
        return None
    m = _DOI_RESCUE_MARKER_RE.search(segment)
    if m:
        doi = _clean_url_doi_token(m.group(1))
        if doi:
            return doi
        wrapped = _rescue_wrapped_doi(segment[m.start(1) :])
        if wrapped:
            return wrapped
    m = _DOI_RESCUE_URL_PATH_RE.search(segment)
    if m:
        return _clean_url_doi_token(m.group(1))
    m = _DOI_RESCUE_BARE_RE.search(segment)
    if m:
        return _clean_url_doi_token(m.group(1))
    return None


# A whole ``url`` value that is a DOI resolver link. The optional spaces are a
# line wrap inside the printed host ("https://doi. org/10.…"); the missing
# "org/" is a misprint ("https://doi.10.1016/…"), still unambiguous because no
# host is named "doi.10.NNNN". The identifier itself must be one unbroken token
# running to the end of the value.
_DOI_RESOLVER_URL_RE = re.compile(
    r"^https?://\s?(?:dx\.\s?)?doi\.\s?(?:org\s?/\s?)?(10\.\d{4,9}/\S+)$",
    re.IGNORECASE,
)

# What marks a resolver-link identifier as carrying text that is not part of
# it: a second DOI glued on, a closing quote, a number glued on after a comma
# (a year or a page), or a query parameter. Each is legal inside a DOI but far
# more often printed text that ran into the link.
_URL_FIELD_DOI_GLUED_RE = re.compile(r"/.*10\.\d{4,9}/|['\"‘’“”]$|,\d+$|&[\w.-]+=")


def _rescue_doi_from_url_field(url: str | None) -> str | None:
    """Recover a DOI from a resolver link the parser filed under ``url``.

    A reference that prints its DOI only as a link can come back with the link
    as ``url`` and no ``doi``, most often when the printed link is broken by a
    line wrap: the segment rescue then finds no clean marker in the text. Fires
    only when the whole value is a resolver link; a publisher URL, or a link
    followed by other text, is declined. So is an identifier with other text
    glued on: a wrong DOI is worse than none, and nothing here repairs one.
    """
    if not url:
        return None
    m = _DOI_RESOLVER_URL_RE.match(url.strip())
    doi = _clean_url_doi_token(m.group(1)) if m else None
    if doi and _URL_FIELD_DOI_GLUED_RE.search(doi):
        return None
    return doi


# The number of an arXiv paper: "arXiv:2408.04667", "arXiv preprint arXiv:2301.07597",
# "arxiv.org/abs/2301.07597v2", "10.48550/arXiv.2301.07597", "CoRR abs/1412.6980", and
# the older "hep-th/9901001".
_ARXIV_REF_ID_RE = re.compile(
    r"(?:\barxiv\.org/(?:abs|pdf)/|\b10\.48550/arxiv\.|\barxiv(?:\s+preprint)?\s*(?::|,\s+abs/)?\s*|\bcorr,?\s+abs/)"
    r"(?P<id>\d{4}\.\d{4,5}(?:v\d+)?|[a-z-]+(?:\.[a-z]{2})?/\d{7}(?:v\d+)?)(?![\w/])",
    re.IGNORECASE,
)


def _arxiv_id_from_segment(segment: str | None) -> str | None:
    """The arXiv number that the reference prints, without its label.

    The parser rarely tags it where it stands in a DOI or a link. Two different
    numbers are two references run together, and give none.
    """
    found = [m.group("id") for m in _ARXIV_REF_ID_RE.finditer(segment or "")]
    papers = {re.sub(r"v\d+$", "", number.lower()) for number in found}
    return found[0] if len(papers) == 1 else None


# An author-date publication year in parentheses ("(2014)", "(2012a)",
# "(2014, March)"). It marks the end of the leading author block, so the text
# before it is the printed byline. Vancouver / numbered styles (bare year at the
# end, "(3)" issue markers) never match, so the author rescue declines on them
# rather than over-capturing the title/container.
_AUTHOR_YEAR_CUT_RE = re.compile(r"\(\s*(?:18|19|20)\d{2}[a-z]?\b")

# Guard: a rescued byline longer than this almost certainly captured a title or
# sentence rather than an author list.
_MAX_RESCUED_AUTHORS_LEN = 300


def _rescue_authors_from_segment(segment: str | None) -> str | None:
    """Recover the author byline from the head of a reference's own segment.

    Scoped to author-date references: cuts at the first parenthesized
    publication year and returns the verbatim text before it, normalized the
    same way an LLM-parsed author is (trailing ``.,`` stripped) so a rescued
    byline is indistinguishable from a parsed one. Declines — returns
    ``None`` — when there is no leading ``(YEAR)`` (Vancouver/numbered styles),
    when the prefix is empty (no printed byline), when it is implausibly long
    (a captured title), or when it carries no letters. Never fabricates; only
    consulted when the LLM emitted ``authors=None``.
    """
    if not segment:
        return None
    m = _AUTHOR_YEAR_CUT_RE.search(segment)
    if not m or m.start() == 0:
        return None
    candidate = segment[: m.start()].strip().rstrip(".,").strip()
    if not candidate or len(candidate) > _MAX_RESCUED_AUTHORS_LEN:
        return None
    if not any(c.isalpha() for c in candidate):
        return None
    return candidate


def _gbm_lock_for(segmenter) -> contextlib.AbstractContextManager:
    """Pure-NumPy TreeEnsemble bundles need no global lock; anything else keeps it."""
    from bibr.utils.gbm_bundle import TreeEnsemble

    if isinstance(getattr(segmenter, "model", None), TreeEnsemble):
        return contextlib.nullcontext()
    return LOCAL_INFERENCE_LOCK


def _page_range(ref_df: pd.DataFrame) -> tuple[int, int] | None:
    """First and last page of the located reference rows, or None without pages."""
    if "page_number" not in ref_df.columns:
        return None
    pages = pd.to_numeric(ref_df["page_number"], errors="coerce").dropna()
    if pages.empty:
        return None
    return int(pages.min()), int(pages.max())


def _in_column_order(ref_df: pd.DataFrame, contents: PaperContents) -> pd.DataFrame:
    """*ref_df* with the rows of every page that has one column from top to bottom.

    The layout model can read the foot of such a page before its head. With
    several columns the boxes do not give the order: those rows stay as they are.
    A row can also carry the box of the page its paragraph began on; only one on
    its own page counts.
    """
    if not {"text_id", "page_number"} <= set(ref_df.columns):
        return ref_df
    boxes: dict[tuple[int, int], tuple[float, float, float, float]] = {}
    for sentence in contents.sentences:
        for place in sentence.provenance or ():
            if place.bbox:
                boxes.setdefault((sentence.text_id, place.page_no), place.bbox)
    rows = [
        (page, boxes.get((text_id, page)), position)
        for position, (page, text_id) in enumerate(
            zip(ref_df["page_number"], ref_df["text_id"], strict=True)
        )
    ]
    ordered: list[int] = []
    for _page, group in groupby(rows, key=lambda row: row[0]):
        page_rows = list(group)
        page_boxes = {position: box for _, box, position in page_rows if box}
        if len(page_boxes) == len(page_rows):
            if max(box[0] for box in page_boxes.values()) < min(
                box[2] for box in page_boxes.values()
            ):
                page_rows.sort(key=lambda row: page_boxes[row[2]][1])
            else:
                from bibr.extract.ref_line_stream import _order_two_column_indices

                order = _order_two_column_indices(
                    [page_boxes[pos] for _, _, pos in page_rows],
                    [str(ref_df.iloc[pos]["text"]) for _, _, pos in page_rows],
                )
                if order is not None:
                    page_rows = [page_rows[i] for i in order[0]]
        ordered.extend(position for _, _, position in page_rows)
    return ref_df.iloc[ordered]


def _chunk(items: list, n: int):
    """Yield successive ``n``-sized chunks of *items*."""
    for i in range(0, len(items), max(1, n)):
        yield items[i : i + n]


def _is_degenerate_ref_failure(exc: BaseException) -> bool:
    """True when a ref-parse batch failed *degenerately* — the model timed out
    or ran to its output-token cap (``IncompleteOutputException``).

    Both are signatures of greedy decoding looping on the batch input (e.g. a
    repetitive APA-ellipsis author list), so the failure is deterministic and
    re-asking the identical prompt is futile — the caller should fall straight
    back to the NER parser instead of burning a retry (and the pipeline budget)
    on a re-loop. ``extract_references`` wraps the original error in
    ``UpstreamServiceError``, so unwrap ``original_error``/``__cause__`` layers
    before classifying.
    """
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, (TimeoutError, IncompleteOutputException)):
            return True
        # The NuExtract native backend reports its own output-cap truncation as
        # a ``NuExtractInvalidOutput`` with category "truncated" rather than an
        # Instructor exception. Same deterministic failure, so it earns the same
        # treatment: skip the futile identical re-ask and salvage / split / fall
        # back to NER. Duck-typed to keep the native client's heavy import out
        # of this module.
        if getattr(cur, "category", None) == "truncated":
            return True
        nxt = getattr(cur, "original_error", None)
        cur = nxt if isinstance(nxt, BaseException) else cur.__cause__
    return False


def _salvage_truncated_batch(exc: BaseException, offset: int) -> list[PaperReferenceLLM]:
    """Recover the complete leading references from a truncated batch completion.

    When a batch fails degenerately by running to its output-token cap, its raw
    completion usually holds many complete leading JSON objects before the cut.
    This validates those against ``PaperReferenceLLM`` and returns the maximal
    prefix that is *positionally aligned* with the input batch — object ``j`` is
    kept only while its model-emitted ``index`` equals ``offset + j`` (the same
    contiguous-numbering contract :meth:`LLMClient.extract_references` trusts).
    The walk stops at the first object whose index breaks that run or fails
    validation, so the caller can treat the remaining ``batch[k:]`` as un-parsed
    and route only it to retry / NER fallback. Returns ``[]`` (no salvage) when
    the raw text is unavailable or the first object is already misaligned, in
    which case the caller's existing degenerate handling is unchanged.
    """
    raw = incomplete_output_text(exc)
    if not raw:
        return []
    salvaged: list[PaperReferenceLLM] = []
    for j, obj in enumerate(salvage_array_objects(raw, "references")):
        if not isinstance(obj, dict) or obj.get("index") != offset + j:
            break
        try:
            salvaged.append(PaperReferenceLLM.model_validate(obj))
        except ValidationError:
            break
    return salvaged


def _is_in_press(year_str: str | None) -> bool:
    """True if the text (a year field or a whole reference) prints an
    'in press' / 'forthcoming' / etc. status; see ``_IN_PRESS_RE``."""
    return bool(year_str and _IN_PRESS_RE.search(year_str))


def _parse_year(year_str: str | None) -> int | None:
    """Parse a year string to int, returning None on failure or 'in press'."""
    if not year_str:
        return None
    if _IN_PRESS_RE.search(year_str):
        return None
    # Strip letter suffixes like "2020a"
    cleaned = re.sub(r"[a-zA-Z]+$", "", year_str.strip())
    try:
        return int(cleaned)
    except (ValueError, TypeError):
        return None


def _expand_compact_last_page(first_page: str | None, last_page: str | None) -> str | None:
    """Expand a bibliographic compact page range ("782-92" → last_page "792").

    MDPI (and Vancouver-style) references drop the shared prefix from the end
    page; the LLM parses the printed digits verbatim. Prefix-fill from
    ``first_page`` when ``last_page`` is numeric, shorter, and smaller — and
    only when the expanded value actually moves the range forward.
    """
    if not first_page or not last_page:
        return last_page
    fp, lp = str(first_page).strip(), str(last_page).strip()
    # isdecimal, not isdigit: superscript and circled digits ("4²", "①") are
    # digits that int() rejects.
    if not (fp.isdecimal() and lp.isdecimal()):
        return last_page
    if len(lp) >= len(fp) or int(lp) >= int(fp):
        return last_page
    expanded = fp[: len(fp) - len(lp)] + lp
    return expanded if int(expanded) > int(fp) else last_page


# Combined "N(M)" volume/issue form, e.g. "21(4)", "55(7)", "12(4-5)".  The
# inner group allows digit ranges and alphanumerics (e.g. "S1") but the outer
# volume must be purely numeric so we never mis-split a year or page span.
_VOL_ISSUE_RE = re.compile(r"^(\d+)\s*\(\s*([0-9A-Za-z/\-–—]+)\s*\)$")
# Same form with the closing paren cut off — the parser regularly ends the span
# mid-issue on Vancouver tails ("2021;236(6" from the printed "236(6):…").
_VOL_ISSUE_TRUNC_RE = re.compile(r"^(\d+)\s*\(\s*([0-9A-Za-z/\-–—]+)$")
# Vancouver "<YEAR>;" delimiter swallowed into the start of a volume/issue span.
_YEAR_PREFIX_RE = re.compile(r"^\s*(?:19|20)\d{2}\s*[;:]\s*")
# Bib-punctuation noise to trim from short numeric spans (volume/issue/pages).
# Parentheses are excluded here so the "N(M)" split can run first.
_BIB_FIELD_TRIM = " \t,;:."


def _clean_bib_field(value: str | None, *, strip_parens: bool = True) -> str | None:
    """Trim trailing/leading bib-punctuation noise from a short field span.

    Also drops a leading Vancouver ``<YEAR>;`` the parser swallowed into the
    span ("2021;236(6" → "236(6"); a bare year-like volume has no delimiter
    after it and is left alone.
    """
    if not isinstance(value, str):
        return value
    chars = _BIB_FIELD_TRIM + "()[]" if strip_parens else _BIB_FIELD_TRIM
    return _YEAR_PREFIX_RE.sub("", value).strip(chars) or None


def _split_vol_issue(volume: str | None, issue: str | None) -> tuple[str | None, str | None]:
    """Normalize the (volume, issue) pair from a NER parse.

    Strips trailing punctuation the parser left attached ("25," → "25") and
    splits a combined ``N(M)`` that landed whole in either span ("21(4)," →
    volume "21", issue "4"). Pure string logic; no segment lookup.
    """
    # First test for a combined form, trimming only outer separators (NOT the
    # parens) so the "N(M)" pattern is still intact.
    candidates = (
        _clean_bib_field(volume, strip_parens=False),
        _clean_bib_field(issue, strip_parens=False),
    )
    for pattern in (_VOL_ISSUE_RE, _VOL_ISSUE_TRUNC_RE):
        for cand in candidates:
            if cand:
                m = pattern.match(cand)
                if m:
                    return m.group(1), (m.group(2).strip() or None)
    # No combined form: just clean each field (parens included now).
    return _clean_bib_field(volume), _clean_bib_field(issue)


def _backfill_issue(issue: str | None, volume: str | None, segment: str) -> str | None:
    """Recover an issue number the LLM dropped from the printed "vol(issue)".

    The reference segment retains the printed form ("Psychophysiology, 55(7),")
    even when the parsed ``issue`` came back null. Only fills a confirmed
    ``{volume}(<digits>)`` match anchored on the known volume — supplements,
    bare volumes, and parenthesized years never match.
    """
    if issue is not None or not volume or not segment:
        return issue
    vol = re.escape(str(volume).strip())
    m = re.search(rf"\b{vol}\s*\(\s*(\d+(?:\s*[–—-]\s*\d+)?)\s*\)", segment)
    return m.group(1).strip() if m else None


def _normalize_vol_issue(
    volume: str | None, issue: str | None, segment: str
) -> tuple[str | None, str | None]:
    """Full (volume, issue) normalization for the NER parse path: clean +
    split a combined ``N(M)`` first, then segment-anchored issue backfill."""
    vol, iss = _split_vol_issue(volume, issue)
    iss = _backfill_issue(iss, vol, segment)
    return vol, iss


# A thesis word. "thesis" stands alone or closes a compound ("Masterthesis"):
# "hypothesis" and "synthesis" name no thesis, nor does "micro-TESE".
_THESIS_RE = re.compile(
    r"dissertation|\b(?-i:[Dd]iss)(?:\.| abstr)"
    r"|\b(?:(?:phd|doctoral|master|bachelor|diploma)s?)?thes[ie]s\b"
    r"|\b(?:tesis|(?-i:[Tt]ese)|thèse|dissertação|habilitationsschrift"
    r"|(?:doktor|diplom|magister|master)arbeit)\b",
    re.IGNORECASE,
)
# Journals called "Proceedings", also for an entry printed without volume or pages.
_PROCEEDINGS_JOURNAL_RE = re.compile(
    r"\bproceedings of (?:the )?(?:national academy|royal society|nutrition society|ieee\W*$)"
    r"|\bmayo clinic proceedings\b",
    re.IGNORECASE,
)
# A venue that is no journal even with a volume and pages: a meeting (its word,
# number, year or name: "Proceedings of the ACL", "Proceedings of Interspeech")
# or its series, a list of dissertations, a preprint server, a series of reports.
_NO_JOURNAL_RE = re.compile(
    r"\b(?:conf(?:erences?)?|workshops?|symp(?:osi(?:um|a))?|congress|convention|meetings?"
    r"|spie|pmlr|lecture notes|proceedings in|\d+(?:st|nd|rd|th)|(?:19|20)\d\d)\b"
    r"|\bproceedings of (?:(?!the\b)|the (?:international|cognitive science|human factors"
    r"|(?-i:(?!(?:IEEE|IEE|IRE)\W*$|ACM on\b)[A-Z]{3,}))\b)"
    r"|\b(?:diss(?:ertation|\.? abstr)|preprint|ssrn|working paper|tech(?:nical|\.) rep)|rxiv\b",
    re.IGNORECASE,
)
# A chapter's entry names the editors of the book or opens a part on "In:"
# ("Fitting In: …" is a title, "Louis ED," an author).
_CHAPTER_RE = re.compile(r"(?<![a-z]\s)\bIn\s*:|\((?:[Ee]ds?|[Hh]rsg)\b|, Eds?\.;")


def _is_journal_article(
    container: str | None, volume: str | None, first_page: str | None, bib_text: str
) -> bool:
    """True when the printed venue is a journal, whatever words the title has:
    a venue with a volume and a page or article number, or one of the journals
    called "Proceedings"."""
    if not container:
        return False
    if _PROCEEDINGS_JOURNAL_RE.search(container):
        return True
    return bool(
        volume
        and first_page
        and not _NO_JOURNAL_RE.search(container)
        and not _CHAPTER_RE.search(bib_text)
    )


def _infer_bibtype(
    container: str | None,
    isbn: str | None,
    bib_text: str,
    crossref_type: str | None = None,
    *,
    volume: str | None = None,
    first_page: str | None = None,
) -> str | None:
    """Infer reference type from available fields.

    Returns a ``BibType`` value string (v6.0 taxonomy).
    Uses ``migrate_bib_type`` for Crossref type mapping.
    """
    if crossref_type:
        return migrate_bib_type(crossref_type)

    if isbn:
        return BibType.BOOK.value
    if _is_journal_article(container, volume, first_page, bib_text):
        return BibType.JOURNAL_ARTICLE.value
    text_lower = bib_text.lower()
    if any(kw in text_lower for kw in ("proceedings", "conference", "workshop", "symposium")):
        return BibType.CONFERENCE_PAPER.value
    if _THESIS_RE.search(bib_text):
        return BibType.THESIS.value
    if any(kw in text_lower for kw in ("preprint", "arxiv", "biorxiv", "medrxiv", "ssrn")):
        return BibType.PREPRINT.value
    if any(kw in text_lower for kw in ("technical report", "working paper", "tech. rep.")):
        return BibType.REPORT.value
    # "in:" as a word: "pain:" and "Berlin:" mark no chapter.
    if (
        "chapter" in text_lower
        or re.search(r"\bin:", text_lower)
        or (container and _CHAPTER_RE.search(bib_text))
    ):
        return BibType.BOOK_CHAPTER.value
    if container:
        return BibType.JOURNAL_ARTICLE.value
    return None


# Vancouver/medical journal tail: "<Container> <YEAR>;<VOL>[(<ISS>)][:<PAGES>].".
# The year sits immediately before a ';' or ':' — a delimiter APA (parenthesized
# year) and other styles never place right after the year — so these anchors are
# inherently Vancouver-scoped and cannot fire on a parenthesized/comma-delimited
# year. The trailing "[eE]?\d" requires a volume/article-id token after the
# delimiter, rejecting a mid-title "…2020: a review." false positive.
_VANCOUVER_YEAR_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})\s*[;:]\s*[eE]?\d")
# Container = the capitalized journal-abbreviation run immediately before the year,
# anchored on the title-ending "[.?!] " so a capitalized title fragment is never grabbed.
# Tokens are capitalized words, optionally joined by " & " ("Work & Stress").
_VANCOUVER_CONTAINER_RE = re.compile(
    r"[.?!]\s+([A-Z][A-Za-z]*(?:\s+(?:&\s+)?[A-Z][A-Za-z]*)*)\s+(?:19|20)\d{2}\s*[;:]\s*[eE]?\d"
)
# Full numeric tail: "<YEAR>;<VOL>[(<ISS>)][:<FIRST>[-<LAST>]]". Page tokens allow
# a letter prefix ("S163", "e015981") and an article-id dot ("1222.e1221"), which
# is how these journals print them. The volume stays purely numeric.
_VANCOUVER_TAIL_RE = re.compile(
    r"(?<!\d)((?:19|20)\d{2})\s*;\s*"  # <YEAR>;
    r"(\d+)"  # volume
    r"(?:\s*\(\s*([^()]{1,24}?)\s*\))?"  # optional (issue)
    r"(?:\s*:\s*"  # optional :pages
    r"([A-Za-z]?\d+(?:\.[A-Za-z]?\d+)?)"
    r"(?:\s*[-–—]\s*([A-Za-z]?\d+))?"
    r")?"
)


def _match_vancouver_tail(fields: dict[str, Any], segment: str) -> re.Match[str] | None:
    """Pick the printed numeric tail this reference's fields belong to.

    Requires an issue or a page after the volume: a bare ``<YEAR>; <N>`` also
    matches book-chapter page spans ("Springer; 2019; 45-52"), where ``N`` is a
    page and not a volume. When the parser already emitted a volume or a year,
    the tail must agree with it — a disagreement means the anchor belongs to
    some other number in the segment, so we fill nothing.
    """
    matches = [m for m in _VANCOUVER_TAIL_RE.finditer(segment) if m.group(3) or m.group(4)]
    if not matches:
        return None
    volume = str(fields.get("volume") or "").strip()
    if volume:
        return next((m for m in matches if m.group(2) == volume), None)
    year = fields.get("year")
    if year:
        return next((m for m in matches if m.group(1) == str(year)), None)
    return matches[0]


def _is_lumped_span(value: Any, segment: str, match: re.Match[str], *groups: int) -> bool:
    """True when ``value`` is unset, or is an undecomposed printed run itself.

    The parser sometimes returns a whole tail run as one span (issue
    ``"368(6469):339-342"``, last_page ``"118–25"``). Replacing a value that is
    byte-identical (modulo whitespace) to the printed run starting at one of
    ``groups`` cannot destroy a correct field — no real issue or page number
    contains the delimiters that follow it.
    """
    if not value:
        return True
    flat = "".join(str(value).split())
    return any(
        match.start(g) >= 0 and flat == "".join(segment[match.start(g) : match.end()].split())
        for g in groups
    )


def _backfill_vancouver_numbers(fields: dict[str, Any], segment: str) -> None:
    """Decompose the Vancouver numeric tail into volume/issue/first/last page.

    Fill-only: a field the parser already populated survives untouched, except
    when it holds the undecomposed span (see ``_is_lumped_span``). Interim
    measure for a ref-parse training-distribution gap — the v4.5-gold parser was
    APA-heavy and tagged this tail ``O``.
    """
    match = _match_vancouver_tail(fields, segment)
    if match is None:
        return
    _, volume, issue, first_page, last_page = match.groups()
    if not fields.get("volume"):
        fields["volume"] = volume
    if issue and _is_lumped_span(fields.get("issue"), segment, match, 2, 3):
        fields["issue"] = issue
    if not first_page:
        return
    if _is_lumped_span(fields.get("first_page"), segment, match, 2, 3, 4):
        fields["first_page"] = first_page
    if not last_page or str(fields["first_page"]).strip() != first_page:
        # A first page the parser read differently means the tail is not the
        # range this reference printed — don't pair a last page onto it.
        return
    if _is_lumped_span(fields.get("last_page"), segment, match, 2, 3, 4, 5):
        fields["last_page"] = last_page


def _backfill_vancouver_tail(fields: dict[str, Any], segment: str | None) -> None:
    """Recover dropped fields from a Vancouver journal-tail segment.

    Fills only what the parser left null (never overrides), verbatim from the printed
    ``<Container> <YEAR>;<VOL>(<ISS>):<PAGES>`` tail. The ``<YEAR>[;:]`` anchor is
    Vancouver-specific, so this is a no-op on APA/other styles. Year prefers the value
    immediately before the already-parsed volume (highest precision), else the first
    journal anchor; the numeric tail is then decomposed into volume/issue/pages.
    """
    if not segment:
        return
    if not fields.get("year") and not _IN_PRESS_RE.search(segment):
        year: int | None = None
        volume = fields.get("volume")
        if volume:
            m = re.search(
                rf"(?<!\d)((?:19|20)\d{{2}})\s*[;:]\s*{re.escape(str(volume))}\b", segment
            )
            if m:
                year = int(m.group(1))
        if year is None:
            m = _VANCOUVER_YEAR_RE.search(segment)
            if m:
                year = int(m.group(1))
        if year is not None:
            fields["year"] = year
    if not fields.get("container"):
        m = _VANCOUVER_CONTAINER_RE.search(segment)
        if m:
            fields["container"] = m.group(1)
    _backfill_vancouver_numbers(fields, segment)


# One end of a printed page range. A letter prefix ("S163", "e0123") and an
# article-id dot ("1222.e1221") are how journals print them; the volume/issue
# span never carries either.
_PAGE_NUMBER = r"[A-Za-z]?\d+(?:\.[A-Za-z]?\d+)?"
# A whole "<FIRST>-<LAST>" run that landed in one page field.
_PAGE_RANGE_SPLIT_RE = re.compile(rf"^\s*({_PAGE_NUMBER})\s*[-–—]\s*({_PAGE_NUMBER})\s*$")
# The anchor may not be the tail of a longer token (a DOI's "021-02446", an
# ISSN, a year range "2010-2015" glued to a word) nor sit inside a volume
# "12(3-4)" span, and the partner must end the run — so a hyphenated
# identifier ("s12872-021-02446-z") never yields a page.
_PAGE_RANGE_BOUNDARY_BEFORE = r"(?<![\w./(-])"
_PAGE_RANGE_BOUNDARY_AFTER = r"(?![\w/-])"


def _page_range_partner(anchor: str, segment: str, *, anchor_is_first: bool) -> str | None:
    """The other end of the one printed page range that starts (or ends) with ``anchor``.

    ``None`` when the segment prints no such range, or more than one distinct
    candidate (a volume span and a page span sharing a number): an ambiguous
    anchor must fill nothing, because a wrong page is worse than a missing one.
    """
    token = re.escape(anchor)
    if anchor_is_first:
        pattern = rf"{_PAGE_RANGE_BOUNDARY_BEFORE}{token}\s*[-–—]\s*({_PAGE_NUMBER}){_PAGE_RANGE_BOUNDARY_AFTER}"
    else:
        pattern = rf"{_PAGE_RANGE_BOUNDARY_BEFORE}({_PAGE_NUMBER})\s*[-–—]\s*{token}{_PAGE_RANGE_BOUNDARY_AFTER}"
    candidates = set(re.findall(pattern, segment))
    return candidates.pop() if len(candidates) == 1 else None


def _backfill_page_range(fields: dict[str, Any], segment: str | None) -> None:
    """Complete a half-emitted page range, fill-only.

    Both parsers drop one end of a range: the CRF tags ``PAGE_RANGE_END``
    without a start (audit M9: 421 of 5,071 val120 references), and the LLM
    returns ``first_page`` alone on a compact "339-42". Three repairs, none of
    which overwrites a populated field with a different value:

    * a whole range lumped into one page field ("41–49") is split, and a
      ``last_page`` that repeats the emitted ``first_page`` ("118–25") keeps
      only its own end;
    * a missing ``last_page`` is read from the segment anchored on the emitted
      ``first_page``, and a missing ``first_page`` from the emitted
      ``last_page`` — only when the segment prints exactly one such range.

    Runs before the compact-range expansion, which then turns "339"/"42" into
    "339"/"342" as it always did.
    """
    first = str(fields.get("first_page") or "").strip()
    last = str(fields.get("last_page") or "").strip()
    if last and (not first or last.startswith(first)):
        m = _PAGE_RANGE_SPLIT_RE.match(last)
        if m and (not first or m.group(1) == first):
            fields["first_page"], fields["last_page"] = m.group(1), m.group(2)
            return
    if first and not last:
        m = _PAGE_RANGE_SPLIT_RE.match(first)
        if m:
            fields["first_page"], fields["last_page"] = m.group(1), m.group(2)
            return
    if not segment or bool(first) == bool(last):
        return
    if first:
        partner = _page_range_partner(first, segment, anchor_is_first=True)
        if partner:
            fields["last_page"] = partner
    else:
        partner = _page_range_partner(last, segment, anchor_is_first=False)
        if partner:
            fields["first_page"] = partner


def _read_prefixed_locator(fields: dict[str, Any]) -> None:
    """Keep an article number whole.

    A parser (or ``_backfill_page_range``) that splits "e00376-18" at the
    hyphen leaves first_page "e00376" and last_page "18": an ASM article number
    and its year suffix, not a page range. A letter-prefixed first page followed
    by a shorter bare number is read by :func:`read_prefixed_locator`; when it
    is one article number, that number is kept whole as first_page with no
    last_page. An abbreviated prefixed range ("S163"/"9") keeps the last page
    as printed.
    """
    first = str(fields.get("first_page") or "").strip()
    last = str(fields.get("last_page") or "").strip()
    if not (first and last):
        return
    pair = read_prefixed_locator(first, last)
    if pair is not None and pair.last is None:
        fields["first_page"], fields["last_page"] = pair


_PROSE_FIELDS = ("title", "authors", "editors", "container", "publisher", "series", "edition")
_LINE_BREAK_RE = re.compile(r"[\n\r\t]")


def _finalize_reference_fields(fields: dict[str, Any], segment: str | None) -> dict[str, Any]:
    """Strategy-independent reference finalize shared by every parse path.

    DOI rescue: a clean printed doi:/doi.org token in the ref's own segment
    covers a DOI the parser under-emitted, but never overrides an emitted one;
    failing that, a resolver link the parser filed under ``url`` gives the DOI.
    A printed arXiv number fills an empty ``arxiv``.
    Also completes a half-emitted page range from the segment, expands compact
    last pages ("782-92" → "792"), backfills a dropped Vancouver year/container
    from the segment, and migrates/infers ``bib_type``.
    Parser-specific steps (issue handling, author rescue) stay in each parse path.
    A line break the segment carries (a reference wrapped across a column or
    page) is a space in the text fields.
    """
    for key in _PROSE_FIELDS:
        value = fields.get(key)
        if isinstance(value, str) and _LINE_BREAK_RE.search(value):
            fields[key] = collapse_ws(value) or None
    _backfill_vancouver_tail(fields, segment)
    _backfill_page_range(fields, segment)
    _read_prefixed_locator(fields)
    if fields.get("year") is not None and not fields.get("year_suffix") and segment:
        suffixes = set(re.findall(rf"(?<!\d){fields['year']}([a-z])(?!\w)", segment))
        if len(suffixes) == 1:
            fields["year_suffix"] = suffixes.pop()
    emitted_doi = _clean_url_doi_token(fields.get("doi"))
    rescued_doi = _rescue_doi_from_segment(segment)
    if (
        emitted_doi
        and rescued_doi
        and rescued_doi.lower().startswith(emitted_doi.lower())
        and len(rescued_doi) > len(emitted_doi)
    ):
        # The NER parser's 256-token window can amputate a DOI mid-token;
        # when the segment's clean DOI strictly extends the emitted prefix,
        # keep the complete identifier.
        fields["doi"] = rescued_doi
    else:
        fields["doi"] = emitted_doi or rescued_doi or _rescue_doi_from_url_field(fields.get("url"))
    fields["arxiv"] = fields.get("arxiv") or _arxiv_id_from_segment(segment)
    fields["last_page"] = _expand_compact_last_page(
        fields.get("first_page"), fields.get("last_page")
    )
    fields["bib_type"] = migrate_bib_type(
        fields.get("bib_type")
        or _infer_bibtype(
            fields.get("container"),
            None,
            segment or fields.get("title") or "",
            volume=fields.get("volume"),
            first_page=fields.get("first_page"),
        )
    )
    return fields


def _quoted_title_reference(citation: str) -> PaperReference | None:
    """The reference for a note citation the tagger found nothing in, when
    the citation opens on a quoted title: that title and its year."""
    found = quoted_title(citation)
    if found is None:
        return None
    title, year = found
    fields = {"bib_id": 1, "title": title, "year": year}
    fields |= dict.fromkeys(("authors", "container", "volume", "first_page"))
    return PaperReference.model_validate(_finalize_reference_fields(fields, citation))


def _decision_reference(citation: str) -> PaperReference | None:
    """The reference for a note citation that opens on a court decision: the
    decision as title and the year of its date. The tagger reads a decision
    ("Civ. 1re, 16 juill. 1998, D. 1999. 306") as no work at all."""
    found = legal_decision(citation)
    if found is None:
        return None
    title, year = found
    fields = {"bib_id": 1, "title": title, "year": year}
    fields |= dict.fromkeys(("authors", "container", "volume", "first_page"))
    return PaperReference.model_validate(_finalize_reference_fields(fields, title))


def _classical_reference(citation: str) -> PaperReference | None:
    """The reference for an undated note citation of a classical work by book
    and chapter ("Plinio, Historia Natural, V, 45"): its author and work."""
    found = classical_work(citation)
    if found is None:
        return None
    authors, title = found
    fields = {"bib_id": 1, "title": title, "authors": authors, "year": None}
    fields |= dict.fromkeys(("container", "volume", "first_page"))
    return PaperReference.model_validate(_finalize_reference_fields(fields, title))


def _year_led_title_reference(ref: PaperReference, citation: str) -> PaperReference | None:
    """*ref* with the title the tagger lost to the year it opens on: of
    "…, 1977 Consumer Credit Survey (Board of Governors …, 1978)" it reads
    1977 as the year and the rest of the title as the container."""
    found = year_led_title(citation)
    if found is None or ref.year is None:
        return None
    title, year = found
    lead, _, rest = title.partition(" ")
    if lead != str(ref.year):
        return None
    fields = ref.model_dump()
    if (fields.get("container") or "").startswith(rest):
        fields["container"] = None
        fields["bib_type"] = None
    fields |= {"title": title, "year": year}
    return PaperReference.model_validate(_finalize_reference_fields(fields, title))


# Prefix placed in ``PaperReference.note`` for numbered references where NER
# yielded neither title nor authors (even after ``lone_container_as_title``).
# Preserving the slot retains numbered bibliography cardinality so downstream
# numeric citation links never shift off-by-one. ``extract`` takes it off again.
_UNRESOLVED_NER_SLOT_PREFIX = "[unresolved_ner_slot"
_UNRESOLVED_NER_SLOT_RE = re.compile(r"^\[unresolved_ner_slot(?:\s+#\d+)?\]\s*")
_BARE_LOCATOR_FRAGMENT_RE = re.compile(
    r"^(?:[cppsСс]\.?\s*\d+(?:\s*[-–—]\s*\d+)?\.?|pp?\.?\s*\d+(?:\s*[-–—]\s*\d+)?\.?)$",
    re.IGNORECASE,
)
_UNRESOLVED_SLOT_MIN_CHARS = 20

# Truncation tail-recovery helpers for >256-token references (e.g. consortium
# author lists) parsed through OnnxRefParser / RefParser.
_TRUNCATED_TAIL_MIN_CHARS = 600
_TAIL_URL_OR_DOI_RE = re.compile(
    r"https?://\S+|www\.\S+|(?:doi:\s*)?10\.\d{4,9}/\S+",
    re.IGNORECASE,
)
_TAIL_ACCESS_DATE_RE = re.compile(
    r"(?:accessed|retrieved|cited|downloaded|visited|consultado|abgerufen|acesso)"
    r"[^.;)\]]{0,40}?(?:1[5-9]|20)\d{2}",
    re.IGNORECASE,
)
_TAIL_PAREN_YEAR_RE = re.compile(
    r"\(\s*(14[5-9]\d|1[5-9]\d{2}|20\d{2})[a-z]?(?:\s*[,;][^)]{0,24})?\s*\)"
)
_TAIL_VANCOUVER_YEAR_RE = re.compile(
    r"(?<!\d)(14[5-9]\d|1[5-9]\d{2}|20\d{2})[a-z]?\s*[;:]\s*(?:[eE]?\d|Suppl\b|S\d)",
    re.IGNORECASE,
)
_TAIL_DELIMITED_YEAR_RE = re.compile(
    r"(?:^|[.,;:\s])(14[5-9]\d|1[5-9]\d{2}|20\d{2})[a-z]?(?=[.,;\s)\]]|$)"
)
_TAIL_MERGE_FIELDS = (
    "title",
    "container",
    "year",
    "volume",
    "issue",
    "first_page",
    "last_page",
    "doi",
    "url",
    "publisher",
    "editors",
    "edition",
    "arxiv",
    "pmid",
    "series",
    "access_date",
    "note",
)


def _tail_slice_for_ner(text: str, max_seq_len: int) -> str:
    """Return a word-aligned tail slice sized to fit inside *max_seq_len* tokens."""
    budget = max(800, min(max_seq_len * 3, 1800))
    if len(text) <= budget:
        return text
    cut = len(text) - budget
    space = text.find(" ", cut)
    if 0 <= space < len(text) - 20:
        cut = space + 1
    return text[cut:].strip()


def _rescue_year_from_tail(segment: str | None) -> int | None:
    """Recover a plausible 4-digit publication year from a truncated reference tail."""
    if not segment or _is_in_press(segment):
        return None
    cleaned = _TAIL_ACCESS_DATE_RE.sub(" ", _TAIL_URL_OR_DOI_RE.sub(" ", segment))
    for pattern in (_TAIL_PAREN_YEAR_RE, _TAIL_VANCOUVER_YEAR_RE):
        matches = pattern.findall(cleaned)
        if matches:
            year = int(matches[-1])
            if 1450 <= year <= 2099:
                return year
    matches = _TAIL_DELIMITED_YEAR_RE.findall(cleaned)
    if matches:
        year = int(matches[-1])
        if 1450 <= year <= 2099:
            return year
    return None


def _is_preserved_unresolved_slot(ref: PaperReference) -> bool:
    """Whether *ref* is a degraded numbered slot preserved to prevent bib_id drift."""
    return bool(ref.note and ref.note.startswith(_UNRESOLVED_NER_SLOT_PREFIX))


def _unresolved_slot_raw_text(ref: PaperReference) -> str:
    """Return the raw marker-stripped text carried by an unresolved numbered slot."""
    if not _is_preserved_unresolved_slot(ref) or not ref.note:
        return ""
    return _UNRESOLVED_NER_SLOT_RE.sub("", ref.note, count=1).strip()


_ORCID_ENTRY_URL_RE = re.compile(
    r"^(?:https?://)?orcid\.org/\d{4}-\d{4}-\d{4}-\d{3}[\dX]/?$", re.IGNORECASE
)
_ANY_ENTRY_URL_RE = re.compile(r"https?://\S+|\borcid\.org/\S+", re.IGNORECASE)


def _is_orcid_only_non_reference(ref: PaperReference) -> bool:
    """An entry without a year or bibliographic metadata whose links are all ORCID iDs.

    Some journals print a block of author ORCID links right before the reference list
    (e.g. ``Bariki Mchome http://orcid.org/0000-0002-...``); those are author identifiers,
    not cited works. Entries that carry a genuine work title or publisher are kept even
    when undated and accompanied by an ORCID link.
    """
    if (
        ref.year is not None
        or ref.is_in_press
        or ref.doi
        or ref.container
        or ref.volume
        or ref.first_page
        or ref.arxiv
        or ref.publisher
    ):
        return False
    combined = " ".join(part for part in (ref.url, ref.title, ref.authors) if part)
    urls = [m.rstrip(".,;)]") for m in _ANY_ENTRY_URL_RE.findall(combined)]
    if not urls or not all(_ORCID_ENTRY_URL_RE.fullmatch(u) for u in urls):
        return False
    raw_title = _ANY_ENTRY_URL_RE.sub(" ", ref.title or "")
    title_words = [
        word
        for word in re.findall(r"[a-z0-9]+", raw_title.lower())
        if word not in {"orcid", "id", "ids"}
    ]
    if not title_words:
        return True
    author_words = set(re.findall(r"[a-z0-9]+", (ref.authors or "").lower()))
    return bool(author_words) and set(title_words).issubset(author_words)


def _is_stub_reference(ref: PaperReference) -> bool:
    """A reference carrying neither a title nor authors — nothing to match on.

    Preserved unresolved numbered NER slots are retained so numbered
    bibliography cardinality and downstream numeric citation links never
    shift off-by-one. Yearless author-ORCID directory lines are dropped too.
    """
    if _is_preserved_unresolved_slot(ref):
        return False
    if _is_orcid_only_non_reference(ref):
        return True
    return not (ref.title or "").strip() and not (ref.authors or "").strip()


def _sequence_references(refs: list[PaperReference]) -> list[PaperReference]:
    """Drop stubs and assign dense IDs to a list without native source positions."""
    kept = [ref for ref in refs if not _is_stub_reference(ref)]
    for i, ref in enumerate(kept, start=1):
        ref.bib_id = i
    return kept


# Leading run of ≥3 dash-like characters (em/en dash, horizontal bar, figure
# dash, hyphen-minus), each optionally trailed by whitespace, anchored at the
# start of the author byline. Matches the printed "same author as the entry
# above" convention (———, — — —, ---) while leaving a stray one/two-char hyphen
# in a real name alone. OCR often renders an em-dash run as ASCII hyphens, so
# the class includes U+002D.
_REPEAT_AUTHOR_RE = re.compile(r"^\s*(?:[‒–—―-]\s*){3,}")


def _resolve_repeated_authors(refs: Sequence[PaperReference | None]) -> None:
    """Expand the em-dash "same author as previous entry" placeholder in place.

    Chicago / older-APA / many economics & humanities bibliographies replace a
    repeated author byline with a run of dashes ("———.", "— — —", "——— and
    Fischer") meaning "same author(s) as the entry above". Both parse paths (NER
    and LLM) extract the author span verbatim, so the placeholder survives into
    ``authors`` — useless for xref/Crossref matching.

    Replaces the leading dash-run with the *previous* reference's resolved
    authors, preserving any trailing coauthors ("——— and Fischer" → "Chami, R.
    and Fischer"). Chained dittos follow the resolved chain. Resolution uses only
    the preceding in-document reference (never external enrichment), so it keeps
    the ground-truth contract. A ditto with no resolvable predecessor — the first
    reference, or one whose immediate predecessor has no author — is left
    verbatim rather than borrowing further up the list.
    """
    prev: str | None = None
    for ref in refs:
        if ref is None:
            prev = None
            continue
        authors = (ref.authors or "").strip()
        m = _REPEAT_AUTHOR_RE.match(authors) if authors else None
        if m is None:
            # A real byline (or an author-less entry) sets / breaks the chain.
            prev = authors or None
            continue
        if not prev:
            # No predecessor to copy from — leave the placeholder untouched and
            # keep the chain broken.
            prev = None
            continue
        suffix = authors[m.end() :].strip()
        # A punctuation-only remainder is just the byline terminator ("———.").
        if suffix and not any(c.isalnum() for c in suffix):
            suffix = ""
        # Collapse the space the join introduces before trailing punctuation
        # ("Chami, R. , & Smith" → "Chami, R., & Smith").
        resolved = re.sub(r"\s+([,;.)])", r"\1", f"{prev} {suffix}") if suffix else prev
        ref.authors = resolved
        prev = resolved


_HYPHENATED_CONTAINER_WORD_RE = re.compile(r"\b([^\W\d_]{2,})[-\u2010\u2011]([^\W\d_]{2,})\b")


def _restore_container_dehyphenation(refs: list[PaperReference], source_ref_text: str) -> None:
    """Restore dehyphenated words in ``container`` from the source sentence text.

    The line-stream path parses raw region lines where a line-wrap hyphen like
    ``Hand-\\nbook`` can survive as ``Hand-book``, whereas the sentence-stream
    ``source_ref_text`` already dehyphenated it with full document context
    (``Handbook``). Only closes a hyphen when the joined word appears verbatim
    in ``source_ref_text`` and the hyphenated form does not.
    """
    if not source_ref_text:
        return
    for ref in refs:
        container = ref.container
        if not container or (
            "-" not in container and "\u2010" not in container and "\u2011" not in container
        ):
            continue

        def _dehyphenate(m: re.Match[str]) -> str:
            joined = f"{m.group(1)}{m.group(2)}"
            hyphenated = m.group(0)
            if joined in source_ref_text and hyphenated not in source_ref_text:
                return joined
            return hyphenated

        updated = _HYPHENATED_CONTAINER_WORD_RE.sub(_dehyphenate, container)
        if updated != container:
            ref.container = updated


# The "same author" dash convention: an entry that opens with a dash run and
# then its year and title ("-1931b. The cytological theory …") or a co-author
# ("- and Dark, S. O. S. 1932.") repeats the byline of the entry above. When
# the layout runs such an entry on after the previous one's pages ("… 24:
# 65-96. -1931b. The …", "… 63: 368-71.- 1933. The …") or into the same
# segment on a new line, neither the cascade nor the line stream starts an
# entry there. A transliterated GOST 7.1 list opens an entry's year area the
# same way and can go on to the volume, issue, part, book or pages area
# without another dash ("… // Plant Soil. – 1973. V. 39, No. 1.", "– 2001.
# N 5. S. 12–15.", "– 2001. Vyp. 5."): a year followed by such an area is no
# entry. An abbreviation carries its period; "N" and "Vol" without one count
# only before a number, so a title may still open with "N uptake" or "Vol de".
# A Cyrillic area word (Т., Вып., Ч., Кн., С., №) never matches the Latin
# capital a title opens with here, so it needs no guard.
_DASH_ENTRY_BODY = (
    r"[‒–—―-]+[ \t]*(?:\n[ \t]*)?"
    r"(?:(?:1[6-9]|20)\d{2}[a-z]?\.\s+"
    r"(?!(?:Vol|No|Nr|Iss|Pp?|S|T|V|Bd|H|Vyp|Ch|Kn)\.|Vol\s*\d|Vol\s+[IVXLC]+\b|N\s+\d)"
    r"[A-Z\"'(«]"
    r"|and\s|&\s)"
)
_DASH_ENTRY_LINE_RE = re.compile(r"(?:^|\n)[ \t]*" + _DASH_ENTRY_BODY)
_DASH_ENTRY_SPLIT_RE = re.compile(
    r"(?:(?<=\.)[ \t]*(?:\n[ \t]*)?|[ \t]*\n[ \t]*)(?=" + _DASH_ENTRY_BODY + ")"
)
_DASH_ENTRY_MIN_LINE_STARTS = 2
_DASH_ENTRY_MIN_CHARS = 12


def _segment_link_dois(
    ref_strings: list[str], link_dois: list[str | None] | None
) -> list[str | None] | None:
    """*link_dois* when there is one per segment, else None.

    The line stream's link DOIs are one per stream entry; when an entry read
    twice is dropped they no longer line up with the segments. The parse
    refuses such a list, so a transform must not rebuild it to its output's
    length by position (a split could even bring the lengths back to equal).
    """
    if link_dois is not None and len(link_dois) != len(ref_strings):
        return None
    return link_dois


def _split_inline_dash_entries(
    ref_strings: list[str], link_dois: list[str | None] | None
) -> tuple[list[str], list[str | None] | None, int]:
    """Parser input with "same author" dash entries run on inside a segment split out.

    Only in a list that uses the convention: at least two of its lines open
    with a dash entry. A segment splits after the previous entry's closing
    period, or at a line break, before each dash entry; an entry with a DOI,
    URL or link DOI is left whole, as is one whose pieces would be fragments.
    Returns the strings, the link DOIs aligned to them, and how many entries
    were added.
    """
    link_dois = _segment_link_dois(ref_strings, link_dois)
    if len(ref_strings) < 3:
        return ref_strings, link_dois, 0
    line_starts = sum(len(_DASH_ENTRY_LINE_RE.findall(segment)) for segment in ref_strings)
    if line_starts < _DASH_ENTRY_MIN_LINE_STARTS:
        return ref_strings, link_dois, 0
    strings: list[str] = []
    dois: list[str | None] = []
    added = 0
    for index, segment in enumerate(ref_strings):
        doi = link_dois[index] if link_dois is not None and index < len(link_dois) else None
        pieces = [piece.strip() for piece in _DASH_ENTRY_SPLIT_RE.split(segment)]
        pieces = [piece for piece in pieces if piece]
        if (
            doi
            or len(pieces) < 2
            or _LINK_OR_DOI_RE.search(segment)
            or any(len(piece) < _DASH_ENTRY_MIN_CHARS for piece in pieces)
        ):
            strings.append(segment)
            dois.append(doi)
            continue
        strings.extend(pieces)
        dois.extend([None] * len(pieces))
        added += len(pieces) - 1
    return strings, (dois if link_dois is not None else None), added


# The old author-year style prints the byline, then the year, comma-closed:
# "Ehrke, G., 1931, Arch. wissensch. Bot., 13, 221; 1932, 17, 650." A later
# work by the same byline follows the first one's pages as "; 1932, 17, 650"
# or ". 1923, Z. Bot., 15, 305", with no byline of its own.
_OLD_STYLE_BYLINE_YEAR_RE = re.compile(r",\s*(?P<year>(?:1[6-9]|20)\d{2})[a-z]?,\s")
_OLD_STYLE_INITIAL_RE = re.compile(r"\b[A-Z]\.")
_SAME_BYLINE_NEXT_YEAR_RE = re.compile(r"(?<=\d)[;.]\s+(?P<year>(?:1[6-9]|20)\d{2})[a-z]?,\s")
_LINK_OR_DOI_RE = re.compile(r"doi|https?://|www\.", re.IGNORECASE)


def _old_style_byline(segment: str) -> tuple[str, int, int] | None:
    """``(byline, year, end)`` of an entry opened "Surname, I., YEAR, ", else None."""
    match = _OLD_STYLE_BYLINE_YEAR_RE.search(segment)
    if match is None:
        return None
    byline = segment[: match.start()].strip()
    if (
        not byline[:1].isupper()
        or len(byline) > 150
        or any(char.isdigit() for char in byline)
        or not _OLD_STYLE_INITIAL_RE.search(byline)
    ):
        return None
    return byline, int(match.group("year")), match.end()


def _same_byline_works(segment: str) -> list[str] | None:
    """Split an old-style entry holding several works of one byline.

    Returns the first work as printed, then each later one prefixed with the
    byline so the parser reads its authors; None when the segment is one work.
    The years must not decrease (the style lists an author's works in date
    order) and every later work must print a volume or page after its year.
    """
    head = _old_style_byline(segment)
    if head is None or _LINK_OR_DOI_RE.search(segment):
        return None
    byline, year, start = head
    cuts = []
    for match in _SAME_BYLINE_NEXT_YEAR_RE.finditer(segment, start):
        if int(match.group("year")) < year:
            return None
        year = int(match.group("year"))
        cuts.append(match)
    if not cuts:
        return None
    works = [segment[: cuts[0].start()].strip()]
    for index, match in enumerate(cuts):
        end = cuts[index + 1].start() if index + 1 < len(cuts) else len(segment)
        body = segment[match.start("year") : end].strip()
        if not any(char.isdigit() for char in body[4:]):
            return None
        works.append(f"{byline}, {body}")
    return works


def _split_same_byline_works(
    ref_strings: list[str], link_dois: list[str | None] | None
) -> tuple[list[str], list[str | None] | None, int]:
    """Parser input with each old-style multi-work entry split into its works.

    Only in a list written in that style (at least half of at least three
    entries open "Surname, I., YEAR, "); an entry with a DOI, URL or link DOI is
    left whole. Returns the strings, the link DOIs aligned to them, and how many
    works were added.
    """
    link_dois = _segment_link_dois(ref_strings, link_dois)
    if len(ref_strings) < 3:
        return ref_strings, link_dois, 0
    styled = sum(_old_style_byline(segment) is not None for segment in ref_strings)
    if 2 * styled < len(ref_strings):
        return ref_strings, link_dois, 0
    strings: list[str] = []
    dois: list[str | None] = []
    added = 0
    for index, segment in enumerate(ref_strings):
        doi = link_dois[index] if link_dois is not None and index < len(link_dois) else None
        works = None if doi else _same_byline_works(segment)
        if works is None:
            strings.append(segment)
            dois.append(doi)
            continue
        strings.extend(works)
        dois.extend([None] * len(works))
        added += len(works) - 1
    return strings, (dois if link_dois is not None else None), added


# A numbered list ("[12] …", "12. …", or "12- …") can print several works under one
# number, each with its own initials-first byline after the previous work's
# pages: "[1] A. Ashtekar, …, 57 (1986), 2244-2247. A. Ashtekar, …" or
# "[30] J.F. Plebanski, …, 2511; J. Samuel, …". A segmentation can also cut an
# entry into a numbered head and unnumbered fragments ("Phys. Rev., D36
# (1987), 1587-1602.") that parse as no reference.
_LIST_MARKER_RE = re.compile(
    r"^\s*(?:\[(?P<bracket>\d{1,3})\]\s|(?P<dotted>\d{1,3})\.\s"
    r"|(?P<dashed>\d{1,3})[-–—](?:\s+(?=[^\d\s])|(?=[A-ZÀ-ÖØ-ÞА-ЯЁ])))"
)
_WORK_INITIALS = r"[A-Z]\.(?:[ \t]?-?[A-Z]\.)*"
_WORK_SURNAME = r"(?:(?:de|van|von|der|den|di|da|le|la)[ \t]+)*[A-Z][^\W\d_]+(?:[-'’][^\W\d_]+)*"
_WORK_AUTHOR = _WORK_INITIALS + r"[ \t]?" + _WORK_SURNAME
_WORK_BYLINE = (
    _WORK_AUTHOR + r"(?:(?:,[ \t]+|,?[ \t]+and[ \t]+|,?[ \t]*&[ \t]*)" + _WORK_AUTHOR + r")*,[ \t]"
)
# The previous work closes on a digit (its pages, year or preprint number) and a
# period, which it keeps, or a semicolon, which is dropped. An editor's byline
# ("12. J. Doe, ed., …") belongs to the work it follows.
_NEXT_NUMBERED_WORK_RE = re.compile(
    r"(?:(?<=\d\.)|(?<=\d)[ \t]*;)[ \t]*\n?[ \t]*(?="
    + _WORK_BYLINE
    + r"(?!eds?\.|\(eds?\.?\)|edited|editors?\b))"
)
_NUMBERED_WORK_MIN_CHARS = 12
# A segment that opens with a byline of its own ("A. Smith, …", "Smith, A., …")
# or with a list number the OCR garbled ("[S] GALASSO …" for "[5]") is an
# entry, not a fragment of the one above.
_OPENS_WITH_BYLINE_RE = re.compile(
    r"^\s*(?:" + _WORK_BYLINE + r"|" + _WORK_SURNAME + r",[ \t]+" + _WORK_INITIALS + r")"
)
_GARBLED_MARKER_RE = re.compile(r"^\s*\[\S{1,4}(?:\]|\s)")
# An entry that already closes on a number and a period ("…, 16, 168.", "…, May
# 2021.", "… (1986).") is a whole work: a fragment printed after it belongs to
# an entry the reading order put elsewhere.
_CLOSED_WORK_RE = re.compile(r"\d\)?\.\s*$")


def _list_marker(segment: str) -> int | None:
    match = _LIST_MARKER_RE.match(segment)
    if match is None:
        return None
    return int(match.group("bracket") or match.group("dotted") or match.group("dashed"))


def _split_numbered_entry_works(
    ref_strings: list[str], link_dois: list[str | None] | None
) -> tuple[list[str], list[str | None] | None, int, int]:
    """Parser input with numbered entries made whole, then split into their works.

    Only in a numbered list (at least three entries, at least half of them
    numbered). An unnumbered segment that opens with neither a byline nor a
    garbled list number joins the numbered entry above it when that entry does
    not already close on a number and a period and the next numbered entry
    carries the following number, so the segment cannot be an entry of its
    own. A numbered entry then splits before each later work that opens with
    an initials-first byline right after a digit and a period or semicolon; an
    entry with a DOI, URL or link DOI is left whole, as is one whose pieces
    would be fragments or whose later pieces carry no number. No entry splits
    when the later works would outnumber the list's numbered strings, which
    turns the parser input's list-number stripping off.

    The entry keeps its first work in its place and the later works follow the
    whole list, so every entry keeps the position its printed number gives it
    (the citation linker reads "[n]" as the n-th reference when the references
    map to no printed number). Returns the strings, the link DOIs aligned to
    them, how many fragments were joined, and how many works were added: the
    last that many strings.
    """
    link_dois = _segment_link_dois(ref_strings, link_dois)
    if len(ref_strings) < 3:
        return ref_strings, link_dois, 0, 0
    markers = [_list_marker(segment) for segment in ref_strings]
    numbered = sum(marker is not None for marker in markers)
    if numbered < 3 or 2 * numbered < len(ref_strings):
        return ref_strings, link_dois, 0, 0
    entries: list[str] = []
    entry_dois: list[str | None] = []
    entry_markers: list[int | None] = []
    joined = 0
    for index, segment in enumerate(ref_strings):
        doi = link_dois[index] if link_dois is not None and index < len(link_dois) else None
        if (
            markers[index] is None
            and not doi
            and entry_markers
            and entry_markers[-1] is not None
            and not _OPENS_WITH_BYLINE_RE.match(segment)
            and not _GARBLED_MARKER_RE.match(segment)
            and not _CLOSED_WORK_RE.search(entries[-1])
        ):
            following = next((m for m in markers[index + 1 :] if m is not None), None)
            if following == entry_markers[-1] + 1:
                entries[-1] = f"{entries[-1].rstrip()} {segment.strip()}"
                joined += 1
                continue
        entries.append(segment)
        entry_dois.append(doi)
        entry_markers.append(markers[index])
    strings: list[str] = []
    dois: list[str | None] = []
    later_works: list[str] = []
    for segment, doi, marker in zip(entries, entry_dois, entry_markers, strict=True):
        pieces = []
        if marker is not None:
            pieces = [piece.strip() for piece in _NEXT_NUMBERED_WORK_RE.split(segment)]
            pieces = [piece for piece in pieces if piece]
        if (
            doi
            or len(pieces) < 2
            or _LINK_OR_DOI_RE.search(segment)
            or any(len(piece) < _NUMBERED_WORK_MIN_CHARS for piece in pieces)
            or not all(any(char.isdigit() for char in piece) for piece in pieces[1:])
        ):
            strings.append(segment)
            dois.append(doi)
            continue
        strings.append(pieces[0])
        dois.append(None)
        later_works.extend(pieces[1:])
    if _list_numbers_stripped(entries) and not _list_numbers_stripped(strings + later_works):
        # Split, the list would no longer read as numbered to the parser, which
        # would then keep every entry's list number in front of its byline.
        return entries, (entry_dois if link_dois is not None else None), joined, 0
    strings.extend(later_works)
    dois.extend([None] * len(later_works))
    return strings, (dois if link_dois is not None else None), joined, len(later_works)


def _list_numbers_stripped(ref_strings: list[str]) -> bool:
    """Whether :func:`_strip_enum_markers` takes the list numbers off *ref_strings*."""
    return 2 * sum(1 for s in ref_strings if _ENTRY_NUMBERING_RE.match(s)) > len(ref_strings)


def _map_bib_text_ids(refs: list[PaperReference], contents: PaperContents) -> None:
    """Map each reference to its source sentence in the references section.

    Uses title-based substring matching (case-insensitive) to find the
    sentence containing each reference's title, then assigns
    ``ref.text_id`` to that sentence's ``text_id``.

    Falls back to fuzzy matching via ``rapidfuzz.fuzz.partial_ratio``
    when exact substring match fails.

    A sentence another reference already took is used only when no other one
    matches, and longer titles choose first: two works of one title (2010a,
    2010b) or a short title inside a longer one ("Autonomous driving" in
    "Legal aspects of autonomous driving") must not share a row, or the
    citation linker reads that row's printed number on both and links neither.
    """
    if not refs:
        return

    # Collect sentences in REFERENCES sections
    ref_section_ids = {
        s.section_id for s in contents.sections if s.section_type == CanonicalSection.REFERENCES
    }
    if not ref_section_ids:
        return

    ref_sentences = [s for s in contents.sentences if s.section_id in ref_section_ids]
    if not ref_sentences:
        return

    from rapidfuzz import fuzz, process

    sent_lower_texts = [collapse_ws(s.text).lower() for s in ref_sentences]
    sent_text_ids = [s.text_id for s in ref_sentences]
    taken = {ref.text_id for ref in refs if ref.text_id is not None}

    # Build a sentinel-delimited concatenation so exact substring search uses
    # a single C-level str.find() instead of an O(R * S) Python scan.
    joined_sents: str | None = None
    sent_ends: list[int] = []
    if all("\x00" not in t for t in sent_lower_texts):
        joined_sents = "\x00".join(sent_lower_texts)
        pos_acc = 0
        for t in sent_lower_texts:
            pos_acc += len(t) + 1  # include trailing \x00 slot
            sent_ends.append(pos_acc)

    pending = [ref for ref in refs if ref.title and ref.text_id is None]
    pending.sort(key=lambda ref: -len(ref.title or ""))
    for ref in pending:
        title_lower = collapse_ws(ref.title or "").lower()
        if not title_lower:
            continue

        # Exact substring fast path: the first free row, else the first row
        hits = []
        if joined_sents is not None and "\x00" not in title_lower:
            search_pos = 0
            while True:
                found = joined_sents.find(title_lower, search_pos)
                if found < 0:
                    break
                i = bisect.bisect_right(sent_ends, found)
                hits.append(i)
                if sent_text_ids[i] not in taken:
                    hits = [i]
                    break
                search_pos = sent_ends[i]
        else:
            for i, text in enumerate(sent_lower_texts):
                if title_lower in text:
                    hits.append(i)
                    if sent_text_ids[i] not in taken:
                        hits = [i]
                        break
        if not hits:
            # Vectorized fuzzy fallback (rapidfuzz runs in C); the next best
            # rows are scored only when the best one is taken
            best = process.extractOne(
                title_lower, sent_lower_texts, scorer=fuzz.partial_ratio, score_cutoff=75
            )
            hits = [best[2]] if best is not None else []
            if best is not None and sent_text_ids[best[2]] in taken:
                hits += [
                    index
                    for _text, _score, index in process.extract(
                        title_lower,
                        sent_lower_texts,
                        scorer=fuzz.partial_ratio,
                        score_cutoff=75,
                        limit=8,
                    )
                ]
        if not hits:
            continue
        chosen = next((i for i in hits if sent_text_ids[i] not in taken), hits[0])
        ref.text_id = sent_text_ids[chosen]
        taken.add(ref.text_id)

    _map_rows_between_neighbours(refs, sent_lower_texts, sent_text_ids)


# This many letters and digits of an entry's opening words identify it among
# the few rows between its neighbours, and still fit in the entry's first row.
_OPENING_KEY_CHARS = 40


def _map_rows_between_neighbours(
    refs: list[PaperReference], rows: list[str], text_ids: list[int]
) -> None:
    """Find the row of the references no title led to, in place.

    The parser read no title in the entry, or the title runs on into a second
    row where a column or a page ends. The list and the rows are both in printed
    order, so the entry starts between the rows of its neighbours, in the one free
    row that opens with its authors (its title, when it names none). An entry whose
    row cannot be told that way keeps none, and so does one that shares its
    opening words with another entry without a row before the same neighbour: in
    a list without titles the only row that fits can be that of a later work.
    """
    index: dict[int | None, int] = {text_id: i for i, text_id in enumerate(text_ids)}
    # How far each reference may reach: up to the next one that has a row.
    ends = [len(rows)] * len(refs)
    for n in range(len(refs) - 1, 0, -1):
        ends[n - 1] = index.get(refs[n].text_id, ends[n])
    openings: dict[int, str] = {}
    rivals: dict[int, list[str]] = defaultdict(list)
    for n, ref in enumerate(refs):
        raw_opening = ref.authors or ref.title or _unresolved_slot_raw_text(ref)
        opening = _match_key(raw_opening)[:_OPENING_KEY_CHARS]
        if ref.text_id is None and opening:
            openings[n] = opening
            rivals[ends[n]].append(opening)
    if not openings:
        return
    taken = {ref.text_id for ref in refs}
    keys = [
        "" if text_id in taken else _match_key(row).lstrip("0123456789")
        for row, text_id in zip(rows, text_ids, strict=True)
    ]
    start = 0
    for n, (ref, end) in enumerate(zip(refs, ends, strict=True)):
        if n in openings:
            fits = [i for i in range(start, end) if keys[i].startswith(openings[n])]
            if len(fits) == 1 and sum(map(keys[fits[0]].startswith, rivals[end])) == 1:
                ref.text_id = text_ids[fits[0]]
        start = index.get(ref.text_id, start - 1) + 1


def _group_segments_into_chunks(ref_strings: list[str], target_chars: int) -> list[str]:
    """Fallback chunking when regions decline: greedy-join segmented refs."""
    chunks: list[str] = []
    cur: list[str] = []
    size = 0
    for ref in ref_strings:
        if cur and size + len(ref) > target_chars:
            chunks.append("\n".join(cur))
            cur, size = [], 0
        cur.append(ref)
        size += len(ref) + 1
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def _chunk_ner_members(chunk: str, ref_strings: list[str]) -> list[str]:
    """NER-fallback members for one region chunk.

    The already-segmented ``ref_strings`` that fall wholly inside *chunk* are
    the members; any run of chunk text they leave uncovered — a reference
    straddling a region-chunk boundary (``region_chunks`` cuts on region
    onsets, which need not align with the seg strategy's boundaries), or a
    whitespace-normalisation mismatch — is recovered by marker-splitting the
    gap, else kept whole, so a boundary-straddled reference is still parsed
    rather than silently dropped. When no segmented ref matches at all, the
    whole chunk is marker-split (else returned as a single entry).
    """
    covered: list[tuple[int, int]] = []
    for r in ref_strings:
        pos = chunk.find(r)
        if pos != -1:
            covered.append((pos, pos + len(r)))
    if not covered:
        return _marker_split_refs(chunk) or [chunk]
    covered.sort()
    members: list[str] = []
    cursor = 0
    for start, end in covered:
        if start < cursor:
            # Overlapping match (one segment a substring of another) — its
            # text is already accounted for by the earlier, outer span.
            continue
        gap = chunk[cursor:start]
        if gap.strip():
            members.extend(_marker_split_refs(gap) or [gap.strip()])
        members.append(chunk[start:end])
        cursor = end
    trailing = chunk[cursor:]
    if trailing.strip():
        members.extend(_marker_split_refs(trailing) or [trailing.strip()])
    return members


async def _parse_refs_via_ner(
    ext: "ReferenceExtractor",
    ref_text: str,  # noqa: ARG001 — uniform strategy signature
    ref_strings: list[str],
) -> list[PaperReference]:
    # Offload the synchronous encoder-CRF forward pass to a worker thread so
    # it does not block the shared serve event loop (BibrPipelineAPI runs
    # enable_async=True, one loop for many concurrent requests).
    if (
        ext._settings.REF_NER_LLM_FALLBACK
        and ext._settings.REF_LLM_BASE_URL
        and ext._settings.REF_LLM_MODEL
        and not ext._llm_skipped
    ):
        aligned = await ext._parse_references_ner_review_aligned(ref_strings)
        return _sequence_references([ref for ref in aligned if ref is not None])
    return await asyncio.to_thread(ext._parse_references_ner, ref_strings)


async def _parse_refs_via_llm(
    ext: "ReferenceExtractor", ref_text: str, ref_strings: list[str]
) -> list[PaperReference]:
    return await ext._parse_references_llm(ref_text, ref_strings)


async def _parse_refs_via_llm_chunked(
    ext: "ReferenceExtractor", ref_text: str, ref_strings: list[str]
) -> list[PaperReference]:
    return await ext._parse_references_llm_chunked(ref_text, ref_strings)


async def _parse_refs_via_ref_llm(
    ext: "ReferenceExtractor",
    ref_text: str,  # noqa: ARG001
    ref_strings: list[str],
) -> list[PaperReference]:
    return await ext._parse_references_ref_llm(ref_strings)


# Parse-strategy registry: adding a strategy (e.g. NuExtract) is one adapter +
# one entry; unknown names fall back to "llm" at the dispatch site.
REF_PARSE_STRATEGIES: dict[str, Any] = {
    "ner": _parse_refs_via_ner,
    "llm": _parse_refs_via_llm,
    "llm-chunked": _parse_refs_via_llm_chunked,
    "ref-llm": _parse_refs_via_ref_llm,
}


# Two segments this alike (fuzzy ratio of their alphanumerics) and printing
# the same years are one entry read twice, as when the layout returns an
# aggregate box and the entry boxes inside it and one of the two reads went
# through OCR. Two editions of one work differ in their year.
_REPEAT_MIN_RATIO = 97
_YEAR_TOKEN = re.compile(r"(?<!\d)(?:1[6-9]|20)\d\d(?!\d)")


def _run_on_length(segments: list[str]) -> int | None:
    """Length of the longest segment when it reads as a run of entries, else None.

    A run-on is at least ``_RUN_ON_MIN_CHARS`` long, at least
    ``_RUN_ON_MEDIAN_FACTOR`` times the list's median segment, and prints at
    least ``_RUN_ON_MIN_YEARS`` distinct years. One long entry (a consortium's
    author list) has one year and is not a run.
    """
    lengths = sorted(len(segment) for segment in segments if segment.strip())
    if len(lengths) < 3:
        return None
    longest = max(segments, key=len)
    if len(longest) < max(_RUN_ON_MIN_CHARS, _RUN_ON_MEDIAN_FACTOR * lengths[len(lengths) // 2]):
        return None
    if len(set(_RUN_ON_YEAR_RE.findall(longest))) < _RUN_ON_MIN_YEARS:
        return None
    return len(longest)


def _has_merged_numbered_gap(segments: list[str]) -> bool:
    """Whether a numbered cascade list skipped an entry number buried inside the preceding segment."""
    if len(segments) < 4:
        return False
    numbered = [
        (i, num)
        for i, seg in enumerate(segments)
        if (num := _printed_entry_number(seg)) is not None
    ]
    if len(numbered) < 4 or 2 * len(numbered) < len(segments):
        return False
    for pos in range(len(numbered) - 1):
        idx, num = numbered[pos]
        _next_idx, next_num = numbered[pos + 1]
        if not (num + 1 < next_num <= num + 5):
            continue
        missing = num + 1
        body = segments[idx]
        if re.search(
            rf"(?:(?:\n|[.?!:/)\]]\s+)\[{missing}\]\s*(?=\S)"
            rf"|\s+\[{missing}\]\s+(?=[\"'“]?[A-ZÀ-ÖØ-ÞА-ЯЁ\uAC00-\uD7AF\u4E00-\u9FFF])"
            rf"|(?:\n|[.?!:/]\s+)\({missing}\)\s*(?=[\"'“(\[]?[A-ZÀ-ÖØ-ÞА-ЯЁ\uAC00-\uD7AF\u4E00-\u9FFF])"
            rf"|(?:\n|[.?!:/]\s+){missing}"
            r"(?:\s*[.)]\s*|\s*[-–—]\s+|\s+(?=[\"'“(\[]?[A-ZÀ-ÖØ-ÞА-ЯЁ\uAC00-\uD7AF\u4E00-\u9FFF])))",
            body[4:],
        ):
            return True
    return False


def _one_span_over_a_list(spans: Sequence[tuple[int, int]], ref_text: str) -> bool:
    """Whether a geometry tier took a whole list for one entry.

    The region floor cannot tell when the layout labelled the entries ``text``.
    """
    return len(spans) == 1 and len(set(_YEAR_TOKEN.findall(ref_text))) >= _ONE_SPAN_LIST_YEARS


def _distinct_count(segments: list[str]) -> int:
    """Segments that do not repeat an earlier one, exactly or nearly."""
    from rapidfuzz import fuzz, process

    # Two entries can only repeat each other when they share the exact same
    # year set, so bucket seen keys by year set instead of scanning all prior keys.
    buckets: dict[frozenset[str], list[str]] = defaultdict(list)
    distinct = 0
    for segment in segments:
        key = _match_key(segment)
        if not key:
            continue
        segment_years = frozenset(_YEAR_TOKEN.findall(segment))
        bucket = buckets[segment_years]
        if (
            not bucket
            or process.extractOne(key, bucket, scorer=fuzz.ratio, score_cutoff=_REPEAT_MIN_RATIO)
            is None
        ):
            distinct += 1
        bucket.append(key)
    return distinct


@dataclasses.dataclass(frozen=True)
class _StreamChoice:
    """The reference line stream's entries and whether they replace the cascade's."""

    selected: bool
    ref_text: str
    ref_strings: list[str]
    spans: tuple[tuple[int, int] | None, ...]
    # One DOI from a link annotation per final segment (the stream's entries
    # when selected, else the cascade's), None where none applies.
    link_dois: list[str | None]


class ReferenceExtractor:
    """Segments and parses a paper's reference list.

    Consumes the references DataFrame located by
    :class:`bibr.extract.ref_locator.RefLocator`; produces finalized
    ``PaperReference`` objects. Warnings are recorded on
    ``contents.processing_warnings`` so they reach the export.
    """

    def __init__(
        self,
        contents: PaperContents,
        file_hash: str = "unknown",
        llm_client: LlmClient | None = None,
        seg_strategy: str | None = None,
        parse_strategy: str | None = None,
        settings: GlobalSettings | None = None,
        memory_mode: str | None = None,
    ):
        self.contents = contents
        self.file_hash = file_hash
        self._settings = settings if settings is not None else snapshot_settings()
        self._memory_mode = memory_mode
        # ``is None``, not ``or``: the standard-mode client is falsy and must be kept.
        self.llm_client = (
            llm_client if llm_client is not None else LLMClient(settings=self._settings)
        )
        self._ref_seg_strategy = seg_strategy
        self._ref_parse_strategy = parse_strategy
        # Diagnostics the reference line stream adds to the yield receipt.
        self._stream_reason_flags: set[str] = set()
        self.validation_issues: list[ValidationIssue] = []
        self._segmentation_attempts: list[ReferenceSegmentationAttempt] = []
        self._selected_segmentation_spans: tuple[tuple[int, int], ...] = ()
        self._credible_source_starts: int | None = None
        self._source_record_count: int | None = None
        self._reference_pages: tuple[int, int] | None = None
        self._aligned_region_onset_cache: dict[tuple[str, tuple[int, ...]], int] = {}

    @property
    def _llm_skipped(self) -> bool:
        """Whether this is a standard run, which asks no LLM (read live: the client can be swapped)."""
        return is_skipped(self.llm_client)

    # Class-attribute seams so tests can patch capture without touching the
    # module functions other callers share.
    _save_ref_training_data = staticmethod(save_ref_training_data)
    _save_seg_training_data = staticmethod(save_seg_training_data)

    async def extract(self, ref_df: pd.DataFrame) -> list[PaperReference]:
        """Segment the references block, then parse each reference.

        Segmentation and parsing strategies are resolved independently
        (:func:`_resolve_ref_strategies`). Segmentation: LLM anchor-emit with
        automatic CRF fallback, or CRF directly. Parsing: batched LLM
        (≤``REF_PARSE_BATCH_SIZE`` refs/call) or per-ref NER.
        """
        self.contents.reference_yield_receipt = None
        self.contents.reference_review_receipt = None
        self.validation_issues.clear()
        self._stream_reason_flags = set()
        self._aligned_region_onset_cache.clear()
        self._segmentation_attempts.clear()
        self._selected_segmentation_spans = ()
        self._credible_source_starts = None
        self._source_record_count = None
        self._reference_pages = _page_range(ref_df)
        ref_df = _in_column_order(ref_df, self.contents)

        seg_strategy, parse_strategy = _resolve_ref_strategies(
            self._ref_seg_strategy,
            self._ref_parse_strategy,
            settings=self._settings,
            llm_skipped=self._llm_skipped,
        )
        source_rows = ref_df["text"].astype(str).tolist()
        source_record_count = sum(bool(collapse_ws(row)) for row in source_rows)
        self._source_record_count = source_record_count
        source_ref_text = _build_ref_text(source_rows)
        ref_text = source_ref_text
        logger.info(
            f"Reference extraction: {len(ref_text)} chars "
            f"(seg={seg_strategy}, parse={parse_strategy})"
        )

        raw_ref_strings = await self._segment_references(ref_text, seg_strategy)
        raw_spans = self._selected_segmentation_spans
        ref_strings = raw_ref_strings
        authoritative = self._authoritative_native_selected()
        if not authoritative:
            ref_strings = drop_non_reference_segments(ref_strings)
            ref_strings = self._maybe_split_merged(ref_strings)
        if ref_strings == raw_ref_strings and len(raw_spans) == len(ref_strings):
            located_spans: tuple[tuple[int, int] | None, ...] = raw_spans
        else:
            located_spans = _locate_segment_spans(ref_text, ref_strings)
        ref_strings, selected_spans, duplicate_rate, duplicate_reasons = (
            _prepare_segment_candidates(
                ref_text, ref_strings, located_spans, authoritative=authoritative
            )
        )
        stream_choice = await asyncio.to_thread(
            self._consider_line_stream, ref_df, ref_text, ref_strings, seg_strategy
        )
        link_dois: list[str | None] | None = None
        later_works = 0
        if stream_choice is not None:
            link_dois = stream_choice.link_dois
            if stream_choice.selected:
                ref_text = stream_choice.ref_text
                ref_strings, selected_spans, duplicate_rate, duplicate_reasons = (
                    _prepare_segment_candidates(
                        ref_text, stream_choice.ref_strings, stream_choice.spans
                    )
                )
        logger.info(f"Segmented {len(ref_strings)} references")
        if parse_strategy in ("ner", "ref-llm") and not authoritative:
            # The receipt keeps the segmentation's spans; only the parser
            # input gains the dash entries run on inside a segment, the
            # later works of a same-byline entry and the works of a numbered
            # entry (its unnumbered fragments joined back first).
            ref_strings, link_dois, dashed = _split_inline_dash_entries(ref_strings, link_dois)
            if dashed:
                self._stream_reason_flags.add("inline_dash_entries_split")
                logger.info("Split %d run-on dash entr(ies) out of segments", dashed)
            ref_strings, link_dois, added = _split_same_byline_works(ref_strings, link_dois)
            if added:
                self._stream_reason_flags.add("same_byline_works_split")
                logger.info("Split %d same-byline work(s) out of old-style entries", added)
            ref_strings, link_dois, joined, later_works = _split_numbered_entry_works(
                ref_strings, link_dois
            )
            if joined:
                self._stream_reason_flags.add("numbered_fragments_joined")
                logger.info("Joined %d unnumbered fragment(s) to their numbered entry", joined)
            if later_works:
                self._stream_reason_flags.add("numbered_works_split")
                logger.info("Split %d later work(s) out of numbered entries", later_works)

        later_refs: list[PaperReference] = []
        if authoritative:
            all_refs = await self._parse_native_references(ref_strings, parse_strategy)
        elif not ref_strings:
            all_refs = []
        elif parse_strategy == "ref-llm" or (
            parse_strategy == "ner"
            and self._settings.REF_NER_LLM_FALLBACK
            and self._settings.REF_LLM_BASE_URL
            and self._settings.REF_LLM_MODEL
            and not self._llm_skipped
        ):
            aligned = (
                await self._parse_references_ref_llm_aligned(ref_strings)
                if parse_strategy == "ref-llm"
                else await self._parse_references_ner_review_aligned(ref_strings)
            )
            if link_dois is not None:
                self._fill_link_dois(aligned, link_dois)
            if later_works:
                later_refs = [ref for ref in aligned[-later_works:] if ref is not None]
            all_refs = _sequence_references([ref for ref in aligned if ref is not None])
        elif later_works:
            all_refs, later_refs = await asyncio.to_thread(
                self._parse_references_ner_with_later_works,
                ref_strings,
                link_dois,
                later_works,
            )
        elif parse_strategy == "ner" and link_dois and any(link_dois):
            all_refs = await asyncio.to_thread(
                self._parse_references_ner_with_links, ref_strings, link_dois
            )
        else:
            parser = REF_PARSE_STRATEGIES.get(parse_strategy, REF_PARSE_STRATEGIES["llm"])
            all_refs = await parser(self, ref_text, ref_strings)

        _restore_container_dehyphenation(all_refs, source_ref_text)
        if not authoritative:
            _resolve_repeated_authors(all_refs)
            # A later work of a numbered entry gets no row. Its printed
            # number would otherwise apply to two different references.
            later_ids = {id(ref) for ref in later_refs}
            _map_bib_text_ids([ref for ref in all_refs if id(ref) not in later_ids], self.contents)
        self._record_yield_receipt(
            ref_text,
            selected_spans,
            parsed_refs=all_refs,
            duplicate_rate=duplicate_rate,
            duplicate_reasons=duplicate_reasons,
            source_record_count=source_record_count,
        )
        for ref in all_refs:
            if _is_preserved_unresolved_slot(ref):
                # The mark has done its work; the note keeps the entry as it is printed.
                ref.note = _unresolved_slot_raw_text(ref) or None
        logger.info(f"Extracted {len(all_refs)} references")
        return all_refs

    async def _parse_native_references(
        self, strings: list[str], strategy: str
    ) -> list[PaperReference]:
        """Join JATS entries by source position before assigning dense bib IDs.

        Only the plain-text subset goes to the parser. Its indices count that
        subset, while a native xref counts every <ref>, including failed ones.
        """
        structured = self.contents.native_partial_references or {}
        positions = [pos for pos in range(1, len(strings) + 1) if pos not in structured]
        subset = [strings[pos - 1] for pos in positions]
        aligned: list[PaperReference | None]
        if not subset:
            aligned = []
        elif strategy == "ref-llm":
            aligned = await self._parse_references_ref_llm_aligned(subset)
        elif strategy == "ner":
            aligned = await self._parse_references_ner_review_aligned(subset)
        else:
            # Even for llm-chunked, use numbered batches here. A free-form
            # chunk has no trustworthy way to identify a missing <ref>.
            positioned = await self._parse_references_llm_positioned(
                _build_ref_text(subset), subset, require_trusted=True
            )
            if not structured and all(_is_stub_reference(ref) for _, ref in positioned):
                raise UpstreamServiceError("LLM", "No JATS reference could be aligned or recovered")
            by_index = dict(positioned)
            aligned = [by_index.get(i) for i in range(1, len(subset) + 1)]

        slots = [
            structured[pos].model_copy() if pos in structured else None
            for pos in range(1, len(strings) + 1)
        ]
        for pos, ref in zip(positions, aligned, strict=True):
            if ref is not None and not _is_stub_reference(ref):
                slots[pos - 1] = ref

        # A lost entry also breaks the "same author as above" chain.
        _resolve_repeated_authors(slots)
        # Each XML row is one sentence. Resolve by position even if several
        # entries have the same title or an earlier one was lost.
        rows = {
            sent.native_reference.position: sent
            for sent in self.contents.sentences
            if sent.native_reference is not None
        }
        refs: list[PaperReference] = []
        for pos, entry in enumerate(slots, 1):
            if entry is not None:
                entry._native_position = pos
                row = rows.get(pos)
                entry.text_id = row.text_id if row is not None else None
                if row and row.native_reference and row.native_reference.doi:
                    entry.doi = row.native_reference.doi
                entry.bib_id = len(refs) + 1
                refs.append(entry)
        if len(refs) < len(slots):
            self._record_warning(
                WarningCode.REF_PARSE_LOST,
                f"{len(slots) - len(refs)} of {len(slots)} JATS references could not be "
                "parsed. Citations to those entries were left unresolved.",
            )
        return refs

    # ------------------------------------------------------------------
    # References from the paper's notes (bibr.extract.footnote_citations)
    # ------------------------------------------------------------------

    def note_citations_for(self, listed: int) -> NoteCitations | None:
        """The notes' citations when they should stand in for the reference list.

        *listed* is the number of references the located list yielded (0 when
        none was found). None when ``REF_FOOTNOTE_CITATIONS`` is off, the list
        is longer than :data:`MAX_LISTED_REFERENCES`, or the notes do not
        carry enough full citations. A failure reading the notes is logged
        and leaves the references as the located list has them.
        """
        if not self._settings.REF_FOOTNOTE_CITATIONS or listed > MAX_LISTED_REFERENCES:
            return None
        try:
            found = note_citations(self.contents)
        except Exception:  # noqa: BLE001 — the notes are a fallback, never fatal
            logger.warning("Reading citations from the notes failed; skipping them", exc_info=True)
            return None
        return found if notes_replace_list(found, listed) else None

    async def extract_from_notes(
        self, found: NoteCitations, listed: list[PaperReference]
    ) -> list[PaperReference]:
        """*listed* followed by one reference per further work the notes cite.

        The citations go through the configured parse strategy like the
        entries of a printed list; repeats and short forms fold into the
        work's first citation, whose note row becomes the reference's
        ``text_id``. A citation the tagger finds nothing in keeps the quoted
        title it opens on, if any. With the ``ner`` parse, a citation of a
        court decision becomes the decision and its year, whatever the
        tagger reads, an undated classical work whose title the tagger
        misses becomes its author and work, and a title that opens on a year,
        which the tagger reads as the work's year, is kept whole and dated by
        its imprint.
        """
        _, parse_strategy = _resolve_ref_strategies(
            self._ref_seg_strategy,
            self._ref_parse_strategy,
            settings=self._settings,
            llm_skipped=self._llm_skipped,
        )
        strings = [citation.text for citation in found.citations]
        logger.info(
            "Reading references from %d citations in %d notes (parse=%s)",
            len(strings),
            found.citing_notes,
            parse_strategy,
        )
        if parse_strategy in ("ner", "ref-llm"):
            aligned = (
                await self._parse_references_ref_llm_aligned(strings)
                if parse_strategy == "ref-llm"
                else await self._parse_references_ner_review_aligned(strings)
            )
            parsed: list[PaperReference] = []
            for citation, ref in zip(found.citations, aligned, strict=True):
                decision = _decision_reference(citation.text)
                if decision is not None:
                    ref = decision
                elif ref is None:
                    ref = _quoted_title_reference(citation.text)
                if ref is None or not (ref.title or "").strip():
                    ref = _classical_reference(citation.text) or ref
                if ref is not None and not (ref.title or "").strip():
                    ref = _year_led_title_reference(ref, citation.text) or ref
                if ref is not None:
                    ref.text_id = citation.text_id
                    parsed.append(ref)
        else:
            parser = REF_PARSE_STRATEGIES.get(parse_strategy, REF_PARSE_STRATEGIES["llm"])
            parsed = await parser(self, "\n".join(strings), strings)
            assign_note_text_ids(parsed, found.citations)
        added = collapse_repeats([ref for ref in parsed if usable_reference(ref)], listed)
        self._record_note_receipt(found, parsed_count=len(parsed), added=len(added))
        if added:
            listed_note = f" beside the {len(listed)} listed" if listed else ""
            self._record_warning(
                WarningCode.REF_FOOTNOTE_CITATIONS,
                f"{len(added)} references read from {len(found.citations)} citations in "
                f"{found.citing_notes} citing notes{listed_note}",
            )
        return _sequence_references([*listed, *added])

    def _record_note_receipt(self, found: NoteCitations, *, parsed_count: int, added: int) -> None:
        """Add the notes as an attempt to the reference yield receipt, selected
        when they added references."""
        flag = "notes_as_reference_list" if added else "notes_parse_empty"
        attempt = ReferenceSegmentationAttempt(
            strategy="footnotes",
            spans=(),
            credible_starts=found.citing_notes,
            selected=added > 0,
            reason_flags=(flag,),
        )
        # Share of the notes' citations that repeat an earlier one.
        total = len(found.citations) + found.repeats
        folded = found.repeats + parsed_count - added
        prior = self.contents.reference_yield_receipt
        if prior is None:
            self.contents.reference_yield_receipt = ReferenceYieldReceipt(
                credible_source_starts=None,
                attempts=(attempt,),
                selected_spans=(),
                source_character_coverage=None,
                parsed_count=parsed_count,
                valid_count=added,
                duplicate_rate=folded / total if total else 0.0,
                reason_flags=(flag,),
            )
            return
        self.contents.reference_yield_receipt = dataclasses.replace(
            prior,
            attempts=(*prior.attempts, attempt),
            parsed_count=prior.parsed_count + parsed_count,
            valid_count=prior.valid_count + added,
            reason_flags=tuple(sorted({*prior.reason_flags, flag})),
        )

    def _record_segmentation_attempt(
        self,
        strategy: str,
        ref_text: str,
        *,
        segments: list[str] | None = None,
        spans: list[tuple[int, int]] | tuple[tuple[int, int], ...] | None = None,
        credible_starts: int | None = None,
        selected: bool,
        reason_flags: tuple[str, ...] = (),
    ) -> None:
        resolved_spans = tuple(spans or ())
        if not resolved_spans and segments:
            resolved_spans = _segments_to_spans(ref_text, segments)
        attempt = ReferenceSegmentationAttempt(
            strategy=strategy,
            spans=resolved_spans,
            credible_starts=credible_starts,
            selected=selected,
            reason_flags=reason_flags,
        )
        self._segmentation_attempts.append(attempt)
        if credible_starts is not None:
            current = self._credible_source_starts or 0
            self._credible_source_starts = max(current, credible_starts)
        if selected:
            self._selected_segmentation_spans = resolved_spans

    def _estimate_credible_source_starts(self, ref_text: str) -> int | None:
        estimates: list[int] = []
        native = self.contents.native_ref_strings
        if isinstance(native, (list, tuple)) and native:
            estimates.append(len(native))
        region_onsets = self._aligned_region_onset_count(ref_text)
        if region_onsets:
            estimates.append(region_onsets)
        marker_starts = len(list(_MARKER_LINE_RE.finditer(ref_text)))
        if marker_starts >= 3:
            estimates.append(marker_starts)
        if self._credible_source_starts is not None:
            estimates.append(self._credible_source_starts)
        return max(estimates) if estimates else None

    def _aligned_region_onset_count(self, ref_text: str) -> int:
        """Count unique layout anchors aligned to physical source offsets."""
        summaries = self._reference_region_summaries()
        if not summaries:
            return 0
        cache_key = (ref_text, tuple(id(s) for s in summaries))
        cached = self._aligned_region_onset_cache.get(cache_key)
        if cached is not None:
            return cached
        try:
            count = len(set(find_anchor_starts(ref_text, region_anchor_texts(summaries))))
        except Exception:  # noqa: BLE001 — receipt evidence is best-effort
            count = 0
        self._aligned_region_onset_cache[cache_key] = count
        return count

    def _record_yield_receipt(
        self,
        ref_text: str,
        selected_spans: tuple[tuple[int, int], ...],
        *,
        parsed_refs: list[PaperReference],
        duplicate_rate: float,
        duplicate_reasons: tuple[str, ...],
        source_record_count: int | None = None,
    ) -> None:
        credible_starts = self._estimate_credible_source_starts(ref_text)
        parsed_count = len(parsed_refs)
        valid_count = sum(
            bool((ref.title or "").strip() or (ref.authors or "").strip()) for ref in parsed_refs
        )
        reasons = set(duplicate_reasons)
        reasons.update(getattr(self.contents, "reference_boundary_reason_flags", None) or ())
        reasons.update(self._stream_reason_flags)
        unavailable_offsets = {
            "source_offsets_unavailable",
            "source_offsets_partially_unavailable",
        }.intersection(reasons)
        coverage = (
            None if unavailable_offsets else _source_character_coverage(ref_text, selected_spans)
        )

        expected_starts = len(selected_spans)
        if credible_starts is not None:
            expected_starts = max(expected_starts, credible_starts)
            if credible_starts >= 5 and valid_count < 0.6 * expected_starts:
                reasons.add("credible_start_under_yield")
        if (
            coverage is not None
            and coverage >= 0.5
            and len(selected_spans) >= 5
            and valid_count < 0.6 * len(selected_spans)
        ):
            reasons.add("parse_under_yield")
        if (
            source_record_count is not None
            and source_record_count >= 5
            and valid_count < source_record_count * 0.85
        ):
            reasons.add("source_record_under_yield")
            expected_starts = max(expected_starts, source_record_count)

        ordered_reasons = tuple(sorted(reasons))
        receipt = ReferenceYieldReceipt(
            credible_source_starts=credible_starts,
            attempts=tuple(self._segmentation_attempts),
            selected_spans=selected_spans,
            source_character_coverage=coverage,
            parsed_count=parsed_count,
            valid_count=valid_count,
            duplicate_rate=duplicate_rate,
            reason_flags=ordered_reasons,
        )
        self.contents.reference_yield_receipt = receipt
        if {
            "credible_start_under_yield",
            "parse_under_yield",
            "source_record_under_yield",
        }.intersection(reasons):
            denominator = (
                f" of {expected_starts} credible/selected starts" if expected_starts else ""
            )
            self.validation_issues.append(
                ValidationIssue(
                    "VAL_REF_LOW_YIELD",
                    IssueSeverity.WARNING,
                    f"{valid_count} valid parsed references{denominator}",
                    origin_stage="extract",
                    count=max(1, expected_starts - valid_count),
                    blocking=False,
                )
            )

    async def _segment_references(self, ref_text: str, seg_strategy: str) -> list[str]:
        """Return per-reference strings.

        ``geom`` runs the local geometry GBM and cascades region→LLM→CRF when
        geometry is absent or the model is unconfident; ``region`` segments by
        layout-region anchors with LLM→CRF fallback; ``crf`` runs the CRF
        directly; ``llm`` is anchor-emit with region→CRF fallback.

        Native pre-segmentation wins over any configured strategy: when the
        input carried already-delimited reference strings (JATS mixed-citations
        on ``contents.native_ref_strings``), segmentation is a solved problem —
        return them verbatim and skip the LLM/geom cascade entirely.
        """
        native = self.contents.native_ref_strings
        if isinstance(native, (list, tuple)) and native:
            logger.debug("Using %d pre-segmented native reference strings", len(native))
            segments = list(native)
            self._record_segmentation_attempt(
                "native",
                ref_text,
                segments=segments,
                credible_starts=len(segments),
                selected=True,
            )
            return segments

        if seg_strategy == "crf":
            return await asyncio.to_thread(self._crf_segment_or_recover, ref_text)

        if seg_strategy == "geom":
            # Offload the synchronous GBM predict to a worker thread so it does
            # not block the shared serve event loop (see _parse_refs_via_ner).
            geom_strings = await asyncio.to_thread(self._segment_geom, ref_text)
            if geom_strings is not None:
                return geom_strings
            return await self._segment_fallback_chain(ref_text)

        if seg_strategy == "region":
            region_strings = self._segment_region_anchors(ref_text, as_fallback=False)
            if region_strings:
                return region_strings
            return await self._segment_fallback_chain(ref_text, try_region=False)

        return await self._segment_llm_then_crf(ref_text)

    def _source_recall_shortfall(self, segment_count: int) -> int | None:
        """Source-record count when *segment_count* falls short of it, else None.

        The region tier's own alignment threshold is computed over surviving
        anchors, so it cannot see references the onset filter discarded. This is
        the missing recall term: the reference section's source record count is
        an independent lower bound on how many references exist.
        """
        min_recall = self._settings.REF_SEG_MIN_SOURCE_RECALL
        records = self._source_record_count
        if not min_recall or not records or records < 5:
            return None
        return records if segment_count < min_recall * records else None

    async def _segment_fallback_chain(self, ref_text: str, try_region: bool = True) -> list[str]:
        """Geom-decline cascade: region anchors (zero cost) → LLM → CRF."""
        region_reserve: list[str] | None = None
        if try_region:
            region_strings = self._segment_region_anchors(ref_text)
            if region_strings:
                records = self._source_recall_shortfall(len(region_strings))
                if records is None:
                    return region_strings
                # Keep the segmentation as a reserve rather than discarding it:
                # it is still better than the CRF last resort if the LLM fails.
                region_reserve = region_strings
                self._record_warning(
                    WarningCode.REF_SEG_REGION_CASCADE,
                    f"region segment count {len(region_strings)} < "
                    f"{self._settings.REF_SEG_MIN_SOURCE_RECALL:.2f} × {records} "
                    "reference-section source records",
                )
        if self._settings.REF_SEG_LLM_FALLBACK and not self._llm_skipped:
            return await self._segment_llm_then_crf(
                ref_text, try_region=False, reserve=region_reserve
            )
        self._record_segmentation_attempt(
            "llm_anchor", ref_text, selected=False, reason_flags=("tier_disabled",)
        )
        self._record_warning(
            WarningCode.REF_SEG_CRF_FALLBACK,
            "standard mode has no LLM tier"
            if self._llm_skipped
            else "LLM seg tier disabled (REF_SEG_LLM_FALLBACK=false)",
        )
        if region_reserve:
            return self._select_region_reserve(ref_text, region_reserve)
        return await asyncio.to_thread(self._crf_segment_or_recover, ref_text)

    def _select_region_reserve(self, ref_text: str, reserve: list[str]) -> list[str]:
        """Re-select a held-back region segmentation after the LLM tier failed."""
        self._record_segmentation_attempt(
            "region",
            ref_text,
            segments=reserve,
            credible_starts=self._aligned_region_onset_count(ref_text) or None,
            selected=True,
        )
        self._record_warning(
            WarningCode.REF_SEG_REGION_RECOVERY,
            f"kept {len(reserve)} region segment(s) after the LLM tier failed",
        )
        return reserve

    def _segment_geom(self, ref_text: str) -> list[str] | None:
        """Local geometry segmentation. Returns ref strings, or None to cascade."""
        lines = self.contents.ref_line_geometry
        if not lines:
            self._record_segmentation_attempt(
                "geom",
                ref_text,
                selected=False,
                reason_flags=("source_geometry_unavailable",),
            )
            # A PDF whose text layer was read still has page lines; it only
            # lacks a line the geometry capture took for the References header.
            self._record_warning(
                WarningCode.REF_SEG_GEOM_CASCADE,
                "no reference header line found in the text layer"
                if self.contents.ref_page_lines
                else "no ref-line geometry (DOCX/non-native)",
            )
            return None
        if getattr(self._settings, "REF_GEOM_TAGGER_MODEL_ID", None):
            tagged = self._segment_geom_tagger(ref_text, lines)
            if tagged is not None:
                return tagged
        segmenter = _get_geom_segmenter(self._settings)
        if segmenter is None:
            self._record_segmentation_attempt(
                "geom", ref_text, selected=False, reason_flags=("segmenter_unavailable",)
            )
            self._record_warning(
                WarningCode.REF_SEG_GEOM_CASCADE, "geom segmenter unavailable (deps/artifact)"
            )
            return None
        try:
            with _gbm_lock_for(segmenter):
                spans, confidence, labeled, aligned = segmenter.segment_spans(ref_text, lines)
        except Exception as e:  # noqa: BLE001 — any geom failure cascades
            self._record_segmentation_attempt(
                "geom", ref_text, selected=False, reason_flags=("segmentation_error",)
            )
            self._record_warning(WarningCode.REF_SEG_GEOM_CASCADE, f"geom error: {e!r}")
            self._override_inference_failed("REF_GEOM_SEG_MODEL_ID", e)
            return None
        self._override_inference_ran("REF_GEOM_SEG_MODEL_ID")
        # Alignment-yield gate: see REF_GEOM_MIN_ALIGN_YIELD in config.py for
        # the OOD rationale. Rides the same cascade path as a sub-threshold
        # confidence result.
        if labeled == 0:
            self._record_segmentation_attempt(
                "geom",
                ref_text,
                spans=spans,
                credible_starts=None,
                selected=False,
                reason_flags=("zero_labeled_starts",),
            )
            self._record_warning(
                WarningCode.REF_SEG_GEOM_CASCADE,
                f"geom alignment yield undefined (labeled 0, aligned {aligned})",
            )
            return None
        yield_ratio = aligned / labeled
        aligned_starts = aligned or None
        if yield_ratio < self._settings.REF_GEOM_MIN_ALIGN_YIELD:
            self._record_segmentation_attempt(
                "geom",
                ref_text,
                spans=spans,
                credible_starts=aligned_starts,
                selected=False,
                reason_flags=("low_alignment_yield",),
            )
            self._record_warning(
                WarningCode.REF_SEG_GEOM_CASCADE,
                f"geom alignment yield {yield_ratio:.2f} < "
                f"{self._settings.REF_GEOM_MIN_ALIGN_YIELD} "
                f"(labeled {labeled}, aligned {aligned})",
            )
            return None
        # Segment-count sanity gate: a confidently *under*-segmenting geom result
        # (arXiv/ACL bare-year styles the GBM's text features miss) clears both
        # the confidence and align-yield gates yet emits far too few spans. The
        # layout reference-onset count is an independent lower bound — when geom
        # emits fewer than GEOM_MIN_REGION_RATIO of it, decline and cascade like a
        # low-confidence result rather than trust the merged spans.
        region_onsets, receipt_region_onsets, min_region_ratio = self._geom_region_floor(ref_text)
        if region_onsets and len(spans) < min_region_ratio * region_onsets:
            self._record_segmentation_attempt(
                "geom",
                ref_text,
                spans=spans,
                credible_starts=max(aligned_starts or 0, receipt_region_onsets) or None,
                selected=False,
                reason_flags=("low_segment_count",),
            )
            self._record_warning(
                WarningCode.REF_SEG_GEOM_CASCADE,
                f"geom segment count {len(spans)} < "
                f"{min_region_ratio:.2f} × {region_onsets} region onsets",
            )
            return None
        if _one_span_over_a_list(spans, ref_text):
            self._record_segmentation_attempt(
                "geom",
                ref_text,
                spans=spans,
                credible_starts=aligned_starts,
                selected=False,
                reason_flags=("one_span_over_a_list",),
            )
            self._record_warning(
                WarningCode.REF_SEG_GEOM_CASCADE, "geom found one entry in a list of many years"
            )
            return None
        ref_strings = [ref_text[s:e] for s, e in spans]
        if ref_strings and confidence >= self._settings.REF_GEOM_SEG_CASCADE_THRESHOLD:
            self._record_segmentation_attempt(
                "geom", ref_text, spans=spans, credible_starts=aligned_starts, selected=True
            )
            # Not captured as seg training data: a model prediction, not an LLM
            # label (see save_seg_training_data).
            return ref_strings
        self._record_segmentation_attempt(
            "geom",
            ref_text,
            spans=spans,
            credible_starts=aligned_starts,
            selected=False,
            reason_flags=("low_confidence_or_empty",),
        )
        self._record_warning(
            WarningCode.REF_SEG_GEOM_CASCADE,
            f"geom low-confidence ({confidence:.3f} < "
            f"{self._settings.REF_GEOM_SEG_CASCADE_THRESHOLD}) or empty",
        )
        return None

    def _geom_region_floor(self, ref_text: str) -> tuple[int, int, float]:
        """Layout onsets, the onsets that align onto *ref_text*, and the segment-count floor.

        A geometry result with fewer than ``ratio × onsets`` spans is declined.
        The floor rises to ``GEOM_STRONG_REGION_RATIO`` when nearly every onset
        aligns, since the onset count is then a reliable lower bound.
        """
        region_onsets = self._region_onset_count()
        receipt_region_onsets = self._aligned_region_onset_count(ref_text) if region_onsets else 0
        min_region_ratio = GEOM_MIN_REGION_RATIO
        if (
            region_onsets
            and receipt_region_onsets >= GEOM_STRONG_REGION_ALIGN_FRACTION * region_onsets
        ):
            min_region_ratio = GEOM_STRONG_REGION_RATIO
        return region_onsets, receipt_region_onsets, min_region_ratio

    def _segment_geom_tagger(self, ref_text: str, lines: list[dict]) -> list[str] | None:
        """The opt-in geometry line tagger, asked before the GBM.

        Returns ref strings when its calibrated paper confidence clears the
        bundle's gate and the geometry tier's own checks pass; that answer is
        final (the line stream does not run over it). Otherwise ``None``, and
        the shipped geometry tier runs exactly as without the tagger, so a
        decline has no effect on the references. The declined ``geom_tagger``
        attempt is still listed in the receipt (``reference_yield.attempts``)
        with its reason, confidence and counts in ``reason_flags``, but carries
        no spans or credible starts that later code reads, and adds no warning.
        An error on one paper is a decline (``tagger_error``) that also adds a
        ``MODEL_OVERRIDE_INFERENCE_FAILED`` warning; errors on
        ``INFERENCE_FAILURE_LIMIT`` papers in a row stop the run.
        """
        try:
            tagger = _get_geom_tagger(self._settings)
            if tagger is None:
                self._decline_geom_tagger(ref_text, "tagger_unavailable")
                return None
            with inference_lock_for(getattr(tagger, "_session", None)):
                spans, confidence, labeled, aligned = tagger.segment_spans(ref_text, lines)
        except _PASS_THROUGH:
            raise
        except Exception as e:  # noqa: BLE001 — one paper's tagger failure is a decline
            logger.warning("geometry line tagger failed on this paper (%r); declining", e)
            self._decline_geom_tagger(ref_text, "tagger_error", f"error={type(e).__name__}")
            # Unlike a decline, an error is recorded on the paper; several in a row stop the run.
            self._override_inference_failed("REF_GEOM_TAGGER_MODEL_ID", e)
            return None
        self._override_inference_ran("REF_GEOM_TAGGER_MODEL_ID")
        counts = (
            f"confidence={confidence:.4f}",
            f"threshold={tagger.threshold:.4f}",
            f"labeled={labeled}",
            f"aligned={aligned}",
            f"spans={len(spans)}",
        )
        if labeled == 0:
            self._decline_geom_tagger(ref_text, "zero_labeled_starts", *counts)
            return None
        if aligned / labeled < self._settings.REF_GEOM_MIN_ALIGN_YIELD:
            self._decline_geom_tagger(ref_text, "low_alignment_yield", *counts)
            return None
        region_onsets, _receipt_onsets, min_region_ratio = self._geom_region_floor(ref_text)
        if region_onsets and len(spans) < min_region_ratio * region_onsets:
            self._decline_geom_tagger(ref_text, "low_segment_count", *counts)
            return None
        if _one_span_over_a_list(spans, ref_text):
            self._decline_geom_tagger(ref_text, "one_span_over_a_list", *counts)
            return None
        # ``accepts`` is False for a NaN confidence.
        if not spans or not tagger.accepts(confidence):
            self._decline_geom_tagger(ref_text, "low_confidence_or_empty", *counts)
            return None
        self._record_segmentation_attempt(
            "geom_tagger",
            ref_text,
            spans=spans,
            credible_starts=aligned or None,
            selected=True,
            reason_flags=("final", *counts),
        )
        return [ref_text[s:e] for s, e in spans]

    def _decline_geom_tagger(self, ref_text: str, reason: str, *detail: str) -> None:
        """List a declined tagger answer in the receipt; it has no effect on the references."""
        self._record_segmentation_attempt(
            "geom_tagger", ref_text, selected=False, reason_flags=(reason, *detail)
        )

    def _region_onset_count(self) -> int:
        """Count of layout reference-onset anchors, or 0 when unavailable.

        The same filtered ``reference_content`` region stream that
        ``_segment_region_anchors`` snaps onto ``ref_text`` — used only as an
        independent lower bound for the geom segment-count sanity gate. Never
        raises: an absent or malformed summary stream just disables the gate.
        """
        summaries = self._reference_region_summaries()
        if not summaries:
            return 0
        try:
            return len(region_anchor_texts(summaries))
        except Exception:  # noqa: BLE001 — the gate must never break extraction
            return 0

    def _reference_region_summaries(self) -> list:
        """Layout regions on the pages of the located reference rows.

        ``contents.region_summaries`` covers the whole document. Reference
        onsets from another list (a multi-article PDF, supplementary references
        the locator did not select, a tail trimmed off the section) would
        otherwise inflate the geom segment-count gate's lower bound and pull
        the region tier's alignment fraction under its threshold, declining
        both free tiers for a correct segmentation. Every summary is kept when
        the reference rows carry no page numbers, and so is any summary without
        a page.
        """
        summaries = list(getattr(self.contents, "region_summaries", None) or [])
        if self._reference_pages is None:
            return summaries
        first, last = self._reference_pages
        return [
            summary
            for summary in summaries
            if not isinstance(getattr(summary, "page", None), int) or first <= summary.page <= last
        ]

    async def _segment_llm_then_crf(
        self, ref_text: str, try_region: bool = True, reserve: list[str] | None = None
    ) -> list[str]:
        """LLM anchor-emit segmentation with region-anchor → CRF fallback.

        *reserve* is a region segmentation the caller held back on a recall
        shortfall; it is preferred over the CRF last resort if the LLM fails.
        """
        if self._llm_skipped:
            # A standard run reaches here only through an explicit ``llm`` strategy.
            self._record_segmentation_attempt(
                "llm_anchor", ref_text, selected=False, reason_flags=("tier_disabled",)
            )
            self._record_warning(WarningCode.REF_SEG_CRF_FALLBACK, "standard mode has no LLM tier")
            return await self._segment_after_llm(ref_text, try_region, reserve)
        try:
            anchors = await self.llm_client.segment_references(ref_text, file_hash=self.file_hash)
            ref_strings = segment_by_anchors(ref_text, anchors)
            spans = _segments_to_spans(ref_text, ref_strings)
            if ref_strings:
                self._record_segmentation_attempt(
                    "llm_anchor", ref_text, spans=spans, selected=True
                )
                self._save_seg_training_data(ref_text, ref_strings, settings=self._settings)
                return ref_strings
            self._record_warning(
                WarningCode.REF_SEG_CRF_FALLBACK, "LLM segmentation produced 0 usable spans"
            )
            self._record_segmentation_attempt(
                "llm_anchor", ref_text, selected=False, reason_flags=("no_usable_spans",)
            )
        except _PASS_THROUGH:
            raise
        except Exception as e:  # noqa: BLE001 — any seg failure triggers fallback
            self._record_segmentation_attempt(
                "llm_anchor", ref_text, selected=False, reason_flags=("segmentation_error",)
            )
            self._record_warning(WarningCode.REF_SEG_CRF_FALLBACK, f"LLM segmentation error: {e!r}")
        return await self._segment_after_llm(ref_text, try_region, reserve)

    async def _segment_after_llm(
        self, ref_text: str, try_region: bool, reserve: list[str] | None
    ) -> list[str]:
        """What follows an LLM tier that gave nothing: region anchors, the held-back
        region reserve, then the CRF last resort."""
        if try_region:
            region_strings = self._segment_region_anchors(ref_text)
            if region_strings:
                return region_strings
        if reserve:
            return self._select_region_reserve(ref_text, reserve)
        return await asyncio.to_thread(self._crf_segment_or_recover, ref_text)

    def _segment_region_anchors(
        self, ref_text: str, *, as_fallback: bool = True
    ) -> list[str] | None:
        """Zero-cost layout-region anchor segmentation.

        The first fallback tier on the geom-decline path (and the primary tier
        for ``REF_SEG_STRATEGY=region``); also the fallback after an explicit
        ``llm`` strategy fails. Declines (``None``) when the region stream is
        absent, too sparse, or does not align with the text.

        ``as_fallback`` distinguishes the two call contexts: when ``False``
        (an explicit ``region`` primary selection), ``REF_SEG_REGION_ANCHORS``
        is bypassed — that flag gates the FALLBACK TIER only, mirroring how
        ``REF_SEG_LLM_FALLBACK`` does not affect an explicit ``llm``
        strategy — every decline is recorded (never silent) so the cascade
        is observable, and a successful segmentation does NOT emit the
        fallback-tier recovery warning (that warning means "recovered after
        another tier declined", which is not true of the normal primary
        path).
        """
        if as_fallback and not self._settings.REF_SEG_REGION_ANCHORS:
            self._record_segmentation_attempt(
                "region", ref_text, selected=False, reason_flags=("tier_disabled",)
            )
            return None
        summaries = self._reference_region_summaries()
        if not summaries:
            self._record_segmentation_attempt(
                "region", ref_text, selected=False, reason_flags=("no_summaries",)
            )
            if not as_fallback:
                self._record_warning(
                    WarningCode.REF_SEG_REGION_CASCADE, "no layout regions available"
                )
            return None
        try:
            segments = segment_by_region_anchors(ref_text, summaries)
        except Exception as e:  # noqa: BLE001 — a fallback tier must never raise
            self._record_segmentation_attempt(
                "region", ref_text, selected=False, reason_flags=("segmentation_error",)
            )
            self._record_warning(WarningCode.REF_SEG_REGION_ERROR, f"region-anchor error: {e!r}")
            return None
        if segments:
            credible_starts = self._aligned_region_onset_count(ref_text)
            self._record_segmentation_attempt(
                "region",
                ref_text,
                segments=segments,
                credible_starts=credible_starts or None,
                selected=True,
            )
            if as_fallback:
                self._record_warning(
                    WarningCode.REF_SEG_REGION_RECOVERY,
                    f"recovered {len(segments)} segment(s) from layout regions",
                )
            return segments
        if not as_fallback:
            self._record_warning(
                WarningCode.REF_SEG_REGION_CASCADE, "too few anchors or misaligned with ref_text"
            )
        self._record_segmentation_attempt(
            "region",
            ref_text,
            credible_starts=self._aligned_region_onset_count(ref_text) or None,
            selected=False,
            reason_flags=("too_few_or_misaligned_anchors",),
        )
        return segments

    def _crf_segment_or_recover(self, ref_text: str) -> list[str]:
        """CRF last-resort segmentation, guarded so a populated references region
        never silently yields 0.

        Synchronous: an encoder-CRF load plus N sliding-window forward passes
        holding the process-wide inference lock. Every caller offloads it with
        ``asyncio.to_thread``, matching ``_segment_geom`` and
        ``_parse_refs_via_ner`` — ``bibr serve`` runs one async worker, so this
        on the loop is head-of-line blocking for every co-resident request. On CRF empty OR exception (e.g. a missing NER
        checkpoint), try a zero-LLM marker split; if that also fails on a
        substantial region, surface a HIGH-severity warning instead of 0 refs.
        """
        strategy = "crf"
        flags: tuple[str, ...] = ()
        if getattr(self._settings, "REF_TEXT_SEG_MODEL_ID", None):
            strategy = "text_tagger"
            ref_strings, failure_reason, flags = self._text_tagger_segment(ref_text)
            if failure_reason == "tagger_unavailable":
                # The shipped segmenter could not be loaded (an override that cannot
                # be loaded stops the run instead): the CRF it replaces runs.
                self._record_segmentation_attempt(
                    strategy, ref_text, selected=False, reason_flags=(failure_reason,)
                )
                strategy, flags = "crf", ()
        if strategy == "crf":
            ref_strings, failure_reason = self._crf_segment(ref_text)
        if ref_strings:
            self._record_segmentation_attempt(
                strategy, ref_text, segments=ref_strings, selected=True, reason_flags=flags
            )
            return ref_strings
        self._record_segmentation_attempt(
            strategy, ref_text, selected=False, reason_flags=(failure_reason, *flags)
        )
        if len(ref_text.strip()) >= _REF_REGION_NONEMPTY_MIN_CHARS:
            recovered = _marker_split_refs(ref_text)
            if recovered:
                self._record_segmentation_attempt(
                    "marker_split",
                    ref_text,
                    segments=recovered,
                    credible_starts=len(recovered),
                    selected=True,
                )
                self._record_warning(
                    WarningCode.REF_SEG_MARKER_SPLIT_RECOVERY,
                    f"recovered {len(recovered)} segment(s) by splitting on reference markers",
                )
                return recovered
            self._record_warning(
                WarningCode.REF_SEG_FAILED,
                f"references region present ({len(ref_text.strip())} chars) but 0 segments",
            )
        return ref_strings

    def _crf_segment(self, ref_text: str) -> tuple[list[str], str]:
        """The CRF segmenter's references, and the reason when there are none."""
        failure_reason = "no_segments"
        try:
            with LOCAL_INFERENCE_LOCK:
                ref_strings = _get_ner_segmenter(self._settings).segment(ref_text)
        except ModelOverrideError:
            # An overridden CRF that cannot be loaded stops the run.
            raise
        except Exception as e:  # noqa: BLE001 — a CRF load/inference failure must not 0 the refs
            ref_strings = []
            if self._llm_skipped and isinstance(e, ImportError):
                # A standard run on an install without the torch extra: the CRF was never
                # going to be there, so this is a missing optional dependency, not an error.
                failure_reason = "crf_unavailable"
                logger.info("CRF segmenter not installed; falling through (%s)", e)
            else:
                failure_reason = "segmentation_error"
                self._record_warning(WarningCode.REF_SEG_CRF_ERROR, f"CRF segmenter error: {e!r}")
                self._override_inference_failed("NER_SEG_CKPT", e)
        else:
            self._override_inference_ran("NER_SEG_CKPT")
        return ref_strings, failure_reason

    def _text_tagger_segment(self, ref_text: str) -> tuple[list[str], str, tuple[str, ...]]:
        """The text segmenter's references (``REF_TEXT_SEG_MODEL_ID``), in the CRF's place.

        Returns ``(references, reason when there are none, the model's figures)``.
        The segmenter answers a text that is not blank: when it finds no
        reference start in a list found by its heading, the list comes back as
        one reference, with ``no_reference_start`` in the figures and a
        ``REF_SEG_NOT_SPLIT`` warning, and no later tier runs. A list the
        locator only guessed (``REF_SECTION_INFERRED``) in which it finds no
        reference start is declined instead
        (``inferred_list_without_reference_start``): the guess and the model
        disagree, so the text is not exported as a reference, and the marker
        split and the notes' citations get their turn as after the CRF. An
        overridden segmenter that cannot be loaded stops the run; the shipped one
        that cannot be loaded answers ``tagger_unavailable`` and the CRF runs in
        its place. An error on this paper is a ``segmentation_error`` with a ``REF_SEG_CRF_ERROR`` and a
        ``MODEL_OVERRIDE_INFERENCE_FAILED`` warning, and the paper goes on to the
        CRF's own next tier; an error on several papers in a row stops the run
        (:func:`~bibr.utils.model_overrides.note_inference_failure`).
        """
        try:
            segmenter = _get_text_segmenter(self._settings)
            if segmenter is None:
                return [], "tagger_unavailable", ()
            with inference_lock_for(getattr(segmenter, "_session", None)):
                result = segmenter.segment_text(ref_text)
        except _PASS_THROUGH:
            raise
        except Exception as e:  # noqa: BLE001 — one paper's failure must not 0 the refs
            logger.warning("text reference segmenter failed on this paper (%r); declining", e)
            self._record_warning(
                WarningCode.REF_SEG_CRF_ERROR, f"text reference segmenter error: {e!r}"
            )
            self._override_inference_failed("REF_TEXT_SEG_MODEL_ID", e)
            return [], "segmentation_error", (f"error={type(e).__name__}",)
        self._override_inference_ran("REF_TEXT_SEG_MODEL_ID")
        if result.no_reference_start and result.segments:
            if self._reference_list_was_inferred():
                return [], "inferred_list_without_reference_start", result.receipt_flags()
            self._record_warning(
                WarningCode.REF_SEG_NOT_SPLIT,
                f"the text reference segmenter found no reference start in the reference list "
                f"({len(ref_text.strip())} chars); it could not be split into entries and is "
                "exported as one block",
            )
        return list(result.segments), "no_segments", result.receipt_flags()

    def _reference_list_was_inferred(self) -> bool:
        """Whether the locator took the reference list on a layout guess, not by its heading."""
        warnings = getattr(self.contents, "processing_warnings", None)
        if not isinstance(warnings, list):
            return False
        return any(
            getattr(warning, "code", None) == WarningCode.REF_SECTION_INFERRED
            for warning in warnings
        )

    def _authoritative_native_selected(self) -> bool:
        """Whether the selected segmentation is a JATS ref-list taken verbatim.

        Each ``<ref>`` is one reference by construction, so the junk filter
        (which drops short entries without a year) and the merge splitter
        (which cuts at in-title citations and bare years) can only lose or
        split real entries, shifting every later bib_id.
        """
        if getattr(self.contents, "native_ref_strings_authoritative", False) is not True:
            return False
        return any(
            attempt.strategy == "native" and attempt.selected
            for attempt in self._segmentation_attempts
        )

    def _maybe_split_merged(self, ref_strings: list[str]) -> list[str]:
        """Split merged reference strings when REF_SPLIT_MERGED_REFS is on.

        Segmenter-agnostic: runs on the post-segment strings regardless of which
        segmentation strategy produced them. One-sided-safe and best-effort.
        """
        if not self._settings.REF_SPLIT_MERGED_REFS:
            return ref_strings
        split, n_new = split_merged_refs(ref_strings)
        if n_new:
            self._record_warning(
                WarningCode.REF_SEG_MERGE_SPLIT,
                f"split merged reference strings into {n_new} more segment(s)",
            )
        return split

    def _override_inference_failed(self, env: str, exc: BaseException) -> None:
        """Record an overridden model's inference error on this paper; no-op for a default.

        Raises :class:`~bibr.exceptions.ModelOverrideError` when the override has
        raised on several papers in a row (:mod:`bibr.utils.model_overrides`).
        """
        warning = note_inference_failure(self._settings, env, exc, paper=self.file_hash or None)
        if warning is not None:
            self._record_warning(WarningCode(warning.code), warning.message)

    def _override_inference_ran(self, env: str) -> None:
        note_inference_success(self._settings, env, paper=self.file_hash or None)

    def _record_warning(self, code: WarningCode, message: str) -> None:
        """Log and persist a segmentation/parse fallback, recovery or loss so
        eval tooling can count it."""
        # INFO, not WARNING: the note is kept in the export (extraction.warnings),
        # where the CLI summary, ``bibr inspect`` and the batch report count it.
        logger.info("Reference extraction note %s: %s", code, message)
        # Also called from asyncio.to_thread workers (geom/CRF segmentation,
        # the NER parse); a single list.append is atomic under the GIL.
        # Mock(spec=PaperContents) doubles don't expose default_factory
        # dataclass fields — create the sink on first write if missing.
        if not hasattr(self.contents, "processing_warnings"):
            self.contents.processing_warnings = []
        self.contents.processing_warnings.append(ProcessingWarning(code, message))

    def _finalize_fields(self, fields: dict[str, Any], segment: str | None) -> dict[str, Any]:
        """:func:`_finalize_reference_fields` for one reference of the list.

        The repairs read the printed text, so an unforeseen shape can make one
        raise. That reference then keeps its fields as parsed, with a warning,
        instead of failing every reference of the paper.
        """
        try:
            return _finalize_reference_fields(dict(fields), segment)
        except Exception as e:  # noqa: BLE001 — one entry must not sink the list
            self._record_warning(
                WarningCode.REF_PARSE_FINALIZE_FAILED,
                f"reference {fields.get('bib_id')} kept as parsed: {e!r}",
            )
            return fields

    async def _reparse_split(
        self, batch: list[str], offset: int, depth: int
    ) -> tuple[list[Any], list[tuple[int, list[str], BaseException]]]:
        """Re-parse a degenerately-failed batch slice, halving on repeat failure.

        Returns ``(parsed_llm_refs, failed_spans)`` where each failed span is
        ``(document_offset, segments, cause)`` for the caller's NER fallback.
        ``depth`` bounds the recursion: with the default entry depth of 1 a
        15-ref batch retries as 8+7, then 4+4+4+3 — small enough for an 8k
        context window, and at most 6 extra LLM calls per failed batch.
        """
        numbered = "\n".join(f"{offset + i}. {r}" for i, r in enumerate(batch))
        try:
            refs = await self.llm_client.extract_references(
                numbered,
                file_hash=self.file_hash,
                start_index=offset,
                expected_count=len(batch),
            )
            return refs, []
        except asyncio.CancelledError:
            raise
        except _PASS_THROUGH:
            raise
        except BaseException as exc:  # noqa: BLE001 — every failure lands in a NER span
            if depth > 0 and len(batch) > 1 and _is_degenerate_ref_failure(exc):
                mid = (len(batch) + 1) // 2
                left, right = await asyncio.gather(
                    self._reparse_split(batch[:mid], offset, depth - 1),
                    self._reparse_split(batch[mid:], offset + mid, depth - 1),
                )
                return left[0] + right[0], left[1] + right[1]
            return [], [(offset, batch, exc)]

    async def _parse_references_llm(
        self, ref_text: str, ref_strings: list[str]
    ) -> list[PaperReference]:
        """Parse pre-segmented references in concurrent batches of ≤N."""
        positioned = await self._parse_references_llm_positioned(ref_text, ref_strings)
        ordered = [ref for _, ref in sorted(positioned, key=lambda item: item[0])]
        return _sequence_references(ordered)

    async def _parse_references_llm_positioned(
        self, ref_text: str, ref_strings: list[str], *, require_trusted: bool = False
    ) -> list[tuple[int, PaperReference]]:
        """Keep each numbered input index through retries and NER recovery."""
        batch_size = max(1, self._settings.REF_PARSE_BATCH_SIZE)
        batches = list(_chunk(ref_strings, batch_size))
        numbered_batches: list[str] = []
        batch_offsets: list[int] = []
        tasks = []
        offset = 1
        for batch in batches:
            numbered = "\n".join(f"{offset + i}. {r}" for i, r in enumerate(batch))
            numbered_batches.append(numbered)
            batch_offsets.append(offset)
            tasks.append(
                self.llm_client.extract_references(
                    numbered,
                    file_hash=self.file_hash,
                    start_index=offset,
                    expected_count=len(batch),
                )
            )
            offset += len(batch)

        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, _PASS_THROUGH):
                raise result
        llm_refs = []
        failures: list[BaseException] = []
        # Indices of refs in a batch the LLM returned with EVERY author null —
        # the observed batch-coherence failure (qual-grade30 M2). Authors are
        # rescued from each ref's own segment only for these; a lone null-author
        # ref in an otherwise-populated batch is left as the LLM emitted it.
        rescue_author_indices: set[int] = set()
        # Refs recovered from their own segments when an LLM batch hard-fails,
        # tagged with the batch's starting document index so they merge back in
        # order. A failed batch is never silently dropped: a *degenerate* failure
        # (timeout / output-cap loop) falls straight back to the NER parser,
        # while a *transient* failure (5xx/429 under concurrent-batch load) is
        # retried once and only then falls back.
        ner_recovered: list[tuple[int, PaperReference]] = []
        ner_attempted: set[int] = set()

        async def _fallback_to_ner(offset: int, segs: list[str], cause: BaseException) -> None:
            """Recover a failed span's refs via the NER parser, tagged with
            their document position so they merge back in order. Logs and gives
            up on just this span if NER itself fails."""
            if isinstance(cause, _PASS_THROUGH):
                raise cause
            failures.append(cause)
            last_index = offset + len(segs) - 1
            if require_trusted:
                ner_attempted.update(range(offset, last_index + 1))
            try:
                # Same offload as _parse_refs_via_ner: keep the CRF forward
                # pass off the shared serve event loop. The *aligned* variant
                # keeps one slot per input segment, so a survivor's tag is its
                # true document position rather than its position among the
                # survivors — the filtered variant silently pulled every ref
                # after a dropped slot one position earlier.
                aligned = await asyncio.to_thread(self._parse_references_ner_aligned, segs)
            except _PASS_THROUGH:
                raise
            except Exception as ner_exc:  # noqa: BLE001
                logger.error(
                    "Reference parse batch (indices %d-%d) hard-failed and "
                    "NER fallback also failed: %s",
                    offset,
                    last_index,
                    ner_exc,
                )
                # The span's references are gone. "A failed batch is never
                # silently dropped" is a contract this path was breaking: only
                # a log line marked the loss, so the export was
                # indistinguishable from a paper that simply printed fewer
                # references.
                self._record_warning(
                    WarningCode.REF_PARSE_LOST,
                    f"indices {offset}-{last_index}, 0/{len(segs)} refs recovered "
                    f"(NER fallback also failed: {ner_exc.__class__.__name__})",
                )
                return
            recovered = [(slot, ref) for slot, ref in enumerate(aligned) if ref is not None]
            for slot, rec in recovered:
                ner_recovered.append((offset + slot, rec))
            self._record_warning(
                WarningCode.REF_PARSE_NER_FALLBACK,
                f"indices {offset}-{last_index}, {len(recovered)}/{len(segs)} refs "
                f"recovered ({cause.__class__.__name__})",
            )

        for bi, res in enumerate(results):
            if isinstance(res, BaseException):
                # A degenerate failure (the model timed out or looped to its
                # output-token cap) is deterministic under greedy decoding —
                # re-asking the IDENTICAL prompt just reproduces the loop. But
                # on small-context servers the same signature is usually
                # size-induced (the batch overflowed the window), and a SMALLER
                # prompt is a different prompt: split the batch and retry the
                # halves (then quarters) before surrendering the span to NER.
                if _is_degenerate_ref_failure(res):
                    b, off = batches[bi], batch_offsets[bi]
                    # An output-cap truncation still delivered the complete
                    # leading refs in its raw completion; keep those and shrink
                    # the batch to the un-parsed tail before splitting / NER.
                    # A surplus object must not occupy a later batch's slot.
                    salvaged = _salvage_truncated_batch(res, off)[: len(b)]
                    if salvaged:
                        llm_refs.extend(salvaged)
                        self._record_warning(
                            WarningCode.REF_PARSE_SALVAGE_RECOVERY,
                            f"indices {off}-{off + len(salvaged) - 1}, "
                            f"{len(salvaged)}/{len(b)} refs salvaged from truncated "
                            f"completion ({res.__class__.__name__})",
                        )
                        b, off = b[len(salvaged) :], off + len(salvaged)
                        if not b:
                            continue
                    logger.warning(
                        "Reference parse batch (indices %d-%d) failed degenerately (%s); %s",
                        off,
                        off + len(b) - 1,
                        res,
                        "splitting batch before NER fallback"
                        if len(b) > 1
                        else "falling back to NER",
                    )
                    if len(b) > 1:
                        mid = (len(b) + 1) // 2
                        (l_refs, l_failed), (r_refs, r_failed) = await asyncio.gather(
                            self._reparse_split(b[:mid], off, depth=1),
                            self._reparse_split(b[mid:], off + mid, depth=1),
                        )
                        split_refs = l_refs + r_refs
                        if split_refs:
                            self._record_warning(
                                WarningCode.REF_PARSE_SPLIT_RECOVERY,
                                f"indices {off}-{off + len(b) - 1}, "
                                f"{len(split_refs)}/{len(b)} refs re-parsed in "
                                f"smaller batches ({res.__class__.__name__})",
                            )
                            llm_refs.extend(split_refs)
                        for span_off, span_segs, span_exc in l_failed + r_failed:
                            await _fallback_to_ner(span_off, span_segs, span_exc)
                    else:
                        await _fallback_to_ner(off, b, res)
                    continue
                logger.warning("Reference parse batch failed: %s; retrying once", res)
                try:
                    res = await self.llm_client.extract_references(
                        numbered_batches[bi],
                        file_hash=self.file_hash,
                        start_index=batch_offsets[bi],
                        expected_count=len(batches[bi]),
                    )
                except asyncio.CancelledError:
                    # Cancellation is not a parse failure — propagate it so the
                    # cancelled coroutine actually stops, never divert to NER.
                    raise
                except _PASS_THROUGH:
                    raise
                except BaseException as retry_exc:  # noqa: BLE001
                    await _fallback_to_ner(batch_offsets[bi], batches[bi], retry_exc)
                    continue
            # ``res`` non-empty, not ``len(res) > 1``: with a batch size of 15,
            # a paper whose reference count is 1 mod 15 ends in a single-entry
            # remainder batch, and requiring two refs left that last reference
            # permanently unrescuable. A one-ref batch that came back
            # author-less IS an all-null batch — there is no
            # "otherwise-populated batch" for it to be the odd one out of.
            if res and all(not r.authors for r in res):
                rescue_author_indices.update(r.index for r in res)
                logger.warning(
                    "Reference parse batch returned all-null authors for %d refs "
                    "(indices %s-%s); rescuing from segments",
                    len(res),
                    res[0].index,
                    res[-1].index,
                )
            llm_refs.extend(res)

        # With XML anchors even an empty reply can go through aligned recovery.
        # The caller checks for total failure including the structured entries.
        if tasks and not llm_refs and not ner_recovered and not require_trusted:
            # Nothing recovered at all (every batch failed the LLM *and* its NER
            # fallback) — an empty result here would be indistinguishable from a
            # paper without references, so fail loud. If NER recovered any batch,
            # we keep those refs rather than discarding a partial-but-valid list.
            # ``failures`` can be empty here: the prompt invites skipping
            # entries it cannot parse, so every batch can "succeed" while
            # returning nothing. Indexing it unguarded turned that into an
            # IndexError — reported as a crash rather than the upstream
            # failure it is. Mirrors the chunked path's guard.
            cause = failures[0] if failures else None
            raise UpstreamServiceError(
                "LLM",
                f"All {len(tasks)} reference parse batches failed",
                cause,
            ) from cause

        if require_trusted:
            # The client marks positional guesses after invalid numbering.
            # Give those slots to NER, just like missing or duplicate indices.
            counts = Counter(ref.index for ref in llm_refs)
            counts.update(index for index, _ in ner_recovered)
            llm_refs = [
                ref
                for ref in llm_refs
                if ref.index_trusted
                and 1 <= ref.index <= len(ref_strings)
                and counts[ref.index] == 1
            ]
        self._save_ref_training_data(ref_text, llm_refs, settings=self._settings)

        all_refs = []
        for ref in llm_refs:
            # An untrusted index is a positional guess, so the segment it points
            # at may belong to a neighbouring reference. Withhold it entirely:
            # every segment-anchored backfill downstream — issue recovery here,
            # author rescue below, DOI rescue inside
            # ``_finalize_reference_fields`` — would otherwise copy another
            # reference's printed values onto this one verbatim.
            segment = (
                ref_strings[ref.index - 1]
                if ref.index_trusted and 0 < ref.index <= len(ref_strings)
                else None
            )
            # The LLM sometimes returns the printed "55(7)" whole in one field.
            # The NER path splits that before the segment-anchored backfill;
            # this path only backfilled, so the combined form survived into
            # ``volume`` *and* defeated the backfill, which anchors its regex on
            # a clean volume.
            volume, issue = _normalize_vol_issue(ref.volume, ref.issue, segment or "")
            fields = self._finalize_fields(
                {
                    **ref.model_dump(),
                    "bib_id": ref.index,
                    "year": ref.year if ref.year else None,
                    "volume": volume,
                    "issue": issue,
                    "authors": ref.authors
                    or (
                        _rescue_authors_from_segment(segment)
                        if ref.index in rescue_author_indices
                        else None
                    ),
                    "editors": ref.editors or None,
                },
                segment,
            )
            all_refs.append(PaperReference.model_validate(fields))

        # Recovered references carry their input position separately because
        # each NER call numbers its own batch from one.
        positioned: list[tuple[int, PaperReference]] = [
            (lref.index, built) for lref, built in zip(llm_refs, all_refs, strict=True)
        ]
        positioned.extend(ner_recovered)
        await self._recover_skipped_segments(positioned, ref_strings, ner_attempted)
        return positioned

    async def _recover_skipped_segments(
        self,
        positioned: list[tuple[int, PaperReference]],
        ref_strings: list[str],
        ner_attempted: set[int],
    ) -> None:
        """Re-parse segments no batch ever returned a reference for, in place.

        A batch that raises is already routed to NER. A batch that *succeeds*
        while quietly returning 12 refs for 15 numbered entries was not: the
        three skipped entries were dropped with only a log warning, which reads
        downstream as a paper that simply printed fewer references and silently
        breaks every numbered inline citation past the gap. The prompt
        explicitly invites skipping entries it cannot parse, so this is the
        expected failure, not an exotic one.

        Recovery is the same NER parser the hard-failure path uses, applied
        only to the missing slots and tagged with their true document position.
        """
        # A ref the LLM returned with neither a title nor authors does not
        # count as covered: _sequence_references drops it further down, and it
        # would take the entry's slot with it — deleting one printed reference
        # and shifting every later bib_id, so [8]..[15] all resolve one row
        # off. Treat those slots as missing and re-parse them like any other.
        stubs = sorted({index for index, ref in positioned if _is_stub_reference(ref)})
        if not ref_strings:
            if stubs:
                self._record_warning(
                    WarningCode.REF_PARSE_LOST,
                    f"{len(stubs)} ref(s) parsed with no title and no authors were dropped; "
                    "no reference strings were available to re-parse them",
                )
            return
        covered = {index for index, ref in positioned if not _is_stub_reference(ref)}
        missing = [
            i for i in range(1, len(ref_strings) + 1) if i not in covered and i not in ner_attempted
        ]
        if not missing:
            return
        try:
            aligned = await asyncio.to_thread(
                self._parse_references_ner_aligned, [ref_strings[i - 1] for i in missing]
            )
        except _PASS_THROUGH:
            raise
        except Exception as ner_exc:  # noqa: BLE001 — recovery is best-effort
            logger.error("NER recovery of %d skipped refs failed: %s", len(missing), ner_exc)
            self._record_warning(
                WarningCode.REF_PARSE_LOST,
                f"{len(missing)} ref(s) skipped by the LLM, 0 recovered "
                f"(NER failed: {ner_exc.__class__.__name__})",
            )
            return
        if len(aligned) != len(missing):
            # ``_parse_references_ner_aligned`` guarantees one slot per input,
            # so this is unreachable in production — but this whole path is
            # best-effort recovery, and raising here would turn a partial
            # result into a failed extraction.
            logger.error(
                "NER recovery returned %d slots for %d skipped refs; skipping recovery",
                len(aligned),
                len(missing),
            )
            return
        recovered = [
            (index, ref)
            for index, ref in zip(missing, aligned, strict=True)
            if ref and not _is_stub_reference(ref)
        ]
        # Drop the stub that occupied a slot NER has now filled, so the entry
        # is not represented twice on the way into _sequence_references.
        replaced = {index for index, _ in recovered}
        if replaced:
            positioned[:] = [
                item
                for item in positioned
                if not (item[0] in replaced and _is_stub_reference(item[1]))
            ]
        positioned.extend(recovered)
        self._record_warning(
            WarningCode.REF_PARSE_NER_FALLBACK,
            f"{len(recovered)}/{len(missing)} ref(s) skipped by the LLM recovered via NER",
        )

    async def _parse_references_llm_chunked(
        self, ref_text: str, ref_strings: list[str]
    ) -> list[PaperReference]:
        """Parse the reference list in region-aligned, chunk-tolerant LLM calls.

        Each chunk is a contiguous slice of ``ref_text`` (:func:`region_chunks`
        when the layout-region stream aligns, else a greedy grouping of the
        already-segmented ``ref_strings`` via :func:`_group_segments_into_chunks`).
        The chunk prompt finds its own reference boundaries rather than trusting
        a numbered contract, so upstream under/over-segmentation is non-critical
        on this path — unlike :meth:`_parse_references_llm`.

        Failure discipline mirrors the batched-LLM path: a degenerate failure
        (timeout / output-token-cap loop) is deterministic under greedy
        decoding, so it skips the retry and falls straight back to the NER
        parser on that chunk's members; a transient failure is retried once
        before falling back.
        """
        # Parse-chunk sourcing is a distinct axis from the seg-cascade tier:
        # region_chunks() here only shapes parse batches, so it runs regardless
        # of REF_SEG_REGION_ANCHORS (which gates the region *segmentation* tier).
        summaries = self._reference_region_summaries()
        chunks = region_chunks(ref_text, summaries)
        if chunks is None:
            chunks = _group_segments_into_chunks(ref_strings, _CHUNK_TARGET_CHARS)
        if not chunks:
            return []

        tasks = [
            self.llm_client.extract_references_chunk(chunk, file_hash=self.file_hash)
            for chunk in chunks
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, _PASS_THROUGH):
                raise result

        ordered_refs: list[PaperReference] = []
        failures: list[BaseException] = []

        async def _fallback_to_ner(ci: int, cause: BaseException) -> list[PaperReference]:
            """Recover chunk ``ci``'s refs via the NER parser. Members are the
            already-segmented refs that fall inside the chunk, or — when the
            chunk was built from raw region text with no matching segment
            (rare) — a zero-LLM marker split, or the whole chunk as a single
            entry as the last resort."""
            if isinstance(cause, _PASS_THROUGH):
                raise cause
            failures.append(cause)
            chunk = chunks[ci]
            members = _chunk_ner_members(chunk, ref_strings)
            try:
                # Same offload as _parse_refs_via_ner: keep the CRF forward
                # pass off the shared serve event loop.
                recovered = await asyncio.to_thread(self._parse_references_ner, members)
            except _PASS_THROUGH:
                raise
            except Exception as ner_exc:  # noqa: BLE001
                logger.error(
                    "Reference parse chunk %d hard-failed and NER fallback also failed: %s",
                    ci,
                    ner_exc,
                )
                # Same contract as the batched path: a dropped chunk must be
                # visible in the export, not only in the log.
                self._record_warning(
                    WarningCode.REF_PARSE_LOST,
                    f"chunk {ci}, 0/{len(members)} refs recovered "
                    f"(NER fallback also failed: {ner_exc.__class__.__name__})",
                )
                return []
            self._record_warning(
                WarningCode.REF_PARSE_NER_FALLBACK,
                f"chunk {ci}, {len(recovered)}/{len(members)} refs recovered",
            )
            return recovered

        for ci, res in enumerate(results):
            if isinstance(res, BaseException):
                if _is_degenerate_ref_failure(res):
                    logger.warning(
                        "Reference parse chunk %d failed degenerately (%s); "
                        "skipping retry, falling back to NER",
                        ci,
                        res,
                    )
                    ordered_refs.extend(await _fallback_to_ner(ci, res))
                    continue
                logger.warning("Reference parse chunk %d failed: %s; retrying once", ci, res)
                try:
                    res = await self.llm_client.extract_references_chunk(
                        chunks[ci], file_hash=self.file_hash
                    )
                except asyncio.CancelledError:
                    # Cancellation is not a parse failure — propagate it so the
                    # cancelled coroutine actually stops, never divert to NER.
                    raise
                except _PASS_THROUGH:
                    raise
                except BaseException as retry_exc:  # noqa: BLE001
                    ordered_refs.extend(await _fallback_to_ner(ci, retry_exc))
                    continue

            chunk_refs = []
            for ref in res:
                fields = self._finalize_fields(
                    {
                        **ref.model_dump(),
                        "bib_id": ref.index,
                        "year": ref.year if ref.year else None,
                        "editors": ref.editors or None,
                    },
                    None,
                )
                chunk_refs.append(PaperReference.model_validate(fields))
            ordered_refs.extend(chunk_refs)

        if tasks and not ordered_refs:
            # Every chunk failed the LLM *and* its NER fallback — an empty
            # result here would be indistinguishable from a paper without
            # references, so fail loud rather than silently exporting 0 refs.
            cause = failures[0] if failures else None
            raise UpstreamServiceError(
                "LLM", f"All {len(tasks)} reference parse chunks failed", cause
            ) from cause

        return _sequence_references(ordered_refs)

    def _ref_llm_record(self, segment: str, fields: dict, index: int) -> PaperReference:
        finalized = self._finalize_fields(
            dict(
                fields,
                title=fields.get("title") or "",
                bib_id=index + 1,
                is_in_press=_is_in_press(segment),
            ),
            segment,
        )
        return PaperReference.model_validate(finalized)

    async def _parse_references_ner_review_aligned(
        self, ref_strings: list[str]
    ) -> list[PaperReference | None]:
        from bibr.clients.ref_llm import parse_batch
        from bibr.extract.ref_review import fold, improves, reasons

        aligned = await asyncio.to_thread(self._parse_references_ner_aligned, ref_strings)
        if not self._settings.REF_NER_LLM_FALLBACK or self._llm_skipped:
            return aligned
        kwargs: dict[str, Any] = {
            "min_coverage": self._settings.REF_NER_LLM_MIN_COVERAGE,
            "long_chars": self._settings.REF_NER_LLM_LONG_CHARS,
        }
        flagged = [
            (i, reasons(text, ref, **kwargs))
            for i, (text, ref) in enumerate(zip(ref_strings, aligned, strict=True))
        ]
        flagged = [(i, flags) for i, flags in flagged if flags]
        configured = bool(self._settings.REF_LLM_BASE_URL and self._settings.REF_LLM_MODEL)
        selected = flagged[: self._settings.REF_NER_LLM_MAX_REVIEWS] if configured else []
        receipt: dict[str, Any] = {
            "model": self._settings.REF_LLM_MODEL,
            "status": "configured" if configured else "not_configured",
            "flagged": len(flagged),
            "attempted": len(selected),
            "accepted": 0,
            "failed": 0,
            "rejected": 0,
            "skipped": len(flagged) - len(selected),
            "reasons": dict(Counter(flag for _, flags in flagged for flag in flags)),
        }
        if selected:
            recorder = getattr(self.llm_client, "record_reference_usage", None)
            parser_inputs = _strip_enum_markers(ref_strings)
            records: list[dict[str, Any] | None] = [None] * len(selected)
            try:
                records = await parse_batch(
                    [parser_inputs[i] for i, _ in selected],
                    self._settings,
                    usage_recorder=recorder if callable(recorder) else None,
                )
            except ValueError as exc:
                # A key that may not be sent (refuse_plaintext_key). The local
                # parses stand, as after a failed review.
                logger.error("Reference review not sent: %s", exc)
            for (index, _flags), fields in zip(selected, records, strict=True):
                if fields is None:
                    receipt["failed"] += 1
                    continue
                try:
                    candidate = self._ref_llm_record(ref_strings[index], fields, index)
                except (ValueError, TypeError):
                    receipt["failed"] += 1
                    continue
                current = aligned[index]
                if not improves(ref_strings[index], current, candidate, **kwargs):
                    receipt["rejected"] += 1
                    continue
                if current is not None:
                    # These source-backed fields are outside the fine-tune's
                    # contract. Preserve them without voting on its 14 fields.
                    for key in ("arxiv", "pmid", "series", "access_date", "note"):
                        value = getattr(current, key)
                        if value and fold(value) in fold(ref_strings[index]):
                            setattr(candidate, key, value)
                aligned[index] = candidate
                receipt["accepted"] += 1
            self._stream_reason_flags.add("ner_ref_llm_review")
        previous = getattr(self.contents, "reference_review_receipt", None)
        if isinstance(previous, dict):
            for key in ("flagged", "attempted", "accepted", "failed", "rejected", "skipped"):
                receipt[key] += previous[key]
            receipt["reasons"] = dict(Counter(previous["reasons"]) + Counter(receipt["reasons"]))
        self.contents.reference_review_receipt = receipt
        logger.info(
            "NER reference review: %d flagged, %d attempted, %d accepted, %d failed, %d rejected, %d skipped",
            receipt["flagged"],
            receipt["attempted"],
            receipt["accepted"],
            receipt["failed"],
            receipt["rejected"],
            receipt["skipped"],
        )
        return aligned

    async def _parse_references_ref_llm(self, ref_strings: list[str]) -> list[PaperReference]:
        aligned = await self._parse_references_ref_llm_aligned(ref_strings)
        return _sequence_references([ref for ref in aligned if ref is not None])

    async def _parse_references_ref_llm_aligned(
        self, ref_strings: list[str]
    ) -> list[PaperReference | None]:
        from bibr.clients.ref_llm import parse_batch

        recorder = getattr(self.llm_client, "record_reference_usage", None)
        records = await parse_batch(
            _strip_enum_markers(ref_strings),
            self._settings,
            usage_recorder=recorder if callable(recorder) else None,
        )
        aligned: list[PaperReference | None] = [None] * len(ref_strings)
        for index, (segment, fields) in enumerate(zip(ref_strings, records, strict=True)):
            if fields is None:
                continue
            try:
                aligned[index] = self._ref_llm_record(segment, fields, index)
            except (ValueError, TypeError):
                continue
        missing = [i for i, ref in enumerate(aligned) if ref is None or _is_stub_reference(ref)]
        if missing:
            self._record_warning(
                WarningCode.REF_PARSE_NER_FALLBACK,
                f"Dedicated reference parser declined or failed {len(missing)} of "
                f"{len(ref_strings)} entries; attempting aligned NER recovery",
            )
            try:
                recovered = await asyncio.to_thread(
                    self._parse_references_ner_aligned, [ref_strings[i] for i in missing]
                )
                for index, ref in zip(missing, recovered, strict=True):
                    aligned[index] = ref
            except ModelOverrideError:
                raise
            except Exception:  # noqa: BLE001 — keep successful model entries
                self._record_warning(
                    WarningCode.REF_PARSE_LOST,
                    "NER recovery failed after dedicated reference parsing; "
                    "completed reference entries were retained",
                )
        self._stream_reason_flags.add("ref_llm_parser_selected")
        return aligned

    def _parse_references_ner(self, ref_strings: list[str]) -> list[PaperReference]:
        """Parse pre-segmented reference strings with the NER parser (batched).

        List-numbering markers are stripped from the parser input only; the
        verbatim segments are kept for issue backfill.
        """
        aligned = self._parse_references_ner_aligned(ref_strings)
        return _sequence_references([ref for ref in aligned if ref is not None])

    def _parse_references_ner_aligned(self, ref_strings: list[str]) -> list[PaperReference | None]:
        """Parse a batch while retaining one output slot per input citation.

        Production extraction filters empty slots through
        :meth:`_parse_references_ner`; evaluation uses the alignment to keep
        invalid outputs in metric denominators.
        """
        ref_parser = _get_ner_parser(self._settings, self._memory_mode)
        parser_inputs = _strip_enum_markers(ref_strings)
        lock = inference_lock_for(getattr(ref_parser, "session", None))
        if lock is not LOCAL_INFERENCE_LOCK:
            # Sibling papers parse at once: their own copy keeps each one's
            # last_truncated_count, which parse_batch writes on the instance.
            ref_parser = copy.copy(ref_parser)
        with lock:
            try:
                parsed = ref_parser.parse_batch(parser_inputs)
            except Exception as e:
                # The callers record the lost references; an overridden parser's
                # error is recorded on the paper too, and several stop the run.
                self._override_inference_failed("NER_PARSER_CKPT", e)
                raise
            self._override_inference_ran("NER_PARSER_CKPT")
            truncated = getattr(ref_parser, "last_truncated_count", 0)
            # When inputs exceed the NER parser's max_seq_len window (e.g. long
            # consortium author lists), run a single bounded tail-window pass to
            # recover trailing title/container/year/pages/DOI fields cleanly.
            max_seq_len = getattr(ref_parser, "max_seq_len", None)
            if isinstance(truncated, int) and truncated > 0 and isinstance(max_seq_len, int):
                tail_targets: list[tuple[int, str]] = []
                for idx, (parser_text, fields) in enumerate(
                    zip(parser_inputs, parsed, strict=True)
                ):
                    if len(parser_text) < _TRUNCATED_TAIL_MIN_CHARS:
                        continue
                    if not (
                        fields.get("title") and fields.get("year") is not None and fields.get("doi")
                    ):
                        tail_slice = _tail_slice_for_ner(parser_text, max_seq_len)
                        if tail_slice and tail_slice != parser_text:
                            tail_targets.append((idx, tail_slice))
                if tail_targets:
                    try:
                        tail_parsed = ref_parser.parse_batch([t for _, t in tail_targets])
                        for (idx, tail_slice), tail_fields in zip(
                            tail_targets, tail_parsed, strict=True
                        ):
                            repair_ner_reference_fields(tail_fields, tail_slice)
                            head_fields = parsed[idx]
                            for key in _TAIL_MERGE_FIELDS:
                                val = tail_fields.get(key)
                                if not val:
                                    continue
                                if not head_fields.get(key):
                                    head_fields[key] = val
                                elif (
                                    key == "doi"
                                    and isinstance(val, str)
                                    and isinstance(head_fields.get("doi"), str)
                                    and val.lower().startswith(str(head_fields["doi"]).lower())
                                    and len(val) > len(str(head_fields["doi"]))
                                ):
                                    head_fields["doi"] = val
                    except Exception:  # noqa: BLE001 — deterministic rescue still runs below
                        logger.debug("Tail-window NER recovery failed; using deterministic rescue")
        if isinstance(truncated, int) and truncated > 0:
            self._record_warning(
                WarningCode.REF_PARSE_TRUNCATED,
                f"{truncated} reference(s) longer than the NER parser's input window; "
                "their trailing fields were not parsed",
            )
        # Deterministic field-boundary repairs over the tagger's output
        # (untitled web refs, run-on titles, access-date years); see
        # bibr.extract.ref_field_repair.
        fired_by_slot: list[list[str]] = [
            repair_ner_reference_fields(fields, parser_text)
            for parser_text, fields in zip(parser_inputs, parsed, strict=True)
        ]
        drop_container_stops(parsed)
        aligned: list[PaperReference | None] = []
        parsed_count = 0
        was_truncated = isinstance(truncated, int) and truncated > 0
        for ref_text, parser_text, fields, fired in zip(
            ref_strings, parser_inputs, parsed, fired_by_slot, strict=True
        ):
            title = fields.get("title") or ""
            authors = fields.get("authors")
            # Strip punctuation noise + split a combined "N(M)" before the
            # segment-anchored backfill (which needs a clean volume).
            volume, issue = _normalize_vol_issue(
                fields.get("volume"), fields.get("issue"), ref_text
            )
            year = fields.get("year")
            if year is None and (was_truncated or len(parser_text) >= _TRUNCATED_TAIL_MIN_CHARS):
                year = _rescue_year_from_tail(ref_text)
            ref_fields = self._finalize_fields(
                {
                    "bib_id": parsed_count + 1,
                    "title": title,
                    "authors": authors,
                    "container": fields.get("container"),
                    "year": year,
                    "volume": volume,
                    "issue": issue,
                    "first_page": fields.get("first_page"),
                    "last_page": fields.get("last_page"),
                    "doi": fields.get("doi"),
                    "url": fields.get("url"),
                    "publisher": fields.get("publisher"),
                    "editors": fields.get("editors"),
                    "edition": fields.get("edition"),
                    # Every field the decoder maps must be passed on here, or
                    # it is dropped before export (TestNerPathKeepsNerOnlyFields
                    # guards it). Verbatim: finalize leaves these five alone.
                    "arxiv": fields.get("arxiv"),
                    "pmid": fields.get("pmid"),
                    "series": fields.get("series"),
                    "access_date": fields.get("access_date"),
                    "note": fields.get("note"),
                    # The NER tag set has no in-press concept, so the tagger
                    # drops the year *and* leaves the flag false — an
                    # "(in press)" reference exported year: null,
                    # is_in_press: false under the default parse strategy and
                    # its in-text citation could never match. Read it off the
                    # segment, the way _backfill_vancouver_tail already does.
                    "is_in_press": _is_in_press(ref_text),
                },
                ref_text,
            )
            if lone_container_as_title(ref_fields, ref_text):
                # The type was inferred from a container the entry does not have.
                ref_fields["bib_type"] = migrate_bib_type(
                    _infer_bibtype(None, None, ref_text or ref_fields["title"])
                )
            has_title = bool((ref_fields.get("title") or "").strip())
            has_authors = bool((ref_fields.get("authors") or "").strip())
            if not has_title and not has_authors:
                printed_number = (
                    None if "editorial_note" in fired else _printed_entry_number(ref_text)
                )
                raw_body = collapse_ws(parser_text)
                looks_substantive = bool(
                    raw_body
                    and any(ch.isalnum() for ch in raw_body)
                    and not _BARE_LOCATOR_FRAGMENT_RE.fullmatch(raw_body)
                    and (
                        len(raw_body) >= _UNRESOLVED_SLOT_MIN_CHARS
                        or bool(_DOI_RESCUE_BARE_RE.search(raw_body))
                        or "http" in raw_body.lower()
                        or "www." in raw_body.lower()
                    )
                )
                if printed_number is not None and printed_number > 0 and looks_substantive:
                    existing_note = (ref_fields.get("note") or "").strip()
                    slot_note = f"{_UNRESOLVED_NER_SLOT_PREFIX} #{printed_number}] {raw_body}"
                    if existing_note and existing_note not in raw_body:
                        slot_note = f"{slot_note} ({existing_note})"
                    ref_fields["bib_id"] = printed_number
                    ref_fields["title"] = ""
                    ref_fields["note"] = slot_note
                    aligned.append(PaperReference.model_validate(ref_fields))
                    parsed_count += 1
                else:
                    aligned.append(None)
                continue
            aligned.append(PaperReference.model_validate(ref_fields))
            parsed_count += 1
        return aligned

    def parse_printed_reference(self, text: str) -> PaperReference | None:
        """Parse one printed citation with the NER parser, as an entry of the list is parsed.

        The paper's own citation line (``bibr.extract.self_citation``) goes
        through the same parser, repairs and finalize as a reference entry, and
        no fine-tuned review. None when the parser reads neither a title nor
        authors in it.
        """
        return self._parse_references_ner_aligned([text])[0]

    # ------------------------------------------------------------------
    # Reference line stream (bibr.extract.ref_line_stream)
    # ------------------------------------------------------------------

    def _consider_line_stream(
        self,
        ref_df: pd.DataFrame,
        ref_text: str,
        ref_strings: list[str],
        seg_strategy: str,
    ) -> _StreamChoice | None:
        """Segment the section as one line stream; decide whether it replaces the cascade.

        Runs for the ``geom`` strategy on inputs with layout regions (PDFs)
        unless native reference strings were taken. The stream's attempt is
        always recorded. When it is not selected the cascade's segments stand
        exactly as they were; a DOI link annotation over a segment's own lines
        can still fill a segment that prints no DOI. Any error keeps the
        cascade's result.
        """
        if seg_strategy != "geom" or ref_df is None:
            return None
        if any(a.strategy == "native" and a.selected for a in self._segmentation_attempts):
            return None
        if not getattr(self.contents, "region_summaries", None):
            # No layout regions: a DOCX, JATS or HTML input, whose paragraphs
            # are the entries already.
            return None
        try:
            return self._line_stream_choice(ref_df, ref_text, ref_strings)
        except ModelOverrideError:
            raise
        except Exception as e:  # noqa: BLE001 — an alternative must never break extraction
            logger.warning("Reference line stream failed: %r", e)
            return None

    def _line_stream_choice(
        self, ref_df: pd.DataFrame, ref_text: str, ref_strings: list[str]
    ) -> _StreamChoice | None:
        tier, tier_spans = self._cascade_selected_tier()
        run_on = _run_on_length(ref_strings) if tier == "geom_tagger" else None
        merged_gap = _has_merged_numbered_gap(ref_strings) if tier == "geom_tagger" else False
        if tier == "geom_tagger" and run_on is None and not merged_gap:
            # An accepted tagger answer is final: skip GBM probabilities, stream
            # segmentation, and shingle quality scoring, and only build the line
            # stream when the PDF actually carries DOI link annotations to borrow.
            # It is not final when one of its segments is a run of entries or
            # swallows the next printed list number.
            link_dois: list[str | None] = [None] * len(ref_strings)
            uri_links = getattr(self.contents, "pdf_uri_links", None)
            if uri_links:
                from bibr.ocr.pdf_links import doi_from_uri

                if any(
                    isinstance(link, dict)
                    and link.get("bbox")
                    and doi_from_uri(link.get("uri")) is not None
                    for link in uri_links
                ):
                    stream = build_line_stream(self.contents, ref_df)
                    if stream is not None:
                        link_dois = link_dois_for_segments(ref_strings, stream.lines)
            self._record_segmentation_attempt(
                "line_stream",
                "",
                spans=(),
                selected=False,
                reason_flags=("tagger_final",),
            )
            return _StreamChoice(
                selected=False,
                ref_text=ref_text,
                ref_strings=ref_strings,
                spans=(),
                link_dois=link_dois,
            )

        stream = build_line_stream(self.contents, ref_df)
        if stream is None:
            return None
        probabilities = stream_probabilities(stream, self._geom_line_predictor())
        segmentation = segment_line_stream(stream, probabilities)
        if segmentation is None:
            return None
        entries, _numbered, entry_dois, split_count = self._post_process_stream_entries(
            segmentation
        )
        if not entries:
            return None

        typical = typical_entry_length(ref_strings, entries)
        section_text = segmentation.section_key
        cascade_quality = segmentation_quality(ref_strings, section_text, typical_length=typical)
        stream_quality = segmentation_quality(entries, section_text, typical_length=typical)
        if (
            ref_strings
            and len(entries) < len(ref_strings)
            and len(entries) < _distinct_count(ref_strings)
        ):
            trigger, selected = "fewer_entries", False
        elif ref_strings and stream.rotated:
            trigger, selected = "rotated_page", False
        elif run_on is not None:
            # The tagger read a run of entries as one. The stream stands in
            # when it yields more entries and none of its own is such a run.
            trigger = "tagger_run_on"
            selected = (
                len(entries) > len(ref_strings)
                and 2 * max(map(len, entries)) <= run_on
                and stream_quality > 0
            )
        elif tier is None or tier in _STREAM_FALLBACK_TIERS or not ref_strings:
            trigger = "cascade_fallback"
            selected = stream_quality >= cascade_quality and stream_quality > 0
        elif len(ref_strings) > _STREAM_SPLIT_REPAIR_RATIO * tier_spans:
            # Most of the cascade's segments came from the merged-reference
            # splitter, not from the tier that was selected.
            trigger = "cascade_split_repaired"
            selected = stream_quality >= cascade_quality
        elif self._cascade_under_yield(ref_text, len(ref_strings)):
            trigger = "cascade_under_yield"
            selected = stream_quality >= cascade_quality
        elif len(entries) > len(ref_strings) and has_full_numbering(entries):
            # The printed numbers say how many entries there are; one merged
            # pair in a long list costs less quality than the margin asks for.
            trigger = "full_numbering"
            selected = stream_quality >= cascade_quality
        else:
            trigger = "quality_margin"
            selected = stream_quality >= cascade_quality + _STREAM_OVERRIDE_MARGIN
        logger.info(
            "Reference line stream: %d entries, quality %.2f vs cascade %s %.2f (%s) -> %s",
            len(entries),
            stream_quality,
            tier,
            cascade_quality,
            trigger,
            "selected" if selected else "kept cascade",
        )
        spans = _locate_segment_spans(segmentation.text, entries)
        flags = (
            trigger,
            f"stream_quality_{stream_quality:.2f}",
            f"cascade_quality_{cascade_quality:.2f}",
            "stream_text_offsets",
            *segmentation.reason_flags,
        )
        if not selected:
            link_dois = link_dois_for_segments(ref_strings, stream.lines)
            self._record_segmentation_attempt(
                "line_stream",
                segmentation.text,
                spans=tuple(span for span in spans if span is not None),
                selected=False,
                reason_flags=flags,
            )
            return _StreamChoice(
                selected=False,
                ref_text=ref_text,
                ref_strings=ref_strings,
                spans=(),
                link_dois=link_dois,
            )
        superseded = [
            dataclasses.replace(
                attempt,
                selected=False,
                reason_flags=(*attempt.reason_flags, "superseded_by_line_stream"),
            )
            if attempt.selected
            else attempt
            for attempt in self._segmentation_attempts
        ]
        self._segmentation_attempts[:] = superseded
        if split_count:
            self._record_warning(
                WarningCode.REF_SEG_MERGE_SPLIT,
                f"split merged line-stream entries into {split_count} more segment(s)",
            )
        self._record_segmentation_attempt(
            "line_stream",
            segmentation.text,
            spans=tuple(span for span in spans if span is not None),
            credible_starts=len(entries),
            selected=True,
            reason_flags=flags,
        )
        return _StreamChoice(
            selected=True,
            ref_text=segmentation.text,
            ref_strings=entries,
            spans=spans,
            link_dois=entry_dois,
        )

    def _post_process_stream_entries(
        self, segmentation: StreamSegmentation
    ) -> tuple[list[str], list[bool], list[str | None], int]:
        """The junk filter and merge splitter the cascade's segments get.

        Entries opened by a verified numbering sequence skip the junk filter:
        a short numbered entry without a year ("[3] Inwent: Internationale
        Weiterbildung und Entwicklung") is still an entry. A split entry's
        link DOI is dropped, as no piece can claim it.
        """
        entries: list[str] = []
        protected: list[bool] = []
        dois: list[str | None] = []
        for entry, numbered, doi in zip(
            segmentation.entries, segmentation.numbered, segmentation.link_dois, strict=True
        ):
            if not numbered and is_non_reference_segment(entry):
                continue
            entries.append(entry)
            protected.append(numbered)
            dois.append(doi)
        if not self._settings.REF_SPLIT_MERGED_REFS or not entries:
            return entries, protected, dois, 0
        find_onsets = _onset_finder_for_bibliography(entries)
        listed = _entries_by_marker(entries)
        unnumbered = _unnumbered_entries(entries)
        split_entries: list[str] = []
        split_protected: list[bool] = []
        split_dois: list[str | None] = []
        added = 0
        for idx, (entry, numbered, doi) in enumerate(zip(entries, protected, dois, strict=True)):
            try:
                offsets = find_onsets(entry)
            except Exception:  # noqa: BLE001 — never fail extraction over a split
                offsets = []
            bounds = [0, *offsets, len(entry)]
            pieces = [entry[a:b].strip() for a, b in zip(bounds, bounds[1:], strict=False)]
            if len(pieces) > 1 and all(pieces):
                kept = kept_pieces(pieces, listed, unnumbered, source_index=idx)
                split_entries.extend(kept)
                split_protected.extend([numbered] + [False] * (len(kept) - 1))
                split_dois.extend([None] * len(kept))
                added += len(kept) - 1
            else:
                split_entries.append(entry)
                split_protected.append(numbered)
                split_dois.append(doi)
        return split_entries, split_protected, split_dois, added

    def _cascade_selected_tier(self) -> tuple[str | None, int]:
        """Strategy and span count of the cascade's selected attempt (the last one)."""
        selected = [attempt for attempt in self._segmentation_attempts if attempt.selected]
        if not selected:
            return None, 0
        return selected[-1].strategy, len(selected[-1].spans)

    def _cascade_under_yield(self, ref_text: str, segment_count: int) -> bool:
        """Pre-parse form of the receipt's credible-start check.

        Counts entry starts (aligned layout onsets, printed markers, the
        tiers' own credible starts), not rows: a reference split into several
        sentence rows is still one entry.
        """
        credible = self._estimate_credible_source_starts(ref_text)
        return bool(
            credible is not None
            and credible >= _STREAM_MIN_EVIDENCE
            and segment_count < _STREAM_CREDIBLE_START_YIELD * credible
        )

    def _geom_line_predictor(self):
        """Lazy per-line start probabilities from the geom segmenter."""

        def predict(records: list[dict]) -> list[float]:
            segmenter = _get_geom_segmenter(self._settings)
            if segmenter is None:
                return []
            with _gbm_lock_for(segmenter):
                try:
                    return list(segmenter.line_start_probabilities(records))
                except Exception as e:
                    # The line stream's caller keeps the cascade's result; an
                    # overridden segmenter's error is recorded on the paper too.
                    self._override_inference_failed("REF_GEOM_SEG_MODEL_ID", e)
                    raise

        return predict

    def _parse_references_ner_with_later_works(
        self, ref_strings: list[str], link_dois: list[str | None] | None, later_works: int
    ) -> tuple[list[PaperReference], list[PaperReference]]:
        """NER parse of a list whose last *later_works* strings are works split
        out of numbered entries; returns all references and those works' ones.

        One batch, so the list-numbering gate sees the whole list as before.
        """
        aligned = self._parse_references_ner_aligned(ref_strings)
        if link_dois is not None:
            self._fill_link_dois(aligned, link_dois)
        later = [ref for ref in aligned[len(aligned) - later_works :] if ref is not None]
        return _sequence_references([ref for ref in aligned if ref is not None]), later

    def _parse_references_ner_with_links(
        self, ref_strings: list[str], link_dois: list[str | None]
    ) -> list[PaperReference]:
        """NER parse, then fill a DOI from a link annotation where none was parsed."""
        aligned = self._parse_references_ner_aligned(ref_strings)
        self._fill_link_dois(aligned, link_dois)
        return _sequence_references([ref for ref in aligned if ref is not None])

    def _fill_link_dois(
        self, aligned: list[PaperReference | None], link_dois: list[str | None]
    ) -> None:
        """Fill a DOI from a link annotation where none was parsed (one per slot)."""
        if len(link_dois) == len(aligned):
            filled = 0
            for ref, doi in zip(aligned, link_dois, strict=True):
                if ref is not None and doi and not ref.doi:
                    ref.doi = doi
                    filled += 1
            if filled:
                self._stream_reason_flags.add("doi_from_link_annotation")
                logger.info("Filled %d reference DOI(s) from link annotations", filled)
