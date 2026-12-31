"""Inline citation detection and resolution — links sentences to bib entries.

3-tier hybrid approach:
  Tier 1: Numeric citations — bracket [1], [3-5] and superscript ^{3}, ^{15,16}
  Tier 2: Author-year citations (Smith, 2020) and Smith (2020)
  Tier 3: LLM fallback for ambiguous/unresolved candidates
"""

import asyncio
import logging
import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import replace
from functools import lru_cache
from itertools import accumulate, pairwise

from bibr.exceptions import ProcessingError
from bibr.models import PaperReference
from bibr.paper_contents import (
    CanonicalSection,
    CitationCandidate,
    CitationLinkingReceipt,
    PaperSentence,
    PaperXref,
)
from bibr.structure import native_citations
from bibr.structure.implicit_sections import title_prose_ids
from bibr.structure.xref_utils import RANGE_DASHES, expand_int_range
from bibr.utils.inline_markup import SUB, SUP, StyleAligner
from bibr.utils.text import collapse_ws, find_text_links

logger = logging.getLogger(__name__)


def _normalize_citation_text(text: str) -> str:
    """Collapse internal whitespace (line breaks, NBSPs) inside citation text."""
    return collapse_ws(text)


def _citation_span_is_resolved(
    text_id: int,
    cite_text: str,
    resolved_pairs: set[tuple[int, str]],
) -> bool:
    """Return whether every component of a citation span is already linked."""
    normalized = _normalize_citation_text(cite_text)
    if (text_id, normalized) in resolved_pairs:
        return True
    inner = normalized.strip("()[]")
    components = [
        _normalize_citation_text(component).strip("()[]")
        for component in re.split(r"\s*;\s*", inner)
        if component.strip()
    ]
    return bool(components) and all(
        (text_id, component) in resolved_pairs for component in components
    )


_YEAR_TOKEN_RE = re.compile(r"\d{4}")


def _inside_linked_work(spans: list[tuple[int, int]], text: str, start: int, end: int) -> bool:
    """Return whether a span restates a linked author-year span that contains it.

    A linked span that names no year outside the span cites one work, so the
    span is that work: the matcher's narrative span absorbs a preceding word
    or name list ("In Smith (2020)", "De Vos (2020)", "Sanchez, Mayo, and
    Rodriguez (2012)"). A linked parenthetical that names other years holds
    other works ("NumPy [Harris et al., 2020], SciPy [Virtanen et al.,
    2020]"), so the spans inside it stay on offer.
    """
    return any(
        span_start <= start
        and end <= span_end
        and not _YEAR_TOKEN_RE.search(text, span_start, start)
        and not _YEAR_TOKEN_RE.search(text, end, span_end)
        for span_start, span_end in spans
    )


def _every_work_overlaps(spans: list[tuple[int, int]], cite_text: str, start: int) -> bool:
    """Return whether each ``;``-separated work of a citation span overlaps *spans*."""
    works = [
        (start + part.start(), start + part.end()) for part in re.finditer(r"[^;]+", cite_text)
    ]
    return bool(works) and all(
        any(span_start < work_end and work_start < span_end for span_start, span_end in spans)
        for work_start, work_end in works
    )


# A year suffix list cites several works of one year: "Oddo et al., 2011a, b",
# "Anderson et al. 1991a b".
_YEAR_SUFFIX_LIST_RE = re.compile(r"\d{4}[a-z](?:\s*,\s*|\s+)[a-z]\b")


def _names_one_work(cite_text: str) -> bool:
    """Return whether an author-year citation text cites exactly one work.

    Its only number is one year ("(Smith, 2020)", "Oddo et al. (2011b)"),
    unlike "(Smith, 2019, 2020)", "2011a, b", "(A, 2019; B, n.d.)" or a
    numeric bracket such as "[e.g., 8, 11]".
    """
    numbers = re.findall(r"\d+", cite_text)
    return (
        len(numbers) == 1
        and len(numbers[0]) == 4
        and ";" not in cite_text
        and _YEAR_SUFFIX_LIST_RE.search(cite_text) is None
    )


def _llm_pick_fits_candidate(candidate: CitationCandidate, reference: PaperReference) -> bool:
    """Return whether a Tier-3 pick may break a same-surname/year tie.

    The pick must be on the matcher's shortlist or, like every shortlisted
    reference, carry a cited family name and the cited year: the shortlist
    itself can miss the right entry when parsed references lack their year
    suffix ("Oddo et al., 2011b") and author counts decide the tie. Other
    Tier-3 candidates carry no local evidence to check: a citation the
    matcher found no reference for usually means that reference was parsed
    badly, so its family name and year cannot vouch for the pick.
    """
    if "ambiguous_same_surname_year" not in candidate.rejection_reasons:
        return True
    if reference.bib_id in candidate.bib_ids:
        return True
    from bibr.structure.citation_matcher import (
        _extract_families_from_span,
        _family_keys_for,
        extract_families,
    )

    cited = {
        key
        for family in _extract_families_from_span(candidate.raw)
        for key in _family_keys_for(family)
    }
    listed = {
        key for family in extract_families(reference.authors) for key in _family_keys_for(family)
    }
    return bool(cited & listed) and str(reference.year) in _YEAR_TOKEN_RE.findall(candidate.raw)


# Some journals set the range of a citation with a long dash: "[4—8]".
_CITED_DASHES = RANGE_DASHES + r"\u2014\u2015"
_CITED_RANGE_RE = re.compile(f"[{_CITED_DASHES}]")

# Bracketed content that LOOKS like a citation but isn't.  Used as a Tier 3
# pre-filter so we don't ask the LLM (and risk it inventing matches) for:
#   [.59, .72]  [-.12, .04]  [0.000, 0.114]  — confidence intervals
#   [Item 5]    [Item 7]                     — survey-item references
#   [IRR]       [OR]         [missed opportunity]  — uppercase abbreviations
# The runs are possessive: what follows each never starts with what it holds,
# so the matches are unchanged, but a failed match no longer hands whitespace
# back and forth between neighbouring runs (quadratic in its length).
_NON_CITATION_BRACKET_RE = re.compile(
    r"^\s*+(?:"
    rf"[-+]?\s*+\.?\d+(?:\.\d+)?\s*+[,;{_CITED_DASHES}]\s*+[-+]?\s*+\.?\d+(?:\.\d+)?"  # CI / range
    r"|"
    r"item\s+\d+"  # [Item 5]
    r"|"
    r"(?-i:[A-Z]{2,5})"  # [IRR], [OR], [SE]
    r"|"
    r"(?-i:[a-z])[A-Za-z\s\-']*+"  # [sic], [missed opportunity]
    r"|"
    r"[A-Za-z][A-Za-z\-']*\s[A-Za-z\s\-']++"  # [Emphasis Added] — but not [Smith]
    r")\s*$",
    re.IGNORECASE,
)


def _looks_like_non_citation_bracket(content: str) -> bool:
    """Return True if bracketed content is clearly not an inline citation.

    Used to filter Tier-3 LLM candidates so confidence intervals, item refs,
    and uppercase abbreviations don't get assigned spurious bib_ids.
    """
    return bool(_NON_CITATION_BRACKET_RE.match(content))


# "[P8]", "[CO2]", "[x1, x2]": a participant, a substance, variables. A mathematician can
# print keys like that ("[Se1] J.-P. Serre ..."). A key with a year ("[Smi19]") is no such label.
_LETTER_LABEL = r"(?:[A-Za-z]\d{1,3}|[A-Za-z]{2,12}\d)"
_LETTER_LABELS_RE = re.compile(rf"\s*{_LETTER_LABEL}(?:\s*[,;]\s*{_LETTER_LABEL})*\s*")
_ROW_LABEL_RE = re.compile(rf"\s*[\[(]?\s*({_LETTER_LABEL})\s*[\]).:]")


def _is_label_of_no_reference(content: str, reference_rows: Collection[str]) -> bool:
    """Whether bracketed *content* is a label such as "P8" that opens no row of the list.

    The LLM is given authors, years and titles, so it can only guess what such a label
    means: for participant 8 it named reference 8.
    """
    if not reference_rows or not _LETTER_LABELS_RE.fullmatch(content):
        return False
    printed = {row[1] for row in map(_ROW_LABEL_RE.match, reference_rows) if row}
    return printed.isdisjoint(re.findall(_LETTER_LABEL, content))


# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

# Tier 1a: Numeric bracket citations [1], [3-5], [1,4,7]
NUMERIC_CITE_RE = re.compile(
    rf"\[\s*(\d+(?:\s*[{_CITED_DASHES}]\s*\d+)?"
    rf"(?:\s*[,;]\s*\d+(?:\s*[{_CITED_DASHES}]\s*\d+)?)*)\s*\]"
)

# Tier 1a-loc: Numeric bracket citations carrying page/section locators:
# "[25, p. 295]", "[25, pp. 10-12]", "[25, с. 254]", "[25, стр. 254]", "[25, S. 12]",
# "[11, p. 295; 12, pp. 10–14]", "[see 25, p. 295]".
# Abbreviated locators require a period (or "§") followed by a positive integer so
# p-values ("[1, p = 0.05]", "[1, p < 0.01]") and decimals never match.
_LOCATOR_DESIGNATOR = r"(?:pp?\.|pages?|с\.|стр\.|S\.|s\.|ch(?:ap)?\.|sec\.|§)"
_LOCATOR_NUM = r"[1-9]\d{0,4}(?:\.\d{1,3})?"
_LOCATOR_VALUE = (
    rf"{_LOCATOR_NUM}(?:\s*[{_CITED_DASHES}]\s*{_LOCATOR_NUM})?"
    rf"(?:\s*,\s*{_LOCATOR_NUM}(?:\s*[{_CITED_DASHES}]\s*{_LOCATOR_NUM})?)*"
)
_HAS_LOCATOR_RE = re.compile(
    rf"[,:]\s*{_LOCATOR_DESIGNATOR}\s*[1-9]",
    re.IGNORECASE,
)
_NUMERIC_LOCATOR_ITEM_RE = re.compile(
    rf"^(?:(?:see(?:\s+also)?|cf\.|e\.g\.,?|i\.e\.,?|also|ср\.|см\.)\s+)?"
    rf"(?P<nums>[1-9]\d{{0,2}}(?:\s*[{_CITED_DASHES}]\s*[1-9]\d{{0,2}})?"
    rf"(?:\s*,\s*[1-9]\d{{0,2}}(?:\s*[{_CITED_DASHES}]\s*[1-9]\d{{0,2}})?)*)"
    rf"(?:\s*[,:]\s*{_LOCATOR_DESIGNATOR}\s*{_LOCATOR_VALUE})?$",
    re.IGNORECASE,
)


def _parse_bracket_with_locator(inner: str) -> tuple[list[int], str] | None:
    """Parse reference numbers from a bracket citation with page/section locators.

    Returns ``(nums, normalized_nums_text)`` when *inner* contains at least one
    explicit page/section locator (e.g. ``25, p. 295`` or ``25, с. 254``) and every
    semicolon-separated item is a valid numeric citation item, else ``None``.
    """
    if not _HAS_LOCATOR_RE.search(inner):
        return None
    parts = [part.strip() for part in inner.split(";") if part.strip()]
    if not parts:
        return None
    nums: list[int] = []
    num_chunks: list[str] = []
    for part in parts:
        m = _NUMERIC_LOCATOR_ITEM_RE.fullmatch(part)
        if m is None:
            return None
        chunk = m.group("nums")
        expanded = _expand_numeric_range(chunk)
        if not expanded:
            return None
        nums.extend(expanded)
        num_chunks.append(chunk)
    return list(dict.fromkeys(nums)), ", ".join(num_chunks)


# Any bracketed span, up to the first "]".
_BRACKET_SPAN_RE = re.compile(r"\[([^\]]+)\]")


def _bracket_spans(text: str) -> Iterator[re.Match[str]]:
    """Iterate ``_BRACKET_SPAN_RE`` matches in *text*.

    The search stops at the last "]": no span closes after it, and each "["
    there was scanned to the end of the text (quadratic in a run of them).
    """
    return _BRACKET_SPAN_RE.finditer(text, 0, text.rfind("]") + 1)


# Tier 1b: Superscript citations ^{3}, ^{15,16}, ^{1-3}, ^{8,9}
# Produced by OCR engines that render superscripts as LaTeX.  Note: unwrapping
# inline math and flattening LaTeX are deferred to finalize_text()
# (clean_text_content_late, late-phase cleaning) so these patterns are still
# intact at citation linking time.
# The (?<!\$) lookbehind excludes math-mode superscripts like $^{2}$
# (e.g. ηp$^{2}$ for partial eta-squared) which are not citations, and
# (?<!\}) excludes a braced LaTeX base ($\mathrm{cm}^{2}$) — whose closing
# brace is neither \w nor $, so it used to emit a false bib xref and have the
# unit stripped from the sentence, leaving "Each plot measured cm in area."
SUPERSCRIPT_CITE_RE = re.compile(
    rf"(?<!\w)(?<!\$)(?<!\}})\^\{{(\d+(?:\s*[{_CITED_DASHES},;]\s*\d+)*)\}}"
)

# Tier 1c: Bare parenthetical-numeric citations (3), (7, 8), (6-8).
# Vancouver/Science-style papers where OCR kept the parentheses.  Runs on
# every paper with printed reference numbers, alongside the bracket and
# superscript markers (mixed styles are real), so each candidate must clear
# its own local guards and the recurring-style gate.
PAREN_NUMERIC_CITE_RE = re.compile(rf"\(\s*(\d{{1,3}}(?:\s*[,{_CITED_DASHES}]\s*\d{{1,3}})*)\s*\)")

_PROCEDURAL_LABEL_WORDS = (
    "step",
    "phase",
    "stage",
    "criterion",
    "criteria",
    "option",
    "item",
    "column",
)
_PROCEDURAL_LABEL_BEFORE_RE = re.compile(
    rf"(?:^|\b)(?:{'|'.join(_PROCEDURAL_LABEL_WORDS)})\s*$",
    re.IGNORECASE,
)
# A questionnaire has an item 37; a study has no step, phase or stage 37.
_NUMBERED_FAR_BEFORE_RE = re.compile(r"\b(?:item|column)\s*$", re.IGNORECASE)
_MAX_PROCEDURAL_LABEL = 12
# "Eq. (3)", "Eqs (4)", "Equation (5)" name an equation, never a reference, and
# so does every later label of "Eqs. (5) and (6)" or "Equations (8)-(9)".
_EQUATION_LABEL_BEFORE_RE = re.compile(
    r"\b(?:eqs?|eqns?|equations?|formula[es]?)\.?\s*"
    rf"(?:\(\d{{1,3}}[a-z]?\)\s*(?:[,{RANGE_DASHES}]|(?:,\s*)?(?:and|or|to)\b)\s*)*$",
    re.IGNORECASE,
)
_AGGREGATE_COUNT_CUE_RE = re.compile(
    r"\b(?:many|majority|minority|half|total|number|count)\b|\bn\s*=\s*$",
    re.IGNORECASE,
)
_AGGREGATE_COUNT_NOUN_RE = re.compile(
    r"\b(?:participants?|respondents?|indicators?|cases?|samples?|observations?|records?)\b",
    re.IGNORECASE,
)
# Matched at the end of the candidate.
_COUNT_COPULA_AFTER_RE = re.compile(r"\s*(?:was|were|is|are|had|have|has)\b", re.IGNORECASE)
_COUNT_CONTAINER_WORDS = ("domain", "subdomain", "category", "group", "class", "sector")
_COUNT_CONTAINER_BEFORE_RE = re.compile(
    rf"\b(?:{'|'.join(_COUNT_CONTAINER_WORDS)})\s*$",
    re.IGNORECASE,
)
# A single interval may cover dozens of reference numbers. Apply these
# guards to ranges only: "young adults (12)" can be an ordinary citation.
_INTERVAL_LABEL_RE = re.compile(
    r"\b(?:age[ds]|age groups?|ranges?(?: from| of)?|IQR|CI|percentiles?)\s*[:=]?\s*$",
    re.IGNORECASE,
)
_AGE_GROUP_RE = re.compile(
    r"\b(?:young(?:er)?|older|middle[- ]aged|adolescent|vs\.?|versus) "
    r"(?:adults?|adolescents?|girls|boys|children|men|women)\s*$",
    re.IGNORECASE,
)
_AGE_BAND_RE = re.compile(rf"\(\d{{1,3}}(?:\s*[{_CITED_DASHES}]\s*\d{{1,3}}|\+)\)")
_INTERVAL_UNIT_RE = re.compile(
    r"\s*(?:years?|months?|weeks?|days?|hours?|minutes?|seconds?|yrs?|mins?|points?)\b",
    re.IGNORECASE,
)
_MEASURE_BEFORE_RE = re.compile(r"(?:^|[\s\[(])(\d+(?:[.,]\d+)?)\s*$")
_MEASURE_GROUP_RE = re.compile(rf"(\d{{1,3}})\s*[{_CITED_DASHES}]\s*(\d{{1,3}})")
_MEASURE_PAIR_RE = re.compile(r"\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*\)")
_COUNT_BEFORE_RE = re.compile(
    r"(?:\b(?:Factor|Sample|(?i:age of|rang(?:ed|ing) from))|\d%\)?[,]?\s+(?:and|or)|∈)\s*$"
)
_COUNT_AFTER_RE = re.compile(r"(?:[-‑](?:item|point)|\s+(?:items|years|iterations))\b", re.I)
_SHORT_NAME_RE = re.compile(rf"\b([A-Z][A-Za-z\d]{{1,5}})\s*[{RANGE_DASHES}]?\s*$")


# Two groups are compared: "39 [27–50] versus 23 [18–29]; p = 0.008".
_COMPARISON_RE = re.compile(r"\b(?:vs\b|versus\b|p\s*[=<>])", re.IGNORECASE)
# The steps of a scale: "a 5-point Likert scale (1–5)", "obstruction grade (1–4)".
# "Several scales (1–4)" and "treatment options (1–5)" are followed by citations.
_SCALE_BEFORE_RE = re.compile(
    r"\b(?:scale|score|scoring|grade|grading|ratings?|rated|numbered)\s*$", re.IGNORECASE
)
_RATING_RE = re.compile(r"\b(?:rat(?:e|ed|es|ing|ings)|scor(?:ed|ing)|Likert)\b", re.IGNORECASE)
_SCALE_STEPS_RE = re.compile(rf"1\s*[{_CITED_DASHES}]\s*\d{{1,2}}")
_SCALE_STEPS_IN_BRACKETS_RE = re.compile(rf"[(\[]{_SCALE_STEPS_RE.pattern}[)\]]")
# A row of brackets with two numbers each: "[1, 8], [2, 8], [1, 6] and [2, 6]".
_BRACKET_PAIRS_RE = re.compile(
    r"\[\d{1,3}\s*,\s*\d{1,3}\](?:(?:\s*[,;/]\s*|\s+)(?:(?:and|or)\s+)?\[\d{1,3}\s*,\s*\d{1,3}\]){2,}"
)
# "ICC (2,1)" is a kind of intraclass correlation; "ICC (12)" can be a citation.
_ICC_KIND_RE = re.compile(r"[1-3]\s*,\s*\d+")


@lru_cache(maxsize=4)
def _rates_several_things(text: str) -> bool:
    """Whether the sentence reads "rating intentionality (1–6), anger (1–5), and blame (1–5)"."""
    return len(_SCALE_STEPS_IN_BRACKETS_RE.findall(text)) > 1 and bool(_RATING_RE.search(text))


def _numbers_a_scale(text: str, match: re.Match) -> bool:
    """Whether "(1–5)" gives the steps of a scale.

    To be asked once reference 1 has been cited: the first citation of a paper
    can read "test scores (1–3)" too.
    """
    return _SCALE_STEPS_RE.fullmatch(match.group(1)) is not None and (
        _SCALE_BEFORE_RE.search(text, max(0, match.start() - 16), match.start()) is not None
        or _rates_several_things(text)
    )


def _value_range_starts(text: str) -> set[int]:
    """Where the brackets of "peak widths of [1, 8], [2, 8] and [1, 6]" start.

    Three or more brackets in a row that share numbers give ranges to try out. Two
    can cite one survey for two methods: "GANs [3, 7] and [5, 7]".
    """
    starts: set[int] = set()
    for row in _BRACKET_PAIRS_RE.finditer(text):
        ends = re.findall(r"\d+", row.group())
        if len(set(ends)) < len(ends):
            starts.update(row.start() + m.start() for m in re.finditer(r"\[", row.group()))
    return starts


# "type 2 (1, 3) diabetes", "wave 3 [1–4]": a number that names something has no range.
_LABELLED_NUMBER_RE = re.compile(
    r"\b(?:arm|category|class|cluster|cohort|experiment|grade|group|model|part|phase|stage|step"
    r"|study|tier|type|version|wave)\s+\d+\s*$",
    re.IGNORECASE,
)


def _is_measurement_interval(text: str, match: re.Match) -> bool:
    """A time/age interval or median (IQR), e.g. '14 (4–31)' or 'aged [15–20]'."""
    group = _MEASURE_GROUP_RE.fullmatch(match.group(1))
    before = text[max(0, match.start() - 160) : match.start()]
    value = None if _LABELLED_NUMBER_RE.search(before) else _MEASURE_BEFORE_RE.search(before)
    if not group:
        # "a median of 19 (18, 21)"
        pair = _MEASURE_PAIR_RE.fullmatch(match.group(0)) if value else None
        return bool(
            value and pair and int(pair[1]) <= float(value[1].replace(",", ".")) <= int(pair[2])
        )
    return bool(
        _INTERVAL_LABEL_RE.search(before)
        or _INTERVAL_UNIT_RE.match(text, match.end())
        or (
            value
            and (
                match[0][0] == "("
                or re.search(r"\b(?:IQR|median|range)\b|±", before, re.I)
                or (
                    int(group[1]) <= float(value[1].replace(",", ".")) <= int(group[2])
                    and _COMPARISON_RE.search(text, max(0, match.start() - 80), match.end() + 80)
                )
                or (
                    re.search(r"\(\s*\d+(?:[.,]\d+)?\s*$", before)
                    and text[match.end() :].lstrip().startswith(")")
                )
            )
        )
        or (
            _AGE_GROUP_RE.search(before)
            and (
                _AGE_BAND_RE.search(before)
                or _AGE_BAND_RE.search(text, match.end(), match.end() + 50)
                or re.match(r"\s+(?:vs\.?|versus)\s+", text[match.end() : match.end() + 12])
                or re.search(r"\b(?:vs\.?|versus)\s+\w+\s*$", before, re.I)
                or re.search(r"\b(?:younger|older) adolescent \w+\s*$", before, re.I)
                or (
                    match[0][0] == "("
                    and (
                        re.search(
                            r"\b(?:young(?:er)?|older|adolescents?)\s+"
                            r"(?:adolescents?|girls|boys|women|men|youths?|children)\s*$",
                            before,
                            re.I,
                        )
                        or re.search(r"\b(?:ages?|aged|age[- ]group|years?)\b", before, re.I)
                    )
                )
            )
        )
    )


# A match of either label pattern starts at most its longest word before the
# trailing whitespace, so the search starts there.
_LABEL_WORD_MAX_LEN = max(map(len, _PROCEDURAL_LABEL_WORDS + _COUNT_CONTAINER_WORDS))

# Tier 1d: OCR-flattened superscript citations \u2014 digits glued to the END of a
# word or after punctuation where GLM-OCR dropped the superscript markup:
# "traits1", "characteristics2,3", "rehabilitation,1", "effectiveness.7,10,11".
# group(1) is the trailing word (with optional trailing punctuation), group(2)
# is the citation digit run.  The lookahead requires the run to be followed by
# whitespace/punctuation/end so mid-word or measurement digits are skipped.
# A match only ever starts at the first letter of a run of word characters
# (letters, ")" and "]"), so the search is anchored at the run's start: tried
# from every letter, a long run ("ACGT" * 5000) was rescanned to its end each
# time. The anchor consumes any leading ")" or "]"; group(1) is unchanged.
# A minus sign is no range dash here: with the raised position lost, "x3−5" is
# as likely arithmetic.
_FLATTENED_DASHES = r"\-\u2010-\u2013"
FLATTENED_SUP_CITE_RE = re.compile(
    r"(?<![a-zA-Z\)\]])[\)\]]*"
    r"([a-zA-Z][a-zA-Z\)\]]*[.,;:]?)"
    rf"(\d{{1,3}}(?:[,{_FLATTENED_DASHES}]\d{{1,3}})*)(?=[\s.,;:)\]]|$)"
)

# A digit can be part of a media or data format. Restrict this to the
# extension itself: genuine citations attach to program names (run.sh37).
_NUMBERED_EXTENSION_RE = re.compile(r"(?:mp[234]|mpeg[124]|nd2|hdf[45]|jp2|bz2|lz4|woff2)", re.I)

_MIN_FLATTENED_ANCHOR_HITS = 2
_MIN_FLATTENED_AMBIGUOUS_PROOF_HITS = _MIN_FLATTENED_ANCHOR_HITS


def _flattened_marker_is_high_specificity(word: str, digits: str) -> bool:
    """Return whether a flattened marker is intrinsically citation-shaped.

    Citation punctuation and multi-ID/range runs are strong anchors. A bare
    word-plus-single-ID carrier remains ambiguous regardless of letter case;
    model names, instruments, disease labels, and real citations are locally
    indistinguishable in that surface form.
    """

    carrier = word.rstrip(".,;:")
    punctuation_attached = len(carrier) < len(word)
    multiple_ids = len(_expand_numeric_range(digits)) > 1
    return punctuation_attached or multiple_ids


_FLATTENED_MODEL_CONTEXT_BEFORE_RE = re.compile(
    r"\b(?:assessed(?:\s+\w+){0,3}\s+using|trained|tuned|fine[- ]?tuned|using)\s+$",
    re.IGNORECASE,
)
_FLATTENED_MODEL_CONTEXT_AFTER_RE = re.compile(
    r"^\s*(?:model|network|architecture|instrument|scale|questionnaire|score)\b",
    re.IGNORECASE,
)
_FLATTENED_VAR_NOUN_AFTER_RE = re.compile(
    r"\s+(?:values?|weights?|labels?|ranks?|metrics?|features?|layers?|folds?|iterations?|batches?|"
    r"mutations?|isoforms?|subunits?|receptors?|genes?|proteins?|channels?|variants?|alleles?|"
    r"homologs?|orthologs?|paralogs?|domains?|complexes?)\b",
    re.IGNORECASE,
)
_SENTENCE_INITIAL_CITE_NOUNS = frozenset(
    {
        "evidence",
        "studies",
        "study",
        "reports",
        "report",
        "findings",
        "results",
        "trials",
        "authors",
        "others",
        "works",
        "work",
        "experiments",
        "data",
        "reviews",
        "analyses",
        "analysis",
        "observations",
        "estimates",
        "research",
        "papers",
        "articles",
    }
)
_FLATTENED_ENTITY_CONTEXT_BEFORE_RE = re.compile(
    r"\b(?:disease|entity|class|category|variant|strain)\s+label"
    r"(?:\s+(?:is|was|named|called))?\s+$",
    re.IGNORECASE,
)


def _flattened_carrier(word: str) -> str:
    """Return the lexical carrier immediately preceding a flattened marker."""

    return word.rstrip(".,;:)]").lstrip("([")


# Float, equation, section and volume/issue/page abbreviations glued to their
# number ("Fig.3", "Eq.5", "Tab.2", "Vol.12", "No.3", "pp.14-16", "Exp.1") are
# locators, not flattened citation superscripts. Abbreviations only: whole
# words such as "figures.1" or "art.5" do carry real flattened citations.
_FLATTENED_LOCATOR_CARRIERS = frozenset(
    {
        "ch",
        "chap",
        "eq",
        "eqn",
        "eqns",
        "eqs",
        "exp",
        "expt",
        "fig",
        "figs",
        "no",
        "pp",
        "sec",
        "sect",
        "suppl",
        "tab",
        "tabs",
        "tbl",
        "vol",
        "vols",
    }
)


_WORDS_THAT_END_NO_SENTENCE = frozenset(
    {"a", "an", "and", "are", "between", "by", "from", "is", "of", "or", "than", "the"}
    | {"vs", "was", "were"}
)


def _citation_lexical_tokens(value: str | None) -> set[str]:
    """Build accent-insensitive tokens for local carrier-to-reference proof."""

    if not value:
        return set()
    normalized = "".join(
        char
        for char in unicodedata.normalize("NFKD", value).casefold()
        if not unicodedata.combining(char)
    )
    return set(re.findall(r"[a-z0-9]+", normalized))


def _flattened_carrier_requires_grounding(carrier: str) -> bool:
    """Return whether a bare single-ID carrier is lexically ambiguous.

    Lowercase prose carriers (``alone1``/``productivity2``) are the ordinary
    shape produced when OCR flattens a superscript. Acronyms, CamelCase model
    names, and title-cased entity names are also common non-citation tokens,
    so those shapes need proof from their exact target reference.
    """

    letters = "".join(char for char in carrier if char.isalpha())
    return bool(letters) and not letters.islower()


_ACRONYM_DEFINITION_RE = re.compile(
    r"\b((?:[A-Za-z][A-Za-z'-]*\s+){1,7}[A-Za-z][A-Za-z'-]*)"
    r"\s*\(([A-Z][A-Z0-9-]{1,9})\)"
)
# Exactly the parenthesised acronym the pattern above requires, so this is a
# necessary condition, not a heuristic. Measured on 23,893 real sentences,
# 1.6% pass it and the match set is identical — ~12 ms/paper of the shared
# serve event loop.
_ACRONYM_PARENTHETICAL_RE = re.compile(r"\([A-Z][A-Z0-9-]{1,9}\)")
_ACRONYM_ALIAS_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "before",
        "between",
        "from",
        "global",
        "health",
        "into",
        "plan",
        "regional",
        "report",
        "study",
        "system",
        "with",
        "within",
        "without",
        "world",
    }
)


def _body_acronym_alias_tokens(body_sents) -> dict[str, set[str]]:
    """Return meaningful expansion tokens for explicitly defined acronyms."""

    aliases: dict[str, set[str]] = {}
    for sentence in body_sents:
        if not _ACRONYM_PARENTHETICAL_RE.search(sentence.text):
            continue
        for match in _ACRONYM_DEFINITION_RE.finditer(sentence.text):
            acronym_tokens = _citation_lexical_tokens(match.group(2))
            if len(acronym_tokens) != 1:
                continue
            expansion = {
                token
                for token in _citation_lexical_tokens(match.group(1))
                if len(token) >= 5 and token not in _ACRONYM_ALIAS_STOPWORDS
            }
            if expansion:
                aliases.setdefault(next(iter(acronym_tokens)), set()).update(expansion)
    return aliases


def _reference_supports_flattened_carrier(
    reference,
    carrier: str,
    *,
    source_text: str | None,
    acronym_alias_tokens: dict[str, set[str]],
) -> bool:
    """Ground *carrier* in bibliographic text from its exact target only."""

    carrier_tokens = _citation_lexical_tokens(carrier)
    if len(carrier_tokens) != 1:
        return False
    target_tokens: set[str] = set()
    for field in ("title", "container", "publisher"):
        target_tokens.update(_citation_lexical_tokens(getattr(reference, field, None)))
    target_tokens.update(_citation_lexical_tokens(source_text))
    if carrier_tokens & target_tokens:
        return True
    carrier_key = next(iter(carrier_tokens))
    return bool(acronym_alias_tokens.get(carrier_key, set()) & target_tokens)


def _flattened_local_context_reasons(text: str, start: int, end: int) -> tuple[str, ...]:
    """Return local model/instrument/entity evidence for an ungrounded token."""

    before = text[max(0, start - 64) : start]
    after = text[end : min(len(text), end + 48)]
    reasons: list[str] = []
    if _FLATTENED_MODEL_CONTEXT_BEFORE_RE.search(
        before
    ) or _FLATTENED_MODEL_CONTEXT_AFTER_RE.search(after):
        reasons.append("model_or_instrument_context")
    if _FLATTENED_ENTITY_CONTEXT_BEFORE_RE.search(before):
        reasons.append("entity_label_context")
    return tuple(reasons)


# Tier 3: Parenthetical author-year (Smith, 2020), (Öztürk & Álvarez, 2020; Brown, 2019)
_UPPER_INIT = r"[A-Z\u00C0-\u00D6\u00D8-\u00DE\u0100-\u024F\u1E00-\u1EFF]"
PAREN_AUTHOR_YEAR_RE = re.compile(
    r"\("
    r"(" + _UPPER_INIT + r"[a-zA-Z\u00C0-\u024F\u1E00-\u1EFF'\-]+"
    r"(?:\s+(?:&|and)\s+" + _UPPER_INIT + r"[a-zA-Z\u00C0-\u024F\u1E00-\u1EFF'\-]+)?"
    r"(?:\s+et\s+al\.?)?)"
    r",?\s*(\d{4}[a-z]?)"
    r"((?:\s*;\s*" + _UPPER_INIT + r"[a-zA-Z\u00C0-\u024F\u1E00-\u1EFF'\-]+"
    r"(?:\s+(?:&|and)\s+" + _UPPER_INIT + r"[a-zA-Z\u00C0-\u024F\u1E00-\u1EFF'\-]+)?"
    r"(?:\s+et\s+al\.?)?,?\s*\d{4}[a-z]?)*)"
    r"\)"
)

# Tier 3: Narrative author-year — Smith (2020), Álvarez et al. (2020)
# A name is at most 64 characters: unbounded, a long capitalised run was
# rescanned to its end from each of its capitals (quadratic in its length).
NARRATIVE_AUTHOR_YEAR_RE = re.compile(
    r"(" + _UPPER_INIT + r"[a-zA-Z\u00C0-\u024F\u1E00-\u1EFF'\-]{1,64}"
    r"(?:\s+(?:&|and)\s+" + _UPPER_INIT + r"[a-zA-Z\u00C0-\u024F\u1E00-\u1EFF'\-]{1,64})?"
    r"(?:\s+et\s+al\.?)?)"
    r"\s*\((\d{4}[a-z]?)\)"
)

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


_NUMBER_RANGE_RE = re.compile(rf"(\d+)\s*[{_CITED_DASHES}]\s*(\d+)")


def _expand_numeric_range(text: str) -> list[int]:
    """Expand a numeric citation group like '1-3,5' into [1, 2, 3, 5].

    A range that runs backwards makes the whole group no citation. It is a
    power of ten whose exponent lost its raised print ("10\u22124, 10\u22121") or a
    span of large numbers ("1,786\u20133,006"), and even in a mistyped list nobody
    can tell which works are meant.
    """
    # A run of hundreds of digits is never a citation number and int()
    # can reject it outright. Discard the whole group before conversion.
    if len(text) > 18 and re.search(r"\d{19}", text):
        return []
    result: list[int] = []
    # Split on comma or semicolon
    parts = re.split(r"[,;]", text)
    for part in parts:
        part = part.strip()
        range_match = _NUMBER_RANGE_RE.match(part)
        if range_match:
            lo, hi = int(range_match.group(1)), int(range_match.group(2))
            if lo > hi:
                return []
            result.extend(expand_int_range(lo, hi))
        elif part.isdecimal():
            result.append(int(part))
    return result


# A large gap in a two-number bracket is treated as interval-like evidence rather than a
# citation pair.
_CI_SPREAD_THRESHOLD = 15


def _is_likely_citation_bracket(
    group_text: str,
    nums: list[int],
    valid_bib_ids: set[int],
    *,
    max_bib: int | None = None,
) -> bool:
    """Filter out numeric brackets that look more like CIs than citations.

    Two heuristics, both targeting cases where ``[A, B]`` happens to have one
    number that coincidentally matches a bib_id:

    1. **Out-of-range:** if any number exceeds the largest valid bib_id, the
       whole bracket is suspect (real citation lists don't reference refs
       that don't exist).
    2. **Wide-gap 2-tuple:** comma-separated brackets with exactly two
       numbers and a spread above ``_CI_SPREAD_THRESHOLD`` read as confidence
       intervals or percentile ranges in author-year papers. In a paper that
       cites with brackets they are ordinary two-reference citations, so
       ``_numeric_candidates`` lifts this rule there unless interval wording
       precedes the bracket.

    Range brackets like ``[3-5]`` and longer lists like ``[1, 7, 12]`` are
    not affected.
    """
    if not nums or not valid_bib_ids:
        return bool(nums)

    if max_bib is None:
        max_bib = max(valid_bib_ids)
    if any(n > max_bib for n in nums):
        return False

    # bib_ids are 1-indexed: a bracket containing 0 (or a negative) is never a
    # citation.  Rejects maths notation like "[0, 1]" / "[0,1]" (the unit
    # interval) whose only in-range member coincidentally matches a bib_id.
    if any(n < 1 for n in nums):
        return False

    # Only apply the wide-gap rule to comma/semicolon-separated 2-tuples
    # where the source group has no range marker.  ``[3-5]`` should still
    # expand to [3, 4, 5] regardless of spread.
    return not (
        len(nums) == 2
        and not _CITED_RANGE_RE.search(group_text)
        and abs(nums[0] - nums[1]) >= _CI_SPREAD_THRESHOLD
    )


_AFFILIATION_RUN_RE = re.compile(r"\b[A-Z][^\W\d_]+,?\d{1,3}(?=[,\s]|$)")
_NUMBERED_NAME_RE = re.compile(r"\b[A-Z][^\W\d_]+,?\s?\d{1,2}(?=[,\s*]|$)")
_BETWEEN_NAMES = frozenset({"and", "und", "y", "e", "et"})


def _names_only(text: str) -> bool:
    """Whether a row holds nothing but names and the numbers behind them."""
    from bibr.structure.citation_matcher import _NAME_PARTICLES

    words = re.findall(r"[^\W\d_]+", text)
    return (
        len(words) >= 4
        and not re.search(r"[\[(]", text)
        and bool(_NUMBERED_NAME_RE.search(text))
        and all(w[0].isupper() or w in _BETWEEN_NAMES or w in _NAME_PARTICLES for w in words)
    )


def _likely_byline(sent: PaperSentence, *, unclassified: bool) -> bool:
    """Names with raised affiliation numbers, even after a cover page."""
    if _names_only(sent.text):
        return True
    if "<sup>" not in (sent.styled_source or ""):
        return False
    front = unclassified and sent.page_number in (1, None)
    if not front and len(_AFFILIATION_RUN_RE.findall(sent.text)) < 3:
        return False
    words = re.findall(r"[^\W\d_]+", sent.text)
    return len(words) >= 2 and 3 * sum(w[0].isupper() for w in words) >= 2 * len(words)


def _get_body_sentences(sentences, sections) -> list[PaperSentence]:
    """Return sentences from body sections only.

    Excludes references, title metadata (including affiliation superscripts),
    figure/table captions, and footnotes.
    Abstract sentences remain eligible because scientific abstracts can cite
    bibliography entries. Display formulas live in equation[] and their
    tags ("(2)") can look like numeric citations.
    """
    _EXCLUDE_TYPES = {
        CanonicalSection.REFERENCES,
        CanonicalSection.FOOTNOTE,
        CanonicalSection.FIGURE,
        CanonicalSection.TABLE,
    }
    exclude_ids = {
        s.section_id
        for s in sections
        if s.section_type in _EXCLUDE_TYPES or s.section_type == CanonicalSection.TITLE
    }
    prose_ids = title_prose_ids(sentences, sections)
    classified = {s.section_id for s in sections if s.section_type != CanonicalSection.UNKNOWN}
    return [
        s
        for s in sentences
        if not s.is_display_formula
        and (s.section_id not in exclude_ids or s.text_id in prose_ids)
        and not _likely_byline(s, unclassified=s.section_id not in classified)
    ]


def _get_caption_and_note_sentences(sentences, sections) -> list[PaperSentence]:
    """Return the sentences of figure and table captions and of footnotes."""
    section_ids = {
        s.section_id
        for s in sections
        if s.section_type
        in (CanonicalSection.FIGURE, CanonicalSection.TABLE, CanonicalSection.FOOTNOTE)
    }
    return [s for s in sentences if s.section_id in section_ids and not s.is_display_formula]


# ---------------------------------------------------------------------------
# Numeric citation style evidence
# ---------------------------------------------------------------------------

# Minimum number of distinct sentences supporting a parenthetical citation style.
_MIN_FALLBACK_STYLE_HITS = 3


def _has_numeric_context(text: str, start: int, end: int) -> bool:
    """Return True when a parenthetical group sits in a maths/CI/decimal context.

    Rejects ``5(3)``, ``.05(3)``, ``(3)=``, ``(3)%``, ``(3)7`` — adjacency to a
    digit, ``=`` or ``%`` marks the parentheses as arithmetic rather than a
    citation.  Trailing punctuation (``(3).``) and whitespace are fine.
    """
    before = text[start - 1] if start > 0 else ""
    after = text[end] if end < len(text) else ""
    if before.isdigit() or before in ("=", "%"):
        return True
    if before == "." and start - 2 >= 0 and text[start - 2].isdigit():
        return True
    return after.isdigit() or after in ("=", "%")


# APA results print degrees of freedom glued to a one-letter (or Greek)
# statistic symbol and follow them with a comparison, usually after a space:
# "F(3, 84) = 4.49", "t(45) = 2.10", "r(58) = .21", "F[1, 44] = 5.92",
# "Fs(1, 44) < 3.78". In a numbered-bibliography paper those numbers fall
# inside the reference range. A spaced letter ("vitamin D (3)") is not a
# statistic symbol.
_STATISTIC_SYMBOL_BEFORE_RE = re.compile(
    r"(?:^|[^0-9A-Za-z\u0370-\u03ff])(?:[A-Za-z]|[A-Z]s|df|[\u0370-\u03ff][2\u00b2]?)$"
)
_COMPARISON_AFTER_RE = re.compile(r"\s*[=<>\u2264\u2265]")


def _is_statistic_group(text: str, start: int, end: int, *, require_both: bool = False) -> bool:
    """Return True when a numeric group reads as a test statistic, not a citation.

    Either signal suffices for a bare parenthetical group. A bracket needs
    both: bracket citations do sit right after a letter ("a[36]; b[37]" in a
    footnoted row, "1100 K[1]") or before a threshold ("statistic [51, 52]
    >= 0.70").
    """
    before = text[max(0, start - 8) : start]
    if require_both:
        before = before.rstrip()  # "F [1, 13] = 5.2"
    symbol = _STATISTIC_SYMBOL_BEFORE_RE.search(before) is not None
    comparison = _COMPARISON_AFTER_RE.match(text, end) is not None
    return symbol and comparison if require_both else symbol or comparison


# Equation tags on display-formula lines: a trailing "(2)" (optionally followed
# by punctuation) or an explicit LaTeX "\tag{2}".
_EQ_TRAILING_TAG_RE = re.compile(r"\((\d{1,3})\)\s*[.,;]?\s*$")
_EQ_LATEX_TAG_RE = re.compile(r"\\tag\{(\d{1,3})\}")


def _collect_equation_tags(sentences) -> set[int]:
    """Return equation numbers tagged on the paper's display formulas.

    Prose mentions of these numbers ("Plugging (3) into (1)") look exactly
    like parenthetical-numeric citations, so the fallback tier cross-checks
    candidates against this set.
    """
    tags: set[int] = set()
    for s in sentences:
        if not s.is_display_formula or not s.text:
            continue
        if s.formula_label and re.fullmatch(r"\d{1,3}", s.formula_label):
            tags.add(int(s.formula_label))
            continue
        m = _EQ_TRAILING_TAG_RE.search(s.text)
        if m:
            tags.add(int(m.group(1)))
        tags.update(int(t) for t in _EQ_LATEX_TAG_RE.findall(s.text))
    return tags


def _is_non_citation_digit_run(text: str, digits: str, end: int) -> bool:
    """Return True when a flattened digit run is not a citation marker.

    Rejects thousands-separated numbers (``60,000``), 4+ digit runs, standalone
    years, decimals (``3.5``) and measurements (``28x28``, ``5%``, ``3×``).
    """
    # thousands separator: comma then exactly three digits, e.g. "60,000"
    if re.search(r"\d,\d{3}(?!\d)", digits):
        return True
    # 4+ digit run (ids/measurements) — the pattern caps each number at 3
    # digits, so this is defensive.
    if any(len(p) >= 4 for p in re.split(f"[,{_CITED_DASHES}]", digits)):
        return True
    if any(1900 <= n <= 2035 for n in _expand_numeric_range(digits)):
        return True
    # decimal continuation: "rate3.5"
    if end < len(text) and text[end] == "." and end + 1 < len(text) and text[end + 1].isdigit():
        return True
    # measurement units glued after the digits: "28x28", "3×", "5%"
    if end < len(text) and text[end] in ("x", "×", "%"):
        return True
    # Space-separated unit range directly after the digits: "five10 – 15 s heating cycles".
    return bool(
        re.match(
            rf"^\s*[{RANGE_DASHES}]\s*\d+(?:\.\d+)?\s*(?:[a-zμ°]{{1,5}}\b|%)",
            text[end:],
            re.IGNORECASE,
        )
    )


# ---------------------------------------------------------------------------
# Tier 2: Author-year citations — reference-anchored matcher in
# bibr.structure.citation_matcher (detect_bib_xrefs calls
# match_with_ambiguous directly).
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Tier 3: LLM fallback
# ---------------------------------------------------------------------------


# Citations per Tier-3 request. The answer is one CitationMatch per citation;
# on a 192-paper evaluation run a request spent about 110 output tokens per
# citation (reasoning included), and the one paper that sent about a hundred
# citations in one request hit the 8192-token citation_max_tokens cap and got
# no link at all. Batches of 40 stay near half that cap and fail on their own.
_TIER3_BATCH_SIZE = 40


async def _resolve_with_llm(
    ambiguous,
    references,
    llm_client,
    file_hash,
    failures: list[tuple[str, list[str]]] | None = None,
) -> list[PaperXref]:
    """Tier 3: resolve unresolved citation candidates in LLM batches.

    Args:
        ambiguous: list of (text_id, citation_text) tuples that couldn't be resolved
        references: list of PaperReference objects
        llm_client: LlmClient instance
        file_hash: file hash for rate-limit tracking
        failures: receives, per failed batch, the call's error code and the
            citation texts that batch asked about
        failures: receives the error code of a failed call

    Batches run concurrently within the client's own concurrency and rate
    limits; a failed batch yields no matches without affecting the others.
    """
    if not ambiguous or not llm_client:
        return []

    reference_summary = [
        {
            "bib_id": r.bib_id,
            "author": r.authors or "",
            "year": r.year,
            "title": r.title,
        }
        for r in references
    ]
    shared_boundary: str | None = None
    if len(ambiguous) > _TIER3_BATCH_SIZE:
        import inspect

        try:
            sig = inspect.signature(llm_client.resolve_citations)
            accepts_boundary = "boundary" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            accepts_boundary = False
        if accepts_boundary:
            from bibr.clients.prompts import fence_boundary

            ref_block = "\n".join(
                f'  bib_id={r["bib_id"]}: {r["author"]} ({r["year"]}) "{r["title"]}"'
                for r in reference_summary
            )
            all_cites = "\n".join(f"  text_id={tid}: {ctext}" for tid, ctext in ambiguous)
            shared_boundary = fence_boundary("citation_resolution", ref_block, all_cites)

    batches = [
        ambiguous[index : index + _TIER3_BATCH_SIZE]
        for index in range(0, len(ambiguous), _TIER3_BATCH_SIZE)
    ]
    results: list[list[PaperXref] | BaseException] = []
    if len(batches) > 1 and shared_boundary is not None:
        # Prime the provider prompt cache on the shared reference block with
        # batch 0 before fanning out batches 1..N concurrently; launching all
        # batches simultaneously races cache creation on Anthropic and causes
        # every batch to pay the cache-write surcharge.
        try:
            first_res = await _resolve_batch_with_llm(
                batches[0],
                reference_summary,
                references,
                llm_client,
                file_hash,
                failures,
                boundary=shared_boundary,
            )
            results.append(first_res)
        except BaseException as exc:  # noqa: BLE001
            results.append(exc)
        tail_results = await asyncio.gather(
            *(
                _resolve_batch_with_llm(
                    batch,
                    reference_summary,
                    references,
                    llm_client,
                    file_hash,
                    failures,
                    boundary=shared_boundary,
                )
                for batch in batches[1:]
            ),
            return_exceptions=True,
        )
        results.extend(tail_results)
    else:
        results = list(
            await asyncio.gather(
                *(
                    _resolve_batch_with_llm(
                        batch,
                        reference_summary,
                        references,
                        llm_client,
                        file_hash,
                        failures,
                        boundary=shared_boundary,
                    )
                    for batch in batches
                ),
                return_exceptions=True,
            )
        )
    xrefs: list[PaperXref] = []
    for result in results:
        if isinstance(result, BaseException):
            raise result
        xrefs.extend(result)
    return xrefs


def _resolve_with_rules(ambiguous, references) -> list[PaperXref]:
    """Tier 3 without an LLM: resolve the same citation texts with matcher rules.

    Takes what ``_resolve_with_llm`` takes, minus the client, and answers the
    same way, one xref per link. A citation the rules cannot place at one
    reference gets none.
    """
    from bibr.structure.citation_matcher import resolve_citations_by_rules

    return [
        PaperXref(
            xref_id=bib_id,
            xref_type="bib",
            contents=_normalize_citation_text(cite_text),
            text_id=text_id,
        )
        for text_id, cite_text, bib_ids in resolve_citations_by_rules(list(ambiguous), references)
        for bib_id in bib_ids
    ]


async def _resolve_batch_with_llm(
    ambiguous,
    reference_summary,
    references,
    llm_client,
    file_hash,
    failures=None,
    *,
    boundary: str | None = None,
) -> list[PaperXref]:
    """Resolve one Tier-3 batch; returns gracefully with [] on any failure."""
    try:
        kwargs = {"boundary": boundary} if boundary is not None else {}
        result = await llm_client.resolve_citations(
            ambiguous_citations=ambiguous,
            reference_summary=reference_summary,
            file_hash=file_hash,
            **kwargs,
        )
        # Gate on real bib_ids, mirroring Tier 1's valid_bib_ids check — a
        # hallucinated bib_id would otherwise flow unvalidated into the
        # exported xrefs. text_id is deliberately NOT validated: the caller's
        # expansion keys on citation_text and re-derives text_id from the
        # original candidates, so a mangled text_id is harmless while a
        # correct match would be lost.
        valid_bib_ids = {r.bib_id for r in references}
        xrefs = []
        for match in result:
            if match.bib_id is None:
                continue
            if match.bib_id not in valid_bib_ids:
                logger.debug("Tier 3 dropped match with unknown bib_id=%s", match.bib_id)
                continue
            xrefs.append(
                PaperXref(
                    xref_id=match.bib_id,
                    xref_type="bib",
                    contents=_normalize_citation_text(match.citation_text),
                    text_id=match.text_id,
                )
            )
        return xrefs
    except ProcessingError:
        raise
    except Exception as e:
        from bibr.clients.llm import llm_failure_code

        logger.warning("Tier 3 LLM citation resolution failed: %s", e)
        if failures is not None:
            failures.append((llm_failure_code(e), [cite_text for _text_id, cite_text in ambiguous]))
        return []


# ---------------------------------------------------------------------------
# Post-linking cleanup
# ---------------------------------------------------------------------------


# Unescaped ``$`` delimits an inline-math span.
_UNESCAPED_DOLLAR_RE = re.compile(r"(?<!\\)\$")
# Greek and extended-Greek letters — notation, not prose.
_MATH_BASE_LETTER_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]")

_STRIP_CITE_SUP_RE = re.compile(
    rf"\$\s+\^\{{(\d+(?:\s*[{_CITED_DASHES},;]\s*\d+)*)\}}\s+\$"
    rf"|(?<![\d$])\^\{{(\d+(?:\s*[{_CITED_DASHES},;]\s*\d+)*)\}}"
)

# Length units take an exponent ("25 cm^{2}", "3 g cm $ ^{3} $", "km^{2}") and
# so does "ms" (m s^{-2} read as ms^{2}). Rate, volume and concentration units
# (min, ml) do not: a superscript after them is a citation
# ("75 beats/min^{10}"). Single letters and Greek bases are already maths.
_UNIT_EXPONENT_BASES = frozenset(
    {
        "cm",
        "dm",
        "ft",
        "km",
        "mi",
        "mm",
        "ms",
        "nm",
        "um",
        "\u00b5m",
        "\u03bcm",
    }
)


_PAREN_MATH_DELIM_RE = re.compile(r"(?<!\\)\\([()])")


def _in_paren_math(text: str, pos: int) -> bool:
    """Whether *pos* lies inside an open ``\\(`` … ``\\)`` inline-math span."""
    depth = 0
    for delim in _PAREN_MATH_DELIM_RE.finditer(text, 0, pos):
        depth = 1 if delim.group(1) == "(" else 0
    return depth == 1


def _superscript_base(text: str, pos: int) -> str:
    """Return the run of letters ending at *pos*."""
    start = pos
    while start > 0 and text[start - 1].isalpha():
        start -= 1
    return text[start:pos]


def _is_citation_superscript(m: re.Match) -> str:
    # A whitespace-padded math wrapper (``$ ^{3} $``) is how GLM-OCR
    # commonly emits citation superscripts. Consume the wrapper atomically;
    # otherwise late inline-math cleanup pairs the orphaned dollars across
    # ordinary prose and leaves spurious ``$ ... $`` spans behind. The word
    # before the wrapper still decides: a unit symbol takes an exponent.
    if m.group(1) is not None:
        before = m.string[: m.start()].rstrip()
        return (
            str(m.group(0))
            if _superscript_base(before, len(before)) in _UNIT_EXPONENT_BASES
            else ""
        )
    pos = m.start()
    text = m.string
    if pos == 0:
        return ""
    # Inside an inline-math span a superscript is an exponent, never a
    # citation marker. Recognising math only by "one alphabetic character
    # preceded by a non-alphabetic one" sent ``$\mathrm{cm}^{2}$`` down the
    # citation path: it emitted a false xref *and* deleted the unit, leaving
    # "Each plot measured cm in area."
    if "$" in text and len(_UNESCAPED_DOLLAR_RE.findall(text[:pos])) % 2 == 1:
        return str(m.group(0))
    # The same between ``\(…\)``, which some OCR models and publishers write
    # instead of ``$…$``: ``\(\chi^{2}(8)=33.8\)``. PaddleOCR-VL's formulas are
    # read as printed before they get here (bibr.ocr.inline_math).
    if "\\(" in text and _in_paren_math(text, pos):
        return str(m.group(0))
    if text[pos - 1] == "}":
        # A braced base is LaTeX, not a word carrying a marker.
        return str(m.group(0))
    base = _superscript_base(text, pos)
    if not base:
        return ""
    if pos - len(base) > 0 and text[pos - len(base) - 1] == "\\":
        # A LaTeX command base (``\chi^{2}``, ``\eta^{2}``, ``\omega^{2}``) is
        # notation; read as a word it lost the square of every χ² and η².
        return str(m.group(0))
    # A Greek letter in the base marks a statistic (``\u03b7p^{2}``);
    # ``effective^{9}`` is an ordinary word followed by a citation marker.
    if _MATH_BASE_LETTER_RE.search(base):
        return str(m.group(0))
    return str(m.group(0)) if len(base) == 1 or base in _UNIT_EXPONENT_BASES else ""


def strip_citation_superscripts(
    sentences,
    sections,
    receipt: CitationLinkingReceipt | None = None,
    xrefs: list | None = None,
) -> CitationLinkingReceipt | None:
    """Remove superscript citation markers from body text in-place.

    Must run **after** citation linking (which needs the ``^{N}`` patterns)
    and **before** ``finalize_text()`` (which would flatten ``^{3}`` to
    bare ``3`` instead of removing it).

    Preserves single-letter-variable exponents (``x^{2}``, ``p^{2}``)
    while stripping multi-letter-word superscripts (``effective^{9}``).

    Returns *receipt* with its candidate offsets moved onto the stripped
    text: a removed marker gets an empty span where it was.
    """
    body_sents = _get_body_sentences(sentences, sections)
    if receipt is None:
        # Legacy direct-call behavior. The pipeline always supplies a receipt,
        # so production cleanup is constrained to accepted detector spans.
        for sent in body_sents:
            sent.text = _STRIP_CITE_SUP_RE.sub(_is_citation_superscript, sent.text)
        return None

    accepted_by_text: dict[int, list[CitationCandidate]] = {}
    for candidate in receipt.candidates:
        if (
            candidate.accepted
            and candidate.style == "numeric"
            and "superscript_marker" in candidate.evidence
        ):
            accepted_by_text.setdefault(candidate.text_id, []).append(candidate)
    removed_by_text: dict[int, tuple[list[tuple[int, int]], list[int]]] = {}
    for sent in body_sents:
        removed: list[tuple[int, int]] = []
        for candidate in sorted(
            accepted_by_text.get(sent.text_id, []), key=lambda item: (item.start, item.end)
        ):
            overlaps = bool(removed) and candidate.start < removed[-1][1]
            if not overlaps and sent.text[candidate.start : candidate.end] == candidate.raw:
                removed.append((candidate.start, candidate.end))
        if removed:
            kept_from = [0] + [end for _start, end in removed]
            kept_to = [start for start, _end in removed] + [len(sent.text)]
            sent.text = "".join(sent.text[a:b] for a, b in zip(kept_from, kept_to, strict=True))
            removed_by_text[sent.text_id] = (
                removed,
                list(accumulate((end - start for start, end in removed), initial=0)),
            )
    if not removed_by_text:
        return receipt
    if xrefs:
        for xref in xrefs:
            if xref.text_id in removed_by_text and xref.start is not None and xref.end is not None:
                removed, removed_before = removed_by_text[xref.text_id]
                xref.start = _offset_after_removal(xref.start, removed, removed_before)
                xref.end = _offset_after_removal(xref.end, removed, removed_before)
    candidates = []
    for candidate in receipt.candidates:
        if candidate.text_id in removed_by_text:
            removed, removed_before = removed_by_text[candidate.text_id]
            candidate = replace(
                candidate,
                start=_offset_after_removal(candidate.start, removed, removed_before),
                end=_offset_after_removal(candidate.end, removed, removed_before),
            )
        candidates.append(candidate)
    return replace(receipt, candidates=tuple(candidates))


def _offset_after_removal(
    offset: int, removed: list[tuple[int, int]], removed_before: list[int]
) -> int:
    """Map *offset* onto a text whose sorted, disjoint *removed* spans were cut out.

    ``removed_before[i]`` is the length of ``removed[:i]``; an offset inside a
    removed span maps to where the span was.
    """
    index = bisect_left(removed, (offset,))
    if index == 0:
        return offset
    return offset - removed_before[index] + max(0, removed[index - 1][1] - offset)


# How far before its expected offset a candidate is looked for first. Late
# cleaning deletes a few characters between two candidates (collapsed
# whitespace, unwrapped "$" and LaTeX commands); the bound keeps the search
# linear. A citation not found there is looked for back to the citation
# before it, within a budget of a few passes over the sentence: one not
# printed any more (a rewritten superscript) is looked for in vain.
_REANCHOR_WINDOW = 512
_REANCHOR_LOOK_BACK_PASSES = 8


def reanchor_citation_receipt(
    receipt: CitationLinkingReceipt, texts: dict[int, str]
) -> CitationLinkingReceipt:
    """Move candidate offsets onto *texts*, the current sentence texts by ``text_id``.

    Late text cleaning (``finalize_text``) only deletes characters, keeping
    their order, so a candidate still printed (whitespace collapsed) starts at
    or before its offset moved as far as the citation before it moved, and
    not before that citation. One no longer printed (a marker the cleaning
    rewrote) gets an empty span there. Sentences missing from *texts* keep
    their offsets, and so do sentences whose candidates all print their text
    at their offsets already, which makes re-anchoring twice a no-op: a receipt
    none of whose candidates moved is returned as it is.
    """
    candidates = list(receipt.candidates)
    by_text: dict[int, list[int]] = {}
    for index, candidate in enumerate(candidates):
        by_text.setdefault(candidate.text_id, []).append(index)
    moved = False
    for text_id, indices in by_text.items():
        text = texts.get(text_id)
        if text is None:
            continue
        indices.sort(key=lambda index: (candidates[index].start, candidates[index].end))
        spans = _reanchored_spans(text, [candidates[index] for index in indices])
        for index, (start, end) in zip(indices, spans, strict=True):
            if (candidates[index].start, candidates[index].end) != (start, end):
                candidates[index] = replace(candidates[index], start=start, end=end)
                moved = True
    return replace(receipt, candidates=tuple(candidates)) if moved else receipt


def reanchor_xrefs(xrefs: list, texts: dict[int, str]) -> None:
    """Move ``PaperXref`` start/end offsets in-place onto cleaned *texts*.

    Mirrors :func:`reanchor_citation_receipt` for ``contents.xrefs`` so spans
    survive ``finalize_text()`` without falling back to a naive sentence-wide
    substring search (which can misplace a flattened superscript ``"1"`` onto
    ``"12 mice"``).
    """
    by_text: dict[int, list] = {}
    for xref in xrefs:
        if xref.start is None or xref.end is None:
            continue
        if xref.start == xref.end:
            continue  # deliberately stripped marker — keep empty span
        by_text.setdefault(xref.text_id, []).append(xref)
    for text_id, group in by_text.items():
        text = texts.get(text_id)
        if text is None:
            continue
        group.sort(key=lambda x: (x.start, x.end))
        pseudo = [
            CitationCandidate(
                text_id=text_id,
                start=x.start,
                end=x.end,
                raw=x.contents or "",
                style=x.tier or "numeric",
                bib_ids=(),
                evidence=(),
                confidence=1.0,
                accepted=True,
                rejection_reasons=(),
            )
            for x in group
        ]
        spans = _reanchored_spans(text, pseudo)
        for xref, (start, end) in zip(group, spans, strict=True):
            xref.start = start
            xref.end = end


def _reanchored_spans(text: str, candidates: list[CitationCandidate]) -> list[tuple[int, int]]:
    """Spans in *text* of one sentence's candidates, given in order of their offsets."""
    # Bare digits are printed by other numbers too: a flattened superscript
    # is printed only where the tier could read it, glued to a word.
    prints = (
        [m.span(2) for m in FLATTENED_SUP_CITE_RE.finditer(text)]
        if any(candidate.style == "flattened-superscript" for candidate in candidates)
        else []
    )
    if _spans_index(text, candidates, set(prints)):
        # Nothing before them changed, or they were re-anchored already.
        return [(candidate.start, candidate.end) for candidate in candidates]
    spans: list[tuple[int, int]] = []
    shift = floor = 0
    taken_to: dict[str, int] = {}
    budget = _REANCHOR_LOOK_BACK_PASSES * len(text)
    # Only citation texts anchor: flattened superscripts are placed between
    # them afterwards.
    flattened: dict[int, tuple[int, int]] = {}
    shared: list[int] = []
    previous = None
    for index, candidate in enumerate(candidates):
        if (candidate.start, candidate.end) == previous:
            # The same span again (Tier 2 keeps one per year of
            # "(Smith, 2010, 2012)"): the same print.
            spans.append(spans[-1])
            shared.append(index)
            continue
        previous = candidate.start, candidate.end
        printed = " ".join(candidate.raw.split())
        expected = candidate.start + shift
        span = None
        if candidate.end > candidate.start and printed:
            if candidate.style == "flattened-superscript":
                flattened[index] = (expected, floor)
            else:
                lowest = max(floor, taken_to.get(printed, 0))
                window = max(lowest, expected - _REANCHOR_WINDOW)
                if window > lowest and budget > 0:
                    # The first print after the citation before it, even
                    # beyond the window: a later print of the same text may
                    # sit inside the window.
                    budget -= min(expected, len(text)) - lowest
                    window = lowest
                span = _print_span(text, candidate, printed, expected, window)
        if span is None:
            spans.append((min(expected, len(text)),) * 2)
            continue
        spans.append(span)
        taken_to[printed] = span[1]
        shift, floor = span[0] - candidate.start, span[0]
    if flattened:
        _place_flattened(text, candidates, spans, flattened, prints)
        # A flattened range has one xref per target. Only the first was
        # placed above; the others still hold its provisional empty span.
        for index in shared:
            spans[index] = spans[index - 1]
    # An empty span stays before the candidates found after it.
    ceiling = len(text)
    for index in range(len(spans) - 1, -1, -1):
        start, end = spans[index]
        if start == end:
            spans[index] = (min(start, ceiling),) * 2
        else:
            ceiling = min(ceiling, start)
    return spans


def _spans_index(
    text: str, candidates: list[CitationCandidate], prints: set[tuple[int, int]]
) -> bool:
    """Whether each candidate prints its text at its span in *text*, or has an empty one."""
    for candidate in candidates:
        start, end = candidate.start, candidate.end
        if not 0 <= start <= end <= len(text):
            return False
        if start == end:
            continue
        if candidate.style == "flattened-superscript" and (start, end) not in prints:
            return False
        if text[start:end] not in (candidate.raw, " ".join(candidate.raw.split())):
            return False
    return True


def _place_flattened(
    text: str,
    candidates: list[CitationCandidate],
    spans: list[tuple[int, int]],
    flattened: dict[int, tuple[int, int]],
    prints: list[tuple[int, int]],
) -> None:
    """Give each flattened superscript in *flattened* (index: expected, floor) a print.

    *prints* are the digit runs the tier reads in *text*, in order. Going
    backwards, a candidate takes the last print of its digits before the
    candidate after it and its expected offset, no further back than the
    next citation found moved (cleaning between the two only deletes) and
    within the window below that bound.
    """
    after = len(text)
    after_shift: int | None = None
    for index in range(len(candidates) - 1, -1, -1):
        candidate = candidates[index]
        if index not in flattened:
            if spans[index][1] > spans[index][0]:
                after, after_shift = spans[index][0], spans[index][0] - candidate.start
            continue
        expected, floor = flattened[index]
        highest = min(expected, after - len(candidate.raw))
        lowest = max(floor, highest - _REANCHOR_WINDOW)
        if after_shift is not None:
            lowest = max(lowest, candidate.start + after_shift)
        position = bisect_right(prints, (highest, len(text))) - 1
        while position >= 0 and prints[position][0] >= lowest:
            start, end = prints[position]
            if text[start:end] == candidate.raw:
                spans[index] = (start, end)
                after = start
                break
            position -= 1


def _print_span(
    text: str, candidate: CitationCandidate, printed: str, expected: int, lowest: int
) -> tuple[int, int] | None:
    """The first print of *candidate* in *text* from *lowest* up to *expected*.

    A citation text is printed by citations only, so the first print not
    taken by a candidate before it is this one's, even where a later print
    happens to sit at *expected*.
    """
    for form in dict.fromkeys((candidate.raw, printed)):
        # A visible, styled superscript can be just "2". A preceding
        # count in "2 patients in group B.2" is also a literal match.
        search = text.rfind if candidate.style == "numeric" and form.isdigit() else text.find
        found = search(form, lowest, expected + len(form))
        if found >= 0:
            return found, found + len(form)
    return None


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


class _Mentions:
    """The markers of one sentence that cite the same work."""

    def __init__(self) -> None:
        self.by_name = False
        self.spans: list[tuple[int, int]] | None = []

    def add(self, xref: PaperXref, text: str) -> bool:
        """Take *xref* as one more mention, unless it repeats one in another form.

        "Smith (2020) [1]" gives a work by name and by number, and a source can
        tag the name and the year of "Smith (2020)" apart. Both are one mention.
        """
        if self.spans is None:
            return False
        if xref.start is None or xref.end is None:
            # Without a place nothing tells a second mention from the first.
            first = not self.spans
            self.spans = None
            return first
        by_name = xref.tier in ("author-year", "llm") or (
            xref.tier == "native" and any(char.isalpha() for char in xref.contents)
        )
        if not self.spans:
            self.by_name = by_name
        elif by_name != self.by_name:
            return False
        span = (xref.start, xref.end)
        index = bisect_left(self.spans, span)
        for before, after in (
            (self.spans[index - 1] if index else None, span),
            (span, self.spans[index] if index < len(self.spans) else None),
        ):
            if before and after and not re.search(r"\w", text[before[1] : after[0]]):
                return False
        self.spans.insert(index, span)
        return True


# ---------------------------------------------------------------------------
# Receipt-bearing citation linker
# ---------------------------------------------------------------------------

_PRINTED_REFERENCE_PREFIX_RE = re.compile(
    r"^\s*(?:\[(\d{1,4})\]|\((\d{1,4})\)|(\d{1,4})[.)]|\^\{(\d{1,4})\})\s*"
)
_INLINE_REFERENCE_MARKER_RE = re.compile(
    r"(?:\[\d{1,3}\]|\(\d{1,3}\)|\d{1,3}[.)])"
    r"(?=\s+(?!(?:https?://|doi:|PMID\b))[^\W\d_])"
)
_GLUED_DOI_RE = re.compile(r"(?:doi:|10\.\d{4,9}/)\S*$", re.IGNORECASE)


def _reference_key(value: str | None) -> str:
    return re.sub(r"[\W_]+", "", (value or "").casefold())


def _matching_pieces(reference: PaperReference, pieces: list[tuple[str, str]]) -> list[int]:
    """Find a printed work in (case-folded, alphanumeric) reference rows."""
    if reference.doi:
        doi = reference.doi.casefold()
        hits = [k for k, (text, _) in enumerate(pieces) if doi in text]
        if hits:
            return hits
    title = _reference_key(reference.title)[:64]
    if len(title) >= 10:
        hits = [k for k, (_, key) in enumerate(pieces) if title in key]
        if len(hits) <= 1:
            return hits
        # Several titles can start with the same words.
        byline = _reference_key(reference.authors)[:32]
        return [k for k in hits if len(byline) >= 6 and byline in pieces[k][1]]
    if reference.year is None:
        return []
    byline = _reference_key(reference.authors)[:32]
    year = str(reference.year)
    return [
        k
        for k, (text, key) in enumerate(pieces)
        if len(byline) >= 6 and year in text and byline in key
    ]


def _reference_piece_matches(piece: str, reference: PaperReference) -> bool:
    return bool(_matching_pieces(reference, [(piece.casefold(), _reference_key(piece))]))


# Entries in a row of a shared list whose own number is not legible.
_MAX_UNNUMBERED_ENTRIES = 3


def _numbered_pieces(source: str) -> list[str]:
    """Split a shared row at consecutive, consistently delimited markers.

    A few numbers can be missing ("22. …", "25. …", "26. …") where the count
    goes on behind them. Their entries stay in the piece in front.
    """
    markers = _INLINE_REFERENCE_MARKER_RE.finditer(source)
    # A damaged opening may precede the first legible marker.
    first = next((m for m in markers if not m.start() or source[m.start() - 1].isspace()), None)
    if first is None:
        return []
    label = first.group()
    number = int(label.strip("[()]."))
    if not number:
        return []
    opening = label.partition(str(number))[0]
    places: dict[int, list[int]] = {}
    for match in markers:
        digits = match.group().strip("[()].")
        for k in range(len(digits)) if not opening else (0,):
            # A DOI and the next marker often run together. Do not treat
            # an ordinary year or page ending in these digits as a label.
            i = match.start() + k
            if (
                digits[k] != "0"
                and match.group()[k:] == label.replace(str(number), digits[k:])
                and (source[i - 1].isspace() or _GLUED_DOI_RE.search(source[max(0, i - 100) : i]))
            ):
                places.setdefault(int(digits[k:]), []).append(i)

    def next_place(wanted: int, after: int) -> int | None:
        found = places.get(wanted, [])
        k = bisect_right(found, after)
        return found[k] if k < len(found) else None

    starts = [first.start()]
    while True:
        for step in range(1, _MAX_UNNUMBERED_ENTRIES + 2):
            place = next_place(number + step, starts[-1])
            if place is not None and (step == 1 or next_place(number + step + 1, place)):
                break
        else:
            break
        number += step
        starts.append(place)
    starts.append(len(source))
    return [source[a:b].strip() for a, b in zip(starts, starts[1:], strict=False)]


def _match_shared_row(
    pieces: list[str], indices: list[int], references: list[PaperReference]
) -> dict[int, int]:
    """Map each parsed work in a shared row to its confirmed piece.

    The parser can split a whole column while all the works still share one
    source text_id. Use their order only if every DOI/title agrees. If the
    works were reordered, require an unambiguous one-to-one assignment.
    """
    if len(pieces) < 2 or 2 * len(pieces) <= len(indices):
        return {}
    if len(pieces) >= len(indices) and all(
        _reference_piece_matches(pieces[k], references[i]) for k, i in enumerate(indices)
    ):
        return {i: k for k, i in enumerate(indices)}
    # Normalize each piece once, even if a whole column is out of order.
    normalized = [(p.casefold(), _reference_key(p)) for p in pieces]
    matched: dict[int, int] = {}
    for i in indices:
        hits = _matching_pieces(references[i], normalized)
        if not hits:
            continue
        if len(hits) != 1 or hits[0] in matched.values():
            return {}
        matched[i] = hits[0]
    # A parsed preamble before the first label can be a spurious work.
    # In that case every numbered piece must have its own confirmed work.
    return matched if len(matched) == min(len(indices), len(pieces)) else {}


def _reference_rows(sentences, references) -> dict[int, str]:
    """Find each work's own printed source, keyed by its internal ID."""
    text_by_id = {sent.text_id: sent.text for sent in sentences if sent.text}
    groups: dict[int, list[int]] = {}
    rows = {}
    for i, reference in enumerate(references):
        rows[reference.bib_id] = text_by_id.get(reference.text_id, "")
        if reference.text_id in text_by_id:
            groups.setdefault(reference.text_id, []).append(i)
    for text_id, indices in groups.items():
        if len(indices) < 2:
            continue
        pieces = _numbered_pieces(text_by_id[text_id])
        matched = _match_shared_row(pieces, indices, references)
        if not matched:
            continue
        # A work at a column break can point to the neighbouring source
        # row. Only fill a vacant label if that row doesn't identify it.
        free = set(range(len(pieces))) - set(matched.values())
        if free:
            for i in range(indices[0], min(indices[-1] + 2, len(references))):
                if i in matched:
                    continue
                ref = references[i]
                if len(groups.get(ref.text_id, ())) == 1 and _reference_piece_matches(
                    rows[ref.bib_id], ref
                ):
                    continue
                hits = [k for k in free if _reference_piece_matches(pieces[k], ref)]
                if len(hits) == 1:
                    matched[i] = hits[0]
                    free.remove(hits[0])
        for i, k in matched.items():
            piece = pieces[k]
            # If the last entry starts over on the next row, retain the
            # complete standalone entry, not its truncated duplicate.
            following = text_by_id.get(text_id + 1, "")
            if (
                k == len(pieces) - 1
                and len(following) > len(piece) >= 32
                and following.startswith(piece[:32])
                and len(groups.get(text_id + 1, ())) == 1
            ):
                piece = ""
            rows[references[i].bib_id] = piece
    return rows


def _reference_number(source: str) -> int | None:
    from bibr.extract.ref_locator import _printed_entry_number

    return _delimited_ref_marker(source) or _printed_entry_number(source)


def _citation_number_to_bib_id(rows: dict[int, str]) -> dict[int, int]:
    """Resolve printed numbers after reference filtering has changed internal IDs.

    Require a majority of uniquely numbered references before changing the
    positional interpretation. Duplicate labels are ambiguous and missing labels
    must not resolve to a different numbered entry just because its ID matches.
    A list is printed in order, so references without a label of their own take
    the numbers between their neighbours' where the count of both agrees. Others
    without readable labels retain their identity fallback when that number is
    not already claimed or ambiguous.
    """
    mapping: dict[int, int] = {}
    ambiguous: set[int] = set()
    unnumbered: set[int] = set()
    for bib_id, source in rows.items():
        number = _reference_number(source)
        if number is None or number <= 0:
            unnumbered.add(bib_id)
        elif number in mapping or number in ambiguous:
            ambiguous.add(number)
            mapping.pop(number, None)
        else:
            mapping[number] = bib_id
    if len(mapping) * 2 <= len(rows):
        return {}
    labelled = {bib_id: number for number, bib_id in mapping.items()}
    last: int | None = None
    run: list[int] = []
    for bib_id in rows:
        if (number := labelled.get(bib_id)) is None:
            run.append(bib_id)
            continue
        between = range(last + 1, number) if last is not None else ()
        if len(between) == len(run) and mapping.keys().isdisjoint(between):
            mapping.update(zip(between, run, strict=True))
        last, run = number, []
    for bib_id in unnumbered - ambiguous - set(mapping.values()):
        mapping.setdefault(bib_id, bib_id)
    return mapping


def _delimited_ref_marker(source: str) -> int | None:
    """Return a punctuated leading citation number (``[1]``, ``(1)``, ``1.``, ``1)``, ``^{1}``)."""
    match = _PRINTED_REFERENCE_PREFIX_RE.match(source)
    if match is None:
        return None
    marker = next((value for value in match.groups() if value is not None), None)
    # A split reference can point to its publication year ("2021. Title")
    # rather than its opening label. Do not assign that year as its number.
    if match[3] and 1500 <= int(match[3]) <= 2099:
        return None
    return int(marker) if marker is not None else None


def _printed_reference_sources(
    sentences,
    sections,
    references,
    citation_to_bib: dict[int, int] | None = None,
    *,
    rows: dict[int, str] | None = None,
) -> dict[int, str]:
    """Return raw reference rows keyed by their matching printed marker.

    Native/JATS references can lack ``PaperReference.text_id`` even though the
    assembled REFERENCES sentences preserve their ordered printed prefixes.
    Restricting the fallback scan to REFERENCES-typed sections keeps those raw
    source strings eligible without treating dense internal IDs or body lists
    as bibliography-style evidence.

    Delimiter-free Vancouver numbering (``1 Smith J...``, ``2 Jones A...``)
    needs marker-to-bibliography agreement across a majority (>=3) of
    anchored references. Without text IDs, independently verify each
    bare-number row's contents against its corresponding parsed work.
    """
    from bibr.extract.ref_locator import _printed_entry_number

    if rows is None:
        rows = _reference_rows(sentences, references)
    valid_bib_ids = {reference.bib_id for reference in references}
    numbering = citation_to_bib or {bib_id: bib_id for bib_id in valid_bib_ids}
    reference_section_ids = {
        section.section_id
        for section in sections
        if section.section_type == CanonicalSection.REFERENCES
    }
    sources: dict[int, str] = {}
    bare_anchored: dict[int, str] = {}
    anchored_count = 0
    for reference in references:
        if reference.text_id is None:
            continue
        anchored_count += 1
        source = rows[reference.bib_id]
        marker = _delimited_ref_marker(source)
        if marker is not None:
            if numbering.get(marker) == reference.bib_id:
                sources[marker] = source
            continue
        bare_marker = _printed_entry_number(source)
        if (
            bare_marker is not None
            and bare_marker > 0
            and numbering.get(bare_marker) == reference.bib_id
        ):
            bare_anchored[bare_marker] = source
    # Admit anchored delimiter-free numbering (Lancet, BMJ, Wiley, Oxford, Cambridge)
    # only when marker-to-bib agreement covers at least 3 entries and >50% of anchored refs.
    if bare_anchored and len(bare_anchored) >= 3 and len(bare_anchored) * 2 > anchored_count:
        for marker, source in bare_anchored.items():
            sources.setdefault(marker, source)
    by_id = {r.bib_id: r for r in references if r.text_id is None}
    verified: dict[int, str] = {}
    for sentence in sentences:
        if sentence.section_id not in reference_section_ids or not sentence.text:
            continue
        marker = _delimited_ref_marker(sentence.text)
        if marker is not None and marker in numbering:
            sources.setdefault(marker, sentence.text)
        elif by_id:
            bare = _printed_entry_number(sentence.text)
            if bare is None or bare not in numbering:
                continue
            ref = by_id.get(numbering[bare])
            if ref is not None and _reference_piece_matches(sentence.text, ref):
                verified[bare] = sentence.text
    if len(verified) >= 3 and 2 * len(verified) > len(references):
        sources.update(verified)
    return sources


# Interval wording just before a wide two-number bracket keeps the interval
# reading even in a bracket-citing paper: "95% CI [12, 45]", "range [18, 65]".
_INTERVAL_CONTEXT_BEFORE_RE = re.compile(
    r"(?:\b(?:CIs?|CrI|HDI|HPD|IQR)\b|\b(?i:ranges?|intervals?|percentiles?)\b|[\u2208\u00b1])"
)


# A printed label can separate a citation from the preceding word ("as
# described in ref. 12"). Its number need not be raised or parenthesized.
_LABELLED_REFERENCE_RE = re.compile(
    r"\b(refs?\.|references?)\s+#?([1-9]\d{0,2}"
    rf"(?:(?:\s*[,;{_CITED_DASHES}]\s*|\s+and\s+)[1-9]\d{{0,2}})*)"
    # Do not backtrack to the first number of an identifier ("Ref. 4-2022", "Ref. 3-A").
    r"(?![\w/]|\.\d|\s*[-‐‑–−/]\s*\w)",
    re.I,
)
_NON_BIB_LABEL_RE = re.compile(
    r"\b(?:supplement(?:al|ary)?|appendix|rec|irb|ethics|committee|approval|protocol|grant)"
    r"\s*(?:[(\[]\s*)?$",
    re.I,
)
_REFERENCE_WORD_CONTEXT_RE = re.compile(
    r"\b(?:see|from|in|as|to|of|using|following|per|also)\s+$", re.I
)


_ICC_CONTEXT_BEFORE_RE = re.compile(r"\bICC\s*$", re.IGNORECASE)
# What a caption says of its picture: "at MNI coordinates [12, 14, 18]".
_VALUES_BEFORE_RE = re.compile(r"\b(?:coordinates?|weights?|windows?)\s*:?\s*$", re.IGNORECASE)
# The author and title of a book before "(Berlin, 1969)", and its page after it.
_BOOK_BEFORE_RE = re.compile(r"(?:^|\s)(?:[A-Z]\.[\s-]?)+[A-Z][\w'’-]+, [^;()]+$")
_PAGE_AFTER_RE = re.compile(r"[,:]?\s*(?:pp?\.\s*)?\d+(?:\s*[-–]\s*\d+)?\s*(?:$|[.,;])")
_SCALE_ENDPOINT_RE = re.compile(
    r"\b(?:scor(?:ed|es|ing)|rat(?:ed|es|ing)|grad(?:ed|es|ing)|"
    r"(rang(?:ed|es|ing)|vari(?:ed|es|ing))|scal(?:ed|es|ing)|assigned)\b"
    r"[^.?!()]{0,40}\bfrom\b[^.?!()]{1,60}(\(\d{1,3}\))\s+(?:to|and)\s+[^.?!()]{1,60}(\(\d{1,3}\))",
    re.IGNORECASE,
)
# "ranging from" also opens a list of cited work: "ranging from natural compounds
# (37) and imaging (38) to ...". A scale starts at 0 or 1, or is a short one.
_MAX_SHORT_SCALE = 10
_PCT_PAREN_PAIR_RE = re.compile(r"(?<!\d)\d{1,5}(?:\.\d+)?%\s*\((\d{1,3})\)")
_PRIMARY_MIXED_PAREN_CUE_RE = re.compile(
    r"(?:\b(?:stud(?:y|ies)|trials?|meta-?analys[ie]s|reviews?|cited|references?|"
    r"comparison|replication|as\s+(?:reported|shown|described|noted)|"
    r"(?:previously|earlier)\s+(?:reported|shown|described))\b|(?:et\s+al|refs?)\.?(?!\w))",
    re.IGNORECASE,
)
_CARDINAL_ONES = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_CARDINAL_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}


def _spelled_cardinal_value(word: str) -> int | None:
    key = word.casefold()
    if key in _CARDINAL_ONES:
        return _CARDINAL_ONES[key]
    if key in _CARDINAL_TENS:
        return _CARDINAL_TENS[key]
    if "-" in key:
        tens, _, ones = key.partition("-")
        if tens in _CARDINAL_TENS and ones in _CARDINAL_ONES and _CARDINAL_ONES[ones] < 10:
            return _CARDINAL_TENS[tens] + _CARDINAL_ONES[ones]
    return None


def _is_spelled_cardinal_repeat(text: str, start: int, nums: list[int]) -> bool:
    if len(nums) != 1 or not (1 <= nums[0] <= 99):
        return False
    m = re.search(r"\b([A-Za-z]+(?:-[A-Za-z]+)?)\s+$", text[max(0, start - 32) : start])
    return m is not None and _spelled_cardinal_value(m.group(1)) == nums[0]


def _is_scale_endpoint_parenthetical(text: str, start: int, end: int) -> bool:
    win_start = max(0, start - 120)
    win = text[win_start : min(len(text), end + 120)]
    if "from" not in win.lower():
        return False
    rel_span = (start - win_start, end - win_start)
    for m in _SCALE_ENDPOINT_RE.finditer(win):
        if rel_span not in (m.span(2), m.span(3)):
            continue
        low, high = sorted(int(m[group].strip("()")) for group in (2, 3))
        if not m[1] or low <= 1 or high <= _MAX_SHORT_SCALE:
            return True
    return False


# The stop of "Lee et al. [1]" opens no list.
_BRACKET_LABEL_RE = re.compile(r"(^|(?<!\bal)[.:,;]\s|\b(?:and|or)\s)\s*(?=\[(\d{1,2})\]\s+\w)")


def _list_label_starts(text: str, *, caption: bool = False) -> set[int]:
    """Where the brackets of a list in the sentence open: "groups: [1] A, [2] B".

    A *caption* names the parts of its figure without a colon too: "Setup. [1]
    laser, [2] mirror".
    """
    labels = list(_BRACKET_LABEL_RE.finditer(text))
    if len(labels) < 2 or not (caption or labels[0][1][:1] == ":"):
        return set()
    if [int(label[2]) for label in labels] != list(range(1, len(labels) + 1)):
        return set()
    return {label.end() for label in labels}


def _is_imprint(text: str, citation: CitationCandidate) -> bool:
    """Whether a note's "(Berlin, 1969)" is where and when the book it names came out."""
    return citation.raw[:1] == "(" and (
        _BOOK_BEFORE_RE.search(text, max(0, citation.start - 200), citation.start) is not None
        or _PAGE_AFTER_RE.match(text, citation.end) is not None
    )


# Bare Unicode superscript numeric citations ("¹⁻³", "¹,²", "⁴", "¹²").
# Negative lookbehind/lookahead excludes signed powers ("10⁻³", "s⁻¹") and
# ionic charges ("Ca²⁺", "SO₄²⁻") directly at match time; math/unit/statistical
# exponents ("m²", "cm³", "χ²", "R²", "ηp²") are screened by
# ``_is_unicode_math_superscript``.
_UNICODE_SUP_DIGITS = "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"
_UNICODE_SUP_TRANS = str.maketrans(_UNICODE_SUP_DIGITS + "\u207b", "0123456789-")
_UNICODE_SUP_DASHES = _CITED_DASHES + r"\u207b"
_UNICODE_SUP_CITE_RE = re.compile(
    rf"(?<![{_UNICODE_SUP_DIGITS}\u207b\u207a])"
    rf"([{_UNICODE_SUP_DIGITS}]{{1,3}}"
    rf"(?:\s*[{_UNICODE_SUP_DASHES},;]\s*[{_UNICODE_SUP_DIGITS}]{{1,3}})*)"
    rf"(?![{_UNICODE_SUP_DIGITS}\u207b\u207a])"
)
# Math operators (∆, ∑, etc.) and Unicode subscripts (₂, ₚ, etc.) beside a
# Unicode superscript indicate notation ("∆R²", "ηₚ²", "CO₃²"), not a citation.
_UNICODE_MATH_SYMBOL_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff\u2200-\u22ff\u2080-\u209f]")
_UNICODE_SUP_ALPHA_RE = re.compile(r"[\u1d2c-\u1d6a\u2071\u207f]")
_UNICODE_SUP_UNIT_BASES = frozenset(
    {
        "cm",
        "dm",
        "ft",
        "km",
        "mi",
        "mm",
        "ms",
        "nm",
        "um",
        "\u00b5m",
        "\u03bcm",
        "kg",
        "mg",
        "ug",
        "ng",
        "ml",
        "dl",
        "mol",
        "mmol",
        "hz",
        "khz",
        "mhz",
        "pa",
        "kpa",
        "mpa",
        "db",
        "rad",
        "deg",
        "sr",
        "yd",
        "lb",
        "oz",
        "ha",
        "sec",
        "hr",
        "yr",
        "px",
        "pt",
        "bp",
        "kb",
        "mb",
        "gb",
        "sd",
        "se",
        "df",
        "chi",
        "eta",
        "omega",
        "phi",
        "rho",
        "tau",
        "sigma",
        "alpha",
        "beta",
        "gamma",
        "delta",
    }
)


def _is_unicode_math_superscript(text: str, start: int, end: int, normalized: str) -> bool:
    """Return True when a bare Unicode superscript is math/unit/chemical notation."""
    if start == 0:
        return True
    if "$" in text and len(_UNESCAPED_DOLLAR_RE.findall(text[:start])) % 2 == 1:
        return True
    if "\\(" in text and _in_paren_math(text, start):
        return True
    if end < len(text) and (
        text[end].isalnum()
        or _UNICODE_SUP_ALPHA_RE.match(text[end])
        or text[end] in "+−=%*/†‡^·⋅×\u207a\u207b"
    ):
        return True
    if end + 1 < len(text) and text[end] in "-‐‑" and text[end + 1].isalpha():
        return True
    if re.match(r"\s*[=≈≤≥<>+−×·⋅*/^]", text[end:]):
        return True
    if text[start - 1].isspace() and _CHEMICAL_AFTER_RE.match(text, end):
        return True
    before = text[max(0, start - 48) : start].rstrip()
    if not before.strip(",;:"):
        return True
    if before[-1] in "-‐‑–−+}" or _UNICODE_MATH_SYMBOL_RE.search(before[-1]):
        return True
    if before[-1].isdigit():
        return re.search(r"(?:[a-zA-Z]{2,}[-‐‑]?\d+|\b(?:19|20)\d{2})$", before) is None
    if before[-1] in ".,;:)]%\"'’”":
        operation = _PAREN_OPERATION_RE.search(before)
        return bool(operation and any(c.isalpha() for c in operation[0]))
    base = _superscript_base(before, len(before))
    if not base:
        return True
    if len(base) == 1:
        return not (base == "s" and before.endswith(("'s", "’s")))
    if _UNICODE_MATH_SYMBOL_RE.search(base):
        return True
    if base in _UNIT_EXPONENT_BASES or (
        normalized in ("2", "3") and base.lower() in _UNICODE_SUP_UNIT_BASES
    ):
        return True
    # Subscript or math symbol directly before a short token (e.g. "∆R²", "ηp²", "H₂O²").
    base_start = len(before) - len(base)
    if base_start > 0 and _UNICODE_MATH_SYMBOL_RE.search(before[base_start - 1]):
        return True
    if (
        normalized in ("2", "3")
        and base.isupper()
        and before.endswith("(" + base)
        and text[end:].lstrip().startswith(")")
    ):
        initials = "".join(re.findall(r"\b[A-Z]", before[: -len(base)]))
        if initials.endswith(base + base[-1] * (int(normalized) - 1)):
            return True
    return False


# Hyphen-glued protein / chemical / compound bracket labels ("IL-[1-2]",
# "CD-[1-3]", "α-[1,4]-glucan", "[1-3]-fold"), NOT space-separated citations
# like "IL-6 [1-2]".
_BRACKET_ENTITY_BEFORE_RE = re.compile(r"(?:[^\W\d_][-‐‑]|(?:\b[A-Z]{1,4}|[\u0370-\u03ff])–)$")
_BRACKET_ENTITY_AFTER_RE = re.compile(r"[-‐‑][^\W\d_]")

# Dosage / physical-measurement units immediately following a bracketed range
# or value ("[1-3] mg/kg", "[2-5] mg/mL", "[1-4] μM"), NOT preceding citations
# ("mg/kg [1-3]", "10 mg/kg [1-3]").
_BRACKET_DOSAGE_UNIT_AFTER_RE = re.compile(
    r"^\s*(?:"
    r"(?:[µμunpmkcd]?[gGlLmM]|I?U|m?mol|m?Eq|cells?|copies|drops?|tablets?|doses?)"
    r"\s*/\s*(?:[µμunpmkcd]?[gGlLmM]|kg|days?|d|hrs?|h|hours?|mins?|min|s|sec|weeks?|wk|months?|m[2²]|cm[2²]|L|mL|dL|bw)\b"
    r"|(?:mg|μg|µg|ug|ng|pg|kg|mL|ml|μL|µL|uL|dL|nL|fL|mM|μM|µM|uM|nM|pM|fM"
    r"|cm|mm|μm|µm|nm|km|ms|μs|µs|ns|Hz|kHz|MHz|GHz|Pa|kPa|MPa|mmHg|cmH2O"
    r"|kcal|kJ|mV|kV|mA|μA|µA|mW|kW|MW|kDa|Da|kbp|kb|bp|Gy|mGy|Sv|mSv|Bq|MBq|GBq"
    r"|mol|mmol|μmol|µmol|umol|nmol|pmol|mEq|IU|CFU|PFU|rpm|ppm|ppb)\b"
    r"|°\s?[CF]\b"
    r"|%"
    r")"
)


def _is_partial_oob_citation_range(
    group_text: str,
    nums: list[int],
    valid_bib_ids: set[int],
    *,
    max_bib: int | None = None,
) -> bool:
    """Whether *nums* is a bounded citation range crossing *max_bib* with in-bounds targets.

    A range such as ``[12-16]`` when only 14 references were extracted has
    in-bounds targets (12..14) and tail targets (15..16) beyond *max_bib*.
    Rejecting the whole bracket drops valid links; requiring an explicit
    bounded range with at least half its targets in bounds keeps intervals or
    scales like ``[1-50]`` or ``[1, 99]`` out.
    """
    if not nums or not valid_bib_ids:
        return False
    if min(nums) < 1 or len(nums) > _MAX_NUMBERS_PER_CITED_MARKER:
        return False
    if not _CITED_RANGE_RE.search(group_text):
        return False
    if max_bib is None:
        max_bib = max(valid_bib_ids)
    in_bounds = [n for n in nums if n in valid_bib_ids]
    oob = [n for n in nums if n > max_bib]
    return bool(in_bounds and oob) and len(in_bounds) >= len(oob)


def _bracket_reasons(
    text: str,
    match: re.Match,
    nums: list[int],
    valid_bib_ids: set[int],
    max_bib: int | None,
) -> list[str]:
    """Why the bracketed numbers *match* finds in *text* are no citation, if they are not."""
    start, end = match.span()
    reasons: list[str] = []
    if not nums:
        reasons.append("empty_numeric_marker")
    elif not _is_likely_citation_bracket(
        match.group(1), nums, valid_bib_ids, max_bib=max_bib
    ) and not _is_partial_oob_citation_range(match.group(1), nums, valid_bib_ids, max_bib=max_bib):
        reasons.append(
            "unknown_bib_id"
            if any(num not in valid_bib_ids for num in nums)
            else "numeric_interval_guard"
        )
    if _BRACKET_ENTITY_BEFORE_RE.search(
        text[max(0, start - 8) : start]
    ) or _BRACKET_ENTITY_AFTER_RE.match(text[end : end + 2]):
        reasons.append("entity_label_context")
    if _BRACKET_DOSAGE_UNIT_AFTER_RE.match(text[end : end + 24]):
        reasons.append("measurement_interval")
    if _is_statistic_group(text, start, end, require_both=True):
        reasons.append("statistic_context")
    if _ICC_CONTEXT_BEFORE_RE.search(text[max(0, start - 16) : start]):
        reasons.append("statistic_context")
    if _is_spelled_cardinal_repeat(text, start, nums):
        reasons.append("spelled_cardinal_repeat")
    if _is_measurement_interval(text, match):
        reasons.append("measurement_interval")
    # Several numbers can be the value of something: "SE = [3, 3, 3]", "x ∈ [1, 5]".
    if len(nums) > 1 and text[max(0, start - 4) : start].rstrip().endswith(("=", "∈")):
        reasons.append("math_or_measurement_context")
    return list(dict.fromkeys(reasons))


def _interrupted_brackets(
    sentences: list[PaperSentence], valid_bib_ids: set[int], max_bib: int | None
) -> list[CitationCandidate]:
    """Read "[35," and "36]" on two rows, cut by a page or column break.

    Each row links the numbers it prints; what a range adds goes to the second.
    """
    from bibr.structure.citation_matcher import neighbours_in_section

    out: list[CitationCandidate] = []
    for left, right in neighbours_in_section(sentences):
        start, end = left.text.rfind("["), right.text.find("]") + 1
        if start < 0 or not end:
            continue
        head, tail = left.text[start:].rstrip(), right.text[:end]
        joined = f"{left.text.rstrip()} {right.text}"
        group = NUMERIC_CITE_RE.fullmatch(joined, start, start + len(head) + 1 + end)
        if group is None:
            continue
        nums = _expand_numeric_range(group.group(1))
        if _bracket_reasons(
            joined, group, nums, valid_bib_ids, max_bib
        ) or _INTERVAL_CONTEXT_BEFORE_RE.search(left.text[max(0, start - 32) : start]):
            continue
        printed = _expand_numeric_range(re.sub(r"\D+$", "", head[1:]))
        for sent, at, raw, numbers in (
            (left, start, head, printed),
            (right, 0, tail, [num for num in nums if num not in printed]),
        ):
            if bib_ids := tuple(num for num in numbers if num in valid_bib_ids):
                out.append(
                    CitationCandidate(
                        text_id=sent.text_id,
                        start=at,
                        end=at + len(raw),
                        raw=raw,
                        style="numeric",
                        bib_ids=bib_ids,
                        evidence=("bracket_marker", "row_break"),
                        confidence=1.0,
                        accepted=True,
                        rejection_reasons=(),
                    )
                )
    return out


def _numeric_candidates(
    body_sents,
    valid_bib_ids: set[int],
    printed_numeric_ids: set[int],
    styles_by_id: dict[int, list[int]],
) -> list[CitationCandidate]:
    candidates: list[CitationCandidate] = []
    # Rejected by one guard only and accepted below in bracket-citing papers:
    # wide two-number brackets with no interval wording before them, and [1],
    # [2], [3] in a list where the paper has cited no number as high before
    # ("Three families exist: [1] uses A, ..." cites its first works).
    held: list[int] = []
    highest_cited = 0
    max_bib = max(valid_bib_ids) if valid_bib_ids else None
    for sent in body_sents:
        sent_text = sent.text
        if printed_numeric_ids and "ref" in sent_text.lower():
            for match in _LABELLED_REFERENCE_RE.finditer(sent_text):
                before = sent_text[max(0, match.start() - 40) : match.start()]
                if _NON_BIB_LABEL_RE.search(before):
                    continue
                # The full word can also name a product or a control sample.
                if not match[1].endswith(".") and not _REFERENCE_WORD_CONTEXT_RE.search(before):
                    continue
                numbers = _expand_numeric_range(re.sub(r"\s+and\s+", ",", match[2], flags=re.I))
                if not numbers or not printed_numeric_ids.issuperset(numbers):
                    continue
                candidates.append(
                    CitationCandidate(
                        text_id=sent.text_id,
                        start=match.start(2),
                        end=match.end(2),
                        raw=match[2],
                        style="numeric",
                        bib_ids=tuple(numbers),
                        evidence=("reference_label",),
                        confidence=1.0,
                        accepted=True,
                        rejection_reasons=(),
                    )
                )
        has_bracket = "[" in sent_text
        handled_bracket_spans: set[tuple[int, int]] = set()
        if has_bracket:
            styles = styles_by_id.get(sent.text_id)
            list_labels = _list_label_starts(sent_text)
            value_ranges = _value_range_starts(sent_text)
            for match in NUMERIC_CITE_RE.finditer(sent_text):
                handled_bracket_spans.add((match.start(), match.end()))
                nums = _expand_numeric_range(match.group(1))
                reasons = _bracket_reasons(sent_text, match, nums, valid_bib_ids, max_bib)
                if match.start() in value_ranges:
                    reasons.append("value_ranges")
                if match.start() in list_labels:
                    reasons.append("list_enumeration")
                # Raised digits beside digits on the line are exponents, but not
                # in a raised bracket: the print of its last digits was misread.
                if (
                    styles
                    and not styles[match.start()] & SUP
                    and len(
                        {styles[i] & SUP for i in range(*match.span(1)) if sent_text[i].isdigit()}
                    )
                    > 1
                ):
                    reasons.append("math_superscript")
                bib_ids = tuple(num for num in nums if num in valid_bib_ids)
                if not bib_ids and "unknown_bib_id" not in reasons:
                    reasons.append("unknown_bib_id")
                oob_printed = tuple(num for num in nums if max_bib is not None and num > max_bib)
                evidence: tuple[str, ...] = ("bracket_marker",)
                if not reasons and oob_printed:
                    evidence = (
                        "bracket_marker",
                        "partial_out_of_bounds",
                        f"unresolved_printed_targets:{','.join(map(str, oob_printed))}",
                    )
                if (
                    reasons == ["numeric_interval_guard"]
                    and len(nums) >= 2
                    and not _INTERVAL_CONTEXT_BEFORE_RE.search(
                        sent_text[max(0, match.start() - 32) : match.start()]
                    )
                ) or (reasons == ["list_enumeration"] and len(list_labels) > highest_cited):
                    held.append(len(candidates))
                elif not reasons:
                    highest_cited = max(highest_cited, *bib_ids)
                candidates.append(
                    CitationCandidate(
                        text_id=sent.text_id,
                        start=match.start(),
                        end=match.end(),
                        raw=match.group(0),
                        style="numeric",
                        bib_ids=bib_ids,
                        evidence=evidence,
                        confidence=1.0 if not reasons else 0.0,
                        accepted=not reasons,
                        rejection_reasons=tuple(reasons),
                    )
                )

        for match in _STRIP_CITE_SUP_RE.finditer(sent_text):
            group_text = match.group(1) or match.group(2) or ""
            nums = _expand_numeric_range(group_text)
            reasons = []
            if _is_citation_superscript(match):
                reasons.append("math_superscript")
            bib_ids = tuple(num for num in nums if num in valid_bib_ids)
            # Same policy as a bracket marker: a number outside the printed
            # range rejects the marker, while a gap inside it (a reference the
            # parser dropped) keeps the numbers that resolve.
            if not bib_ids or min(nums) < 1 or (max_bib is not None and max(nums) > max_bib):
                reasons.append("unknown_bib_id")
            candidates.append(
                CitationCandidate(
                    text_id=sent.text_id,
                    start=match.start(),
                    end=match.end(),
                    raw=match.group(0),
                    style="numeric",
                    bib_ids=bib_ids,
                    evidence=("superscript_marker",),
                    confidence=1.0 if not reasons else 0.0,
                    accepted=not reasons,
                    rejection_reasons=tuple(dict.fromkeys(reasons)),
                )
            )

        if any(ch in _UNICODE_SUP_DIGITS for ch in sent_text):
            for match in _UNICODE_SUP_CITE_RE.finditer(sent_text):
                raw_sup = match.group(1)
                normalized = raw_sup.translate(_UNICODE_SUP_TRANS)
                if _is_unicode_math_superscript(sent_text, match.start(), match.end(), normalized):
                    continue
                nums = _expand_numeric_range(normalized)
                if not nums or min(nums) < 1:
                    continue
                bib_ids = tuple(num for num in nums if num in valid_bib_ids)
                oob_printed = tuple(num for num in nums if max_bib is not None and num > max_bib)
                reasons = []
                evidence = ("unicode_superscript_marker",)
                if oob_printed:
                    if _is_partial_oob_citation_range(
                        normalized, nums, valid_bib_ids, max_bib=max_bib
                    ):
                        evidence = (
                            "unicode_superscript_marker",
                            "partial_out_of_bounds",
                            f"unresolved_printed_targets:{','.join(map(str, oob_printed))}",
                        )
                    else:
                        reasons.append("unknown_bib_id")
                if not bib_ids and "unknown_bib_id" not in reasons:
                    reasons.append("unknown_bib_id")
                candidates.append(
                    CitationCandidate(
                        text_id=sent.text_id,
                        start=match.start(),
                        end=match.end(),
                        raw=raw_sup,
                        style="numeric",
                        bib_ids=bib_ids,
                        evidence=evidence,
                        confidence=1.0 if not reasons else 0.0,
                        accepted=not reasons,
                        rejection_reasons=tuple(dict.fromkeys(reasons)),
                    )
                )

        # Retain locally rejected bracket-shaped negatives in the receipt.
        # They are deliberately excluded from LLM fallback, but silently
        # dropping them would make candidate-resolution diagnostics dishonest.
        if has_bracket:
            for match in _bracket_spans(sent_text):
                if (match.start(), match.end()) in handled_bracket_spans:
                    continue
                locator_parsed = _parse_bracket_with_locator(match.group(1))
                if locator_parsed is not None:
                    handled_bracket_spans.add((match.start(), match.end()))
                    nums, nums_text = locator_parsed
                    reasons = []
                    if not _is_likely_citation_bracket(
                        nums_text, nums, valid_bib_ids, max_bib=max_bib
                    ) and not _is_partial_oob_citation_range(
                        nums_text, nums, valid_bib_ids, max_bib=max_bib
                    ):
                        reasons.append(
                            "unknown_bib_id"
                            if any(num not in valid_bib_ids for num in nums)
                            else "numeric_interval_guard"
                        )
                    if _BRACKET_ENTITY_BEFORE_RE.search(
                        sent_text[max(0, match.start() - 8) : match.start()]
                    ) or _BRACKET_ENTITY_AFTER_RE.match(sent_text[match.end() : match.end() + 2]):
                        reasons.append("entity_label_context")
                    if _is_statistic_group(
                        sent_text, match.start(), match.end(), require_both=True
                    ):
                        reasons.append("statistic_context")
                    bib_ids = tuple(num for num in nums if num in valid_bib_ids)
                    if not bib_ids and "unknown_bib_id" not in reasons:
                        reasons.append("unknown_bib_id")
                    if not reasons:
                        highest_cited = max(highest_cited, *bib_ids)
                    candidates.append(
                        CitationCandidate(
                            text_id=sent.text_id,
                            start=match.start(),
                            end=match.end(),
                            raw=match.group(0),
                            style="numeric",
                            bib_ids=bib_ids,
                            evidence=("bracket_marker", "bracket_locator"),
                            confidence=1.0 if not reasons else 0.0,
                            accepted=not reasons,
                            rejection_reasons=tuple(dict.fromkeys(reasons)),
                        )
                    )
                    continue
                if not _looks_like_non_citation_bracket(match.group(1)):
                    continue
                candidates.append(
                    CitationCandidate(
                        text_id=sent.text_id,
                        start=match.start(),
                        end=match.end(),
                        raw=match.group(0),
                        style="numeric",
                        bib_ids=(),
                        evidence=("bracket_marker", "non_citation_shape"),
                        confidence=0.0,
                        accepted=False,
                        rejection_reasons=("non_citation_bracket",),
                    )
                )
    if printed_numeric_ids:
        candidates.extend(_interrupted_brackets(body_sents, valid_bib_ids, max_bib))
    bracket_sentences = {
        candidate.text_id
        for candidate in candidates
        if candidate.accepted and "bracket_marker" in candidate.evidence
    }
    if len(bracket_sentences) >= _MIN_FALLBACK_STYLE_HITS:
        for index in held:
            candidates[index] = replace(
                candidates[index],
                evidence=(*candidates[index].evidence, "bracket_citation_style"),
                confidence=1.0,
                accepted=True,
                rejection_reasons=(),
            )
    return candidates


# A marker expanding to more numbers than this is taken for a bracketed scale
# or span ("[1-50]"), not a citation list, when sizing the bibliography.
_MAX_NUMBERS_PER_CITED_MARKER = 20


def cited_reference_numbers(receipt: CitationLinkingReceipt | None) -> set[int]:
    """Printed reference numbers cited by the body's bracket and superscript markers.

    Counts accepted markers and markers rejected only as ``unknown_bib_id`` —
    a number that no parsed reference carries, which is how a reference
    dropped from the parsed list shows up in the body. Candidate ``bib_ids``
    hold only the parsed ones (already remapped to internal IDs), so the
    printed numbers are re-read from the marker text. The noisier
    parenthetical and flattened-superscript fallback tiers are left out.
    """
    numbers: set[int] = set()
    if receipt is None:
        return numbers
    for candidate in receipt.candidates:
        if candidate.style != "numeric" or not set(candidate.rejection_reasons) <= {
            "unknown_bib_id"
        }:
            continue
        if "bracket_marker" in candidate.evidence:
            if "bracket_locator" in candidate.evidence:
                parsed = _parse_bracket_with_locator(candidate.raw.strip("[]"))
                group_text = parsed[1] if parsed else None
            else:
                match = NUMERIC_CITE_RE.fullmatch(candidate.raw)
                group_text = match.group(1) if match else None
        elif "superscript_marker" in candidate.evidence:
            match = _STRIP_CITE_SUP_RE.fullmatch(candidate.raw)
            group_text = (match.group(1) or match.group(2)) if match else None
        elif "unicode_superscript_marker" in candidate.evidence:
            match = _UNICODE_SUP_CITE_RE.fullmatch(candidate.raw)
            group_text = match.group(1).translate(_UNICODE_SUP_TRANS) if match else None
        else:
            continue
        nums = _expand_numeric_range(group_text) if group_text else []
        # A bracket containing 0 is never a citation (``[0, 1]``, the unit
        # interval), mirroring ``_is_likely_citation_bracket``.
        if nums and min(nums) >= 1 and len(nums) <= _MAX_NUMBERS_PER_CITED_MARKER:
            numbers.update(nums)
    return numbers


def _fallback_style_reasons(
    local_candidates: list[CitationCandidate],
    printed_numeric_ids: set[int],
) -> tuple[tuple[str, ...], float]:
    eligible_sentences = {
        candidate.text_id for candidate in local_candidates if not candidate.rejection_reasons
    }
    # Keep headroom above the minimum acceptance floor so independently
    # recurring fallback styles can still be compared by evidence strength.
    # A detector with exactly three eligible sentences clears the gate but
    # does not receive the same score as one recurring throughout the paper.
    recurrence_score = min(len(eligible_sentences) / (2 * _MIN_FALLBACK_STYLE_HITS), 1.0)
    printed_floor = 3
    printed_score = min(len(printed_numeric_ids) / printed_floor, 1.0)
    reasons: list[str] = []
    if len(eligible_sentences) < _MIN_FALLBACK_STYLE_HITS:
        reasons.append("insufficient_recurring_marker_evidence")
    if len(printed_numeric_ids) < printed_floor:
        reasons.append("no_printed_numeric_bibliography_evidence")
    return tuple(reasons), recurrence_score * printed_score


# A label ending in digits right before the parentheses: the text before them
# matches ``(?:[A-Za-z]{2,}[)\]]?\d+|[A-Z][A-Z0-9-]{2,}\s+\d+)\s*$``. Searched
# there, that pattern was tried from every position of the sentence prefix,
# once per candidate (quadratic in a long run of letters); this mirror image
# is matched at the candidate in the reversed sentence, so it reads only the
# label. Two letters stand for ``{2,}``: only whether it matches is used.
_ADJACENT_NUMERIC_LABEL_REVERSED_RE = re.compile(
    r"\s*(?:\d+[)\]]?[A-Za-z]{2}|\d+\s+[A-Z0-9-]{2,}[A-Z])"
)


# "never (1), former (2), or current smoker (3)"
_MAX_CODED_WORDS = 3


def _is_small_contiguous_sequence(sentence_matches: list[re.Match]) -> bool:
    """Return whether a sentence's parentheses number a short list: (1) ... (2) ..."""
    sentence_numbers = [_expand_numeric_range(candidate.group(1)) for candidate in sentence_matches]
    flat_sequence = [numbers[0] for numbers in sentence_numbers if len(numbers) == 1]
    return (
        len(flat_sequence) >= 2
        and len(flat_sequence) == len(sentence_matches)
        and flat_sequence == list(range(flat_sequence[0], flat_sequence[0] + len(flat_sequence)))
        and flat_sequence[0] <= 3
        # "grew until 2019 (3), and most now meet the criteria (4)." cites; the numbers
        # of "yes (1), no (2)" are codes.
        and (
            any(
                re.match(r"\s*[^\s.,;:)]", m.string[m.end() : m.end() + 9])
                for m in sentence_matches
            )
            or all(
                len(re.findall(r"\w+", first.string[first.end() : second.start()]))
                <= _MAX_CODED_WORDS
                for first, second in pairwise(sentence_matches)
            )
        )
    )


# "(50; Appendix 2)" and "(PHQ-9; 58)": a citation that shares its bracket with words.
_BRACKET_RE = re.compile(r"\(([^()]{3,800})\)")
_CITED_NUMBERS_RE = re.compile(rf"\s*(\d{{1,3}}(?:\s*[,{_CITED_DASHES}]\s*\d{{1,3}})*)\s*")
# Not "(45; male)", "(30; minutes)", "(mg/kg; 10)" or "(SD; 12)".
_POINTER_AFTER_RE = re.compile(
    r"\s*(?:https?:|www\.|see\b|reviewed\b|(?:Appendix|Box|Fig|Figure|Figures|Online|Suppl\w*|Table|Tables)\b)"
)
_SHORT_FORM_OR_LINK_RE = re.compile(r"[A-Z][\w\-]*[A-Z]|https?:|www\.")
_LINK_OPENINGS = frozenset({"http:", "https:", "www."})
_STATISTIC_WORD_RE = re.compile(r"\s*(?:SD|SEM?|IQR|CI|df|OR|RR|HR|[NnPp])\b")
_FREE_NUMBER_AT_END_RE = re.compile(r"(?:^|[^\w\-\u2010\u2011])[\d.,]*\d%?\s*$")


def _stands_for(short_form: str, words: str) -> bool:
    """Whether *words* spell *short_form* out: "the Patient Health Questionnaire-9 (PHQ-9; 58)".

    Its first letter opens one of the words, and another one a later word. Not so
    in "above the usual cut-off (BMI; 25)".
    """
    letters = re.sub(r"[\W\d_]", "", short_form).casefold()
    openings = "".join(re.findall(r"\b[^\W\d_]", words)).casefold()
    _, found, behind = openings.partition(letters[0])
    return bool(found) and any(letter in behind for letter in letters[1:])


def _citations_beside_words(text: str) -> Iterator[re.Match]:
    """The numbers of "(50; Appendix 2)" and "(PHQ-9; 58)", for a paper that cites as "(50)"."""
    for bracket in _BRACKET_RE.finditer(text):
        start, end = bracket.span(1)
        first, last = text.find(";", start, end), text.rfind(";", start, end)
        if first < 0:
            continue
        ahead = _CITED_NUMBERS_RE.fullmatch(text, start, first)
        if ahead:
            if _POINTER_AFTER_RE.match(text, first + 1, end):
                yield ahead
            continue
        behind = _CITED_NUMBERS_RE.fullmatch(text, last + 1, end)
        words = text[start:last]
        named = _SHORT_FORM_OR_LINK_RE.search(words)
        if (
            behind
            and named
            and (
                named.group() in _LINK_OPENINGS
                or _stands_for(named.group(), text[max(0, start - 120) : start + named.start()])
            )
            and not _STATISTIC_WORD_RE.match(words, words.rfind(";") + 1)
            and not _FREE_NUMBER_AT_END_RE.search(words)
        ):
            yield behind


# "were: (1) stroke (2019) (9); (2) age ≥ 18": an item starts behind a colon or a semicolon.
_ITEM_BEFORE_RE = re.compile(r"[:;]\s*(?:(?:and|or)\s+)?$")
_ITEM_AFTER_RE = re.compile(r"\s+(?!(?:and|or|to)\b)[^\W\d_]")


def _opens_an_item(text: str, match: re.Match) -> bool:
    """Whether "(2)" numbers an item of a list that other parentheses interrupt."""
    before = text[max(0, match.start() - 8) : match.start()]
    return bool(_ITEM_BEFORE_RE.search(before) and _ITEM_AFTER_RE.match(text, match.end()))


def _parenthetical_local_reasons(
    text: str,
    match: re.Match,
    reversed_text: str,
    numbers_an_item: bool,
) -> tuple[str, ...]:
    """Reject locally evidenced list, count, label, equation and statistic parentheses.

    Bare ``(N)`` syntax is shared by citations, procedure numbering, sample
    counts, and entity/version labels. These guards use only the candidate's
    sentence; no stronger detector is allowed to veto a genuine independent
    parenthetical citation style elsewhere in the document.
    """

    start, end = match.span()
    # The guards read the sentence in place: copying the text before and after
    # every candidate is quadratic in a sentence of many. ``before_end`` is
    # where the text before the candidate ends without trailing whitespace.
    before_end = start
    while before_end and text[before_end - 1].isspace():
        before_end -= 1
    window = text[max(0, start - 160) : start]
    label_from = max(0, before_end - _LABEL_WORD_MAX_LEN)
    reasons: list[str] = []

    if (
        not before_end
        or (
            _PROCEDURAL_LABEL_BEFORE_RE.search(text, label_from, start)
            and (
                int(re.split(r"\D", match.group(1))[0]) <= _MAX_PROCEDURAL_LABEL
                or _NUMBERED_FAR_BEFORE_RE.search(text, label_from, start)
            )
        )
        or numbers_an_item
    ):
        reasons.append("list_enumeration")

    if (
        _AGGREGATE_COUNT_CUE_RE.search(window)
        and _AGGREGATE_COUNT_NOUN_RE.search(window)
        and (
            _COUNT_COPULA_AFTER_RE.match(text, end)
            or _COUNT_CONTAINER_BEFORE_RE.search(text, label_from, start)
        )
    ):
        reasons.append("parenthetical_count")

    # ``GLASS63 (207)`` and ``IPCAT 213 (111)`` are entity/version labels,
    # not a second citation grammar. The immediately preceding digit is
    # candidate-local evidence and does not suppress parenthetical citations
    # elsewhere in a mixed-style document.
    if _ADJACENT_NUMERIC_LABEL_REVERSED_RE.match(reversed_text, len(text) - start):
        reasons.append("adjacent_numeric_label")

    if _EQUATION_LABEL_BEFORE_RE.search(window):
        reasons.append("equation_tag")
    if _is_measurement_interval(text, match):
        reasons.append("measurement_interval")
        if _INTERVAL_UNIT_RE.match(text, end):
            reasons.append("unit_after")
    if _COUNT_BEFORE_RE.search(window) or _COUNT_AFTER_RE.match(text, end):
        reasons.append("parenthetical_count")
    if "ranging from (" in window.lower() and window.rstrip().endswith(" to"):
        reasons.append("parenthetical_count")
    if _is_scale_endpoint_parenthetical(text, start, end):
        reasons.append("parenthetical_count")
    if _ICC_CONTEXT_BEFORE_RE.search(window) and _ICC_KIND_RE.fullmatch(match.group(1)):
        reasons.append("statistic_context")
    if (
        re.fullmatch(r"\d{1,3}", match.group(1))
        and "%" in window[-16:]
        and re.search(r"\d%\s*$", window)
        and len(_PCT_PAREN_PAIR_RE.findall(text[max(0, start - 160) : min(len(text), end + 160)]))
        >= 2
    ):
        reasons.append("parenthetical_count")
    # The positions in a compound's name: "β-(1,3)-glucan".
    if re.search(r"[^\W\d_][-‐‑]$", window) or re.match(r"[-‐‑][^\W\d_]", text[end : end + 2]):
        reasons.append("entity_label_context")
    if match.group(1).startswith("0"):
        reasons.append("leading_zero")
    if (start and text[start - 1] == "/") or text.startswith("/", end):
        reasons.append("math_or_measurement_context")
    if _is_statistic_group(text, start, end):
        reasons.append("statistic_context")

    return tuple(reasons)


# In running text the number of an equation follows a word such as these
# ("Plugging (3) into (1)", "we minimise (4)") or a formula. "Was obtained (4)" is none.
_EQUATION_NUMBER_BEFORE_RE = re.compile(
    r"(?:\b(?:in|into|from|by|of|using|with|via|to|on|and|or|between|than|that|see|get|have"
    r"|(?:(?:min|max|opt)imi[sz]|solv|giv|deriv|prov|evaluat|comput|integrat|substitut|combin|rewrit)"
    r"(?:es?|ing)|(?:obtain|yield|insert|recover|consider)(?:s|ing)?|(?:satisf|impl|simplif|appl)"
    r"(?:y|ies|ying))|=[^=.]{0,60})\s*$",
    re.IGNORECASE,
)
# The equation of another work ("the CKD-EPI equation (26)") or a formula for infants
# ("an amino acid formula (26)"). Not "into equation (5)", "Solving equation (7)".
_NAMED_EQUATION_BEFORE_RE = re.compile(
    r"(?:(?:[\w\-][A-Z][\w\-]*|\w\s+[A-Z][\w\-]+)(?:['\u2019]s)?\s+(?:equations?|formulas?|formulae)"
    r"|\b(?!(?:above|and|by|following|from|in|into|of|or|see|that|the|these|this|to|using|via|with)\b)"
    r"[a-z][\w\-]*\s+(?:formulas?|formulae))\s*$"
)
_ET_AL_BEFORE_RE = re.compile(r"\bet\s+al\.?\s*$", re.IGNORECASE)
_CLAUSE_ENDS_RE = re.compile(r"\s*(?:[.,;:)]|$)")


def _cites_a_shared_number(text: str, match: re.Match) -> bool:
    """Whether "(3)" cites reference 3 in a paper that also numbers an equation 3.

    Only for a paper that is known to cite in this form. A group such as "(3, 7)"
    or "(3–5)" names no equation. A single number has to end its clause or to
    follow "et al.", as a citation does.
    """
    start, end = match.span()
    before = text[max(0, start - 80) : start]
    if not match.group(1).isdigit():
        return not before.rstrip().endswith("=")
    return bool(_ET_AL_BEFORE_RE.search(before)) or (
        _CLAUSE_ENDS_RE.match(text, end) is not None
        and _EQUATION_NUMBER_BEFORE_RE.search(before) is None
    )


def _cites_an_equation(text: str, match: re.Match, equation_count: int) -> bool:
    """Whether "equation (26)" cites reference 26, in a paper that is known to cite in this form.

    The number must be higher than the paper has equations, and end its clause.
    """
    start, end = match.span()
    return (
        match.group(1).isdigit()
        and int(match.group(1)) > equation_count
        and _NAMED_EQUATION_BEFORE_RE.search(text, max(0, start - 60), start) is not None
        and _CLAUSE_ENDS_RE.match(text, end) is not None
    )


def _stands_alone(sent: PaperSentence, match: re.Match, before: PaperSentence | None) -> bool:
    """Whether the row is nothing but the marker of the sentence in front of it ("(30).").

    A page break can part the two paragraphs. The number of an equation has no
    full stop behind it.
    """
    return (
        before is not None
        and before.section_id == sent.section_id
        and (before.paragraph_id == sent.paragraph_id or sent.text.rstrip().endswith("."))
        and not before.is_display_formula
        and before.text.rstrip()[-1:].isalpha()
        and not re.search(r"\w", sent.text[: match.start()] + sent.text[match.end() :])
    )


# What a look at one sentence can object to a number in parentheses.
_LOCAL_DOUBTS = frozenset(
    {
        "adjacent_numeric_label",
        "equation_tag",
        "list_enumeration",
        "measurement_interval",
        "parenthetical_count",
        "scale_steps",
        "statistic_context",
    }
)


def _next_in_the_numbering(
    candidates: list[CitationCandidate], references: Collection[int], equations: Collection[int]
) -> set[int]:
    """The refused markers that cite exactly what the paper would otherwise skip.

    References are numbered in the order of their first citation. Where the
    accepted markers go from 24 to 29, "(25)", "(26)", "(27)" and "(28)" between
    them are citations, also in "76.6% (25) and 86% (26) to 40% (27) and 59.7% (28)".
    Not so the numbers of the paper's *equations*: "the bound (5) holds".
    """
    found: set[int] = set()
    highest = 0
    waiting: list[int] = []

    def close(until: int) -> None:
        reached, closing = highest, []
        for index in waiting:
            new = [number for number in candidates[index].bib_ids if number > reached]
            if new and new == list(range(reached + 1, new[-1] + 1)) and new[-1] < until:
                closing.append(index)
                reached = new[-1]
        if highest and reached == until - 1:
            found.update(closing)

    for index, candidate in enumerate(candidates):
        if candidate.rejection_reasons:
            if _LOCAL_DOUBTS.issuperset(candidate.rejection_reasons) and not (
                set(equations) & set(candidate.bib_ids)
            ):
                waiting.append(index)
        elif candidate.bib_ids and max(candidate.bib_ids) > highest:
            close(min(number for number in candidate.bib_ids if number > highest))
            highest, waiting = max(candidate.bib_ids), []
    close(max(references, default=0) + 1)
    return found


def _parenthetical_candidates(
    body_sents,
    valid_bib_ids: set[int],
    equation_tags: frozenset[int],
    printed_numeric_ids: set[int],
    references_by_number: dict[int, PaperReference] | None = None,
) -> tuple[list[CitationCandidate], float]:
    has_out_of_range_pct_counts = any(
        int(m.group(1)) not in valid_bib_ids
        for sent in body_sents
        if "%" in sent.text
        for m in _PCT_PAREN_PAIR_RE.finditer(sent.text)
    )
    candidates: list[CitationCandidate] = []
    # Refused for a single reason that does not hold in a paper known to cite this way.
    likely: set[int] = set()
    equation_count = sum(bool(sent.is_display_formula) for sent in body_sents)
    first_cited = False
    for sent, previous in zip(body_sents, [None, *body_sents], strict=False):
        for match in _citations_beside_words(sent.text):
            nums = _expand_numeric_range(match.group(1))
            known = bool(nums) and all(num in valid_bib_ids for num in nums)
            if known:
                likely.add(len(candidates))
            candidates.append(
                CitationCandidate(
                    text_id=sent.text_id,
                    start=match.start(1),
                    end=match.end(1),
                    raw=match.group(1),
                    style="paren-numeric",
                    bib_ids=tuple(num for num in nums if num in valid_bib_ids),
                    evidence=("parenthetical_marker",),
                    confidence=0.75,
                    accepted=False,
                    rejection_reasons=("words_in_brackets",)
                    if known
                    else ("words_in_brackets", "unknown_bib_id"),
                )
            )
        sentence_matches = list(PAREN_NUMERIC_CITE_RE.finditer(sent.text))
        if not sentence_matches:
            continue
        # Once per sentence: both are linear in it.
        numbers_items = _is_small_contiguous_sequence(sentence_matches)
        reversed_text = sent.text[::-1]
        for match in sentence_matches:
            nums = _expand_numeric_range(match.group(1))
            reasons = list(
                _parenthetical_local_reasons(
                    sent.text,
                    match,
                    reversed_text,
                    numbers_items or _opens_an_item(sent.text, match),
                )
            )
            if _is_spelled_cardinal_repeat(sent.text, match.start(), nums):
                reasons.append("parenthetical_count")
            if (
                has_out_of_range_pct_counts
                and len(nums) == 1
                and re.fullmatch(r"\d{1,3}", match.group(1))
                and re.search(r"\d%\s*$", sent.text[max(0, match.start() - 16) : match.start()])
            ):
                reasons.append("parenthetical_count")
            if not nums:
                reasons.append("empty_numeric_marker")
            if any(num >= 1900 for num in nums):
                reasons.append("year")
            if _has_numeric_context(sent.text, match.start(), match.end()):
                reasons.append("math_or_measurement_context")
            if any(num not in valid_bib_ids for num in nums):
                reasons.append("unknown_bib_id")
            if first_cited and _numbers_a_scale(sent.text, match):
                reasons.append("scale_steps")
            first_cited = first_cited or (not reasons and 1 in nums)
            shared = any(num in equation_tags for num in nums)
            if not sent.is_display_formula and (
                (shared and not reasons and _cites_a_shared_number(sent.text, match))
                or (
                    not shared
                    and reasons == ["equation_tag"]
                    and _cites_an_equation(sent.text, match, equation_count)
                )
                or (
                    not shared
                    and reasons == ["list_enumeration"]
                    and _stands_alone(sent, match, previous)
                )
                # "CRISPR-Cas9 (47)": in such a paper the number is no part of the label.
                or (not shared and reasons == ["adjacent_numeric_label"])
            ):
                likely.add(len(candidates))
            if shared:
                reasons.append("equation_tag")
            candidates.append(
                CitationCandidate(
                    text_id=sent.text_id,
                    start=match.start(),
                    end=match.end(),
                    raw=match.group(0),
                    style="paren-numeric",
                    bib_ids=tuple(num for num in nums if num in valid_bib_ids),
                    evidence=("parenthetical_marker",),
                    confidence=0.75,
                    accepted=False,
                    rejection_reasons=tuple(dict.fromkeys(reasons)),
                )
            )
    style_reasons, score = _fallback_style_reasons(
        candidates,
        printed_numeric_ids,
    )
    if not style_reasons:
        # Repetition of a single chemical label such as "Ang (1–7)"
        # doesn't by itself establish the use of parenthetical citations.
        eligible = [c for c in candidates if not c.rejection_reasons]
        if len(eligible[0].bib_ids) > 1 and len({c.bib_ids for c in eligible}) == 1:
            texts = {sent.text_id: sent.text for sent in body_sents}
            carriers = [
                _SHORT_NAME_RE.search(texts[c.text_id][max(0, c.start - 32) : c.start])
                for c in eligible
            ]
            names = {m[1] for m in carriers if m}
            if all(carriers) and len(names) == 1:
                # "Smith (1–3)" is also repeated if several studies by
                # Smith are discussed together. Check the actual targets.
                from bibr.structure.citation_matcher import _family_keys_for, extract_families

                name = names.pop().casefold()
                if not any(
                    name in _family_keys_for(family)
                    for n in eligible[0].bib_ids
                    if references_by_number and (reference := references_by_number.get(n))
                    for family in extract_families(reference.authors, rules=True)
                ):
                    style_reasons = ("repeated_entity_range",)
                    score = 0.0
    style_evidence = (
        f"recurring_sentences:{len({c.text_id for c in candidates if not c.rejection_reasons})}",
        f"printed_reference_prefixes:{len(printed_numeric_ids)}",
    )
    if not style_reasons:
        candidates = [
            replace(c, rejection_reasons=(), evidence=(*c.evidence, "proven_style"))
            if index in likely
            else c
            for index, c in enumerate(candidates)
        ]
        next_cited = _next_in_the_numbering(candidates, valid_bib_ids, equation_tags)
        candidates = [
            replace(c, rejection_reasons=(), evidence=(*c.evidence, "next_in_the_numbering"))
            if index in next_cited
            else c
            for index, c in enumerate(candidates)
        ]
    resolved = [
        replace(
            candidate,
            accepted=not candidate.rejection_reasons and not style_reasons,
            confidence=score if not candidate.rejection_reasons else 0.0,
            rejection_reasons=(
                candidate.rejection_reasons if candidate.rejection_reasons else style_reasons
            ),
            evidence=candidate.evidence + style_evidence,
        )
        for candidate in candidates
    ]
    return resolved, score


_SPACE_SEP_SUP_TAIL_RE = re.compile(
    rf"((?:\s+\d{{1,3}}(?:[{_FLATTENED_DASHES}]\d{{1,3}})?)+)(?=\s*$|[,;:)\]]|\.(?!\d)|(\s+[a-z]))"
)


# "groups¹² 20 30 animals each", "surgery⁷ 8 24 48 and 72 hours"
_COUNTED_AFTER_RE = re.compile(
    r"\s+(?:(?:and|or|to|vs\.?|versus)\s+\d|(?:seconds?|minutes?|min|hours?|hrs?|days?|weeks?|months?|years?"
    r"|participants?|patients?|individuals?|subjects?|samples?|cases?|children|adults?|animals?|mice"
    r"|rats?|women|men|girls?|boys?|controls?|eyes?|items?|points?|times?|studies|trials?|per\s?cent"
    r"|percent|cells?|folds?|[hdgl]|[µμumnp]?s|[µμumnpk]g|[µμucmnk]?m|[µμumnpk]l|[µμumnp]?mol|i?u|k?da"
    r"|k?bp?|k?hz|[mk]?v|[mk]?pa|mmhg|k?cal|k?j|rpm|ppm|ppb)\b)",
    re.IGNORECASE,
)


def _rising_tail(
    text: str, end: int, last: int, valid_ids: set[int], *, within_clause: bool = False
) -> tuple[int, list[int]]:
    """Read on in a list of citations set with spaces ("3 5–7 12") that got as far as ``last``.

    The numbers must be references, rise, and run up to the end of the clause.
    ``within_clause`` lets the sentence go on behind two or more numbers that do
    not count anything. Returns where the list ends and the numbers added:
    ``(end, [])`` for none.
    """
    tail = _SPACE_SEP_SUP_TAIL_RE.match(text, end)
    if not tail:
        return end, []
    tokens = tail.group(1).split()
    if tail.group(2) and (
        not within_clause or len(tokens) < 2 or _COUNTED_AFTER_RE.match(text, tail.end(1))
    ):
        return end, []
    numbers: list[int] = []
    for token in tokens:
        expanded = _expand_numeric_range(token)
        if not expanded or expanded[0] <= last or not valid_ids.issuperset(expanded):
            return end, []
        numbers.extend(expanded)
        last = expanded[-1]
    return tail.end(1), numbers


def _extend_space_separated_superscript(
    text: str, word: str, digits: str, end: int, nums: list[int], valid_bib_ids: set[int]
) -> tuple[str, int, list[int]]:
    """Extend a punctuation-attached flattened superscript across BMJ-style space-separated
    citation numbers (e.g. ``WHO.1 2`` or ``outcomes.3 5-7``) at sentence/clause end."""
    if not word or word[-1] not in ".,;:" or not nums:
        return digits, end, nums
    new_end, more = _rising_tail(text, end, nums[-1], valid_bib_ids)
    return text[end - len(digits) : new_end], new_end, nums + more


def _flattened_candidates(
    body_sents,
    valid_bib_ids: set[int],
    printed_numeric_ids: set[int],
    references_by_number: dict[int, PaperReference],
    reference_sources: dict[int, str],
    styles_by_id: dict[int, list[int]],
) -> tuple[list[CitationCandidate], float]:
    acronym_alias_tokens = _body_acronym_alias_tokens(body_sents)
    candidates: list[CitationCandidate] = []
    for sent in body_sents:
        links = None
        matches = list(FLATTENED_SUP_CITE_RE.finditer(sent.text))
        prints = {match.group() for match in matches}
        for match in matches:
            word, digits = match.group(1), match.group(2)
            match_end = match.end(2)
            reasons: list[str] = []
            if (styles := styles_by_id.get(sent.text_id)) and styles[match.start(2)] & SUB:
                reasons.append("subscript")
            if not (styles and styles[match.start(2)] & SUP):
                if (
                    match.start(1)
                    and sent.text[match.start(1) - 1] == "."
                    and _NUMBERED_EXTENSION_RE.fullmatch(word + digits)
                ):
                    reasons.append("filename_extension")
                # Digits inside an address are part of the identifier.
                # A raised citation can immediately follow a URL, and a
                # closing bracket or full stop can delimit it in plain text.
                if links is None:
                    links = (
                        find_text_links(sent.text)
                        if "/" in sent.text or "www." in sent.text
                        else []
                    )
                if any(
                    link.start <= match.start(2) < link.end
                    and not (match_end == link.end and word.endswith("."))
                    for link in links
                ):
                    reasons.append("link_identifier")
            if sum(char.isalpha() for char in word) < 2:
                reasons.append("single_letter_carrier")
            if match.start(1) > 0 and sent.text[match.start(1) - 1].isdigit():
                reasons.append("entity_label_context")
            nums = _expand_numeric_range(digits)
            if nums and all(num in valid_bib_ids for num in nums):
                digits, match_end, nums = _extend_space_separated_superscript(
                    sent.text, word, digits, match_end, nums, valid_bib_ids
                )
            if _is_non_citation_digit_run(sent.text, digits, match_end):
                reasons.append("math_or_measurement_context")
            if not nums or any(num not in valid_bib_ids for num in nums):
                reasons.append("unknown_bib_id")
            high_specificity = _flattened_marker_is_high_specificity(word, digits)
            carrier = _flattened_carrier(word)
            punctuation_attached = len(word.rstrip(".,;:")) < len(word)
            requires_grounding = _flattened_carrier_requires_grounding(carrier)
            is_sentence_initial_cite_noun = (
                match.start(1) == 0
                and carrier.istitle()
                and carrier.casefold() in _SENTENCE_INITIAL_CITE_NOUNS
            )
            if (
                high_specificity
                and not punctuation_attached
                and requires_grounding
                and not is_sentence_initial_cite_noun
            ):
                high_specificity = False
            # "IPV1, IPV2 and IPV3" are three names, not one with three citations.
            if word.isupper() and word.isalpha() and {word + "1", word + "2"} <= prints:
                reasons.append("entity_label_context")
            if word in _UNIT_EXPONENT_BASES and digits in ("2", "3"):
                reasons.append("unit_exponent")
            # A wide range glued straight to a name is a poor anchor:
            # e.g. a dataset labelled "Series5–50" would create 46 links
            # each time it was mentioned, proving its own citation style.
            if len(nums) > _MAX_NUMBERS_PER_CITED_MARKER and word == carrier and requires_grounding:
                reasons.append("entity_label_context")
            if carrier.casefold() in _FLATTENED_LOCATOR_CARRIERS:
                reasons.append("locator_abbreviation")
            # "The loadings were.67": a decimal whose space was lost.
            if digits.startswith("0") or (
                word.endswith(".") and carrier.casefold() in _WORDS_THAT_END_NO_SENTENCE
            ):
                reasons.append("decimal_fraction")
            grounding_required = not high_specificity and requires_grounding
            grounded = bool(
                grounding_required
                and any(
                    (target := references_by_number.get(num)) is not None
                    and _reference_supports_flattened_carrier(
                        target,
                        carrier,
                        source_text=reference_sources.get(num),
                        acronym_alias_tokens=acronym_alias_tokens,
                    )
                    for num in nums
                )
            )
            # Model/instrument/entity syntax is candidate-local negative
            # evidence even when the target reference happens to repeat the
            # token. Lexical overlap alone cannot turn ``BERT12 model`` or
            # ``COVID19`` into a superscript citation.
            reasons.extend(
                _flattened_local_context_reasons(
                    sent.text,
                    match.start(1),
                    match_end,
                )
            )
            if (
                not punctuation_attached
                and word == carrier
                and _FLATTENED_VAR_NOUN_AFTER_RE.match(sent.text, match_end)
            ):
                reasons.append("model_or_instrument_context")
            if grounding_required and not grounded:
                reasons.append("reference_carrier_mismatch")
            evidence = [
                "word_attached_digit_run",
                (
                    "high_specificity_marker"
                    if high_specificity
                    else "ambiguous_alphanumeric_carrier"
                ),
            ]
            if grounding_required and nums:
                evidence.append(
                    f"reference_carrier_{'grounded' if grounded else 'ungrounded'}:{nums[0]}"
                )
            candidates.append(
                CitationCandidate(
                    text_id=sent.text_id,
                    start=match.start(2),
                    end=match_end,
                    raw=digits,
                    style="flattened-superscript",
                    bib_ids=tuple(num for num in nums if num in valid_bib_ids),
                    evidence=tuple(evidence),
                    confidence=0.7,
                    accepted=False,
                    rejection_reasons=tuple(dict.fromkeys(reasons)),
                )
            )
    anchors = [
        candidate
        for candidate in candidates
        if not candidate.rejection_reasons and "high_specificity_marker" in candidate.evidence
    ]
    anchor_sentence_count = len({candidate.text_id for candidate in anchors})
    printed_floor = 3
    recurrence_score = min(
        anchor_sentence_count / (2 * _MIN_FLATTENED_ANCHOR_HITS),
        1.0,
    )
    printed_score = min(len(printed_numeric_ids) / printed_floor, 1.0)
    style_reasons: list[str] = []
    if anchor_sentence_count < _MIN_FLATTENED_ANCHOR_HITS:
        style_reasons.append("insufficient_recurring_marker_evidence")
    if len(printed_numeric_ids) < printed_floor:
        style_reasons.append("no_printed_numeric_bibliography_evidence")
    score = recurrence_score * printed_score
    resolved: list[CitationCandidate] = []
    for candidate in candidates:
        is_ambiguous = "high_specificity_marker" not in candidate.evidence
        has_document_proof = (
            not is_ambiguous or anchor_sentence_count >= _MIN_FLATTENED_AMBIGUOUS_PROOF_HITS
        )
        accepted = not candidate.rejection_reasons and not style_reasons and has_document_proof
        rejection_reasons = list(candidate.rejection_reasons)
        if not accepted:
            rejection_reasons.extend(style_reasons)
            if is_ambiguous:
                rejection_reasons.append("ambiguous_alphanumeric_carrier")
        resolved.append(
            replace(
                candidate,
                accepted=accepted,
                confidence=score if accepted else 0.0,
                rejection_reasons=tuple(dict.fromkeys(rejection_reasons)),
                evidence=candidate.evidence
                + (
                    f"recurring_anchor_sentences:{anchor_sentence_count}",
                    f"printed_reference_prefixes:{len(printed_numeric_ids)}",
                ),
            )
        )
    return resolved, score


_RAISED_NUMBER_RE = re.compile(r"[0-9]{1,3}(?!\d)")
_RAISED_TAIL_RE = re.compile(r"(\s*[-‐‑‒–—−,;]\s*|\s+)([0-9]{1,3})(?!\d)")
_QUANTITY_AFTER_RE = re.compile(
    r"\s+(?:participants?|patients?|individuals?|subjects?|samples?|cases?|children|adults?)\b",
    re.I,
)
_DIGIT_RE = re.compile(r"[0-9]")
_CHEMICAL_AFTER_RE = re.compile(
    r"\s+(?:[A-Z][a-z]?(?:\s+(?:NMR|MRI|MRS)\b|[-–])|[A-Z]{1,2}\b|J\w{0,6}\s*=)"
)
_PAREN_OPERATION_RE = re.compile(
    r"\(\s*(?:[^\W\d_]\d?|\d+)(?:\s*[-+−×⋅*/]\s*(?:[^\W\d_]\d?|\d+))+\s*\)$"
)
_DIMENSIONAL_ACRONYM_RE = re.compile(r"\b\d+D[-‐‑– ]?([A-Z]{2,})$")


def _raised_marker_context(text: str, start: int, end: int) -> bool:
    """Keep note labels, powers, units and isotope labels out of raised citations."""
    before = text[max(0, start - 48) : start].rstrip()
    if end < len(text) and (text[end].isalnum() or text[end] in "+−=%*/†‡"):
        return False
    if end + 1 < len(text) and text[end] in "-‐‑" and text[end + 1].isalpha():
        return False
    # PDF extraction can separate a superscript from its symbol, e.g.
    # isotope masses ("¹ H NMR"), spin states or couplings ("³ JHH = ...").
    if start and text[start - 1].isspace() and _CHEMICAL_AFTER_RE.match(text, end):
        return False
    if not before.strip(",;:"):
        # A sentence splitter can leave just the citation in its own row.
        # A number opening a sentence of prose is often an affiliation.
        return not text[end:].strip(" \t.,;:)]")
    if before[-1].isdigit():
        # Digits can be part of the word being cited (e.g. "Psb28"), but
        # a numeric base with a raised number is usually a power of ten.
        return re.search(r"(?:[a-zA-Z]{2,}\d+|\b(?:19|20)\d{2})$", before) is not None
    if before[-1] in ".,;:)]%\"'’”":
        # A citation can follow "(RCT)", "(2018–2022)" or "(P = 0.1)".
        # A raised number after a variable expression is an exponent.
        operation = _PAREN_OPERATION_RE.search(before)
        return not operation or not any(c.isalpha() for c in operation[0])
    base = _superscript_base(before, len(before))
    if len(base) == 1:
        return base == "s" and before.endswith(("'s", "’s"))
    if text[start:end] in ("2", "3") and base:
        if re.match(r"\s*[=≈≤≥]", text[end:]) or (
            before.endswith("/" + base) and base.lower() in _UNIT_EXPONENT_BASES
        ):
            return False
        # A compact initialism can use an exponent for a repeated
        # initial: "International Computing Centre (IC²)".
        if base.isupper() and before.endswith("(" + base) and text[end:].lstrip().startswith(")"):
            initials = "".join(re.findall(r"\b[A-Z]", before[: -len(base)]))
            if initials.endswith(base + base[-1] * (int(text[start:end]) - 1)):
                return False
    return bool(base and base not in _UNIT_EXPONENT_BASES and not _MATH_BASE_LETTER_RE.search(base))


def _numeric_styles(body_sents: list[PaperSentence]) -> dict[int, list[int]]:
    """Align the formatting of each paragraph once, in sentence order."""
    aligners: dict[tuple[int, int], StyleAligner] = {}
    by_id: dict[int, list[int]] = {}
    for sent in body_sents:
        source = sent.styled_source
        if not source or ("<sup>" not in source and "<sub>" not in source):
            continue
        key = (sent.paragraph_id, id(source))
        if key not in aligners:
            aligners[key] = StyleAligner(source)
        if styles := aligners[key].styles_for(sent.text):
            by_id[sent.text_id] = styles
    return by_id


def _raised_after_symbol(
    text: str, start: int, end: int, styles: list[int], reference_sources: dict[int, str]
) -> bool:
    """Additional raised references in a paper whose other markers already prove the style.

    PDF text joins the marker to the last digit of an identifier, version, or
    subscript. A visibly raised pair can follow even a measurement. A single
    digit after a symbol is more likely an exponent, so require two digits or
    an explicit address. Never take a fragment of a marker or a power of ten.
    """
    if not start or not text[start - 1].isalnum():
        return False
    if end < len(text) and not text[end].isspace() and text[end] not in ".,;:!?)]}":
        return False
    raw = text[start:end]
    before = text[max(0, start - 96) : start]
    if raw.startswith("0") or re.match(r"\s*[=≈≤≥+−×/*]", text[end:]):
        return False
    if raw.isdigit() and all(style & SUP for style in styles[start:end]):
        if _GLUED_DOI_RE.search(before) or re.search(r"\b(?:https?://|www\.)\S+$", before, re.I):
            return True
        if len(raw) < 2 or styles[start - 1] & SUB:
            return False
        if before[-1].isdigit():
            return bool(re.search(r"(?:\d\.|[A-Za-z][-‐‑.]?)\d+$", before)) and not re.search(
                r"[xX]10$", before
            )
        # A numbered model, a measurement, or an acronym ending in a
        # single letter, e.g. "EQ-5D", "7 h", or "IES-R".
        if re.search(r"(?:\d\s*(?:\w{1,2}/)?|[A-Z]{2,}[-‐‑])[^\W\d_]{1,3}$", before):
            return True
        # Single-letter software may have that name in its reference.
        base = _superscript_base(before, len(before))
        return (
            len(base) == 1
            and base.isupper()
            and bool(re.search(r"\b" + base + r"\b", reference_sources.get(int(raw), "")))
        )
    if re.search(r"(?:[\[;,]\d{1,3}|(?:\b|[x×])10)$", before):
        return False
    first = _RAISED_NUMBER_RE.match(raw)
    if first and (tail := _RAISED_TAIL_RE.match(raw, first.end())):
        return (
            0 < int(first[0]) < int(tail[2])
            and int(tail[2]) > 3
            and bool(styles[start + tail.start(2)] & SUP)
        )
    return False


def _raised_after_sentence(previous: PaperSentence, sent: PaperSentence, end: int) -> bool:
    """A sentence splitter can leave a citation at the front of the next row."""
    if (
        previous.section_id != sent.section_id
        or previous.paragraph_id != sent.paragraph_id
        or previous.styled_source != sent.styled_source
        or not previous.text.endswith(".")
        or len(re.findall(r"\b[a-z]{3,}\b", previous.text[-180:])) < 3
    ):
        return False
    # Keep affiliations and isotope labels at the start of a row out.
    return (
        end < len(sent.text)
        and sent.text[end].isspace()
        and not _CHEMICAL_AFTER_RE.match(sent.text, end)
        and not re.match(
            r"\s+(?:Department|Division|Institute|University|College|School|Faculty|Centre|Center|Hospital|Laboratory)\b",
            sent.text[end:],
        )
    )


def _with_spaced_lists_read_on(
    candidates: list[CitationCandidate], texts: dict[int, str], valid_ids: set[int]
) -> list[CitationCandidate]:
    """Finish the lists set with spaces whose raised print was only seen at their start.

    A long list such as "17 23 24 29 31 36" can lose its style after the first
    numbers. For a paper that prints its lists this way.
    """
    out: list[CitationCandidate] = []
    for candidate in candidates:
        before = out[-1] if out else None
        if before and before.text_id == candidate.text_id and candidate.start < before.end:
            continue  # the end of the list that was just read
        text = texts[candidate.text_id]
        end, more = _rising_tail(
            text, candidate.end, max(candidate.bib_ids), valid_ids, within_clause=True
        )
        if more:
            candidate = replace(
                candidate,
                end=end,
                raw=text[candidate.start : end],
                bib_ids=(*candidate.bib_ids, *more),
            )
        out.append(candidate)
    return out


def _raised_candidates(
    body_sents: list[PaperSentence],
    valid_ids: set[int],
    styles_by_id: dict[int, list[int]],
    reference_sources: dict[int, str],
    other_style_recurs: bool,
) -> list[CitationCandidate]:
    """Read actual raised digits in a numbered paper, before their style is lost.

    The plain text alone cannot tell an identifier from a citation attached to
    one ("CD412"), or a comma-separated pair from a quantity ("101,102").
    Use the source's styles on the sentence, then keep the original print and
    offsets. Unlike a LaTeX marker, this superscript stays in the text.
    """
    if not styles_by_id or not valid_ids:
        return []
    candidates: list[CitationCandidate] = []
    max_id = max(valid_ids)
    # Keep markers on symbols out of the evidence establishing this
    # document's citation style, even if they recur in many paragraphs.
    secondary: list[CitationCandidate] = []
    dimensional: dict[tuple[str, str], set[int]] = {}
    symbols: dict[tuple[int, int], tuple[str, str]] = {}
    for index, sent in enumerate(body_sents):
        styles = styles_by_id.get(sent.text_id)
        if not styles:
            continue
        text = sent.text
        end = 0
        for digit in _DIGIT_RE.finditer(text):
            start = digit.start()
            if start < end or not styles[start] & SUP or (start and styles[start - 1] & SUP):
                continue
            match = _RAISED_NUMBER_RE.match(text, start)
            if not match:
                continue
            end = match.end()
            tokens = [match.group()]
            while tail := _RAISED_TAIL_RE.match(text, end):
                gap = tail.group(1)
                # The end of a run can lose styling. Require fresh style
                # evidence across whitespace so "study², 15 cases" stops
                # at 2, while a pair of separately raised numbers joins.
                if not styles[tail.start(2)] & SUP and (
                    len(gap.strip()) < len(gap) or _QUANTITY_AFTER_RE.match(text, tail.end())
                ):
                    break
                tokens.extend(("-" if gap.strip() not in ("", ",", ";") else ",", tail.group(2)))
                end = tail.end()
            anchor = _raised_marker_context(text, start, end)
            if not anchor and not (
                _raised_after_symbol(text, start, end, styles, reference_sources)
                or (
                    not start and index and _raised_after_sentence(body_sents[index - 1], sent, end)
                )
            ):
                continue
            previous = start - 1
            while previous >= 0 and text[previous].isspace():
                previous -= 1
            if previous >= 0 and styles[previous] & SUP and text[previous].isalpha():
                continue
            # The end of a raised word ("CreERT2") of which some letters lost their style.
            letter = start - 1
            while letter >= 0 and text[letter].isalpha() and not styles[letter] & SUP:
                letter -= 1
            if letter >= 0 and text[letter].isalpha():
                continue
            # A stacked exponent and index can be flattened in either
            # order ("I² ₈₀₀"). A subscript cannot start a new word.
            following = end
            while following < len(text) and text[following].isspace():
                following += 1
            if following < len(text) and styles[following] & SUB:
                continue
            numbers = _expand_numeric_range("".join(tokens))
            if not numbers or min(numbers) < 1 or max(numbers) > max_id:
                continue
            targets = tuple(n for n in numbers if n in valid_ids)
            if targets:
                # Repeated dimensional notation ("3D-ABC²", "3DABC²")
                # can also appear without its prefix as "ABC²". An
                # ordinary acronym by itself still takes citations.
                if text[start:end] in ("2", "3"):
                    before = text[max(0, start - 32) : start].rstrip()
                    prefix = _DIMENSIONAL_ACRONYM_RE.search(before)
                    base = prefix[1] if prefix else _superscript_base(before, len(before))
                    symbol = base, text[start:end]
                    symbols[sent.text_id, start] = symbol
                    if prefix:
                        dimensional.setdefault(symbol, set()).add(sent.text_id)
                (candidates if anchor else secondary).append(
                    CitationCandidate(
                        text_id=sent.text_id,
                        start=start,
                        end=end,
                        raw=text[start:end],
                        style="numeric",
                        bib_ids=targets,
                        evidence=("styled_superscript",),
                        confidence=1.0,
                        accepted=True,
                        rejection_reasons=(),
                    )
                )
    texts = {sent.text_id: sent.text for sent in body_sents}
    spaced = {c.text_id for c in candidates if len(c.bib_ids) > 1 and re.search(r"\d\s+\d", c.raw)}
    if len(spaced) >= _MIN_FALLBACK_STYLE_HITS:
        candidates = _with_spaced_lists_read_on(candidates, texts, valid_ids)
        secondary = _with_spaced_lists_read_on(secondary, texts, valid_ids)
    if dimensional:
        powers = {key for key, ids in dimensional.items() if len(ids) >= _MIN_FALLBACK_STYLE_HITS}
        candidates = [c for c in candidates if symbols.get((c.text_id, c.start)) not in powers]
    # A byline can carry many superscript affiliations in one sentence.
    # Repeated powers in prose can share the same exponent throughout.
    if len({c.text_id for c in candidates}) < _MIN_FALLBACK_STYLE_HITS:
        return []
    cited = {n for c in candidates for n in c.bib_ids}
    if len(cited) < _MIN_FALLBACK_STYLE_HITS:
        return []
    # Isolated superscripts can be footnotes or powers. In a paper with
    # another established numeric style require repeated grouped markers.
    # Without a group at all, require coverage of most of the bibliography.
    groups = {c.text_id for c in candidates if len(c.bib_ids) > 1}
    if (other_style_recurs and len(groups) < 2) or (
        not groups and 2 * len(cited) <= len(valid_ids)
    ):
        return []
    return candidates + secondary


def _without_lone_powers(
    numeric: list[CitationCandidate],
    other_style_recurs: bool,
    valid_citation_numbers: set[int],
    printed_numeric_ids: set[int],
) -> list[CitationCandidate]:
    """Refuse raised digits of the font ("¹⁻³") in a paper that does not cite with them.

    "age²", "3D-SIM²" and the marks of a list of addresses look like a citation,
    so the paper has to show that habit in other places, as it has to for
    ``_raised_candidates``: in three sentences, for three works, and with groups
    of numbers or with marks for most of a numbered list. A LaTeX marker
    ("$^{12}$") is the same habit, because OCR can write a paper's marks both ways.
    """
    habit = [
        c
        for c in numeric
        if c.accepted
        and not {"unicode_superscript_marker", "superscript_marker"}.isdisjoint(c.evidence)
    ]
    cited = {number for c in habit for number in c.bib_ids}
    groups = {c.text_id for c in habit if len(c.bib_ids) > 1}
    if (
        len({c.text_id for c in habit}) >= _MIN_FALLBACK_STYLE_HITS
        and len(cited) >= _MIN_FALLBACK_STYLE_HITS
        and (
            len(groups) >= 2
            if other_style_recurs
            else groups or (printed_numeric_ids and 2 * len(cited) > len(valid_citation_numbers))
        )
    ):
        return numeric
    return [
        replace(
            c,
            accepted=False,
            confidence=0.0,
            rejection_reasons=(*c.rejection_reasons, "insufficient_recurring_marker_evidence"),
        )
        if c.accepted and "unicode_superscript_marker" in c.evidence
        else c
        for c in numeric
    ]


def _digits_belong_to_names(
    bracketed: list[CitationCandidate],
    flattened: list[CitationCandidate],
    valid_citation_numbers: set[int],
) -> bool:
    """Whether the digits glued to words are no citations, as the paper cites in brackets.

    How often each style occurs decides nothing: a paper can print both. But
    when bracketed numbers cite most of the list, among it the few works that
    the glued digits could mean, the digits belong to names ("ABA2", "aao1,2").
    """
    cited, glued = (
        {number for c in group if c.accepted for number in c.bib_ids}
        for group in (bracketed, flattened)
    )
    return (
        bool(glued)
        and glued <= cited
        and len(cited) > max(len(valid_citation_numbers) / 2, 2 * len(glued))
    )


def _without_numbered_names(
    flattened: list[CitationCandidate], texts: dict[int, str]
) -> list[CitationCandidate]:
    """Refuse a number that belongs to a name ("lme4", "hg38", "the OCI-AML3 cells").

    For a paper whose raised citations are seen: there the print tells a citation
    from the number of a name, which stands on the line. Some citations lose
    their raised print. A list ("differs9,10") and a number behind a stop
    ("cells.19") are such ones.
    """

    def _is_name(c: CitationCandidate) -> bool:
        return c.accepted and c.raw.isdecimal() and texts[c.text_id][c.start - 1].isalpha()

    return [
        replace(
            c,
            accepted=False,
            confidence=0.0,
            rejection_reasons=(*c.rejection_reasons, "numbered_name"),
        )
        if _is_name(c)
        else c
        for c in flattened
    ]


def _dedupe_candidates(candidates: list[CitationCandidate]) -> list[CitationCandidate]:
    """Deduplicate accepted spans while retaining distinct rejected evidence."""

    out: list[CitationCandidate] = []
    accepted_positions: dict[tuple[int, int, int, tuple[int, ...]], int] = {}
    rejected_seen: set[tuple] = set()
    for candidate in candidates:
        if candidate.accepted:
            key = (candidate.text_id, candidate.start, candidate.end, candidate.bib_ids)
            previous = accepted_positions.get(key)
            if previous is None:
                accepted_positions[key] = len(out)
                out.append(candidate)
            elif candidate.confidence > out[previous].confidence:
                out[previous] = candidate
            continue
        rejected_key = (
            candidate.text_id,
            candidate.start,
            candidate.end,
            candidate.style,
            candidate.bib_ids,
            candidate.rejection_reasons,
        )
        if rejected_key not in rejected_seen:
            rejected_seen.add(rejected_key)
            out.append(candidate)
    return out


def _detect_candidates(sentences, sections, references, references_from_notes=False, rules=False):
    """Run every non-LLM citation tier. Synchronous; see the caller's note.

    With *references_from_notes* (the list was read from the paper's notes) a
    number in the text is a note mark, not a reference number, so the numeric
    tiers resolve none; the notes are linked by their footnote xrefs. With
    *rules*, the author-year tier reads names as ``match_with_candidates``
    does with its own *rules*.
    """
    body_sents = _get_body_sentences(sentences, sections)
    valid_bib_ids = {reference.bib_id for reference in references}
    if references_from_notes:
        citation_to_bib: dict[int, int] = {}
        valid_citation_numbers: set[int] = set()
        reference_sources: dict[int, str] = {}
    else:
        rows = _reference_rows(sentences, references)
        native_ids = native_citations.source_bib_ids(references)
        if native_ids:
            # Even an empty mapping is authoritative when all labels are
            # ambiguous. A positional fallback would undo that decision.
            citation_to_bib = native_citations.citation_numbers(
                sentences, native_ids, _reference_number
            )
        else:
            citation_to_bib = _citation_number_to_bib_id(rows) or {i: i for i in valid_bib_ids}
        valid_citation_numbers = set(citation_to_bib)
        reference_sources = (
            _printed_reference_sources(sentences, sections, references, citation_to_bib, rows=rows)
            if valid_citation_numbers
            else {}
        )
    printed_numeric_ids = set(reference_sources)
    references_by_id = {reference.bib_id: reference for reference in references}
    references_by_number = {
        number: references_by_id[bib_id] for number, bib_id in citation_to_bib.items()
    }
    styles_by_id = _numeric_styles(body_sents) if len(printed_numeric_ids) >= 3 else {}

    numeric = _numeric_candidates(
        body_sents, valid_citation_numbers, printed_numeric_ids, styles_by_id
    )
    equation_tags = frozenset(_collect_equation_tags(sentences))
    parenthetical, parenthetical_score = _parenthetical_candidates(
        body_sents,
        valid_citation_numbers,
        equation_tags,
        printed_numeric_ids,
        references_by_number,
    )
    bracket_rows = {c.text_id for c in numeric if c.accepted and "bracket_marker" in c.evidence}
    other_style_recurs = len(bracket_rows) >= _MIN_FALLBACK_STYLE_HITS or any(
        c.accepted for c in parenthetical
    )
    raised = _raised_candidates(
        body_sents,
        valid_citation_numbers,
        styles_by_id,
        reference_sources,
        other_style_recurs,
    )
    numeric = _without_lone_powers(
        numeric,
        other_style_recurs or bool(raised),
        valid_citation_numbers,
        printed_numeric_ids,
    )
    numeric.extend(raised)
    numeric_sentence_count = len({candidate.text_id for candidate in numeric if candidate.accepted})
    numeric_score = min(numeric_sentence_count / _MIN_FALLBACK_STYLE_HITS, 1.0)
    flattened, flattened_score = _flattened_candidates(
        body_sents,
        valid_citation_numbers,
        printed_numeric_ids,
        references_by_number,
        reference_sources,
        styles_by_id,
    )
    if raised:
        # The styled run also tells where a numbered name ends. Do not
        # additionally link "CD4<sup>2</sup>" to reference 42.
        occupied: dict[int, set[int]] = {}
        for marker in raised:
            occupied.setdefault(marker.text_id, set()).update(range(marker.start, marker.end))
        flattened = _without_numbered_names(
            [
                c
                for c in flattened
                if c.text_id not in occupied
                or occupied[c.text_id].isdisjoint(range(c.start, c.end))
            ],
            {sent.text_id: sent.text for sent in body_sents},
        )
    if _digits_belong_to_names(
        parenthetical + [c for c in numeric if "bracket_marker" in c.evidence],
        flattened,
        valid_citation_numbers,
    ):
        flattened_score = 0.0
        flattened = [
            replace(
                c,
                accepted=False,
                confidence=0.0,
                rejection_reasons=c.rejection_reasons + ("bracketed_style",),
            )
            if c.accepted
            else c
            for c in flattened
        ]
    primary_numeric_sents = {
        c.text_id
        for c in numeric
        if c.accepted
        and (
            "bracket_marker" in c.evidence
            or "superscript_marker" in c.evidence
            or "unicode_superscript_marker" in c.evidence
        )
    }
    if len(primary_numeric_sents) >= 8:
        paren_eligible = [c for c in parenthetical if c.accepted]
        paren_sents = {c.text_id for c in paren_eligible}
        out_of_range = [
            c
            for c in parenthetical
            if "unknown_bib_id" in c.rejection_reasons
            and not (
                set(c.rejection_reasons)
                & {"year", "equation_tag", "statistic_context", "measurement_interval"}
            )
        ]
        single_counts = [c for c in out_of_range if re.fullmatch(r"\(\d{1,3}\)", c.raw)]
        # Who cites the list in "[3]" grades strokes in "(5–15)": those numbers are
        # cited in brackets elsewhere, while "(12, 13)" can add works of its own.
        bracketed = {
            number
            for c in numeric
            if c.accepted and "bracket_marker" in c.evidence
            for number in c.bib_ids
        }
        parenthesised = {number for c in paren_eligible for number in c.bib_ids}
        nothing_new = 5 * len(parenthesised & bracketed) >= 4 * len(parenthesised)
        if (
            paren_eligible
            and (
                all(
                    len(c.bib_ids) == 1 and re.fullmatch(r"\(\d{1,3}\)", c.raw)
                    for c in paren_eligible
                )
                or nothing_new
                # Groups that run past the list number something else, such as
                # the compounds of a review: "glycosides (9–12)", "(34–77)". A
                # single "(45)" can be a head count and says nothing of groups.
                or len(out_of_range) - len(single_counts) >= len(paren_eligible)
            )
            and len(paren_sents) < 0.35 * len(primary_numeric_sents)
        ):
            sent_text_by_id = {s.text_id: s.text for s in body_sents}
            cued_ids = {
                id(c)
                for c in paren_eligible
                if _PRIMARY_MIXED_PAREN_CUE_RE.search(
                    sent_text_by_id.get(c.text_id, "")[
                        max(0, c.start - 64) : min(
                            len(sent_text_by_id.get(c.text_id, "")), c.end + 48
                        )
                    ]
                )
            }
            if single_counts or nothing_new or not cued_ids:
                parenthetical = [
                    replace(
                        c,
                        accepted=False,
                        confidence=0.0,
                        rejection_reasons=c.rejection_reasons + ("parenthetical_count",),
                    )
                    if c.accepted and id(c) not in cued_ids
                    else c
                    for c in parenthetical
                ]
                if not any(c.accepted for c in parenthetical):
                    parenthetical_score = 0.0

    # Captions and notes cite as the body does. They are read for what the body
    # proves and prove nothing themselves: digits glued to a word mean too many
    # other things there, and so do bare parentheses, unless the body cites in
    # them alone. Notes that are the reference list cite nothing.
    notes = [] if references_from_notes else _get_caption_and_note_sentences(sentences, sections)
    if notes:
        proven = {"reference_label"}
        for style in ("bracket_marker", "superscript_marker", "unicode_superscript_marker"):
            rows_with = {c.text_id for c in numeric if c.accepted and style in c.evidence}
            if len(rows_with) >= _MIN_FALLBACK_STYLE_HITS:
                proven.add(style)
        note_styles = _numeric_styles(notes) if styles_by_id else {}
        in_notes = _numeric_candidates(
            notes, valid_citation_numbers, printed_numeric_ids, note_styles
        )
        in_notes = [c for c in in_notes if c.accepted and not proven.isdisjoint(c.evidence)]
        if raised:
            in_notes += _raised_candidates(
                [*body_sents, *notes],
                valid_citation_numbers,
                styles_by_id | note_styles,
                reference_sources,
                False,
            )
        note_texts = {sent.text_id: sent.text for sent in notes}
        rows_with = {c.text_id for c in parenthetical if c.accepted}
        if len(rows_with) >= _MIN_FALLBACK_STYLE_HITS and len(proven) == 1 and not raised:
            in_parentheses, _score = _parenthetical_candidates(
                [*body_sents, *notes],
                valid_citation_numbers,
                equation_tags,
                printed_numeric_ids,
                references_by_number,
            )
            in_notes += [c for c in in_parentheses if c.accepted and c.text_id in note_texts]
        labels = {
            sent.text_id: _list_label_starts(sent.text, caption=True)
            for sent in notes
            if "[" in sent.text
        }
        for c in in_notes:
            # The mark that opens a note is its own label, and in a list of
            # addresses a raised number belongs to the word after it.
            before = note_texts.get(c.text_id, "")[: c.start]
            if (
                before
                and not ("superscript" in c.evidence[0] and before[-1].isspace())
                and c.start not in labels.get(c.text_id, ())
                and not (len(c.bib_ids) > 1 and _VALUES_BEFORE_RE.search(before[-32:]))
            ):
                numeric.append(c)

    from bibr.structure.citation_matcher import match_running_citations, match_with_candidates

    _tier2, _tier2_ambiguous, author_year = match_with_candidates(
        body_sents, references, rules=rules
    )
    if notes:
        _tier2, _tier2_ambiguous, in_notes = match_with_candidates(notes, references, rules=rules)
        author_year.extend(
            c for c in in_notes if c.accepted and not _is_imprint(note_texts[c.text_id], c)
        )
    if rules and len({c.text_id for c in author_year if c.accepted}) >= _MIN_FALLBACK_STYLE_HITS:
        author_year.extend(match_running_citations([*body_sents, *notes], references))
    # Detect ranges and ground superscripts in printed-number space, then keep
    # both the receipt and emitted links in internal-ID space. Author-year and
    # LLM matches already use internal IDs and must not be remapped.
    numeric_candidates = [
        replace(
            candidate,
            bib_ids=tuple(citation_to_bib.get(number, number) for number in candidate.bib_ids),
        )
        for candidate in numeric + parenthetical + flattened
    ]
    candidates = _dedupe_candidates(numeric_candidates + author_year)
    return (
        body_sents,
        citation_to_bib,
        numeric_score,
        parenthetical_score,
        flattened_score,
        candidates,
    )


# High-precision guards for unmatched author-year citations (target_id=null).
_UNMATCHED_MIN_REFS = 5
_UNMATCHED_MIN_ACCEPTED_AY = 3
_UNMATCHED_MIN_LINKED_SHARE = 0.65
_UNMATCHED_TITLE_SURNAME_RE = re.compile(r"^[A-ZÀ-Þ][^\W\d_A-Z]")
_OWN_CITATION_LABEL_RE = re.compile(
    r"\b(?:citation|cite (?:this )?(?:article|paper) as|how to cite(?: this (?:article|paper))?)\s*:\s*$",
    re.I,
)
# Restrict unmatched target_id=null emission to unmistakable citation forms
# (parenthetical "Author, 2020" or narrative "Author et al. (2020)" / "A & B (2020)")
# so single-noun narrative spans ("Germany (2019)", "Python (2020)", "Brexit (2016)",
# "London Olympics (2012)") never produce false missing-reference alerts.
_UNMATCHED_CITATION_FORM_RE = re.compile(
    r",\s*(?:18|19|20)\d{2}[a-z]?\b|"
    r"\bet\s+al\.?\s*[\[(]?\s*(?:18|19|20)\d{2}|"
    r"(?:&|\band\b)\s+[A-ZÀ-Þ][^\W\d_A-Z]+[^()\[\]]{0,20}\(\s*(?:18|19|20)\d{2}"
)
_UNMATCHED_FORBIDDEN_SURFACE_RE = re.compile(
    r"[=<>≤≥%±§#]|https?://|\bdoi\b|\b(?:SD|SE|CI|df|OR|HR|RR|IQR|ANOVA|MANOVA)\b|"
    r"\b[pnN]\s*[=<>≤≥]|\d{4}\.\d",
)
_UNMATCHED_NON_AUTHOR_WORDS = frozenset(
    {
        "act",
        "after",
        "amendment",
        "appendix",
        "april",
        "around",
        "august",
        "autumn",
        "award",
        "battery",
        "before",
        "between",
        "by",
        "census",
        "chapter",
        "charter",
        "circa",
        "code",
        "cohort",
        "constitution",
        "convention",
        "copyright",
        "database",
        "dataset",
        "december",
        "declaration",
        "directive",
        "during",
        "edition",
        "experiment",
        "fall",
        "february",
        "fig",
        "figure",
        "for",
        "framework",
        "from",
        "grant",
        "group",
        "guide",
        "guidelines",
        "in",
        "index",
        "inventory",
        "january",
        "july",
        "june",
        "law",
        "manual",
        "march",
        "may",
        "model",
        "november",
        "october",
        "panel",
        "phase",
        "plan",
        "policy",
        "program",
        "programme",
        "project",
        "protocol",
        "published",
        "questionnaire",
        "received",
        "regulation",
        "release",
        "report",
        "resolution",
        "retrieved",
        "revised",
        "sample",
        "scale",
        "section",
        "september",
        "series",
        "since",
        "spring",
        "standards",
        "strategy",
        "study",
        "submitted",
        "summer",
        "supplement",
        "survey",
        "table",
        "task",
        "test",
        "the",
        "treaty",
        "trial",
        "until",
        "updated",
        "version",
        "wave",
        "winter",
    }
)


def _unmatched_author_year_xrefs(
    candidates: Sequence[CitationCandidate],
    references: Sequence[PaperReference],
    native_spans_by_text: Mapping[int, Sequence[tuple[int, int, int]]],
    texts: Mapping[int, str],
) -> list[PaperXref]:
    """Build ``target_id=null`` (``xref_id=0``) bib xrefs for high-precision unmatched citations.

    Emits ONLY author-year candidates whose sole rejection reason is
    ``no_reference_match`` in a paper with a complete bibliography (majority of
    author-year citations linked), a plausible Title-Cased author surname, a valid
    publication year, and no yearless reference carrying that surname.
    """
    if len(references) < _UNMATCHED_MIN_REFS:
        return []
    ay_candidates = [c for c in candidates if c.style == "author-year"]
    accepted_ay = [c for c in ay_candidates if c.accepted]
    if len(accepted_ay) < _UNMATCHED_MIN_ACCEPTED_AY:
        return []

    from bibr.structure.citation_matcher import (
        _extract_families_from_span,
        _family_keys_for,
        extract_families,
    )

    yearless_family_keys: set[str] = set()
    for reference in references:
        if reference.year is None and not reference.is_in_press:
            for family in extract_families(reference.authors):
                yearless_family_keys.update(_family_keys_for(family))

    accepted_spans_by_text: dict[int, list[tuple[int, int]]] = {}
    for cand in candidates:
        if cand.accepted:
            accepted_spans_by_text.setdefault(cand.text_id, []).append((cand.start, cand.end))

    ambiguous_count = sum(
        1
        for c in ay_candidates
        if not c.accepted and "ambiguous_same_surname_year" in c.rejection_reasons
    )
    emitted: list[PaperXref] = []
    seen_spans: set[tuple[int, int, int]] = set()
    for cand in ay_candidates:
        if cand.accepted or cand.rejection_reasons != ("no_reference_match",):
            continue
        text = texts.get(cand.text_id, "")
        if text[cand.start : cand.end] != cand.raw or _OWN_CITATION_LABEL_RE.search(
            text, max(0, cand.start - 60), cand.start
        ):
            continue
        span_key = (cand.text_id, cand.start, cand.end)
        if span_key in seen_spans:
            continue
        if any(
            s < cand.end and cand.start < e for s, e in accepted_spans_by_text.get(cand.text_id, ())
        ):
            continue
        if any(
            s < cand.end and cand.start < e
            for s, e, _ in native_spans_by_text.get(cand.text_id, ())
        ):
            continue
        raw = _normalize_citation_text(cand.raw)
        if _UNMATCHED_FORBIDDEN_SURFACE_RE.search(raw):
            continue
        if not _UNMATCHED_CITATION_FORM_RE.search(raw):
            continue
        years = [int(y) for y in _YEAR_TOKEN_RE.findall(raw)]
        if not years or not all(1800 <= y <= 2035 for y in years):
            continue
        families = _extract_families_from_span(raw)
        if not families:
            continue
        # Narrative spans can absorb a leading discourse word ("However, Missingone (2021)");
        # inspect the family right before the year (the last extracted family).
        target_family = families[-1].strip()
        if not target_family or len(target_family) < 2:
            continue
        # Require a Title-Cased author surname (blocks all-caps acronyms like PISA/OECD/TIMSS).
        parts = [p for p in re.split(r"[\s\-']+", target_family) if p]
        if not parts or not any(_UNMATCHED_TITLE_SURNAME_RE.match(p) for p in parts):
            continue
        if any(p.lower() in _UNMATCHED_NON_AUTHOR_WORDS for p in parts):
            continue
        cand_keys = {key for family in families for key in _family_keys_for(family)}
        if cand_keys & yearless_family_keys:
            continue
        seen_spans.add(span_key)
        emitted.append(
            PaperXref(
                xref_id=0,
                xref_type="bib",
                contents=raw,
                text_id=cand.text_id,
                tier="author-year",
                start=cand.start,
                end=cand.end,
            )
        )
    denom = len(accepted_ay) + len(emitted) + ambiguous_count
    if denom == 0 or len(accepted_ay) / denom < _UNMATCHED_MIN_LINKED_SHARE:
        return []
    return emitted


def _unmatched_bracket_xrefs(
    candidates: Sequence[CitationCandidate], texts: Mapping[int, str]
) -> list[PaperXref]:
    """Keep a single missing reference number between two cited neighbours.

    Only a gap in an established bracket style qualifies. A number beyond
    the list, a range, an index or a candidate rejected by any other guard
    supplies no evidence of a missing work. Native spans are already reserved.
    """
    rows: set[int] = set()
    cited: set[int] = set()
    for candidate in candidates:
        if (
            candidate.accepted
            and "bracket_marker" in candidate.evidence
            and (match := NUMERIC_CITE_RE.fullmatch(candidate.raw))
        ):
            rows.add(candidate.text_id)
            cited.update(_expand_numeric_range(match[1]))
    if len(rows) < _MIN_FALLBACK_STYLE_HITS:
        return []
    emitted = []
    for cand in candidates:
        if (
            cand.rejection_reasons != ("unknown_bib_id",)
            or cand.evidence != ("bracket_marker",)
            or not (number := re.fullmatch(r"\[\s*([1-9]\d{0,2})\s*\]", cand.raw))
            or not {int(number[1]) - 1, int(number[1]) + 1} <= cited
        ):
            continue
        text = texts.get(cand.text_id, "")
        before = text[max(0, cand.start - 40) : cand.start]
        if (
            text[cand.start : cand.end] != cand.raw
            or not before[-1:].isspace()
            or _has_numeric_context(text, cand.start, cand.end)
            or _PROCEDURAL_LABEL_BEFORE_RE.search(before)
            or _EQUATION_LABEL_BEFORE_RE.search(before)
            or _INTERVAL_CONTEXT_BEFORE_RE.search(before)
            or _COMPARISON_AFTER_RE.match(text, cand.end)
        ):
            continue
        emitted.append(
            PaperXref(
                xref_id=0,
                xref_type="bib",
                text_id=cand.text_id,
                start=cand.start,
                end=cand.end,
                contents=_normalize_citation_text(cand.raw),
                tier="numeric",
            )
        )
    return emitted


async def detect_bib_xrefs_with_receipt(
    sentences,
    sections,
    references,
    llm_client=None,
    file_hash="unknown",
    *,
    references_from_notes: bool = False,
    rule_tier3: bool = False,
    existing_bib_xrefs: list[PaperXref] | None = None,
    emit_unmatched_citations: bool = False,
) -> tuple[list[PaperXref], CitationLinkingReceipt]:
    """Detect bib xrefs and return the full evidence/rejection receipt.

    *references_from_notes*: the references were read from the paper's notes
    (``REF_FOOTNOTE_CITATIONS``), so only author-year citations link to them.

    *rule_tier3*: with no *llm_client*, read the citations with matcher rules
    in place of the LLM. Tier 2 reads names as ``match_with_candidates`` does
    with its *rules*, and the citations Tier 3 would send to the LLM are
    resolved by ``_resolve_with_rules``. Off, a run with no LLM links what the
    exact reading links and leaves the rest unlinked, as before. An
    *llm_client* always wins, and a run with one reads as it always did.
    """
    from bibr.structure.citation_matcher import _SENTENCE_BOUNDARY_RE

    use_rules = bool(rule_tier3 and not llm_client)

    # Every tier below the LLM one is synchronous regex work over the whole
    # body — median 23 ms, p99 120 ms, max 438 ms on 479 real PMC exports.
    # ``bibr serve`` runs one async worker, so leaving it on the loop is
    # head-of-line blocking for every co-resident request; the neighbouring
    # parse_segment stage already offloads work of exactly this shape.
    (
        body_sents,
        citation_to_bib,
        numeric_score,
        parenthetical_score,
        flattened_score,
        candidates,
    ) = await asyncio.to_thread(
        _detect_candidates, sentences, sections, references, references_from_notes, use_rules
    )

    valid_bib_ids = {reference.bib_id for reference in references}
    all_xrefs: list[PaperXref] = []
    # A sentence can cite a work more than once, and each marker is a mention
    # of its own. A caption or note is one row of several sentences, so the
    # place of the sentence in the row counts there.
    mentions: dict[tuple[int, int, int], _Mentions] = {}
    sentence_ends = {
        sent.text_id: [end.start() for end in _SENTENCE_BOUNDARY_RE.finditer(sent.text)]
        for sent in _get_caption_and_note_sentences(sentences, sections)
    }
    texts_by_id = {sent.text_id: sent.text for sent in sentences}

    def _add_xrefs(xrefs: list[PaperXref]) -> None:
        for xref in xrefs:
            place = bisect_right(sentence_ends.get(xref.text_id, ()), xref.start or 0)
            known = mentions.setdefault((xref.text_id, xref.xref_id, place), _Mentions())
            if known.add(xref, texts_by_id.get(xref.text_id, "")):
                all_xrefs.append(xref)

    # Seed from authoritative native bibliography xrefs (e.g. JATS <xref
    # ref-type="bibr" rid="...">). Detector tiers still run to catch any
    # untagged citations in the prose or untagged intermediates in a numeric
    # range (e.g. "<xref rid='B1'>1</xref>-<xref rid='B3'>3</xref>"), but
    # cannot emit conflicting bib_ids or trigger Tier-3 LLM calls on spans
    # already linked natively.
    native_spans_by_text: dict[int, list[tuple[int, int, int]]] = {}
    native_candidates: list[CitationCandidate] = []
    if existing_bib_xrefs:
        # Native IDs name source positions even when a printed label differs.
        # Preserve unresolved spans so another tier cannot reassign them.
        native_ids = native_citations.source_bib_ids(references)
        if native_ids or references_from_notes:
            existing_bib_xrefs = [
                replace(xref, xref_id=native_ids.get(xref.xref_id, 0))
                for xref in existing_bib_xrefs
            ]
        valid_native = [
            xref
            for xref in existing_bib_xrefs
            if xref.xref_type == "bib" and xref.xref_id in valid_bib_ids
        ]
        _add_xrefs(valid_native)
        grouped_native: dict[tuple[int, int, int, str], list[int]] = {}
        for xref in existing_bib_xrefs:
            if xref.xref_type != "bib":
                continue
            if xref.start is not None and xref.end is not None and xref.start < xref.end:
                native_spans_by_text.setdefault(xref.text_id, []).append(
                    (xref.start, xref.end, xref.xref_id)
                )
                # Even a dropped target reserves its span. Numeric fallback
                # could otherwise attach the citation to a different work.
                if xref.xref_id not in valid_bib_ids:
                    continue
                key = (xref.text_id, xref.start, xref.end, _normalize_citation_text(xref.contents))
                grouped_native.setdefault(key, []).append(xref.xref_id)
        for (text_id, start, end, raw), bib_ids in grouped_native.items():
            native_candidates.append(
                CitationCandidate(
                    text_id=text_id,
                    start=start,
                    end=end,
                    raw=raw,
                    style="native",
                    bib_ids=tuple(dict.fromkeys(bib_ids)),
                    evidence=("native_xml_xref",),
                    confidence=1.0,
                    accepted=True,
                    rejection_reasons=(),
                )
            )

    def _native_overlaps(text_id: int, start: int, end: int) -> list[tuple[int, int, int]]:
        return [
            span
            for span in native_spans_by_text.get(text_id, ())
            if span[0] < end and start < span[1]
        ]

    if native_spans_by_text:
        range_targets = None
        filtered_candidates: list[CitationCandidate] = []
        for candidate in candidates:
            hits = _native_overlaps(candidate.text_id, candidate.start, candidate.end)
            if not hits:
                filtered_candidates.append(candidate)
                continue
            # Numeric range bridging two native xrefs (e.g. "(1-3)" where only
            # 1 and 3 carry <xref>): fill in the untagged intermediate bib_ids
            # without duplicating or contradicting the native endpoints.
            if (
                candidate.accepted
                and candidate.style in ("numeric", "paren-numeric")
                and len(hits) >= 2
                and _CITED_RANGE_RE.search(candidate.raw)
            ):
                if range_targets is None:
                    range_targets = native_citations.range_targets(
                        sentences, references, citation_to_bib
                    )
                extra_ids = native_citations.range_interiors(candidate, hits, range_targets)
                if extra_ids:
                    filtered_candidates.append(replace(candidate, bib_ids=extra_ids))
        candidates = filtered_candidates

    _add_xrefs(
        [
            PaperXref(
                xref_id=bib_id,
                xref_type="bib",
                contents=_normalize_citation_text(candidate.raw),
                text_id=candidate.text_id,
                tier=candidate.style,
                start=candidate.start,
                end=candidate.end,
            )
            for candidate in candidates
            if candidate.accepted
            for bib_id in candidate.bib_ids
        ]
    )

    if llm_client or use_rules:
        # How the candidates this tier handles are labelled in the receipt.
        resolver = "rules" if use_rules else "llm"
        # From the accepted candidates, not from ``all_xrefs``: those are
        # de-duplicated on ``(text_id, xref_id)``, so when one sentence cites
        # the same reference twice in different surface forms the second form
        # never entered this set and was re-offered to the Tier-3 LLM — which
        # could attach a second, different link to an already-linked citation.
        # A span the matcher split by year ("(Smith, 2020, 2021)": one
        # candidate per year, all with that raw) is not resolved while a year
        # is left on a same-surname tie: a linked 2020 must not hide the 2021
        # the shortlist could not pick. (A year with no reference at all is
        # offered through the bracket spans inside, see _inside_linked_work.)
        unresolved_spans = {
            (candidate.text_id, candidate.start, candidate.end)
            for candidate in candidates
            if not candidate.accepted
            and "ambiguous_same_surname_year" in candidate.rejection_reasons
        }
        resolved_pairs = {
            (candidate.text_id, _normalize_citation_text(candidate.raw))
            for candidate in candidates
            if candidate.accepted
            and (candidate.text_id, candidate.start, candidate.end) not in unresolved_spans
        }
        # By position as well as by text: the matcher's narrative span absorbs
        # a preceding word or name list ("In Smith (2020)"), so a regex span
        # for the same work inside it is already linked.
        references_by_id = {reference.bib_id: reference for reference in references}
        linked_spans: dict[int, list[tuple[int, int]]] = {}
        # The matcher splits a group "(A, 2020; B, 2019)" into one span per
        # work. Those spans are offered on their own (the unresolved ones), so
        # a regex span whose every work the matcher saw adds nothing.
        tier2_spans: dict[int, list[tuple[int, int]]] = {}
        for candidate in candidates:
            if candidate.style != "author-year":
                continue
            tier2_spans.setdefault(candidate.text_id, []).append((candidate.start, candidate.end))
            if candidate.accepted:
                linked_spans.setdefault(candidate.text_id, []).append(
                    (candidate.start, candidate.end)
                )
        ambiguous: list[tuple[int, str, int, int]] = []
        for candidate in candidates:
            if (
                candidate.style == "author-year"
                and not candidate.accepted
                and not _citation_span_is_resolved(
                    candidate.text_id,
                    candidate.raw,
                    resolved_pairs,
                )
            ):
                ambiguous.append((candidate.text_id, candidate.raw, candidate.start, candidate.end))
        reference_rows = [row for row in _reference_rows(sentences, references).values() if row]
        for sent in body_sents:
            sent_linked = linked_spans.get(sent.text_id, [])
            sent_native = [(s, e) for s, e, _ in native_spans_by_text.get(sent.text_id, ())]
            for match in _bracket_spans(sent.text):
                match_text = match.group(1)
                if NUMERIC_CITE_RE.fullmatch(f"[{match_text.strip()}]"):
                    continue
                if _looks_like_non_citation_bracket(match_text):
                    continue
                if _is_label_of_no_reference(match_text, reference_rows):
                    continue
                cite_text = match.group(0)
                if (
                    not _citation_span_is_resolved(sent.text_id, cite_text, resolved_pairs)
                    and not _inside_linked_work(sent_linked, sent.text, match.start(), match.end())
                    and not _every_work_overlaps(sent_native, cite_text, match.start())
                ):
                    ambiguous.append((sent.text_id, cite_text, match.start(), match.end()))
            for pattern in (PAREN_AUTHOR_YEAR_RE, NARRATIVE_AUTHOR_YEAR_RE):
                for match in pattern.finditer(sent.text):
                    cite_text = match.group(0)
                    if (
                        not _citation_span_is_resolved(sent.text_id, cite_text, resolved_pairs)
                        and not _inside_linked_work(
                            sent_linked, sent.text, match.start(), match.end()
                        )
                        and not _every_work_overlaps(
                            tier2_spans.get(sent.text_id, []), cite_text, match.start()
                        )
                        and not _every_work_overlaps(sent_native, cite_text, match.start())
                    ):
                        ambiguous.append((sent.text_id, cite_text, match.start(), match.end()))

        if ambiguous:
            ambiguous = list(dict.fromkeys(ambiguous))
            # Drop each occurrence nested in another span of its sentence. In
            # (start, -end) order a span is nested exactly when an earlier,
            # different span reaches at least as far.
            spans_by_text: dict[int, set[tuple[int, int]]] = {}
            for text_id, _cite_text, start, end in ambiguous:
                spans_by_text.setdefault(text_id, set()).add((start, end))
            nested: set[tuple[int, int, int]] = set()
            for text_id, spans in spans_by_text.items():
                reach = -1
                for start, end in sorted(spans, key=lambda span: (span[0], -span[1])):
                    if end <= reach:
                        nested.add((text_id, start, end))
                    reach = max(reach, end)
            ambiguous = [
                occurrence
                for occurrence in ambiguous
                if (occurrence[0], occurrence[2], occurrence[3]) not in nested
            ]
            source_by_id = {sent.text_id: sent.text for sent in body_sents}
            candidate_spans = {
                (candidate.text_id, candidate.start, candidate.end) for candidate in candidates
            }
            for text_id, cite_text, start, end in ambiguous:
                if (text_id, start, end) in candidate_spans:
                    continue
                candidate_spans.add((text_id, start, end))
                source = source_by_id.get(text_id, "")
                candidates.append(
                    CitationCandidate(
                        text_id=text_id,
                        start=start,
                        end=end,
                        raw=source[start:end] if source else cite_text,
                        style=resolver,
                        bib_ids=(),
                        evidence=(f"{resolver}_candidate",),
                        confidence=0.0,
                        accepted=False,
                        rejection_reasons=(f"unresolved_{resolver}_candidate",),
                    )
                )

            unique_cites: dict[str, int] = {}
            for text_id, cite_text, _start, _end in ambiguous:
                unique_cites.setdefault(_normalize_citation_text(cite_text), text_id)
            tier3_failures: list[tuple[str, list[str]]] = []
            tier3_questions = [(text_id, cite_text) for cite_text, text_id in unique_cites.items()]
            if use_rules:
                tier3 = await asyncio.to_thread(_resolve_with_rules, tier3_questions, references)
            else:
                tier3 = await _resolve_with_llm(
                    tier3_questions, references, llm_client, file_hash, tier3_failures
                )
            if tier3_failures:
                # Record on the receipt why the candidates a failed batch was
                # asked about stay unresolved, instead of looking like no match.
                failed_reason: dict[str, str] = {}
                for code, batch_texts in tier3_failures:
                    for batch_text in batch_texts:
                        failed_reason.setdefault(batch_text, f"llm_failed:{code}")
                affected = {
                    (text_id, start, end): failed_reason[normalized]
                    for text_id, cite_text, start, end in ambiguous
                    if (normalized := _normalize_citation_text(cite_text)) in failed_reason
                }
                for index, candidate in enumerate(candidates):
                    failed_span = (candidate.text_id, candidate.start, candidate.end)
                    if not candidate.accepted and failed_span in affected:
                        candidates[index] = replace(
                            candidate,
                            rejection_reasons=(*candidate.rejection_reasons, affected[failed_span]),
                        )
            # One citation text can name several works, so keep every match;
            # a text that names one work takes one (a hedge links nothing).
            resolved_map: dict[str, list[int]] = {}
            for xref in tier3:
                matches = resolved_map.setdefault(_normalize_citation_text(xref.contents), [])
                if xref.xref_id not in matches:
                    matches.append(xref.xref_id)
            # Candidates appended below are accepted, so they never match here.
            indices_by_span: dict[tuple[int, int, int], list[int]] = {}
            for index, candidate in enumerate(candidates):
                indices_by_span.setdefault(
                    (candidate.text_id, candidate.start, candidate.end), []
                ).append(index)
            llm_xrefs: list[PaperXref] = []
            for text_id, cite_text, start, end in ambiguous:
                normalized_contents = _normalize_citation_text(cite_text)
                picks = resolved_map.get(normalized_contents, [])
                if not picks:
                    continue
                one_work = _names_one_work(normalized_contents)
                linked: set[int] = set()
                matched_candidate = False
                span_indices = indices_by_span.get((text_id, start, end), ())
                for index in span_indices:
                    candidate = candidates[index]
                    if (
                        candidate.accepted
                        or _normalize_citation_text(candidate.raw) != normalized_contents
                    ):
                        continue
                    matched_candidate = True
                    # A year sibling already linked in this span is not this year's work.
                    taken = {
                        bib_id
                        for other in span_indices
                        if candidates[other].accepted
                        for bib_id in candidates[other].bib_ids
                    }
                    if set(picks) <= taken:
                        continue
                    fitting = tuple(
                        bib_id
                        for bib_id in picks
                        if bib_id not in taken
                        and _llm_pick_fits_candidate(candidate, references_by_id[bib_id])
                    )
                    refusal = None
                    if not fitting:
                        refusal = "llm_outside_shortlist"
                    elif len(fitting) > 1 and one_work:
                        refusal = "llm_ambiguous"
                    if refusal:
                        candidates[index] = replace(
                            candidate,
                            rejection_reasons=(*candidate.rejection_reasons, refusal),
                        )
                        continue
                    linked.update(fitting)
                    candidates[index] = replace(
                        candidate,
                        bib_ids=fitting,
                        evidence=candidate.evidence
                        + tuple(
                            f"{resolver}_overrode:{reason}"
                            for reason in candidate.rejection_reasons
                        )
                        + (f"{resolver}_resolution",),
                        confidence=max(candidate.confidence, 0.85),
                        accepted=True,
                        rejection_reasons=(),
                    )
                if not matched_candidate and (len(picks) == 1 or not one_work):
                    linked.update(picks)
                    source = source_by_id.get(text_id, "")
                    candidates.append(
                        CitationCandidate(
                            text_id=text_id,
                            start=start,
                            end=end,
                            raw=source[start:end] if source else normalized_contents,
                            style=resolver,
                            bib_ids=tuple(picks),
                            evidence=(f"{resolver}_resolution",),
                            confidence=0.85,
                            accepted=True,
                            rejection_reasons=(),
                        )
                    )
                llm_xrefs.extend(
                    PaperXref(
                        xref_id=bib_id,
                        xref_type="bib",
                        contents=normalized_contents,
                        text_id=text_id,
                        # The export's tier vocabulary is closed: a link the rules
                        # placed is an author-year link; the receipt records the
                        # resolver ("rules").
                        tier="llm" if not use_rules else "author-year",
                        start=start,
                        end=end,
                    )
                    for bib_id in picks
                    if bib_id in linked
                )
            _add_xrefs(llm_xrefs)

            candidates = _dedupe_candidates(candidates)

    if emit_unmatched_citations:
        all_xrefs.extend(
            _unmatched_author_year_xrefs(candidates, references, native_spans_by_text, texts_by_id)
        )
        all_xrefs.extend(_unmatched_bracket_xrefs(candidates, texts_by_id))

    if native_candidates:
        candidates = native_candidates + candidates
    accepted_count = sum(1 for candidate in candidates if candidate.accepted)
    resolved_candidate_fraction = accepted_count / len(candidates) if candidates else None
    unique_linked = {
        xref.xref_id
        for xref in all_xrefs
        if xref.xref_type == "bib" and xref.xref_id in valid_bib_ids
    }
    unique_linked_bib_fraction = len(unique_linked) / len(valid_bib_ids) if valid_bib_ids else None
    author_year_candidates = [
        candidate for candidate in candidates if candidate.style == "author-year"
    ]
    author_year_score = (
        sum(1 for candidate in author_year_candidates if candidate.accepted)
        / len(author_year_candidates)
        if author_year_candidates
        else 0.0
    )
    receipt = CitationLinkingReceipt(
        style_scores={
            "numeric": numeric_score,
            "paren-numeric": parenthetical_score,
            "flattened-superscript": flattened_score,
            "author-year": author_year_score,
        },
        candidates=tuple(candidates),
        resolved_candidate_fraction=resolved_candidate_fraction,
        unique_linked_bib_fraction=unique_linked_bib_fraction,
    )
    logger.info("Bib xref detection complete: %d total xrefs", len(all_xrefs))
    return all_xrefs, receipt


async def detect_bib_xrefs(
    sentences,
    sections,
    references,
    llm_client=None,
    file_hash="unknown",
    *,
    receipt_sink: list[CitationLinkingReceipt] | None = None,
    references_from_notes: bool = False,
    rule_tier3: bool = False,
    existing_bib_xrefs: list[PaperXref] | None = None,
    emit_unmatched_citations: bool = False,
) -> list[PaperXref]:
    """Compatibility wrapper preserving the public list-return contract."""

    xrefs, receipt = await detect_bib_xrefs_with_receipt(
        sentences,
        sections,
        references,
        llm_client=llm_client,
        file_hash=file_hash,
        references_from_notes=references_from_notes,
        rule_tier3=rule_tier3,
        existing_bib_xrefs=existing_bib_xrefs,
        emit_unmatched_citations=emit_unmatched_citations,
    )
    if receipt_sink is not None:
        receipt_sink.append(receipt)
    return xrefs
