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
from collections.abc import Iterator
from dataclasses import replace
from itertools import accumulate

from bibr.exceptions import ProcessingError
from bibr.models import PaperReference
from bibr.paper_contents import (
    CanonicalSection,
    CitationCandidate,
    CitationLinkingReceipt,
    PaperSentence,
    PaperXref,
)
from bibr.structure.xref_utils import expand_int_range
from bibr.utils.text import collapse_ws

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
    r"[-+]?\s*+\.?\d+(?:\.\d+)?\s*+[,;–\-]\s*+[-+]?\s*+\.?\d+(?:\.\d+)?"  # CI / range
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


# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

# Tier 1a: Numeric bracket citations [1], [3-5], [1,4,7]
NUMERIC_CITE_RE = re.compile(
    r"\[(\d+(?:\s*[-\u2013]\s*\d+)?(?:\s*[,;]\s*\d+(?:\s*[-\u2013]\s*\d+)?)*)\]"
)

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
SUPERSCRIPT_CITE_RE = re.compile(r"(?<!\w)(?<!\$)(?<!\})\^\{(\d+(?:\s*[-\u2013,;]\s*\d+)*)\}")

# Tier 1c: Bare parenthetical-numeric citations (3), (7, 8), (6-8).
# Vancouver/Science-style papers where OCR kept the parentheses.  Runs on
# every paper with printed reference numbers, alongside the bracket and
# superscript markers (mixed styles are real), so each candidate must clear
# its own local guards and the recurring-style gate.
PAREN_NUMERIC_CITE_RE = re.compile(r"\((\d{1,3}(?:\s*[,\u2013-]\s*\d{1,3})*)\)")

_PROCEDURAL_LABEL_WORDS = ("step", "phase", "stage", "criterion", "criteria", "option", "item")
_PROCEDURAL_LABEL_BEFORE_RE = re.compile(
    rf"(?:^|\b)(?:{'|'.join(_PROCEDURAL_LABEL_WORDS)})\s*$",
    re.IGNORECASE,
)
# "Eq. (3)", "Eqs (4)", "Equation (5)" name an equation, never a reference, and
# so does every later label of "Eqs. (5) and (6)" or "Equations (8)-(9)".
_EQUATION_LABEL_BEFORE_RE = re.compile(
    r"\b(?:eqs?|eqns?|equations?)\.?\s*"
    r"(?:\(\d{1,3}[a-z]?\)\s*(?:[,\u2013-]|,?\s*(?:and|or|to)\b)\s*)*$",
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
FLATTENED_SUP_CITE_RE = re.compile(
    r"(?<![a-zA-Z\)\]])[\)\]]*"
    r"([a-zA-Z][a-zA-Z\)\]]*[.,;:]?)(\d{1,3}(?:[,\u2013-]\d{1,3})*)(?=[\s.,;:)\]]|$)"
)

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
_UPPER_INIT = r"[A-Z\u00C0-\u00D6\u00D8-\u00DE\u0100-\u024F]"
PAREN_AUTHOR_YEAR_RE = re.compile(
    r"\("
    r"(" + _UPPER_INIT + r"[a-zA-Z\u00C0-\u024F'\-]+"
    r"(?:\s+(?:&|and)\s+" + _UPPER_INIT + r"[a-zA-Z\u00C0-\u024F'\-]+)?"
    r"(?:\s+et\s+al\.?)?)"
    r",?\s*(\d{4}[a-z]?)"
    r"((?:\s*;\s*" + _UPPER_INIT + r"[a-zA-Z\u00C0-\u024F'\-]+"
    r"(?:\s+(?:&|and)\s+" + _UPPER_INIT + r"[a-zA-Z\u00C0-\u024F'\-]+)?"
    r"(?:\s+et\s+al\.?)?,?\s*\d{4}[a-z]?)*)"
    r"\)"
)

# Tier 3: Narrative author-year — Smith (2020), Álvarez et al. (2020)
# A name is at most 64 characters: unbounded, a long capitalised run was
# rescanned to its end from each of its capitals (quadratic in its length).
NARRATIVE_AUTHOR_YEAR_RE = re.compile(
    r"(" + _UPPER_INIT + r"[a-zA-Z\u00C0-\u024F'\-]{1,64}"
    r"(?:\s+(?:&|and)\s+" + _UPPER_INIT + r"[a-zA-Z\u00C0-\u024F'\-]{1,64})?"
    r"(?:\s+et\s+al\.?)?)"
    r"\s*\((\d{4}[a-z]?)\)"
)

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _expand_numeric_range(text: str) -> list[int]:
    """Expand a numeric citation group like '1-3,5' into [1, 2, 3, 5].

    Reversed ranges (e.g. '5-3' from OCR errors) are interpreted in
    ascending order \u2014 citations should be recoverable even from typos.
    """
    result: list[int] = []
    # Split on comma or semicolon
    parts = re.split(r"[,;]", text)
    for part in parts:
        part = part.strip()
        # Check for range (hyphen or en-dash)
        range_match = re.match(r"(\d+)\s*[-\u2013]\s*(\d+)", part)
        if range_match:
            a, b = int(range_match.group(1)), int(range_match.group(2))
            lo, hi = (a, b) if a <= b else (b, a)
            result.extend(expand_int_range(lo, hi))
        elif part.isdigit():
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
        and "-" not in group_text
        and "\u2013" not in group_text
        and abs(nums[0] - nums[1]) >= _CI_SPREAD_THRESHOLD
    )


def _get_body_sentences(sentences, sections) -> list[PaperSentence]:
    """Return sentences from body sections only.

    Excludes references, every title section (which can contain author bylines
    with affiliation superscripts), figure/table captions, and footnotes.
    Abstract sentences remain eligible because scientific abstracts can cite
    bibliography entries. Display-formula sentences are excluded: they export
    as "[equation]" placeholders, and in a numbered bibliography their equation
    tags ("(2)") pass every numeric-citation filter.
    """
    _EXCLUDE_TYPES = {
        CanonicalSection.REFERENCES,
        CanonicalSection.FOOTNOTE,
        CanonicalSection.FIGURE,
        CanonicalSection.TABLE,
    }
    exclude_ids = set()
    for s in sections:
        # Every TITLE-typed section is front matter, including genuine title
        # sections at level > 0 and the synthetic level-0 root/title placeholder.
        # Level-0 UNKNOWN sections remain eligible body-continuation text.
        if s.section_type in _EXCLUDE_TYPES or s.section_type == CanonicalSection.TITLE:
            exclude_ids.add(s.section_id)
    body = [s for s in sentences if not s.is_display_formula]
    if not exclude_ids:
        return body
    return [s for s in body if s.section_id not in exclude_ids]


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
    symbol = _STATISTIC_SYMBOL_BEFORE_RE.search(text[max(0, start - 8) : start]) is not None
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
    if any(len(p) >= 4 for p in re.split(r"[,–-]", digits)):
        return True
    if any(1900 <= n <= 2035 for n in _expand_numeric_range(digits)):
        return True
    # decimal continuation: "rate3.5"
    if end < len(text) and text[end] == "." and end + 1 < len(text) and text[end + 1].isdigit():
        return True
    # measurement units glued after the digits: "28x28", "3×", "5%"
    return end < len(text) and text[end] in ("x", "×", "%")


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
    r"\$\s+\^\{(\d+(?:\s*[-–,;]\s*\d+)*)\}\s+\$"
    r"|(?<![\d$])\^\{(\d+(?:\s*[-–,;]\s*\d+)*)\}"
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
    # PaddleOCR-VL writes inline math as ``\(…\)`` rather than ``$…$``: a
    # scanned "χ²(8) = 33.8" arrives as ``\(\chi^{2}(8)=33.8\)``.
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
    previous = None
    for index, candidate in enumerate(candidates):
        if (candidate.start, candidate.end) == previous:
            # The same span again (Tier 2 keeps one per year of
            # "(Smith, 2010, 2012)"): the same print.
            spans.append(spans[-1])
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
        found = text.find(form, lowest, expected + len(form))
        if found >= 0:
            return found, found + len(form)
    return None


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Receipt-bearing citation linker
# ---------------------------------------------------------------------------

_PRINTED_REFERENCE_PREFIX_RE = re.compile(
    r"^\s*(?:\[(\d{1,4})\]|\((\d{1,4})\)|(\d{1,4})[.)]|\^\{(\d{1,4})\})\s*"
)


def _citation_number_to_bib_id(sentences, references) -> dict[int, int]:
    """Resolve printed numbers after reference filtering has changed internal IDs.

    Require a majority of uniquely numbered references before changing the
    positional interpretation. Duplicate labels are ambiguous and missing labels
    must not resolve to a different numbered entry just because its ID matches.
    References without readable labels retain their identity fallback when that
    number is not already claimed or ambiguous.
    """
    from bibr.extract.ref_locator import _printed_entry_number

    text_by_id = {sent.text_id: sent.text for sent in sentences if sent.text}
    mapping: dict[int, int] = {}
    ambiguous: set[int] = set()
    unnumbered: set[int] = set()
    for reference in references:
        source = text_by_id.get(reference.text_id, "")
        match = _PRINTED_REFERENCE_PREFIX_RE.match(source)
        number = (
            int(next(value for value in match.groups() if value is not None))
            if match
            else _printed_entry_number(source)
        )
        if number is None or number <= 0:
            unnumbered.add(reference.bib_id)
        elif number in mapping or number in ambiguous:
            ambiguous.add(number)
            mapping.pop(number, None)
        else:
            mapping[number] = reference.bib_id
    if len(mapping) * 2 <= len(references):
        return {}
    for bib_id in unnumbered - ambiguous:
        mapping.setdefault(bib_id, bib_id)
    return mapping


def _delimited_ref_marker(source: str) -> int | None:
    """Return a punctuated leading citation number (``[1]``, ``(1)``, ``1.``, ``1)``, ``^{1}``)."""
    match = _PRINTED_REFERENCE_PREFIX_RE.match(source)
    if match is None:
        return None
    marker = next((value for value in match.groups() if value is not None), None)
    return int(marker) if marker is not None else None


def _printed_reference_sources(
    sentences, sections, references, citation_to_bib: dict[int, int] | None = None
) -> dict[int, str]:
    """Return raw reference rows keyed by their matching printed marker.

    Native/JATS references can lack ``PaperReference.text_id`` even though the
    assembled REFERENCES sentences preserve their ordered printed prefixes.
    Restricting the fallback scan to REFERENCES-typed sections keeps those raw
    source strings eligible without treating dense internal IDs or body lists
    as bibliography-style evidence.

    Delimiter-free Vancouver numbering (``1 Smith J...``, ``2 Jones A...``) is
    accepted ONLY on the anchored ``reference.text_id`` path where explicit
    marker-to-bibliography agreement holds across a majority (>=3) of anchored
    references; the unanchored section scan remains strictly delimited.
    """
    from bibr.extract.ref_locator import _printed_entry_number

    text_by_id = {sent.text_id: sent.text for sent in sentences if sent.text}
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
        source = text_by_id.get(reference.text_id, "")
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
    for sentence in sentences:
        if sentence.section_id not in reference_section_ids or not sentence.text:
            continue
        marker = _delimited_ref_marker(sentence.text)
        if marker is not None and marker in numbering:
            sources.setdefault(marker, sentence.text)
    return sources


# Interval wording just before a wide two-number bracket keeps the interval
# reading even in a bracket-citing paper: "95% CI [12, 45]", "range [18, 65]".
_INTERVAL_CONTEXT_BEFORE_RE = re.compile(
    r"(?:\b(?:CIs?|CrI|HDI|HPD|IQR)\b|\b(?i:ranges?|intervals?|percentiles?)\b|[\u2208\u00b1])"
)


def _numeric_candidates(body_sents, valid_bib_ids: set[int]) -> list[CitationCandidate]:
    candidates: list[CitationCandidate] = []
    # Wide two-number brackets rejected only by the interval guard, with no
    # interval wording before them; accepted below in bracket-citing papers.
    wide_pairs: list[int] = []
    max_bib = max(valid_bib_ids) if valid_bib_ids else None
    for sent in body_sents:
        sent_text = sent.text
        has_bracket = "[" in sent_text
        handled_bracket_spans: set[tuple[int, int]] = set()
        if has_bracket:
            for match in NUMERIC_CITE_RE.finditer(sent_text):
                handled_bracket_spans.add((match.start(), match.end()))
                nums = _expand_numeric_range(match.group(1))
                reasons: list[str] = []
                if not nums:
                    reasons.append("empty_numeric_marker")
                elif not _is_likely_citation_bracket(
                    match.group(1), nums, valid_bib_ids, max_bib=max_bib
                ):
                    reasons.append(
                        "unknown_bib_id"
                        if any(num not in valid_bib_ids for num in nums)
                        else "numeric_interval_guard"
                    )
                if _is_statistic_group(sent_text, match.start(), match.end(), require_both=True):
                    reasons.append("statistic_context")
                bib_ids = tuple(num for num in nums if num in valid_bib_ids)
                if not bib_ids and "unknown_bib_id" not in reasons:
                    reasons.append("unknown_bib_id")
                if reasons == ["numeric_interval_guard"] and not _INTERVAL_CONTEXT_BEFORE_RE.search(
                    sent_text[max(0, match.start() - 32) : match.start()]
                ):
                    wide_pairs.append(len(candidates))
                candidates.append(
                    CitationCandidate(
                        text_id=sent.text_id,
                        start=match.start(),
                        end=match.end(),
                        raw=match.group(0),
                        style="numeric",
                        bib_ids=bib_ids,
                        evidence=("bracket_marker",),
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

        # Retain locally rejected bracket-shaped negatives in the receipt.
        # They are deliberately excluded from LLM fallback, but silently
        # dropping them would make candidate-resolution diagnostics dishonest.
        if has_bracket:
            for match in _bracket_spans(sent_text):
                if (match.start(), match.end()) in handled_bracket_spans:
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
    bracket_sentences = {
        candidate.text_id
        for candidate in candidates
        if candidate.accepted and "bracket_marker" in candidate.evidence
    }
    if len(bracket_sentences) >= _MIN_FALLBACK_STYLE_HITS:
        for index in wide_pairs:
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
            match = NUMERIC_CITE_RE.fullmatch(candidate.raw)
            group_text = match.group(1) if match else None
        elif "superscript_marker" in candidate.evidence:
            match = _STRIP_CITE_SUP_RE.fullmatch(candidate.raw)
            group_text = (match.group(1) or match.group(2)) if match else None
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


def _is_small_contiguous_sequence(sentence_matches: list[re.Match]) -> bool:
    """Return whether a sentence's parentheses number a short list: (1) ... (2) ..."""
    sentence_numbers = [_expand_numeric_range(candidate.group(1)) for candidate in sentence_matches]
    flat_sequence = [numbers[0] for numbers in sentence_numbers if len(numbers) == 1]
    return (
        len(flat_sequence) >= 2
        and len(flat_sequence) == len(sentence_matches)
        and flat_sequence == list(range(flat_sequence[0], flat_sequence[0] + len(flat_sequence)))
        and flat_sequence[0] <= 3
    )


def _parenthetical_local_reasons(
    text: str,
    match: re.Match,
    reversed_text: str,
    is_small_contiguous_sequence: bool,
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
        or _PROCEDURAL_LABEL_BEFORE_RE.search(text, label_from, start)
        or is_small_contiguous_sequence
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
    if _is_statistic_group(text, start, end):
        reasons.append("statistic_context")

    return tuple(reasons)


def _parenthetical_candidates(
    body_sents,
    valid_bib_ids: set[int],
    equation_tags: frozenset[int],
    printed_numeric_ids: set[int],
) -> tuple[list[CitationCandidate], float]:
    candidates: list[CitationCandidate] = []
    for sent in body_sents:
        sentence_matches = list(PAREN_NUMERIC_CITE_RE.finditer(sent.text))
        if not sentence_matches:
            continue
        # Once per sentence: both are linear in it.
        is_small_contiguous_sequence = _is_small_contiguous_sequence(sentence_matches)
        reversed_text = sent.text[::-1]
        for match in sentence_matches:
            nums = _expand_numeric_range(match.group(1))
            reasons = list(
                _parenthetical_local_reasons(
                    sent.text, match, reversed_text, is_small_contiguous_sequence
                )
            )
            if not nums:
                reasons.append("empty_numeric_marker")
            if any(num >= 1900 for num in nums):
                reasons.append("year")
            if any(num in equation_tags for num in nums):
                reasons.append("equation_tag")
            if _has_numeric_context(sent.text, match.start(), match.end()):
                reasons.append("math_or_measurement_context")
            if any(num not in valid_bib_ids for num in nums):
                reasons.append("unknown_bib_id")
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
    style_evidence = (
        f"recurring_sentences:{len({c.text_id for c in candidates if not c.rejection_reasons})}",
        f"printed_reference_prefixes:{len(printed_numeric_ids)}",
    )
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


_SPACE_SEP_SUP_TAIL_RE = re.compile(r"((?:\s+\d{1,3}(?:[\u2013-]\d{1,3})?)+)(?=\s*$|[.,;:)\]])")


def _extend_space_separated_superscript(
    text: str, word: str, digits: str, end: int, nums: list[int], valid_bib_ids: set[int]
) -> tuple[str, int, list[int]]:
    """Extend a punctuation-attached flattened superscript across BMJ-style space-separated
    citation numbers (e.g. ``WHO.1 2`` or ``outcomes.3 5-7``) at sentence/clause end."""
    if not word or word[-1] not in ".,;:" or not nums:
        return digits, end, nums
    tail_match = _SPACE_SEP_SUP_TAIL_RE.match(text, end)
    if tail_match is None:
        return digits, end, nums
    extra_nums: list[int] = []
    prev = nums[-1]
    for token in tail_match.group(1).split():
        expanded = _expand_numeric_range(token)
        if not expanded or expanded[0] <= prev or any(n not in valid_bib_ids for n in expanded):
            return digits, end, nums
        extra_nums.extend(expanded)
        prev = expanded[-1]
    if not extra_nums:
        return digits, end, nums
    new_end = tail_match.end(1)
    return text[end - len(digits) : new_end], new_end, nums + extra_nums


def _flattened_candidates(
    body_sents,
    valid_bib_ids: set[int],
    printed_numeric_ids: set[int],
    references,
    reference_sources: dict[int, str],
    citation_to_bib: dict[int, int] | None = None,
) -> tuple[list[CitationCandidate], float]:
    references_by_id = {reference.bib_id: reference for reference in references}
    if citation_to_bib:
        references_by_id = {
            number: references_by_id[bib_id] for number, bib_id in citation_to_bib.items()
        }
    acronym_alias_tokens = _body_acronym_alias_tokens(body_sents)
    candidates: list[CitationCandidate] = []
    for sent in body_sents:
        for match in FLATTENED_SUP_CITE_RE.finditer(sent.text):
            word, digits = match.group(1), match.group(2)
            match_end = match.end(2)
            reasons: list[str] = []
            if sum(char.isalpha() for char in word) < 2:
                reasons.append("single_letter_carrier")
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
            if carrier.casefold() in _FLATTENED_LOCATOR_CARRIERS:
                reasons.append("locator_abbreviation")
            grounding_required = (
                not high_specificity
                and len(nums) == 1
                and _flattened_carrier_requires_grounding(carrier)
            )
            target = references_by_id.get(nums[0]) if len(nums) == 1 else None
            grounded = bool(
                grounding_required
                and target is not None
                and _reference_supports_flattened_carrier(
                    target,
                    carrier,
                    source_text=reference_sources.get(nums[0]),
                    acronym_alias_tokens=acronym_alias_tokens,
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


def _resolve_competing_fallback_styles(
    parenthetical: list[CitationCandidate],
    flattened: list[CitationCandidate],
) -> tuple[list[CitationCandidate], list[CitationCandidate]]:
    """Preserve independently proven fallback styles.

    Relative frequency is useful diagnostic evidence, not a candidate-local
    rejection reason. Mixed source documents can legitimately contain both
    parenthetical and flattened numeric citations, so each detector keeps its
    own accepted/rejected result.
    """

    return parenthetical, flattened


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
        key = (
            candidate.text_id,
            candidate.start,
            candidate.end,
            candidate.style,
            candidate.bib_ids,
            candidate.rejection_reasons,
        )
        if key not in rejected_seen:
            rejected_seen.add(key)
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
        citation_to_bib = _citation_number_to_bib_id(sentences, references)
        valid_citation_numbers = set(citation_to_bib) or valid_bib_ids
        reference_sources = _printed_reference_sources(
            sentences, sections, references, citation_to_bib
        )
    printed_numeric_ids = set(reference_sources)

    numeric = _numeric_candidates(body_sents, valid_citation_numbers)
    numeric_sentence_count = len({candidate.text_id for candidate in numeric if candidate.accepted})
    numeric_score = min(numeric_sentence_count / _MIN_FALLBACK_STYLE_HITS, 1.0)
    equation_tags = frozenset(_collect_equation_tags(sentences))
    parenthetical, parenthetical_score = _parenthetical_candidates(
        body_sents,
        valid_citation_numbers,
        equation_tags,
        printed_numeric_ids,
    )
    flattened, flattened_score = _flattened_candidates(
        body_sents,
        valid_citation_numbers,
        printed_numeric_ids,
        references,
        reference_sources,
        citation_to_bib,
    )
    parenthetical, flattened = _resolve_competing_fallback_styles(
        parenthetical,
        flattened,
    )

    from bibr.structure.citation_matcher import match_with_candidates

    _tier2, _tier2_ambiguous, author_year = match_with_candidates(
        body_sents, references, rules=rules
    )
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
        valid_bib_ids,
        numeric_score,
        parenthetical_score,
        flattened_score,
        candidates,
    )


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
    use_rules = bool(rule_tier3 and not llm_client)

    # Every tier below the LLM one is synchronous regex work over the whole
    # body — median 23 ms, p99 120 ms, max 438 ms on 479 real PMC exports.
    # ``bibr serve`` runs one async worker, so leaving it on the loop is
    # head-of-line blocking for every co-resident request; the neighbouring
    # parse_segment stage already offloads work of exactly this shape.
    (
        body_sents,
        valid_bib_ids,
        numeric_score,
        parenthetical_score,
        flattened_score,
        candidates,
    ) = await asyncio.to_thread(
        _detect_candidates, sentences, sections, references, references_from_notes, use_rules
    )

    all_xrefs: list[PaperXref] = []
    seen: set[tuple[int, int]] = set()

    def _add_xrefs(xrefs: list[PaperXref]) -> None:
        for xref in xrefs:
            key = (xref.text_id, xref.xref_id)
            if key not in seen:
                seen.add(key)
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
        valid_native = [
            xref
            for xref in existing_bib_xrefs
            if xref.xref_type == "bib" and xref.xref_id in valid_bib_ids
        ]
        _add_xrefs(valid_native)
        grouped_native: dict[tuple[int, int, int, str], list[int]] = {}
        for xref in valid_native:
            if xref.start is not None and xref.end is not None and xref.start < xref.end:
                native_spans_by_text.setdefault(xref.text_id, []).append(
                    (xref.start, xref.end, xref.xref_id)
                )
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
            ):
                native_ids = {hit[2] for hit in hits}
                extra_ids = tuple(b for b in candidate.bib_ids if b not in native_ids)
                if extra_ids:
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
                            for bib_id in extra_ids
                        ]
                    )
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
        for sent in body_sents:
            sent_linked = linked_spans.get(sent.text_id, [])
            sent_native = [(s, e) for s, e, _ in native_spans_by_text.get(sent.text_id, ())]
            for match in _bracket_spans(sent.text):
                match_text = match.group(1)
                if NUMERIC_CITE_RE.fullmatch(f"[{match_text.strip()}]"):
                    continue
                if _looks_like_non_citation_bracket(match_text):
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
                    key = (candidate.text_id, candidate.start, candidate.end)
                    if not candidate.accepted and key in affected:
                        candidates[index] = replace(
                            candidate,
                            rejection_reasons=(*candidate.rejection_reasons, affected[key]),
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
    )
    if receipt_sink is not None:
        receipt_sink.append(receipt)
    return xrefs
