"""Source checks for bounded NER-to-fine-tuned reference review.

These are observable routing signals, not calibrated confidence. A review
replaces the entire primary parse only when it improves those checks without
discarding supported title, author or year evidence.
"""

from __future__ import annotations

import re
import unicodedata

from bibr.models import PaperReference

_CJK_CHAR_CLASS = r"\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_CJK_CHAR_RE = re.compile(rf"[{_CJK_CHAR_CLASS}]")
_WORDS = re.compile(rf"[{_CJK_CHAR_CLASS}]|[^\W\d_{_CJK_CHAR_CLASS}]+", re.UNICODE)
_SUPPORT_WORDS = re.compile(rf"[{_CJK_CHAR_CLASS}]|[^\W_{_CJK_CHAR_CLASS}]+", re.UNICODE)
_YEAR = re.compile(r"(?<!\d)(?:1[5-9]|20)\d\d(?!\d)")
_URL_RE = re.compile(r"(?:https?://|www\.|(?:dx\.)?doi\.org/)\S+", re.IGNORECASE)
_DOI_RE = re.compile(r"\b10\.\d{4,9}/\S+", re.IGNORECASE)
_FIELDS = ("authors", "title", "container", "editors", "publisher", "edition")
_COVERAGE_STOPWORDS = frozenset(
    {
        "pp",
        "pg",
        "pgs",
        "vol",
        "vols",
        "no",
        "nos",
        "nr",
        "eds",
        "ed",
        "edn",
        "retrieved",
        "available",
        "from",
        "accessed",
        "access",
        "doi",
        "http",
        "https",
        "url",
        "uri",
        "arxiv",
        "pmid",
        "pmcid",
        "isbn",
        "issn",
        "et",
        "al",
        "in",
        "online",
        "web",
        "cited",
    }
)
_INPUT_FLAGS = frozenset({"long_reference", "truncated_input"})
DEFAULT_LOW_CONFIDENCE_THRESHOLD = 0.5
_HYPHEN_TRANSLATION = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2013": "-",
        "\u2014": "-",
    }
)


def fold(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = re.sub(r"\u00ad\s*", "", normalized)
    return re.sub(r"\s+", " ", normalized).strip().casefold().translate(_HYPHEN_TRANSLATION)


def _content_words(text: str) -> set[str]:
    stripped = _DOI_RE.sub(" ", _URL_RE.sub(" ", fold(text)))
    return {
        word
        for word in _WORDS.findall(stripped)
        if (len(word) > 1 or _CJK_CHAR_RE.fullmatch(word) is not None)
        and word not in _COVERAGE_STOPWORDS
    }


def _ordered_subsequence(needle: list[str], haystack: list[str]) -> bool:
    pos = 0
    for token in needle:
        try:
            pos = haystack.index(token, pos) + 1
        except ValueError:
            return False
    return True


def _is_supported(value: str, folded_source: str) -> bool:
    folded_value = fold(value)
    if not folded_value:
        return True
    if folded_value in folded_source:
        return True
    val_tokens = _SUPPORT_WORDS.findall(folded_value)
    if not val_tokens:
        return False
    if _ordered_subsequence(val_tokens, _SUPPORT_WORDS.findall(folded_source)):
        return True
    dehyphenated = re.sub(r"[-\u00ad\u2010\u2011]\s*", "", folded_source)
    return _ordered_subsequence(val_tokens, _SUPPORT_WORDS.findall(dehyphenated))


def coverage(reference: str, parsed: PaperReference | None) -> float:
    words = _content_words(reference)
    if not words or parsed is None:
        return 0.0
    claimed = {word for key in _FIELDS for word in _WORDS.findall(fold(getattr(parsed, key) or ""))}
    return len(words & claimed) / len(words)


def reasons(
    reference: str,
    parsed: PaperReference | None,
    *,
    min_coverage: float,
    long_chars: int,
    truncated: bool = False,
    min_marginal: float | None = None,
    low_confidence_threshold: float = DEFAULT_LOW_CONFIDENCE_THRESHOLD,
) -> tuple[str, ...]:
    if parsed is None:
        return ("empty_parse",)
    flags = []
    source = fold(reference)
    if not parsed.title:
        flags.append("missing_title")
    if parsed.year is None and not parsed.is_in_press and _YEAR.search(reference):
        flags.append("missing_printed_year")
    if parsed.year is not None:
        suffix = re.search(rf"(?<!\d){parsed.year}([a-z])(?!\w)", reference)
        if suffix and parsed.year_suffix != suffix[1]:
            flags.append("missing_year_suffix")
    for key in ("title", "authors", "container"):
        value = getattr(parsed, key)
        if value and not _is_supported(value, source):
            flags.append(f"unsupported_{key}")
    if coverage(reference, parsed) < min_coverage:
        flags.append("unassigned_words")
    if len(reference) > long_chars:
        flags.append("long_reference")
    if truncated:
        flags.append("truncated_input")
    if min_marginal is not None and min_marginal < low_confidence_threshold:
        flags.append("low_crf_confidence")
    return tuple(flags)


def _any_secondary_field_added(current: PaperReference, candidate: PaperReference) -> bool:
    for key in (
        "container",
        "editors",
        "publisher",
        "edition",
        "year",
        "year_suffix",
        "volume",
        "issue",
        "first_page",
        "last_page",
        "doi",
        "url",
    ):
        if getattr(candidate, key) and not getattr(current, key):
            return True
    return False


def _split_into_new_fields(
    current: PaperReference,
    candidate: PaperReference,
    key: str,
    cur_tokens: list[str],
    cand_tokens: list[str],
) -> bool:
    if key != "title" or not cand_tokens:
        return False
    n = len(cand_tokens)
    if cur_tokens[:n] == cand_tokens:
        remainder = cur_tokens[n:]
    elif cur_tokens[-n:] == cand_tokens:
        remainder = cur_tokens[:-n]
    else:
        return False
    new_field_tokens: set[str] = set()
    for field in ("authors", "container", "editors", "publisher", "edition", "year"):
        if not getattr(current, field) and getattr(candidate, field):
            new_field_tokens.update(_SUPPORT_WORDS.findall(fold(str(getattr(candidate, field)))))
    return bool(new_field_tokens & set(remainder))


def _weakens_primary_field(
    current: PaperReference,
    candidate: PaperReference,
    source: str,
) -> bool:
    for key in ("title", "authors"):
        cur_val = getattr(current, key)
        if not cur_val or not _is_supported(cur_val, source):
            continue
        cand_val = getattr(candidate, key)
        if not cand_val or not _is_supported(cand_val, source):
            return True
        cur_tokens = _SUPPORT_WORDS.findall(fold(cur_val))
        cand_tokens = _SUPPORT_WORDS.findall(fold(cand_val))
        if len(cand_tokens) < len(cur_tokens):
            if "".join(cand_tokens) == "".join(cur_tokens):
                continue
            if _split_into_new_fields(current, candidate, key, cur_tokens, cand_tokens):
                continue
            return True
    return False


def _cleaned_container_or_publisher(
    current: PaperReference,
    candidate: PaperReference,
    source: str,
) -> bool:
    for field in ("editors", "edition"):
        cur_val = getattr(current, field)
        cand_val = getattr(candidate, field)
        if cur_val and (
            not cand_val
            or len(_SUPPORT_WORDS.findall(fold(cand_val)))
            < len(_SUPPORT_WORDS.findall(fold(cur_val)))
        ):
            return False
    cleaned = False
    for field in ("container", "publisher"):
        cur_val = getattr(current, field)
        cand_val = getattr(candidate, field)
        if not cur_val:
            continue
        if not cand_val or not _is_supported(cand_val, source):
            return False
        cur_tokens = _SUPPORT_WORDS.findall(fold(cur_val))
        cand_tokens = _SUPPORT_WORDS.findall(fold(cand_val))
        if len(cand_tokens) < len(cur_tokens):
            if not cand_tokens or cur_tokens[: len(cand_tokens)] != cand_tokens:
                return False
            cleaned = True
    return cleaned


def improves(
    reference: str,
    current: PaperReference | None,
    candidate: PaperReference,
    *,
    min_coverage: float,
    long_chars: int,
    truncated: bool = False,
    min_marginal: float | None = None,
    low_confidence_threshold: float = DEFAULT_LOW_CONFIDENCE_THRESHOLD,
) -> bool:
    if current is None:
        return bool(candidate.title or candidate.authors)
    source = fold(reference)
    for key in ("title", "authors"):
        value = getattr(current, key)
        if value and _is_supported(value, source) and not getattr(candidate, key):
            return False
    if current.year is not None and str(current.year) in reference and candidate.year is None:
        return False
    if _weakens_primary_field(current, candidate, source):
        return False
    before = set(
        reasons(
            reference,
            current,
            min_coverage=min_coverage,
            long_chars=long_chars,
            truncated=truncated,
            min_marginal=min_marginal,
            low_confidence_threshold=low_confidence_threshold,
        )
    )
    after = set(reasons(reference, candidate, min_coverage=min_coverage, long_chars=long_chars))
    was_truncated = truncated or "truncated_input" in before
    low_confidence = "low_crf_confidence" in before
    # Length and input truncation belong to the input, so no parser can clear them.
    before -= _INPUT_FLAGS
    after -= _INPUT_FLAGS
    real_before = before - {"low_crf_confidence"}
    old_coverage, new_coverage = coverage(reference, current), coverage(reference, candidate)
    if real_before:
        if any(flag.startswith("unsupported_") for flag in after - real_before):
            return False
        if len(after) < len(real_before) or (
            new_coverage > old_coverage and len(after) <= len(real_before)
        ):
            return True
        return (
            was_truncated
            and len(after) <= len(real_before)
            and new_coverage >= old_coverage
            and _any_secondary_field_added(current, candidate)
        )
    if after:
        return False
    if new_coverage > old_coverage:
        return True
    if (
        was_truncated
        and new_coverage >= old_coverage
        and _any_secondary_field_added(current, candidate)
    ):
        return True
    if low_confidence:
        return new_coverage >= old_coverage or _cleaned_container_or_publisher(
            current, candidate, source
        )
    return False
