"""Per-field comparison metrics for evaluating bibr extraction against ground truth.

All metric functions return a float in [0, 1] where higher is better.
No external dependencies beyond rapidfuzz (already a core bibr dep).

Evaluation methodology follows GROBID (Levenshtein matching, cascade reference
matching) and OmniDocBench (Normalized Edit Distance) best practices.
"""

from __future__ import annotations

import functools
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from rapidfuzz.distance import JaroWinkler, LCSseq, Levenshtein
from rapidfuzz.fuzz import token_sort_ratio

from bibr.utils.text import (
    _DOI_EMBEDDED_URL_RE,
    _DOI_SUPPLEMENT_PATH_RE,
    _DOI_URL_PREFIXES,
    _DOI_URL_QUERY_RE,
    DOI_HYPHENS,
    _strip_doi_trailing_junk,
)

# ---------------------------------------------------------------------------
# Text normalization & Unicode/CJK tokenization helpers
# ---------------------------------------------------------------------------

# Scripts written without inter-word spaces (Han, hiragana/katakana, Thai).
# str.split() returns a single token for these however long the string is, so
# both title containment and token-based metrics handle them explicitly.
_SCRIPTIO_CONTINUA_RE = re.compile("[぀-ヿ㐀-䶿一-鿿豈-﫿฀-๿]")
_CONTINUA_CLASS = _SCRIPTIO_CONTINUA_RE.pattern
_CONTINUA_PIECE_RE = re.compile(rf"{_CONTINUA_CLASS}|(?:(?!{_CONTINUA_CLASS}).)+")


@functools.lru_cache(maxsize=4096)
def _is_latin(char: str) -> bool:
    return unicodedata.name(char, "").startswith("LATIN ")


def _normalize_unicode(text: str) -> str:
    """NFKD normalize and strip combining characters (diacritics)."""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def _normalize_nfkc_text(text: str) -> str:
    """NFKC normalize (resolves ligatures like ﬁ -> fi), strip combining marks, casefold."""
    return _normalize_unicode(unicodedata.normalize("NFKC", text)).casefold()


def _strip_punctuation(text: str) -> str:
    """Remove punctuation and collapse whitespace."""
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _word_text(text: str) -> str:
    r"""Casefolded NFKD text with every non-word character replaced by a space.

    Word characters are those ``[\W_]`` does not match: letters and digits in
    every script. Combining marks on Latin letters (and on anything that is not
    a letter) are dropped, so "Méthode" reads "methode"; marks on letters of
    other scripts stay in their word, since ``\W`` would otherwise split a
    Devanagari word at every vowel sign. NFC then recomposes what is left.
    """
    decomposed = unicodedata.normalize("NFKD", unicodedata.normalize("NFKD", text).casefold())
    out: list[str] = []
    keep_marks = False
    for char in decomposed:
        if char < "\x80":
            keep_marks = False
            out.append(char if char.isalnum() else " ")
        elif unicodedata.category(char)[0] == "M":
            if keep_marks:
                out.append(char)
        elif char.isalnum():
            keep_marks = char.isalpha() and not _is_latin(char)
            out.append(char)
        else:
            keep_marks = False
            out.append(" ")
    return unicodedata.normalize("NFC", "".join(out))


def tokenize(text: str) -> list[str]:
    r"""Casefold -> NFKD -> split on ``[\W_]+`` -> drop empties.

    Letters survive in every script ("Straße" is one token, "strasse"), and
    diacritics on Latin letters are stripped. Scripts written without spaces
    between words (Han, kana, Thai) give one token per character, so recall and
    ROUGE-L on them measure their text rather than whole sentences. Numbers are
    kept (content); no stopword removal. Prediction and reference go through the
    SAME tokenizer.
    """
    if not text:
        return []
    tokens: list[str] = []
    for word in _word_text(text).split():
        if _SCRIPTIO_CONTINUA_RE.search(word):
            tokens.extend(_CONTINUA_PIECE_RE.findall(word))
        else:
            tokens.append(word)
    return tokens


# ---------------------------------------------------------------------------
# DOI normalization
# ---------------------------------------------------------------------------

# Bare DOI check shared across real DOIs (10.1000/...) and synthetic test DOIs
# (10.1/a), while rejecting non-DOI junk and trailing-hyphen wrap stubs.
_EVAL_BARE_DOI_RE = re.compile(r"^10\.\d+/[^\s]*[^\s-]$")


def normalize_doi(doi: str) -> str:
    """Normalize a DOI using the same canonical cleanup rules as ``bibr.utils.text``.

    Translates Unicode hyphens, strips URL/``doi:``/``urn:doi:`` prefixes,
    decodes ``%2f``, strips embedded URLs, HighWire supplement paths, query
    strings, and balance-aware trailing punctuation, collapses repeated slashes,
    and lowercases. Returns ``""`` when empty or not a valid bare DOI.
    """
    if not doi or not isinstance(doi, str):
        return ""
    cleaned = doi.strip().translate(DOI_HYPHENS)
    while True:
        lower = cleaned.lower()
        stripped = False
        for prefix in _DOI_URL_PREFIXES:
            if lower.startswith(prefix):
                cleaned = cleaned[len(prefix) :].strip()
                stripped = True
                break
        if not stripped:
            break
    cleaned = re.sub(r"%2f", "/", cleaned, flags=re.IGNORECASE)
    cleaned = _strip_doi_trailing_junk(cleaned)
    slash_pos = cleaned.find("/")
    if slash_pos >= 0:
        suffix = cleaned[slash_pos + 1 :]
        m = _DOI_EMBEDDED_URL_RE.search(suffix)
        if m:
            cleaned = cleaned[: slash_pos + 1 + m.start()]
    last_line = cleaned.rfind("\n", 0, max(len(cleaned) - 1, 0)) + 1
    cleaned = cleaned[:last_line] + _DOI_SUPPLEMENT_PATH_RE.sub("", cleaned[last_line:])
    cleaned = _DOI_URL_QUERY_RE.sub("", cleaned)
    cleaned = _strip_doi_trailing_junk(cleaned)
    cleaned = cleaned.rstrip("/ ")
    cleaned = re.sub(r"/+", "/", cleaned)
    cleaned = cleaned.lower()
    if not _EVAL_BARE_DOI_RE.match(cleaned):
        return ""
    return cleaned


# ---------------------------------------------------------------------------
# Globally-greedy bipartite matching
# ---------------------------------------------------------------------------


def _greedy_match_count(pairs: list[tuple[float, int, int]]) -> int:
    """Globally-greedy matching: pick highest-scoring pair, mark both sides used, repeat.

    Args:
        pairs: list of (score, gt_index, ext_index) tuples.

    Returns:
        Number of matched pairs.
    """
    pairs.sort(key=lambda x: -x[0])
    matched_gt: set[int] = set()
    matched_ext: set[int] = set()
    count = 0
    for _score, gi, ei in pairs:
        if gi not in matched_gt and ei not in matched_ext:
            matched_gt.add(gi)
            matched_ext.add(ei)
            count += 1
    return count


def _greedy_match_pairs(pairs: list[tuple[float, int, int]]) -> list[tuple[int, int]]:
    """Globally-greedy matching returning the matched (gt_idx, ext_idx) pairs."""
    pairs.sort(key=lambda x: -x[0])
    matched_gt: set[int] = set()
    matched_ext: set[int] = set()
    result = []
    for _score, gi, ei in pairs:
        if gi not in matched_gt and ei not in matched_ext:
            matched_gt.add(gi)
            matched_ext.add(ei)
            result.append((gi, ei))
    return result


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _lcs_length(x: list[str], y: list[str]) -> int:
    """Length of the longest common subsequence between two token lists.

    rapidfuzz's bit-parallel LCS over the token lists: the same value as the
    textbook (m+1)x(n+1) table at a fraction of the cost and O(n) memory.
    """
    if not x or not y:
        return 0
    return int(LCSseq.similarity(x, y))


# ---------------------------------------------------------------------------
# Title metrics
# ---------------------------------------------------------------------------


def title_exact_match(extracted: str, ground_truth: str) -> float | None:
    """1.0 if titles match (case-insensitive, NFKC-normalized, stripped), else 0.0.

    None when the ground truth has no title — nothing to evaluate against.
    """
    if not ground_truth.strip():
        return None
    e = unicodedata.normalize("NFKC", extracted).strip().casefold()
    g = unicodedata.normalize("NFKC", ground_truth).strip().casefold()
    return 1.0 if e == g else 0.0


def title_exact_norm(extracted: str, ground_truth: str) -> float | None:
    """Simple exact title match after NFKC, diacritic, case, punctuation, and whitespace cleanup.

    Unlike ``title_soft_match``, does NOT forgive prefix truncation/containment.
    None when the ground truth has no title.
    """
    if not ground_truth.strip():
        return None
    e = _strip_punctuation(_normalize_nfkc_text(extracted))
    g = _strip_punctuation(_normalize_nfkc_text(ground_truth))
    return 1.0 if e == g else 0.0


def title_similarity(extracted: str, ground_truth: str) -> float | None:
    """Normalized Levenshtein similarity between casefolded NFKC titles (0-1).

    Uses Normalized Levenshtein Distance (standard in GROBID and OmniDocBench)
    rather than Jaro-Winkler (designed for short person names, not titles).
    None when the ground truth has no title.
    """
    if not ground_truth.strip():
        return None
    e = unicodedata.normalize("NFKC", extracted).strip().casefold()
    g = unicodedata.normalize("NFKC", ground_truth).strip().casefold()
    return Levenshtein.normalized_similarity(e, g)


# A containment match must retain at least this fraction of the longer title.
# Without it the rule would forgive a dropped translation or subtitle of any
# length, even when the remaining title is less than half of the original.
_MIN_CONTAINMENT_LENGTH_RATIO = 0.7


def title_soft_match(extracted: str, ground_truth: str) -> float | None:
    """1.0 if titles match after NFKC/diacritic/case/punctuation/whitespace normalization.

    Follows GROBID's "soft" matching mode: ignores punctuation, extra whitespace,
    Unicode ligature/combining variants, and case differences.  Also returns 1.0
    when the shorter title is a word-aligned prefix of the longer one *and*
    retains at least ``_MIN_CONTAINMENT_LENGTH_RATIO`` of it — a tolerance for a
    trailing-word difference, not for a dropped subtitle.

    None when the ground truth has no title.
    """
    if not ground_truth.strip():
        return None
    e = _strip_punctuation(_normalize_nfkc_text(extracted))
    g = _strip_punctuation(_normalize_nfkc_text(ground_truth))
    if e == g:
        return 1.0
    return 1.0 if _is_containment_match(e, g) else 0.0


def title_soft_containment(extracted: str, ground_truth: str) -> float | None:
    """1.0 when ``title_soft_match`` scored 1.0 via containment, not exact match.

    A diagnostic helper only: it is not reported per paper and no aggregate
    sums it. None when the ground truth has no title (same exclusion as
    ``title_soft_match``).
    """
    if not ground_truth.strip():
        return None
    e = _strip_punctuation(_normalize_nfkc_text(extracted))
    g = _strip_punctuation(_normalize_nfkc_text(ground_truth))
    if e == g:
        return 0.0
    return 1.0 if _is_containment_match(e, g) else 0.0


def _is_containment_match(e: str, g: str) -> bool:
    """Shorter title is a word-aligned prefix of the longer, and long enough."""
    short, long = (g, e) if len(g) <= len(e) else (e, g)
    if not _containment_eligible(short):
        return False
    if len(short) < _MIN_CONTAINMENT_LENGTH_RATIO * len(long):
        return False
    return long.startswith(short) and (len(long) == len(short) or long[len(short)] == " ")


# Character floor standing in for "at least two words" where words are not
# space-delimited. Two Latin words run ~10 characters; 6 CJK characters is
# already a substantive phrase, well clear of coincidental-prefix territory.
_MIN_CONTINUA_PREFIX_CHARS = 6


def _containment_eligible(short: str) -> bool:
    """Is ``short`` substantial enough that a prefix match means something?

    Guards the containment rule against false positives on very short strings.
    The original two-word test silently excluded scriptio-continua scripts: a
    Japanese main-title/subtitle split scored 0.0 while the byte-for-byte
    equivalent Latin split scored 1.0, because a spaceless Japanese title is one
    ``split()`` token. Those scripts get an equivalent character floor instead.
    """
    if len(short.split()) >= 2:
        return True
    return bool(_SCRIPTIO_CONTINUA_RE.search(short)) and len(short) >= _MIN_CONTINUA_PREFIX_CHARS


# ---------------------------------------------------------------------------
# DOI metric
# ---------------------------------------------------------------------------


def doi_match(extracted: str, ground_truth: str) -> float | None:
    """1.0 if DOIs match after normalization, else 0.0.

    Normalizes URL prefixes, doi: prefix, URL-encoding, embedded URL suffixes,
    trailing punctuation, and case before comparison.

    None only when *neither* side has a DOI: the paper prints none and the
    extraction asserts none, so there is nothing to compare and the paper is
    excluded rather than penalized. Asserting a DOI against a page that prints
    none is a wrong answer, not an abstention, and scores 0.0 — otherwise the
    metric is recall-only and an invented DOI costs nothing.
    """
    gt = normalize_doi(ground_truth)
    ext = normalize_doi(extracted)
    if not gt:
        return None if not ext else 0.0
    return 1.0 if ext == gt else 0.0


# ---------------------------------------------------------------------------
# Abstract metrics
# ---------------------------------------------------------------------------


def abstract_rouge_l(extracted: str, ground_truth: str) -> float | None:
    """ROUGE-L F1 score between abstracts (0-1) using Unicode/CJK-aware tokenization + LCS.

    None when the ground truth has no abstract.
    """
    ext_tokens = tokenize(extracted)
    gt_tokens = tokenize(ground_truth)

    if not gt_tokens:
        return None
    if not ext_tokens:
        return 0.0

    lcs_len = _lcs_length(ext_tokens, gt_tokens)

    precision = lcs_len / len(ext_tokens)
    recall = lcs_len / len(gt_tokens)

    if precision + recall == 0:
        return 0.0

    return 2 * (precision * recall) / (precision + recall)


def abstract_ned(extracted: str, ground_truth: str) -> float | None:
    """Normalized Edit Distance similarity for abstracts (0-1).

    Standard metric used by OmniDocBench. Computed as 1 - NED where
    NED = levenshtein_distance / max(len_a, len_b), after NFKC and casefolding.

    None when the ground truth has no abstract.
    """
    if not ground_truth.strip():
        return None
    if not extracted.strip():
        return 0.0
    e = unicodedata.normalize("NFKC", extracted).strip().casefold()
    g = unicodedata.normalize("NFKC", ground_truth).strip().casefold()
    return Levenshtein.normalized_similarity(e, g)


# ---------------------------------------------------------------------------
# Author metrics
# ---------------------------------------------------------------------------


def _normalize_name(name: str) -> str:
    """Normalize a name: lowercase, strip diacritics, strip whitespace."""
    return _normalize_unicode(name.lower().strip())


def _name_similarity(ext_name: str, gt_name: str) -> float:
    """Order-insensitive Jaro-Winkler similarity between two normalized names.

    Compared both as printed and with the tokens of each side sorted, taking the
    better of the two. Raw Jaro-Winkler is order-sensitive: a family-first
    byline ("Oloda Oluwatayo Felix" vs "Oluwatayo Felix Oloda") scores 0.837,
    below the match threshold, purely because of token order. Sorting alone
    would fix that but costs the alignment tolerance the raw form gives to an
    inserted or dropped middle name, so both orderings are tried.
    """
    sim = JaroWinkler.normalized_similarity(ext_name, gt_name)
    ext_sorted = " ".join(sorted(ext_name.split()))
    gt_sorted = " ".join(sorted(gt_name.split()))
    if ext_sorted == ext_name and gt_sorted == gt_name:
        return sim
    return max(sim, JaroWinkler.normalized_similarity(ext_sorted, gt_sorted))


# Institutional words glued onto an author name by affiliation-bleed bugs
# (e.g. "John Smith University", "James Larus EPFL"). Ignored when the word
# already appears in the gold author name (e.g. organizational authors).
_INSTITUTION_NOISE_TOKENS = frozenset(
    {
        "university",
        "univ",
        "institute",
        "inst",
        "department",
        "dept",
        "college",
        "hospital",
        "school",
        "center",
        "centre",
        "laboratory",
        "lab",
        "faculty",
        "academy",
        "clinic",
        "corporation",
        "corp",
        "inc",
        "ltd",
        "gmbh",
        "epfl",
        "mit",
        "cern",
    }
)


def _token_covered(
    gt_token: str,
    ext_tokens: list[str],
    threshold: float,
    *,
    allow_initial: bool = True,
) -> bool:
    """Is one gold name token accounted for by some extracted token?

    Single-character initial abbreviations ("j" for "john") count as covered
    when ``allow_initial`` is True, but multi-character prefixes ("rob" for
    "robertson") must meet the fuzzy similarity threshold — prefix-matching
    arbitrary substrings falsely accepted truncated/different names.
    """
    for et in ext_tokens:
        if JaroWinkler.normalized_similarity(gt_token, et) >= threshold:
            return True
        if allow_initial:
            if len(et) == 1 and gt_token.startswith(et):
                return True
            if len(gt_token) == 1 and et.startswith(gt_token):
                return True
    return False


def _tokens_covered(ext_name: str, gt_name: str, threshold: float) -> bool:
    """Every gold token must be accounted for, and glued affiliations are rejected.

    Jaro-Winkler's prefix boost scores a dropped or replaced surname at
    0.85-0.95 ("kaisin" or "kaisin x" vs "kaisin yee"; "john s" vs "john
    smith"). Checking every multi-character gold token regardless of candidate
    length — and disallowing 1-char initial fallback on the trailing family-name
    token — closes both holes while preserving legitimate initial abbreviations
    ("J. Smith" vs "John Smith") and extra middle names ("John Andrew Smith" vs
    "John Smith"). Extra tokens that look like glued institutional words (when
    absent from gold) are rejected.
    """
    # Punctuation-stripped so "A." counts as the one-character initial it is.
    ext_tokens = _strip_punctuation(ext_name).split()
    gt_tokens = _strip_punctuation(gt_name).split()
    if not gt_tokens:
        return True
    if not ext_tokens:
        return False

    # Reject obvious glued affiliation words not present in gold.
    gt_token_set = set(gt_tokens)
    if len(ext_tokens) > len(gt_tokens) + 2:
        return False
    for et in ext_tokens:
        if et in _INSTITUTION_NOISE_TOKENS and et not in gt_token_set:
            return False

    # Every multi-char gold token must be covered. When gold has multiple tokens,
    # the final multi-char token is the surname (from "given family") and must
    # match fuzzily rather than via a 1-char initial ("John S" != "John Smith").
    multi_indices = [idx for idx, tok in enumerate(gt_tokens) if len(tok) >= 2]
    last_multi_idx = multi_indices[-1] if len(multi_indices) >= 2 else -1
    for idx, gt_tok in enumerate(gt_tokens):
        if len(gt_tok) < 2:
            continue
        allow_initial = idx != last_multi_idx
        if not _token_covered(gt_tok, ext_tokens, threshold, allow_initial=allow_initial):
            return False
    return True


def _fuzzy_name_f1(
    ext_names: list[str],
    gt_names: list[str],
    threshold: float = 0.85,
    full_names: bool = False,
) -> float:
    """Greedy-bipartite fuzzy F1 over normalized name strings.

    ``full_names`` marks the inputs as whole printed names rather than family
    names: those are compared order-insensitively (``_name_similarity``) and
    must additionally clear the token-coverage guard (``_tokens_covered``).
    Both are scoped to full names on purpose — applied to the family-only
    diagnostic they would forgive exactly the given/family boundary
    disagreements it exists to expose.
    """
    if not ext_names and not gt_names:
        return 1.0
    if not ext_names or not gt_names:
        return 0.0
    pairs = []
    for gi, gt_name in enumerate(gt_names):
        for ei, ext_name in enumerate(ext_names):
            sim = (
                _name_similarity(ext_name, gt_name)
                if full_names
                else JaroWinkler.normalized_similarity(ext_name, gt_name)
            )
            if sim < threshold:
                continue
            if full_names and not _tokens_covered(ext_name, gt_name, threshold):
                continue
            pairs.append((sim, gi, ei))
    tp = _greedy_match_count(pairs)
    precision = tp / len(ext_names)
    recall = tp / len(gt_names)
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def _full_name(d: dict) -> str:
    return _normalize_name(f"{d.get('given', '')} {d.get('family', '')}".strip())


def _family_or_full(d: dict) -> str:
    """Family name, falling back to the full name when ``family`` is empty.

    An author with no ``family`` used to be dropped from both sides. That let a
    zero-author prediction score 1.0 against a gold record whose only author is
    stored family-less (``{given: "Director-General", family: ""}`` — an
    organizational byline), and let a prediction that put the whole name in
    ``given`` escape the precision denominator entirely.
    """
    family = _normalize_name(d.get("family") or "")
    return family or _normalize_name(f"{d.get('given', '')} {d.get('family', '')}".strip())


def authors_family_f1(extracted: list[dict], ground_truth: list[dict]) -> float:
    """F1 matching on family names with fuzzy matching (Jaro-Winkler >= 0.85).

    Uses globally-greedy bipartite matching on Jaro-Winkler similarity to handle
    diacritics, OCR errors, and transliteration variants. Jaro-Winkler is
    appropriate here (designed for person-name strings). Authors with an empty
    ``family`` fall back to their full name (see ``_family_or_full``) rather
    than being dropped.
    """
    ext_names = [n for n in (_family_or_full(d) for d in extracted) if n]
    gt_names = [n for n in (_family_or_full(d) for d in ground_truth) if n]
    return _fuzzy_name_f1(ext_names, gt_names)


def authors_fullname_f1(extracted: list[dict], ground_truth: list[dict]) -> float:
    """F1 over full printed names ("given family"), boundary-insensitive.

    The PDF prints a flat name string with no marker of where the family name
    begins, so a given/family split difference on an otherwise identical name
    (e.g. "Veras de Paula" vs "de Paula") is a naming-convention disagreement,
    not an extraction error. Same fuzzy greedy matching as authors_family_f1
    (order-insensitive, see ``_name_similarity``), plus a token-coverage guard
    so a shorter candidate cannot match on Jaro-Winkler's prefix boost alone
    (``_tokens_covered``).
    """
    ext_names = [n for n in (_full_name(d) for d in extracted) if n]
    gt_names = [n for n in (_full_name(d) for d in ground_truth) if n]
    return _fuzzy_name_f1(ext_names, gt_names, full_names=True)


def _name_tokens(d: dict) -> tuple[str, ...]:
    """The words of a full name, sorted. A one-word name the gold stores as given = family
    ("Kardi Kardi") is that word once, so it equals an export of "Kardi"."""
    given = _strip_punctuation(_normalize_name(d.get("given") or ""))
    family = _strip_punctuation(_normalize_name(d.get("family") or ""))
    if given == family:
        given = ""
    return tuple(sorted(f"{given} {family}".split()))


def authors_exact_f1(extracted: list[dict], ground_truth: list[dict]) -> float:
    """F1 over full names whose words match the gold's exactly, in any order.

    ``authors_fullname_f1`` is fuzzy, so a surname with an affiliation letter
    glued on ("Slaughterd" for "Slaughter") or a name carrying an extra word
    ("James Larus EPFL") still scores 1.00 there. Here a name counts only when
    its words equal the gold's after lowercasing and removing diacritics and
    punctuation. Word order and the given/family boundary stay free, as in
    ``authors_fullname_f1``; an initial does not match the full given name.
    """
    ext = Counter(k for k in map(_name_tokens, extracted) if k)
    gt = Counter(k for k in map(_name_tokens, ground_truth) if k)
    if not ext and not gt:
        return 1.0
    tp = sum((ext & gt).values())
    if tp == 0:
        return 0.0
    precision = tp / sum(ext.values())
    recall = tp / sum(gt.values())
    return 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------------------
# First-author metric
# ---------------------------------------------------------------------------


def first_author_match(extracted: list[dict], ground_truth: list[dict]) -> float:
    """Fuzzy similarity on the first author's family name (0-1)."""
    if not extracted and not ground_truth:
        return 1.0
    if not extracted or not ground_truth:
        return 0.0

    ext_first = (extracted[0].get("family") or "").strip()
    gt_first = (ground_truth[0].get("family") or "").strip()

    if not ext_first and not gt_first:
        return 1.0
    if not ext_first or not gt_first:
        return 0.0

    return token_sort_ratio(ext_first.lower(), gt_first.lower()) / 100.0


# ---------------------------------------------------------------------------
# Reference metrics
# ---------------------------------------------------------------------------


def references_count_ratio(extracted_count: int, ground_truth_count: int) -> float:
    """min/max ratio of reference counts, or 1.0 if both zero."""
    if extracted_count == 0 and ground_truth_count == 0:
        return 1.0
    if extracted_count == 0 or ground_truth_count == 0:
        return 0.0

    return min(extracted_count, ground_truth_count) / max(extracted_count, ground_truth_count)


def references_count_exact(extracted_count: int, ground_truth_count: int) -> float:
    """Simple 1.0/0.0 exact match on total reference count."""
    return 1.0 if extracted_count == ground_truth_count else 0.0


# ---------------------------------------------------------------------------
# Reference matching helpers
# ---------------------------------------------------------------------------


def _get_ref_title(ref: dict) -> str:
    """Extract title from a reference dict, handling both bibr and Crossref key conventions."""
    return (ref.get("title") or ref.get("article-title") or ref.get("article_title") or "").strip()


def _get_ref_author(ref: dict) -> str:
    """First word of a reference's author string, read as the first author's family name.

    Empty when that word is only initials ("J." of "J. M. Smith"): two
    references do not share a first author because both names start with J.
    """
    author = (ref.get("author") or "").strip().lower()
    if not author:
        return ""
    first = re.split(r"[,\s]", author)[0]
    return first if any(len(part) > 1 for part in _strip_punctuation(first).split()) else ""


_NON_YEAR_VALUES = frozenset(
    {
        "n.d",
        "n. d",
        "nd",
        "s.d",
        "s. d",
        "sd",
        "no date",
        "in press",
        "forthcoming",
        "advance online publication",
        "unpublished",
        "submitted",
        "in preparation",
        "to appear",
    }
)
_YEAR_SUFFIX_RE = re.compile(r"^(\d{4})[a-z]$", re.IGNORECASE)


def _get_ref_year(ref: dict) -> str:
    """Extract normalized publication year from a reference dict.

    Non-year placeholders (e.g. ``"n.d."``, ``"in press"``) return ``""`` to
    align with ``bibr.schemas`` (where ``year: int | None`` is ``None`` when no
    numeric year is printed). A single-letter disambiguation suffix on a 4-digit
    year (e.g. ``"2018a"``) is stripped to the 4-digit year so it compares evenly
    with integer ``year`` extractions (whose suffix is stored separately).
    """
    raw = str(ref.get("year") or ref.get("publication_year") or "").strip()
    if not raw:
        return ""
    norm = re.sub(r"\s+", " ", raw.casefold().strip(" .()"))
    if norm in _NON_YEAR_VALUES:
        return ""
    m = _YEAR_SUFFIX_RE.match(raw)
    if m:
        return m.group(1)
    return raw


_AUTHOR_STOPWORDS = {"and", "et", "al", "jr", "sr", "ed", "eds"}
# What ends the first author in a printed author string.
_AUTHOR_SEPARATOR_RE = re.compile(r"[,;&]|\band\b|\bet\b", re.IGNORECASE)


def _author_name_words(text: str) -> list[str]:
    """Name words of an author string: no diacritics, punctuation, initials or connectors."""
    cleaned = _strip_punctuation(_normalize_unicode(text.lower()))
    return [t for t in cleaned.split() if len(t) > 1 and t not in _AUTHOR_STOPWORDS]


def _first_author_tokens(ref: dict) -> tuple[list[str], bool]:
    """Name words of a reference's first author, and whether they are the family name alone.

    A structured author list (``authors_list``, family names) states the family
    name. A printed author string does not: its first author is the text before
    the first separator, which may hold the family name alone ("Smith, J."),
    initials first ("J. M. Smith", which leaves "smith") or a spelled-out given
    name ("John Smith").
    """
    names = ref.get("authors_list")
    if isinstance(names, list) and names and str(names[0] or "").strip():
        return _author_name_words(str(names[0])), True
    raw = ref.get("authors") if isinstance(ref.get("authors"), str) else ref.get("author")
    if not isinstance(raw, str) or not raw.strip():
        return [], False
    head = _AUTHOR_SEPARATOR_RE.split(raw.strip(), maxsplit=1)[0]
    return _author_name_words(head), False


def _same_name_word(a: str, b: str) -> bool:
    return token_sort_ratio(a, b) >= 85.0


def _first_author_agrees(ext_ref: dict, gt_ref: dict) -> bool:
    """True when both references name the same first author, in whatever order the name is printed.

    A known family name must appear among the other side's first-author words
    (its longest word, so "van der Berg" is found as "Berg"). Two printed
    strings agree when every name word of the shorter is found in the longer:
    "J. Smith" and "Smith, John" agree, "John Smith" and "John Adams" do not.
    """
    ext, ext_is_family = _first_author_tokens(ext_ref)
    gt, gt_is_family = _first_author_tokens(gt_ref)
    if not ext or not gt:
        return False
    if ext_is_family and gt_is_family:
        return _same_name_word(" ".join(ext), " ".join(gt))
    if ext_is_family != gt_is_family:
        family, printed = (gt, ext) if gt_is_family else (ext, gt)
        longest = max(len(t) for t in family)
        return all(any(_same_name_word(t, p) for p in printed) for t in family if len(t) == longest)
    short, long_ = sorted((ext, gt), key=len)
    return all(any(_same_name_word(t, p) for p in long_) for t in short)


def _ref_surname_tokens(ref: dict) -> list[str]:
    """Surname-ish tokens from a reference's author field.

    Accepts ``authors_list`` (list of family names, GROBID style) or
    ``authors`` (bibr-style string ``"Caravolas, M., Lervåg, A., & Hulme, C"``).
    Both forms are normalized through the same pipeline (diacritic strip,
    punctuation strip, whitespace split), so multi-word surnames tokenize
    identically regardless of source — initials and connector words drop out.
    """
    names = ref.get("authors_list")
    if isinstance(names, list):
        raw = " ".join(str(n) for n in names if n)
    else:
        authors_val = ref.get("authors")
        raw = authors_val if isinstance(authors_val, str) else ""
    if not raw or not raw.strip():
        return []
    text = _strip_punctuation(_normalize_unicode(raw.lower()))
    return [t for t in text.split() if len(t) > 1 and t not in _AUTHOR_STOPWORDS]


def _author_list_recall_ok(ext_ref: dict, gt_ref: dict) -> bool:
    """True when every gold surname is (fuzzily) recalled in the extraction."""
    gt_tokens = _ref_surname_tokens(gt_ref)
    ext_tokens = _ref_surname_tokens(ext_ref)
    if not gt_tokens or not ext_tokens:
        return False
    for gt_tok in gt_tokens:
        if not any(JaroWinkler.normalized_similarity(gt_tok, et) >= 0.9 for et in ext_tokens):
            return False
    return True


def _author_token_f1(ext_ref: dict, gt_ref: dict) -> float | None:
    """Token-level F1 over reference surname tokens (precision + recall).

    When ``ext_ref`` carries a printed author string rather than structured
    ``authors_list``, a single person may contribute 1-3 words (given + middle +
    surname), so ``precision`` is measured against structured entries when
    available and over distinct author entries otherwise.
    """
    gt_tokens = _ref_surname_tokens(gt_ref)
    if not gt_tokens:
        return None
    ext_tokens = _ref_surname_tokens(ext_ref)
    if not ext_tokens:
        return 0.0

    recalled = sum(
        1
        for gt_tok in gt_tokens
        if any(JaroWinkler.normalized_similarity(gt_tok, et) >= 0.9 for et in ext_tokens)
    )
    recall = recalled / len(gt_tokens)
    if recall == 0.0:
        return 0.0

    # Estimate extracted author slots: exact list length if structured, or split
    # by separators when string-formatted (avoiding over-penalizing "Given Surname").
    ext_list = ext_ref.get("authors_list")
    if isinstance(ext_list, list) and ext_list:
        ext_units = [u for u in (_author_name_words(str(n)) for n in ext_list) if u]
        matched_units = sum(
            1
            for unit in ext_units
            if any(
                JaroWinkler.normalized_similarity(gt_tok, w) >= 0.9
                for w in unit
                for gt_tok in gt_tokens
            )
        )
        precision = matched_units / len(ext_units) if ext_units else 0.0
    else:
        raw = ext_ref.get("authors") if isinstance(ext_ref.get("authors"), str) else ""
        # Count matched tokens vs total non-initial tokens, forgiving up to 1
        # spelled-out given name per recalled gold surname.
        matched_toks = sum(
            1
            for et in ext_tokens
            if any(JaroWinkler.normalized_similarity(gt_tok, et) >= 0.9 for gt_tok in gt_tokens)
        )
        # Allow up to 2 extra given-name tokens per gold author without penalty,
        # but penalize hallucinated extra authors cleanly.
        effective_ext = max(matched_toks, len(ext_tokens) - 2 * len(gt_tokens))
        if raw and ";" in raw:
            entries = [e for e in raw.split(";") if _author_name_words(e)]
            matched_entries = sum(
                1
                for entry in entries
                if any(
                    JaroWinkler.normalized_similarity(gt_tok, w) >= 0.9
                    for w in _author_name_words(entry)
                    for gt_tok in gt_tokens
                )
            )
            precision = matched_entries / len(entries) if entries else 0.0
        else:
            precision = matched_toks / effective_ext if effective_ext else 0.0
            precision = min(1.0, precision)

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _author_list_correct(ext_ref: dict, gt_ref: dict) -> bool:
    """True when every gold surname is recalled without egregious author hallucination.

    Requires 100% recall of gold surnames AND guards against massive precision
    failures (e.g. hallucinating 5+ bogus authors alongside the real ones) while
    still tolerating full given/middle names in printed strings.
    """
    if not _author_list_recall_ok(ext_ref, gt_ref):
        return False
    f1 = _author_token_f1(ext_ref, gt_ref)
    if f1 is None:
        return False
    return f1 >= 0.65


def _get_ref_container(ref: dict) -> str:
    return str(ref.get("container") or ref.get("journal") or "").strip()


def _get_ref_volume(ref: dict) -> str:
    return str(ref.get("volume") or "").strip()


_PAGE_RANGE_RE = re.compile(r"^\s*(?P<first>.+?)\s*[-–—]\s*(?P<last>.+?)\s*$")


def _split_page_range(value: str) -> tuple[str, str] | None:
    match = _PAGE_RANGE_RE.fullmatch(value)
    if match is None:
        return None
    first = match.group("first").strip()
    last = match.group("last").strip()
    return (first, last) if first and last else None


def _expand_abbreviated_last_page(first: str, last: str) -> str:
    """Expand abbreviated numeric end-page (e.g. ``1234`` + ``40`` -> ``1240``)."""
    if first.isdigit() and last.isdigit() and 0 < len(last) < len(first):
        candidate = first[: len(first) - len(last)] + last
        if int(candidate) >= int(first):
            return candidate
    return last


def _get_ref_pages(ref: dict) -> tuple[str, str]:
    first = str(ref.get("first_page") or "").strip()
    last = str(ref.get("last_page") or "").strip()
    return _split_page_range(first) or _split_page_range(last) or (first, last)


def _pages_correct(ext_ref: dict, gt_ref: dict) -> bool:
    """First page must match (case-insensitive); last page matches when gold has one
    (supporting abbreviated numeric end-pages such as ``1234-40`` vs ``1234-1240``)."""
    gt_first, gt_last = _get_ref_pages(gt_ref)
    ext_first, ext_last = _get_ref_pages(ext_ref)
    if not gt_first:
        return False
    if ext_first.casefold() != gt_first.casefold():
        return False
    if not gt_last:
        return True
    if not ext_last:
        return False
    gt_last_exp = _expand_abbreviated_last_page(gt_first, gt_last)
    ext_last_exp = _expand_abbreviated_last_page(ext_first, ext_last)
    return ext_last_exp.casefold() == gt_last_exp.casefold()


def _coordinates_agree(ext_ref: dict, gt_ref: dict) -> bool:
    """Same year, volume and first page: a journal reference identified without its title."""
    gt = (_get_ref_year(gt_ref), _get_ref_volume(gt_ref), _get_ref_pages(gt_ref)[0])
    ext = (_get_ref_year(ext_ref), _get_ref_volume(ext_ref), _get_ref_pages(ext_ref)[0])
    return all(gt) and tuple(v.lower() for v in gt) == tuple(v.lower() for v in ext)


_TITLE_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "into",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
    }
)


def _ref_similarity_tiebreak(ext_ref: dict, gt_ref: dict) -> float:
    """Continuous secondary similarity in [0, 1] used to break tier ties deterministically.

    ``_ref_similarity`` returns discrete cascade tiers (1.0 / 0.9 / 0.8 / 0.7 /
    0.6) so callers and tests can inspect which level fired. When two pairs tie
    at the same tier (for example two same-author same-year papers at 0.7, or
    two similar-title papers at 0.9), sorting by ``(tier, tiebreak)`` prevents
    arbitrary order-dependent matching.
    """
    parts: list[float] = []
    ext_title = _get_ref_title(ext_ref)
    gt_title = _get_ref_title(gt_ref)
    if ext_title and gt_title:
        parts.append(token_sort_ratio(ext_title.lower(), gt_title.lower()) / 100.0)
    ext_year = _get_ref_year(ext_ref)
    gt_year = _get_ref_year(gt_ref)
    if ext_year and gt_year:
        parts.append(1.0 if ext_year == gt_year else 0.0)
    if _first_author_agrees(ext_ref, gt_ref):
        parts.append(1.0)
    ext_vol = _get_ref_volume(ext_ref).casefold()
    gt_vol = _get_ref_volume(gt_ref).casefold()
    if ext_vol and gt_vol:
        parts.append(1.0 if ext_vol == gt_vol else 0.0)
    ext_fp, _ = _get_ref_pages(ext_ref)
    gt_fp, _ = _get_ref_pages(gt_ref)
    if ext_fp and gt_fp:
        parts.append(1.0 if ext_fp.casefold() == gt_fp.casefold() else 0.0)
    ext_c = _get_ref_container(ext_ref)
    gt_c = _get_ref_container(gt_ref)
    if ext_c and gt_c:
        parts.append(token_sort_ratio(ext_c.lower(), gt_c.lower()) / 100.0)
    return sum(parts) / len(parts) if parts else 0.0


def _ref_similarity(ext_ref: dict, gt_ref: dict) -> float:
    """Compute similarity between two reference dicts using a cascade.

    Returns a score in [0, 1] following GROBID's citation signature approach:
      - 1.0 for DOI match
      - 0.9 for title match (fuzzy token_sort_ratio >= 85)
      - 0.8 for the same year, volume and first page
      - 0.7 for first author + year match
      - 0.6 for match against unstructured citation string
      - 0.0 for no match

    The two levels below the title are what match a reference list printed
    without titles (common in chemistry and physics). The first author is
    compared by name words, not by the first word of the string, so a list
    printed initials first ("J. M. Smith") matches a gold family name.
    """
    # Level 1: DOI match
    ext_doi = normalize_doi(ext_ref.get("doi") or ext_ref.get("DOI") or "")
    gt_doi = normalize_doi(gt_ref.get("doi") or gt_ref.get("DOI") or "")
    if ext_doi and gt_doi and ext_doi == gt_doi:
        return 1.0

    # Level 2: Title match (fuzzy)
    ext_title = _get_ref_title(ext_ref)
    gt_title = _get_ref_title(gt_ref)
    if ext_title and gt_title and token_sort_ratio(ext_title.lower(), gt_title.lower()) >= 85.0:
        return 0.9

    # Level 3: year, volume and first page agree
    if _coordinates_agree(ext_ref, gt_ref):
        return 0.8

    # Level 4: first author + year match
    ext_surname = _get_ref_author(ext_ref)
    gt_surname = _get_ref_author(gt_ref)
    ext_year = _get_ref_year(ext_ref)
    gt_year = _get_ref_year(gt_ref)

    if (
        ext_year
        and gt_year
        and ext_year == gt_year
        and (
            (ext_surname and gt_surname and token_sort_ratio(ext_surname, gt_surname) >= 85.0)
            or _first_author_agrees(ext_ref, gt_ref)
        )
    ):
        return 0.7

    # Level 5: Match against unstructured citation string (common in Crossref)
    gt_unstructured = (gt_ref.get("unstructured") or "").lower()
    if gt_unstructured and len(gt_unstructured) > 20:
        matches = 0
        checks = 0
        # The first author's name must stand in the string as a whole word.
        # A substring test finds an initials block ("em") in almost any text.
        name_words = _first_author_tokens(ext_ref)[0]
        name_words = [w for w in name_words if len(w) >= 3] or name_words
        if name_words:
            checks += 1
            string_words = set(_author_name_words(gt_unstructured))
            if any(word in string_words for word in name_words):
                matches += 1
        if ext_year:
            checks += 1
            if re.search(rf"(?<!\d){re.escape(ext_year)}(?!\d)", gt_unstructured):
                matches += 1
        if ext_title and len(ext_title) > 10:
            checks += 1
            raw_title_tokens = tokenize(ext_title)
            title_words = [
                w for w in raw_title_tokens if len(w) >= 3 and w not in _TITLE_STOPWORDS
            ] or raw_title_tokens
            unstructured_tokens = set(tokenize(gt_unstructured))
            if title_words:
                word_matches = sum(1 for w in title_words if w in unstructured_tokens)
                if word_matches >= len(title_words) * 0.6:
                    matches += 1
        if checks >= 2 and matches >= 2:
            return 0.6

    return 0.0


def _gold_ref_matchable(gt_ref: dict) -> bool:
    """False when no level of ``_ref_similarity`` can fire for this gold reference.

    A gold record made from publisher XML holds an empty reference where the
    XML gives a citation as plain text, or where none of its tagged values is
    printed in the PDF. No extraction can match it. The conditions below are
    the gold-side preconditions of the cascade, level by level: change them
    together.
    """
    if normalize_doi(gt_ref.get("doi") or gt_ref.get("DOI") or "") or _get_ref_title(gt_ref):
        return True
    year = _get_ref_year(gt_ref)
    if year and _get_ref_volume(gt_ref) and _get_ref_pages(gt_ref)[0]:
        return True
    if year and (_get_ref_author(gt_ref) or _first_author_tokens(gt_ref)[0]):
        return True
    return len(gt_ref.get("unstructured") or "") > 20


# Gold-side "does this reference carry the field?" getters, one per
# ref_field_scores() metric. This table is the single source for both the
# accuracy denominators below and the pooled counts in
# evaluate.ref_field_counts, so the two can never disagree the way two copied
# predicate tables could.
_REF_GOLD_FIELD_GETTERS = {
    "title": _get_ref_title,
    "year": _get_ref_year,
    "doi": lambda ref: normalize_doi(ref.get("doi") or ref.get("DOI") or ""),
    "author": _ref_surname_tokens,
    "journal": _get_ref_container,
    "volume": _get_ref_volume,
    "pages": lambda ref: _get_ref_pages(ref)[0],
}


@dataclass(frozen=True)
class ReferenceMatchResult:
    """One shared reference-matching pass.

    The n×m similarity matrix is built and greedily matched once; every
    reference metric derives from this instead of re-matching. ``pairs`` holds
    (gold_idx, ext_idx) in greedy-match order. ``gold_has_field`` maps each
    field to per-gold-reference presence, computed once from the getters above.
    ``gold_matchable`` is False for a gold reference that carries nothing any
    extraction could match (see ``_gold_ref_matchable``); such a reference is
    set aside: it is in ``n_gold`` but in no pair and in no field's presence.
    """

    pairs: tuple[tuple[int, int], ...]
    n_extracted: int
    n_gold: int
    gold_has_field: dict[str, tuple[bool, ...]]
    gold_matchable: tuple[bool, ...] = ()

    @property
    def n_gold_unmatchable(self) -> int:
        return sum(1 for ok in self.gold_matchable if not ok)


def match_references(
    extracted_refs: list[dict], ground_truth_refs: list[dict]
) -> ReferenceMatchResult:
    """Match extracted references to gold once; all ref metrics derive from this."""
    pairs: list[tuple[int, int]] = []
    if extracted_refs and ground_truth_refs:
        scored: list[tuple[float, float, int, int]] = []
        for gi, gt_ref in enumerate(ground_truth_refs):
            for ei, ext_ref in enumerate(extracted_refs):
                sim = _ref_similarity(ext_ref, gt_ref)
                if sim > 0:
                    tb = _ref_similarity_tiebreak(ext_ref, gt_ref)
                    scored.append((sim, tb, gi, ei))
        scored.sort(key=lambda x: (-x[0], -x[1], x[2], x[3]))
        matched_gt: set[int] = set()
        matched_ext: set[int] = set()
        for _sim, _tb, gi, ei in scored:
            if gi not in matched_gt and ei not in matched_ext:
                matched_gt.add(gi)
                matched_ext.add(ei)
                pairs.append((gi, ei))
    matchable = tuple(_gold_ref_matchable(ref) for ref in ground_truth_refs)
    return ReferenceMatchResult(
        pairs=tuple(pairs),
        n_extracted=len(extracted_refs),
        n_gold=len(ground_truth_refs),
        gold_has_field={
            field: tuple(
                ok and bool(get(ref)) for ok, ref in zip(matchable, ground_truth_refs, strict=True)
            )
            for field, get in _REF_GOLD_FIELD_GETTERS.items()
        },
        gold_matchable=matchable,
    )


def ref_matching_f1(
    extracted_refs: list[dict],
    ground_truth_refs: list[dict],
    match: ReferenceMatchResult | None = None,
) -> float | None:
    """F1 for individual reference matching using globally-greedy bipartite matching.

    Computes pairwise similarity using the cascade of ``_ref_similarity``, then
    matches using globally-greedy algorithm (picks highest-scoring pair first).
    This avoids the order-dependent artifacts of sequential greedy matching.

    A gold reference that carries nothing to match on is set aside: it is not
    in the recall denominator, and one unmatched extracted reference per such
    gold reference is left out of the precision denominator, because the
    extraction of that very reference cannot be told from a spurious one.
    None when every gold reference is of that kind: there is nothing to score.

    Pass a ``match_references()`` result to reuse a shared matching pass.
    """
    if not extracted_refs and not ground_truth_refs:
        return 1.0
    if not ground_truth_refs:
        return 0.0

    if match is None:
        match = match_references(extracted_refs, ground_truth_refs)
    set_aside = match.n_gold_unmatchable
    scorable = match.n_gold - set_aside
    if scorable == 0:
        return None
    tp = len(match.pairs)
    counted = match.n_extracted - min(set_aside, match.n_extracted - tp)
    if tp == 0 or counted == 0:
        return 0.0

    precision = tp / counted
    recall = tp / scorable
    return 2 * (precision * recall) / (precision + recall)


def ref_field_scores(
    extracted_refs: list[dict],
    ground_truth_refs: list[dict],
    match: ReferenceMatchResult | None = None,
) -> dict[str, float | None]:
    """Per-field accuracy on matched reference pairs.

    Returns dict with keys:
    - ref_title_acc: among matched GT refs with titles, fraction with correct title (fuzzy >= 85)
    - ref_year_acc: among matched GT refs with years, fraction with correct year
    - ref_doi_recall: among ALL GT refs with DOIs, fraction extracted with correct DOI —
      an unmatched gold ref with a DOI counts as a miss
    - ref_author_acc: among matched GT refs with authors, fraction where all gold surnames
      are recalled in the extraction (JaroWinkler >= 0.9 per surname)
    - ref_journal_acc: among matched GT refs with a container/journal name, fraction correct
      (token_sort_ratio >= 85)
    - ref_volume_acc: among matched GT refs with a volume, fraction with exact volume match
    - ref_pages_acc: among matched GT refs with a first_page, fraction correct (first page
      exact; last page exact when gold carries one)

    A metric is None when the ground truth has no refs with that field
    (nothing to evaluate against, e.g. a paper that prints no reference
    DOIs) — callers must exclude None from aggregates rather than average
    it as 0.

    Pass a ``match_references()`` result to reuse a shared matching pass.
    """
    if match is None:
        match = match_references(extracted_refs, ground_truth_refs)
    gold_has = match.gold_has_field
    gold_title_total = sum(gold_has["title"])
    gold_year_total = sum(gold_has["year"])
    gold_doi_total = sum(gold_has["doi"])
    gold_author_total = sum(gold_has["author"])
    gold_journal_total = sum(gold_has["journal"])
    gold_volume_total = sum(gold_has["volume"])
    gold_pages_total = sum(gold_has["pages"])

    title_gt_matched = 0
    title_correct = 0
    year_gt_matched = 0
    year_correct = 0
    doi_correct = 0
    author_gt_matched = author_correct = author_recall_correct = 0
    author_f1_values: list[float] = []
    journal_gt_matched = journal_correct = 0
    volume_gt_matched = volume_correct = 0
    pages_gt_matched = pages_correct_n = 0

    ext_doi_total = sum(
        1 for ref in extracted_refs if normalize_doi(ref.get("doi") or ref.get("DOI") or "")
    )

    if extracted_refs and ground_truth_refs:
        for gi, ei in match.pairs:
            gt_ref = ground_truth_refs[gi]
            ext_ref = extracted_refs[ei]

            # Presence comes from the shared gold-presence table above —
            # never re-derived inline — so these denominators cannot drift
            # from the pooled ``<field>_matched`` counts in
            # ``evaluate.ref_field_counts``. Only the comparison values are
            # fetched here.
            if gold_has["title"][gi]:
                title_gt_matched += 1
                gt_title = _get_ref_title(gt_ref)
                ext_title = _get_ref_title(ext_ref)
                if ext_title and token_sort_ratio(ext_title.lower(), gt_title.lower()) >= 85.0:
                    title_correct += 1

            # Year accuracy (only count pairs where GT has a year)
            if gold_has["year"][gi]:
                year_gt_matched += 1
                gt_year = _get_ref_year(gt_ref)
                ext_year = _get_ref_year(ext_ref)
                if ext_year and gt_year == ext_year:
                    year_correct += 1

            if gold_has["doi"][gi]:
                gt_doi = normalize_doi(gt_ref.get("doi") or gt_ref.get("DOI") or "")
                ext_doi = normalize_doi(ext_ref.get("doi") or ext_ref.get("DOI") or "")
                if ext_doi and ext_doi == gt_doi:
                    doi_correct += 1

            if gold_has["author"][gi]:
                author_gt_matched += 1
                if _author_list_correct(ext_ref, gt_ref):
                    author_correct += 1
                if _author_list_recall_ok(ext_ref, gt_ref):
                    author_recall_correct += 1
                f1 = _author_token_f1(ext_ref, gt_ref)
                if f1 is not None:
                    author_f1_values.append(f1)

            if gold_has["journal"][gi]:
                journal_gt_matched += 1
                gt_container = _get_ref_container(gt_ref)
                ext_container = _get_ref_container(ext_ref)
                if (
                    ext_container
                    and token_sort_ratio(ext_container.lower(), gt_container.lower()) >= 85.0
                ):
                    journal_correct += 1

            if gold_has["volume"][gi]:
                volume_gt_matched += 1
                if _get_ref_volume(ext_ref).casefold() == _get_ref_volume(gt_ref).casefold():
                    volume_correct += 1

            if gold_has["pages"][gi]:
                pages_gt_matched += 1
                if _pages_correct(ext_ref, gt_ref):
                    pages_correct_n += 1

    def accuracy(correct: int, matched_total: int, gold_total: int) -> float | None:
        if gold_total == 0:
            return None
        # Gold has the field but no matched pair carries it → extraction miss.
        return correct / matched_total if matched_total else 0.0

    # Reference DOI precision: among all extracted refs asserting a DOI,
    # fraction matching gold's DOI. None when neither side carries any DOIs;
    # 0.0 when extraction asserts DOIs that do not match gold.
    if ext_doi_total > 0:
        ref_doi_precision: float | None = doi_correct / ext_doi_total
    elif gold_doi_total > 0:
        ref_doi_precision = None
    else:
        ref_doi_precision = None

    ref_author_f1: float | None
    if gold_author_total == 0:
        ref_author_f1 = None
    elif author_f1_values:
        ref_author_f1 = sum(author_f1_values) / len(author_f1_values)
    else:
        ref_author_f1 = 0.0

    return {
        "ref_title_acc": accuracy(title_correct, title_gt_matched, gold_title_total),
        "ref_year_acc": accuracy(year_correct, year_gt_matched, gold_year_total),
        "ref_doi_recall": doi_correct / gold_doi_total if gold_doi_total else None,
        "ref_doi_precision": ref_doi_precision,
        "ref_author_acc": accuracy(author_correct, author_gt_matched, gold_author_total),
        "ref_author_recall": accuracy(author_recall_correct, author_gt_matched, gold_author_total),
        "ref_author_f1": ref_author_f1,
        "ref_journal_acc": accuracy(journal_correct, journal_gt_matched, gold_journal_total),
        "ref_volume_acc": accuracy(volume_correct, volume_gt_matched, gold_volume_total),
        "ref_pages_acc": accuracy(pages_correct_n, pages_gt_matched, gold_pages_total),
    }


# ---------------------------------------------------------------------------
# Paper-level pass/fail floors
# ---------------------------------------------------------------------------
#
# When primary metrics approach 1.0, their means can hide papers that regress
# badly. FLOORS defines, per
# primary metric, the minimum score a single paper must clear; pass_rate()
# turns that into a paper-level aggregate (fraction of papers that clear every
# floor) that a saturated mean cannot mask.
#
# Scale and rationale for the defaults:
# - title_soft: 1.0/0.0 (exact after normalization) — 0.9 tolerates none of
#   its own noise, so it really means "must be an exact soft match".
# - doi_match: 1.0/0.0/None (None when the paper prints no DOI) — a printed
#   DOI must always be recovered verbatim; floor is 1.0 since anything else
#   is a wrong DOI, not a partial one.
# - authors_fullname_f1: fuzzy F1 on full printed names ("given family"),
#   boundary-insensitive — 0.9 tolerates at most one dropped/extra author on a
#   typical 5-8 author paper. The printed page carries no marker of where the
#   family name begins, so gating on family-only names would penalize a
#   given/family split disagreement on an otherwise byte-identical name as if
#   it were an extraction error. Family-only authors_f1 is still computed and
#   reported (see PRIMARY_METRIC_COLS in evaluate.py) as a diagnostic, but is
#   not part of the gate.
# - ref_matching_f1: bipartite-matched F1 over the reference list — 0.8
#   tolerates the segmentation/parsing noise floor without passing papers
#   that dropped a meaningful fraction of the bibliography.
# A paper whose value for a given floor metric is None (ground truth has
# nothing to score against for that paper) does not fail that floor — the
# metric is simply excluded, matching how it's excluded from mean aggregates.
FLOORS: dict[str, float] = {
    "title_soft": 0.9,
    "doi_match": 1.0,
    "authors_fullname_f1": 0.9,
    "ref_matching_f1": 0.8,
}


def paper_passes_floors(
    row: Mapping[str, float | None], floors: Mapping[str, float] = FLOORS
) -> bool:
    """True iff every floor metric present (non-None) in ``row`` meets its floor.

    A metric missing from ``row`` or holding ``None`` (nothing to score for
    that paper) never fails the paper — only a present value below its floor
    does.
    """
    for metric, floor in floors.items():
        value = row.get(metric)
        if value is None:
            continue
        if value < floor:
            return False
    return True


def pass_rate(
    rows: Iterable[Mapping[str, float | None]], floors: Mapping[str, float] = FLOORS
) -> float | None:
    """Fraction of ``rows`` (one dict of metrics per paper) that pass every floor.

    None when ``rows`` is empty — nothing to aggregate.
    """
    rows = list(rows)
    if not rows:
        return None
    passing = sum(1 for row in rows if paper_passes_floors(row, floors))
    return passing / len(rows)
