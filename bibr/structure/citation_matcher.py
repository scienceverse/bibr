"""Reference-anchored Tier 2 xref matcher.

Replaces the regex-based ``_detect_author_year_citations`` from
``citation_linker``. Instead of matching open patterns and trying to look up
author surnames in a flat string, we:

1. Parse author family names out of every ``PaperReference``.
2. Walk every parenthetical / narrative ``(YYYY)`` candidate span in body text.
3. Match candidates back to refs by ``(year, family overlap)`` with
   disambiguation by:

   - number of family-name matches (more = better)
   - "et al." preferring 3+ author refs
   - year_suffix match
   - smaller author-list size when match counts tie

Candidate matching and ambiguity handling are exercised by the synthetic citation-linking tests.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from difflib import SequenceMatcher

from bibr.models import PaperReference
from bibr.paper_contents import CitationCandidate, PaperSentence, PaperXref
from bibr.utils.text import IN_PRESS_LABEL, collapse_ws, normalize_doi, without_et_al

# ---------------------------------------------------------------------------
# Author family extraction
# ---------------------------------------------------------------------------

_HYPHENATED_INITIALS_RE = re.compile(r"[A-Z]\.?(?:[-\u2010\u2011][A-Z]\.?)+")


def _is_initials(s: str, *, caps_surnames: bool = False) -> bool:
    """True if s looks like author initials (e.g., 'J.', 'J. A.', 'JA').

    With *caps_surnames*, an unspaced, undotted all-caps run of four letters or
    more ("NGUYEN") is a surname printed in capitals, not initials: those come
    as "JA", "J. A." or "J.A.".
    """
    s = s.strip().rstrip(".")
    if not s or len(s) > 12:
        return False
    if _HYPHENATED_INITIALS_RE.fullmatch(s):
        return True
    alphas = [c for c in s if c.isalpha()]
    if not alphas:
        return False
    if caps_surnames and len(s) >= 4 and s.isalpha() and s.isupper():
        return False
    upper_ratio = sum(1 for c in alphas if c.isupper()) / len(alphas)
    return len(alphas) <= 6 and upper_ratio >= 0.6 and all(c.isalpha() or c in ". " for c in s)


_DOTTED_INITIALS_RE = re.compile(r"(?:[^\W\d_]\.[\s\-\u2010]*)+")


def _is_dotted_initials(s: str) -> bool:
    """True for initials printed with their dots ("J.", "J. A.", "J.-P.")."""
    s = s.strip()
    return bool(_DOTTED_INITIALS_RE.fullmatch(s)) and re.sub(r"[.\s\-\u2010]", "", s).isupper()


def _is_caps_family(s: str, following: str | None, *, last: bool) -> bool:
    """True for a surname in capitals of any length that dotted initials follow.

    "LEE, J., NGUYEN, T.": the short names "LEE" and "SÁ" read like initials
    ("JA", "LEE" are both three capitals) until the initials after the comma
    show which is which. *last*: ``following`` ends the string, which lost its
    final dot.
    """
    letters = [c for c in s if c.isalpha()]
    if following is None or len(letters) < 2 or not all(c.isupper() for c in letters):
        return False
    if not all(c.isalpha() or c in " -'\u2019" for c in s):
        return False
    return _is_dotted_initials(following) or (last and _is_dotted_initials(following + "."))


# The longest run of capitals that ends "Family Initials" ("Li JAMK"); after a
# family printed in capitals ("NGUYEN TA") it is shorter, because longer runs
# are the second word of a name ("WORLD BANK", "MITRE ATLAS").
_MAX_TRAILING_INITIALS = 4
_MAX_INITIALS_AFTER_CAPS_FAMILY = 3


def _is_caps_name_end(tokens: list[str]) -> bool:
    """True when the last word is too long to be the initials of the word before it."""
    letters = sum(c.isalpha() for c in tokens[-1])
    after_caps = len(tokens) > 1 and len(tokens[-2]) >= 4 and tokens[-2].isalpha()
    after_caps = after_caps and tokens[-2].isupper()
    return letters > (_MAX_INITIALS_AFTER_CAPS_FAMILY if after_caps else _MAX_TRAILING_INITIALS)


# "Z. Fu", "J.-P. de Ruiter": how some lists print every name but the first.
_INITIALS_FIRST_RE = re.compile(r"(?:[^\W\d_]\.[\s\-\u2010\u2011]*)+(?=[^\W\d_]{2})")
# "Harrell FE Jr", "Owens AP 3rd".
_GENERATION_RE = re.compile(r"\s+(?:[JS]r|[2-9](?:nd|rd|th)|I{2,3}|IV)\.?$")
# "Lohmann J Butz MV": initials after a name end it, so what follows them is
# the next author, whose comma was lost.
_LOST_COMMA_RE = re.compile(r"((?<=[a-zß-ɏḀ-ỿ]) [A-Z]{1,3})\s+(?=[A-ZÀ-Þ][a-zß-ɏḀ-ỿ'’\-]+ )")


def _vancouver_family(part: str, *, rules: bool) -> str | None:
    """Return the family name from a Vancouver ``Family Initials`` part, or ``None``."""
    cleaned = re.sub(r"^(?:and|&)\s+", "", part.strip(), flags=re.IGNORECASE)
    if rules:
        cleaned = _GENERATION_RE.sub("", cleaned)
    tokens = cleaned.rstrip(".").split()
    suffix_start = len(tokens)
    # The last word of "Family Initials" is the initials, as long as it
    # looks like some ("Li JAMK"); a word before it in capitals is the family.
    while (
        suffix_start > 0
        and _is_initials(
            tokens[suffix_start - 1], caps_surnames=rules and suffix_start < len(tokens)
        )
        and not (rules and suffix_start == len(tokens) and _is_caps_name_end(tokens))
    ):
        initials = "".join(c for c in tokens[suffix_start - 1] if c.isalpha())
        if not initials or not all(c.isupper() for c in initials):
            break
        suffix_start -= 1
    if suffix_start == len(tokens) or suffix_start == 0:
        return None
    family = " ".join(tokens[:suffix_start]).strip()
    return family or None


def _expand_lost_vancouver_commas(part: str, *, rules: bool) -> list[str]:
    """Split a comma-less Vancouver run only when every resulting piece has trailing initials.

    Avoids mistaking a dotless middle initial in given-first order
    (``Alice B Carter and Carl Davis``) for a Vancouver ``Family Initials`` entry.
    """
    split_parts = [
        name.strip() for name in _LOST_COMMA_RE.sub(r"\1,", part).split(",") if name.strip()
    ]
    if len(split_parts) <= 1:
        return [part]
    if all(
        (rules and _ET_AL_RE.fullmatch(sub.rstrip(".")))
        or _vancouver_family(sub, rules=rules) is not None
        for sub in split_parts
    ):
        return split_parts
    return [part]


def extract_families(authors_str: str | None, *, rules: bool = False) -> list[str]:
    """Best-effort APA-style author parsing — returns family names in order.

    Handles APA "Family, J. A., Family, J., & Family, J." patterns plus
    multi-word names ("Della Sala", "van der Vyver"), hyphenated names
    ("Fei-Fei"), continuation dots ". . ." and "and"/"&" connectors.

    With *rules* (a run with no LLM, see ``match_with_candidates``) a surname
    printed in capitals is read as one (``_is_initials``, ``_is_caps_family``),
    and a list of "Family Initials" may hold a few parts of another form: a
    study group, an "et al." before the last name.
    """
    authors_str = without_et_al(authors_str)
    if not authors_str:
        return []
    s = authors_str.strip().rstrip(".")
    s = re.sub(r"\.\s*\.\s*\.?", ",", s)
    s = re.sub(r"\s+&\s+", ", ", s)
    s = re.sub(r"\s+\band\b\s+", ", ", s)

    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        return []

    # Vancouver: ``Family Initials, Family Initials`` (commas or semicolons).
    # Detect this before the APA alternating ``Family, Initials`` walk.  Every
    # component must carry its own trailing initials so mixed/organizational
    # strings fall back to the established best-effort parser below.
    vancouver_source = re.sub(
        r"(?:[,;]\s*)?(?:(?:\.{2,}|…)\s*)?et\s+al\.?\s*$",
        "",
        authors_str,
        flags=re.IGNORECASE,
    )
    vancouver_parts = [p.strip() for p in re.split(r"[,;]", vancouver_source) if p.strip()]
    vancouver_parts = [
        name
        for part in vancouver_parts
        for name in _expand_lost_vancouver_commas(part, rules=rules)
    ]
    vancouver_families: list[str] = []
    others = 0
    for part in vancouver_parts:
        cleaned = re.sub(r"^(?:and|&)\s+", "", part, flags=re.IGNORECASE)
        if rules:
            if _ET_AL_RE.fullmatch(cleaned.rstrip(".")):
                continue
            cleaned = _GENERATION_RE.sub("", cleaned)
        family = _vancouver_family(part, rules=rules)
        if family is None:
            if not rules or not vancouver_families:
                vancouver_families = []
                break
            others += 1
            family = " ".join(cleaned.rstrip(".").split()).strip()
            if not family:
                vancouver_families = []
                break
        vancouver_families.append(family)
    if vancouver_families and 2 * others <= len(vancouver_families):
        return vancouver_families

    families: list[str] = []
    i = 0
    while i < len(parts):
        cur = parts[i]
        following = parts[i + 1] if i + 1 < len(parts) else None
        if rules and (in_front := _INITIALS_FIRST_RE.match(cur)):
            families.append(cur[in_front.end() :])
            i += 1
            continue
        if _is_initials(cur, caps_surnames=rules) and not (
            rules and _is_caps_family(cur, following, last=i + 2 == len(parts))
        ):
            i += 1
            continue
        families.append(cur)
        if i + 1 < len(parts) and _is_initials(parts[i + 1], caps_surnames=rules):
            i += 2
        else:
            i += 1
    return families


# Lowercase surname particles ("van der Toorn", "de la Cruz"). Whitelist —
# "and", "of", "to" must NOT be treated as particles.
_NAME_PARTICLES = frozenset(
    {
        "van",
        "der",
        "den",
        "von",
        "de",
        "del",
        "della",
        "di",
        "da",
        "du",
        "la",
        "le",
        "el",
        "al",
        "ten",
        "ter",
        "bin",
        "ben",
    }
)

# English stop-words that look like family names but aren't.
_STOP_WORDS = frozenset(
    {
        "In",
        "And",
        "The",
        "See",
        "But",
        "For",
        "Also",
        "Cf",
        "However",
        "Although",
        "Findings",
        "Then",
        "When",
        "While",
        "Since",
        "Because",
        "Though",
        "First",
        "Second",
        "Third",
        "Recent",
        "Recently",
        "Indeed",
        "Furthermore",
        "Moreover",
        "Additionally",
        "Specifically",
        "Conversely",
        "By",
        "Of",
        "At",
        "On",
        "Per",
        "Via",
        "Such",
        "These",
        "Those",
        "This",
        "That",
    }
)


# ASCII apostrophe (U+0027), left single quote (U+2018), right single quote (U+2019).
_APOS = chr(0x27) + chr(0x2018) + chr(0x2019)

# Trailing possessive: apostrophe (any variant) followed by optional ‘s’, at end of string.
_POSSESSIVE_RE = re.compile("[" + _APOS + "]s?$")


# Footnote and equal-contribution marks a reference list prints before a name.
_LEADING_NON_WORD_RE = re.compile(r"^\W+")
# The text layer and OCR print one name's apostrophe differently ("O'Brien",
# "O’Brien"), within one paper too.
_APOS_FOLD = str.maketrans({"‘": "'", "’": "'"})


def _family_key(family: str, *, rules: bool = False) -> str:
    """Normalize a family name for matching.

    Strips trailing possessive ``’s`` / ``’s`` / ``‘s``
    ("Perruchet’s" -> "perruchet", "Andersson’s" -> "andersson"),
    trailing lone apostrophes, trailing punctuation, a "Jr" or "III", and
    lowercases. With *rules*, also leading marker characters ("*Berg", "†Berg").
    """
    s = _GENERATION_RE.sub("", family.strip())
    if rules:
        s = _LEADING_NON_WORD_RE.sub("", s)
    s = s.rstrip(",.").lower().translate(_APOS_FOLD)
    s = _POSSESSIVE_RE.sub("", s)
    # Citations often omit reference-list diacritics (Garcia vs García). Keep
    # the displayed family untouched, but compare on a decomposed ASCII key.
    return "".join(
        char for char in unicodedata.normalize("NFKD", s) if not unicodedata.combining(char)
    )


def _family_keys_for(family: str, *, rules: bool = False) -> set[str]:
    """All match-keys for a family name. Multi-word names also index under
    their last token so a candidate ``Toorn`` can match a ref ``van der Toorn``,
    and a given-first name whose surname matches a lowercase particle spelling
    (e.g. ``Minh Le``, ``Wei Du``) still indexes under that title-cased surname.
    """
    raw_parts = _GENERATION_RE.sub("", family.strip()).rstrip(",.").split()
    base = _family_key(family, rules=rules)
    if not base:
        return set()
    keys = {base}
    parts = base.split()
    if len(parts) > 1:
        last = parts[-1]
        raw_last = raw_parts[-1] if raw_parts else ""
        if last not in _NAME_PARTICLES or (raw_last[:1].isupper() and not raw_last.isupper()):
            keys.add(last)
    return keys


# ---------------------------------------------------------------------------
# Reference index
# ---------------------------------------------------------------------------


def _fold(text: str | None) -> str:
    """Lowercase and strip diacritics, for comparing printed strings."""
    return "".join(
        char
        for char in unicodedata.normalize("NFKD", (text or "").lower())
        if not unicodedata.combining(char)
    )


def _whole_name_words(text: str | None) -> tuple[str, ...]:
    """The words of a name, folded, without "and" (or "&") and "the"."""
    words = re.findall(r"[^\W_]+", _fold(text))
    return tuple(word for word in words if word not in ("and", "the"))


@dataclass(frozen=True)
class _RefIdx:
    bib_id: int
    year: int | None
    year_suffix: str | None
    families: tuple[str, ...]
    is_in_press: bool
    family_key_sets: tuple[frozenset[str], ...]
    # Authors, year and the whole title, folded: two entries with the same key
    # are one work listed twice unless the volume or pages they print differ
    # (``_is_same_work``). None when the entry prints no author or no title, so
    # nothing vouches that it is a repeat.
    duplicate_key: tuple[str, int | None, str] | None = None
    authors: str | None = None
    # The words of the whole author string, or of the title that stands in its
    # place (``_whole_name_words``)
    whole_name: tuple[str, ...] = ()
    entry: PaperReference | None = None
    # Whether the printed author list ends in "et al."
    shortened: bool = False

    @property
    def author_count(self) -> int:
        """How many authors the work has: a list that "et al." closes stands for
        three or more, and for more than it names."""
        named = len(self.family_key_sets)
        return max(named + 1, 3) if self.shortened else named


_NON_WORD_RE = re.compile(r"[\W_]+")
# What tells two entries with the same authors, year and title apart: the
# issues of a series, the parts of a work, the editions of a book
_WORK_FIELDS = ("volume", "issue", "first_page", "last_page", "edition", "version")
# How much of two titles must agree for one work printed in other words ("vs.", "versus")
_SAME_TITLE_RATIO = 0.9
# Minimum folded alphanumeric length for an informative title (blocks empty / trivial
# placeholders from getting a spurious SequenceMatcher ratio of 1.0).
_MIN_TITLE_ALNUM = 4
_CONTAINER_GLOSS_RE = re.compile(r"\([^)]*\)")
_CONTAINER_STOPWORDS = frozenset({"of", "the", "and", "in", "for", "on"})


def _folded_alnum(text: str | None) -> str:
    """The letters and digits of ``text``, lowercased and without diacritics."""
    return _NON_WORD_RE.sub("", _fold(text))


def _canonical_doi(doi: str | None) -> str:
    """Normalized bare DOI (lowercased, preserving suffix punctuation), or ``""``."""
    cleaned = normalize_doi(doi)
    return cleaned.lower() if cleaned else ""


def _doi_key_for_conflict(doi: str | None) -> str:
    """DOI representation for conflict detection (preserves punctuation even on raw strings)."""
    if not doi or not doi.strip():
        return ""
    return _canonical_doi(doi) or re.sub(r"\s+", "", doi).lower()


def _container_tokens(text: str | None) -> list[str]:
    """Folded significant tokens of a journal/book container."""
    folded = _fold(text).replace("&amp;", " and ").replace("&", " and ")
    return [t for t in re.split(r"[^\w]+", folded) if t and t not in _CONTAINER_STOPWORDS]


def _token_abbreviates(short: str, long: str) -> bool:
    """Whether *short* can be an ISO 4 truncation or contraction of *long*."""
    if short == long:
        return True
    if not short or not long or len(short) > len(long):
        return False
    if short.isdigit() or long.isdigit() or (len(short) == 1 and len(long) == 1):
        return False
    if long.startswith(short):
        return True
    if len(short) < 3 or short[0] != long[0]:
        return False
    rest = iter(long)
    return all(ch in rest for ch in short)


def _container_token_lists_match(ta: list[str], tb: list[str]) -> bool:
    """Whether two non-empty container token lists represent the same venue."""
    if ta == tb:
        return True
    short, long = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    if len(short) == 1 and len(long) > 1 and short[0] == "".join(t[0] for t in long):
        return True
    if len(ta) != len(tb):
        return False
    return all(
        _token_abbreviates(x, y) or _token_abbreviates(y, x) for x, y in zip(ta, tb, strict=True)
    )


def _containers_compatible(a: str | None, b: str | None) -> bool:
    """Whether two containers are compatible (same journal, abbreviation, or one omitted)."""
    variants_a = [
        tokens
        for raw in (
            a or "",
            _CONTAINER_GLOSS_RE.sub(" ", a or ""),
            (a or "").partition(":")[0],
        )
        if (tokens := _container_tokens(raw))
    ]
    variants_b = [
        tokens
        for raw in (
            b or "",
            _CONTAINER_GLOSS_RE.sub(" ", b or ""),
            (b or "").partition(":")[0],
        )
        if (tokens := _container_tokens(raw))
    ]
    if not variants_a or not variants_b:
        return True
    return any(_container_token_lists_match(ta, tb) for ta in variants_a for tb in variants_b)


def _is_informative_title(folded_title: str) -> bool:
    """Whether a folded alphanumeric title carries enough signal to identify a work."""
    return len(folded_title) >= _MIN_TITLE_ALNUM and any(ch.isalpha() for ch in folded_title)


def _is_same_work(a: PaperReference, b: PaperReference) -> bool:
    """Whether two entries that print one title are one work: no field both print differs."""
    for name in _WORK_FIELDS:
        printed_a, printed_b = (
            _folded_alnum(getattr(a, name, None)),
            _folded_alnum(getattr(b, name, None)),
        )
        if printed_a and printed_b and printed_a != printed_b:
            return False
    doi_a, doi_b = _doi_key_for_conflict(a.doi), _doi_key_for_conflict(b.doi)
    if doi_a and doi_b and doi_a != doi_b:
        return False
    canon_a = _canonical_doi(a.doi)
    same_doi = bool(canon_a) and canon_a == _canonical_doi(b.doi)
    return same_doi or _containers_compatible(a.container, b.container)


def _is_listed_again(a: PaperReference, b: PaperReference) -> bool:
    """Whether two entries of one first author and year print one work in other words.

    "Flexibility vs. efficiency?" and "Flexibility versus efficiency?" are one work when both
    print the same normalized DOI, or the same volume and first page in compatible containers,
    and nothing that differs.
    """

    def same(field: str) -> bool:
        printed = _folded_alnum(getattr(a, field, None))
        return bool(printed) and printed == _folded_alnum(getattr(b, field, None))

    doi_a = _canonical_doi(a.doi)
    same_doi = bool(doi_a) and doi_a == _canonical_doi(b.doi)
    same_locator = (
        same("volume") and same("first_page") and _containers_compatible(a.container, b.container)
    )
    if not (same_doi or same_locator) or not _is_same_work(a, b):
        return False
    first, second = _folded_alnum(a.title), _folded_alnum(b.title)
    if not (_is_informative_title(first) and _is_informative_title(second)):
        return False
    return (
        re.findall(r"\d+", first) == re.findall(r"\d+", second)
        and SequenceMatcher(None, first, second, autojunk=False).ratio() >= _SAME_TITLE_RATIO
    )


def _build_ref_index(
    references: list[PaperReference], *, rules: bool = False
) -> tuple[
    list[_RefIdx],
    dict[tuple[int | None, str | None], list[_RefIdx]],
    list[_RefIdx],
]:
    """Build (refs, year_suffix_index, in_press_refs) from PaperReference list.

    With *rules*, a work listed twice (the same authors, year and whole title,
    and no volume or page that differs) is indexed once, under its first
    entry: a citation of it is not ambiguous. Entries that print different
    year suffixes ("2018a", "2018b") stay apart, since a citation names one of
    them by its suffix. Names are
    read as ``extract_families`` and ``_family_key`` read them with *rules*.
    """
    refs: list[_RefIdx] = []
    in_press: list[_RefIdx] = []
    by_year: dict[tuple[int | None, str | None], list[_RefIdx]] = defaultdict(list)
    listed: dict[tuple[tuple[str, int | None, str], str | None], list[PaperReference]] = {}
    for r in references:
        is_in_press = bool(getattr(r, "is_in_press", False) or r.year == 0)
        year = None if r.year in (0, None) else r.year
        # A book without authors is cited by its editors.
        listed_authors = without_et_al(r.authors)
        names = listed_authors or r.editors
        families = tuple(extract_families(names, rules=rules))
        authors, title = _folded_alnum(listed_authors), _folded_alnum(r.title)
        whole_name = _whole_name_words(names or r.title)
        if families and whole_name != _whole_name_words(" ".join(families)):
            whole_name = ()  # a person's: the initials are not in the citation
        idx = _RefIdx(
            bib_id=r.bib_id,
            year=year,
            year_suffix=r.year_suffix,
            families=families,
            is_in_press=is_in_press,
            family_key_sets=tuple(frozenset(_family_keys_for(f, rules=rules)) for f in families),
            duplicate_key=(
                (authors, year, title)
                if rules and authors and _is_informative_title(title)
                else None
            ),
            authors=names,
            whole_name=whole_name,
            entry=r,
            shortened=bool(listed_authors) and listed_authors != r.authors,
        )
        refs.append(idx)
        if idx.duplicate_key is not None:
            twins = listed.setdefault((idx.duplicate_key, idx.year_suffix), [])
            if any(_is_same_work(r, twin) for twin in twins):
                continue
            twins.append(r)
        by_year[(idx.year, idx.year_suffix)].append(idx)
        if is_in_press:
            in_press.append(idx)
    return refs, by_year, in_press


# ---------------------------------------------------------------------------
# Candidate span extraction
# ---------------------------------------------------------------------------

_YEAR_RE = re.compile(r"\b(?P<year>\d{4})(?P<suffix>[a-z])?\b")
# A long group can contain dozens of short works. Limit a single citation
# below after splitting on the separators, not the entire parenthesis. An
# abbreviation or non-year qualifier in parentheses of its own is part of the
# group: "(see the Behavioral Trials (ORBIT) model; Czajkowski, 2015)",
# "(see Study 1 (N = 45); Smith, 2020)", "(Experiment 2; Smith, 2020)".
# Nested parens containing a 4-digit publication year are excluded so
# narrative citations inside parentheticals ("(as Smith (2010) and ...)")
# continue to flow through the narrative matcher.
_PAREN_CHUNK_RE = re.compile(
    r"\(((?:[^()]|\((?![^()]*(?<!\d)(?:1[5-9]|20)\d{2}(?!\d))[^()]*+\))++)\)"
)
_YEAR_PAREN_RE = re.compile(r"\(\s*(\d{4})([a-z])?\s*\)")
# Year at the OPEN of a paren, allowing trailing content: "(2010; Study 1)",
# "(2010, p. 5)", "(2010a, 2010b)", "(1954/2004)". Does NOT match
# "(Smith, 2010)" (author first).
_YEAR_PAREN_OPEN_RE = re.compile(r"\(\s*(\d{4})([a-z])?(?=[\s;,:/)])")
# Additional year tokens inside the same paren (e.g. "2010b" in "(2010a, 2010b)").
# Plausible publication years (1500-2099) — covers classical citations like
# Darwin (1859) while avoiding sample sizes ("n=2500") inside a citation paren.
_EXTRA_YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20\d{2})([a-z])?\b")
# A bare suffix after a suffixed year cites another work of that year: the "b"
# of "2020a, b", "2020a,b", "2020a b", "2020b and c". Only where the letter ends
# the citation or the list ("p. 5", "n = 12" and "a review" are not suffixes).
_SUFFIX_CONTINUATION_RE = re.compile(
    r"(?:\s*,?\s*(?:and|&)\s*|\s*,\s*|\s+)([a-z])(?=\s*(?:[,;)\]&]|and\b|$))"
)
# Nothing but years: "2015b", "2017, 2019".
_BARE_YEARS_RE = re.compile(
    r"(?:1[5-9]|20)\d{2}[a-z]?(?:(?:,\s*|\s(?:and|&)\s)(?:1[5-9]|20)\d{2}[a-z]?)*"
)
_IN_PRESS_RE = re.compile(r"\b(" + IN_PRESS_LABEL + r")\b", re.IGNORECASE)
# "(American Diabetes Association, n.d.)": a work without a year.
_NO_DATE_RE = re.compile(r"\bn\.\s?d\.")
_IN_PRESS_PAREN_RE = re.compile(r"\(\s*(" + IN_PRESS_LABEL + r")\s*\)", re.IGNORECASE)

# In a family-first byline the cited name is at the *start* of an
# unsegmented full name. Require a year and verify all surnames in order
# before treating these short runs of ideographs as author names.
_HAN_FAMILY = r"[\u3400-\u9fff々]{1,4}?"
_HAN_NAMES = rf"{_HAN_FAMILY}(?:\s*[・、，,]\s*{_HAN_FAMILY}){{0,15}}"
_HAN_CITE_RE = re.compile(
    rf"(?:[（(]\s*(?P<inner>{_HAN_NAMES})(?:\s*(?P<others>他|等))?[\s,，]+"
    rf"|(?<![\u3400-\u9fff々・])(?P<outer>{_HAN_NAMES})\s*[（(]\s*)"
    r"(?P<year>1[5-9]\d{2}|20\d{2})(?P<suffix>[a-z])?\s*[)）]"
)
_UPPER_LATIN_CLS = r"[A-Z\u00C0-\u00D6\u00D8-\u00DE\u0100-\u024F\u1E00-\u1EFF]"
_SENTENCE_BOUNDARY_RE = re.compile(r"[.!?]\s+(?=" + _UPPER_LATIN_CLS + ")")

# Character class fragment covering Latin-extended letters plus all apostrophe variants.
# NOTE: byte-identical to bibr.utils.text.NAME_CHAR_CLS. Unify with it in the
# deferred Task 1b — left separate for now because this feeds LIVE in-text
# citation matching and there is no xref P/R/F1 gate yet to catch a recall shift.
_NAME_CHAR_CLS = "[a-zA-ZÀ-ɏḀ-ỿ" + _APOS + r"\-]"

_PARTICLES_PAT = "|".join(sorted(_NAME_PARTICLES, key=len, reverse=True))
_CAPITALIZED_FAMILY_PAT = _UPPER_LATIN_CLS + _NAME_CHAR_CLS + "+"
_APOSTROPHE_PARTICLE_FAMILY_PAT = "[dDlL][" + _APOS + "]" + _UPPER_LATIN_CLS + _NAME_CHAR_CLS + "*"
_FAMILY_HEAD_PAT = "(?:" + _CAPITALIZED_FAMILY_PAT + "|" + _APOSTROPHE_PARTICLE_FAMILY_PAT + ")"
_FAMILY_PHRASE_PAT = (
    "(?:(?:\\b(?:"
    + _PARTICLES_PAT
    + ")\\s+){1,3})?"
    + _FAMILY_HEAD_PAT
    + "(?:\\s+"
    + _CAPITALIZED_FAMILY_PAT
    + ")?"
)
# "and colleagues", "y cols.", "e col.", "et coll.", "und Kollegen", "e.a.",
# "dkk.", "ve ark.", "и др.": "et al." in other words and languages.
_AND_OTHERS_PAT = (
    r"(?:and\s+(?:colleagues|others|co-?authors|co-?workers)"
    r"|y\s+(?:cols?|colaboradores|otros)"
    r"|e\s+(?:coll?s?|colaboradores|collaboratori|outros|altri)"
    r"|et\s+(?:coll?|collab\.?|autres)"
    r"|und\s+(?:kollegen|mitarbeiter|andere)"
    r"|u\.\s?a"
    r"|en\s+(?:collega[\u2019']?s|anderen)"
    r"|e\.\s?a"
    r"|dkk"
    r"|ve\s+ark"
    r"|и\s+др"
    r")(?!\w)"
)
# "Zhang K. et al. (2025)", where another Zhang published in the same year.
_INITIALS_PAT = r"(?:,?\s+(?:" + _UPPER_LATIN_CLS + r"\.[\s\-]?){1,3}(?=,?\s*et\s+al))?"
_NARRATIVE_NAMES_PAT = (
    _FAMILY_PHRASE_PAT
    + _INITIALS_PAT
    + "(?:"
    + "(?:[,]\\s+"
    + _FAMILY_PHRASE_PAT
    + ")"
    + "|(?:[,]?\\s+(?:&|and)\\s+"
    + _FAMILY_PHRASE_PAT
    + ")"
    + "|(?:[,]?\\s+(?:et\\s+al|(?i:"
    + _AND_OTHERS_PAT
    + "))\\.?)"
    + "){0,6}"
)
# "Smith et al.'s (2010)" and "Smith, (2010)" as well as "Smith (2010)".
_NARRATIVE_PREFIX_RE = re.compile(_NARRATIVE_NAMES_PAT + "(?:[" + _APOS + "]s)?,?\\s*$")
# A sentence connective followed by a comma can look like the first
# author in a list. Restrict this to narrative citations.
_LEAD_IN_RE = re.compile(
    r"(?:Similarly|Previously|Recently|Conversely|However|Moreover|Thus|Hence|Furthermore|"
    r"Additionally|Specifically|Recentemente|Anteriormente),\s+"
)
_FAMILY_MULTI_RE = re.compile(_FAMILY_PHRASE_PAT)

_WORK_NOUNS = (
    "account|analysis|article|book|essay|findings|framework|method|model|monograph|paper|"
    "publication|report|results|review|study|survey|theory|work"
)
_SEPARATED_POSSESSIVE_PREFIX_RE = re.compile(
    r"(?P<name>" + _NARRATIVE_NAMES_PAT + r")[" + _APOS + r"]s?\s+"
    r"(?P<bridge>(?:(?:[A-Za-zÀ-ɏ-]+)\s+){0,6}(?i:" + _WORK_NOUNS + r"))\s*$"
)


# What shows that a common word is an author's name: "First et al.", "First & Gibbon".
_AFTER_NAME_RE = re.compile(r"[\s,]*(?:et[\s.,]*al\b|(?:&|and\b)\s*" + _UPPER_LATIN_CLS + ")")


def _extract_families_from_span(span: str) -> list[str]:
    """Pull family-name tokens out of a candidate span (before year)."""
    span = _YEAR_RE.split(span, maxsplit=1)[0]
    out: list[str] = []
    for match in _FAMILY_MULTI_RE.finditer(span):
        t = match.group().strip().rstrip(",.")
        if not t:
            continue
        words = t.split()
        while len(words) > 1 and words[0] in _STOP_WORDS:
            words = words[1:]
        if not words:
            continue
        family_words = [
            word
            for word in words
            if word[:1].isupper() or re.match(r"^[dDlL][" + _APOS + r"][A-Z]", word)
        ]
        if not family_words or (
            all(word in _STOP_WORDS for word in family_words)
            and not _AFTER_NAME_RE.match(span, match.end())
        ):
            continue
        out.append(" ".join(words))
    return out


@dataclass
class _Candidate:
    text_id: int
    start: int
    end: int
    raw: str
    year: int | None  # None means in-press / forthcoming, or "n.d."
    year_suffix: str | None
    families: list[str]
    has_et_al: bool
    is_in_press: bool = False
    surface_kind: str = "standard"
    # Whether only the year follows the last family cited, so that nothing
    # says the work has more authors than are named
    bare: bool = True
    # The words of a listed whole name (``_RefIdx.whole_name``) the names end in
    whole_name: tuple[str, ...] = ()
    # The initials printed before the names of a citation in running text ("X. Zhang et al.")
    initials: str = ""


# "et al." as the papers print it. A citation with this after its family cites
# a work of several authors, and the exact spelling is not the same in any two
# of them.
_ET_AL_RE = re.compile(r"(?<!\w)et[\s.,\-\u2010\u2011]*al(?!\w)", re.IGNORECASE)
_AND_OTHERS_RE = re.compile(r"(?<!\w)" + _AND_OTHERS_PAT, re.IGNORECASE)


def _has_et_al(text: str, *, rules: bool = False) -> bool:
    """Whether a citation's names are followed by "et al." or its equivalent.

    The literal "et al" only, unless *rules*: "et. al.", "etal", a non-breaking
    space or a line break inside it, "and colleagues" and the same in other
    languages.
    """
    if not rules:
        return "et al" in text.lower()
    return bool(_ET_AL_RE.search(text) or _AND_OTHERS_RE.search(text))


def _is_bare(before_year: str) -> bool:
    """Whether the text before a citation's year ends with its last family.

    "(Smith, 2010)" and "Smith (2010)" do; "(Smith et. al., 2010)", "Smith and
    colleagues (2010)" and "Smith J (2010)" have more words after the name,
    which may say the work has more authors than are named.
    """
    last_end = None
    for match in _FAMILY_MULTI_RE.finditer(before_year):
        last_end = match.end()
    if last_end is None:
        return False
    return re.search(r"[^\W\d_]", before_year[last_end:]) is None


def _suffixes(text: str, end: int, suffix: str | None) -> list[str | None]:
    """A year's suffix and the bare suffixes printed after it, in order, each
    later in the alphabet than the one before: "2020a, b" gives ``a, b``."""
    suffixes: list[str | None] = [suffix]
    last = suffix
    while last is not None and (m := _SUFFIX_CONTINUATION_RE.match(text, end)):
        if m.group(1) <= last:
            break
        last = m.group(1)
        suffixes.append(last)
        end = m.end()
    return suffixes


_WORK_SEPARATOR_RE = re.compile(r"(?:[,:]\s*|[,\s](?:and|&|see(?: also)?|in)\s+)\Z")


def _parenthetical_parts(chunk: str) -> list[str]:
    """Split cited works, keeping coauthors and repeated years together.

    A comma between years can introduce a new byline, as in "Lee 2005,
    Chen and Shah 2010", and so can "see" or "in" ("Lee 2005, as cited in
    Shah 2010"). Look backwards from the next year so a qualifier such as
    "with infants" can follow the previous one. Require a complete name
    phrase so repeated years, suffixes and page numbers stay intact.
    """
    parts = []
    for part in chunk.split(";"):
        start = 0
        if "," in part or " and " in part or " & " in part:
            previous = None
            for year in _EXTRA_YEAR_RE.finditer(part):
                if previous is not None and year.start() - previous <= 180:
                    between = part[previous : year.start()].rstrip(" ,")
                    names = _NARRATIVE_PREFIX_RE.search(between)
                    if (
                        names
                        and _WORK_SEPARATOR_RE.search(between, 0, names.start())
                        and _extract_families_from_span(names.group())
                    ):
                        parts.append(part[start:previous])
                        start = previous + names.start()
                previous = year.end()
                if year.group(2):
                    while suffix := _SUFFIX_CONTINUATION_RE.match(part, previous):
                        previous = suffix.end()
        parts.append(part[start:])
    return parts


# What a longer name or a list of authors prints before its last name.
_NAME_BEFORE_RE = re.compile(
    r"(?:&|\band|\b([^\W\d_][\w'’.\-]*)(?:\s+(?:of|for))?),?\s+(?:[Tt]he\s+)?$"
)


def _is_named_before(text: str) -> bool:
    """Whether *text* ends in "&", "and" or a capitalised word that opens no sentence."""
    before = _NAME_BEFORE_RE.search(text)
    return before is not None and (
        before[1] is None or (before[1][0].isupper() and before[1].lower() not in _OPENER_WORDS)
    )


def _listed_whole_name(
    text: str, listed: Collection[tuple[str, ...]], *, least: int = 2
) -> tuple[str, ...]:
    """The name in *listed*, of *least* words or more, that *text* ends with.

    The end of a longer name ("NSW Department of Health") and the last of
    several authors ("Prince & World Health Organization") are not it.
    """
    words = [
        (word, match.start())
        for match in re.finditer(r"[^\W_]+", text)
        for word in _whole_name_words(match.group())
    ]
    for i in range(len(words) - least + 1):
        name = tuple(word for word, _start in words[i:])
        if name in listed and not _is_named_before(text[: words[i][1]]):
            return name
    return ()


def _find_candidates(
    text: str,
    text_id: int,
    *,
    rules: bool = False,
    whole_names: Collection[tuple[str, ...]] = (),
) -> list[_Candidate]:
    """Walk a sentence; return all parenthetical + narrative citation candidates.

    *rules* reads "et al." in more of the ways it is written and notes whether
    a citation is bare (``_Candidate.bare``). *whole_names* are the names of the
    references (``_RefIdx.whole_name``): a citation that ends in one of them
    names that body, however its words are written.
    """
    out: list[_Candidate] = []

    if rules and ("(" in text or "（" in text):
        for match in _HAN_CITE_RE.finditer(text):
            out.append(
                _Candidate(
                    text_id=text_id,
                    start=match.start(),
                    end=match.end(),
                    raw=match.group(),
                    year=int(match["year"]),
                    year_suffix=match["suffix"],
                    families=re.split(r"\s*[・、，,]\s*", match["inner"] or match["outer"]),
                    has_et_al=bool(match["others"]),
                    surface_kind="family-first",
                )
            )

    for m in _PAREN_CHUNK_RE.finditer(text):
        chunk = m.group(1)
        chunk_cursor = 0
        parts = _parenthetical_parts(chunk)
        names = ""
        for sub in parts:
            sub = sub.strip()
            names_before, names = names, ""
            if not sub or len(sub) > 500:
                continue

            in_press = bool(_IN_PRESS_RE.search(sub))
            years = list(_YEAR_RE.finditer(sub))
            # Without a year only the whole name says enough.
            undated: tuple[str, ...] = ()
            if no_date := _NO_DATE_RE.search(sub):
                undated = _listed_whole_name(sub[: no_date.start()], whole_names, least=1)
            if not years and not in_press and not undated:
                continue
            # "(Lee et al., 2015a; 2015b)": a year alone is another work of the
            # names right before it.
            if _BARE_YEARS_RE.fullmatch(sub):
                names = names_before
            else:
                names = sub[: years[0].start()] if years else sub
            families = _extract_families_from_span(names)
            whole_name = _listed_whole_name(names, whole_names)
            if len(parts) > 1:
                relative = m.group(1).find(sub, chunk_cursor)
                chunk_cursor = max(relative, chunk_cursor) + len(sub)
                start = m.start(1) + max(relative, 0)
                end = start + len(sub)
            else:
                start, end = m.start(), m.end()
            raw_span = text[start:end]
            if undated:
                out.append(
                    _Candidate(
                        text_id=text_id,
                        start=start,
                        end=end,
                        raw=raw_span,
                        year=None,
                        year_suffix=None,
                        families=[],
                        has_et_al=False,
                        whole_name=undated,
                    )
                )
            if not families and not whole_name:
                continue
            if years:
                et_al = _has_et_al(names, rules=rules)
                bare = _is_bare(names)
                for ym in years:
                    for suffix in _suffixes(sub, ym.end(), ym.group("suffix")):
                        out.append(
                            _Candidate(
                                text_id=text_id,
                                start=start,
                                end=end,
                                raw=raw_span,
                                year=int(ym.group("year")),
                                year_suffix=suffix,
                                families=families,
                                has_et_al=et_al,
                                bare=bare,
                                whole_name=whole_name,
                            )
                        )
            elif in_press:
                out.append(
                    _Candidate(
                        text_id=text_id,
                        start=start,
                        end=end,
                        raw=raw_span,
                        year=None,
                        year_suffix=None,
                        families=families,
                        has_et_al=_has_et_al(sub, rules=rules),
                        is_in_press=True,
                        bare=_is_bare(_IN_PRESS_RE.split(sub, maxsplit=1)[0]),
                        whole_name=whole_name,
                    )
                )

    # Narrative: walk every "(YYYY...)" paren where the year comes first,
    # allowing trailing content like "(2010; Study 1)" or "(2010a, 2010b)".
    depth = 0
    depth_pos = 0
    for ym in _YEAR_PAREN_OPEN_RE.finditer(text):
        pos = ym.start()
        if pos > depth_pos:
            depth += text.count("(", depth_pos, pos) - text.count(")", depth_pos, pos)
            depth_pos = pos
        # Allow one level of nesting: a "(YYYY" at depth 1 is an inner work of a
        # group cite "(Salter et al. (1969), Caves (1992), ...)". Deeper nesting is
        # pathological, and ordinary asides "(... (n=2500))" carry no "(YYYY" so
        # never reach here.
        if depth > 1:
            continue
        lookback_start = max(0, ym.start() - 120)
        search_region = text[lookback_start : ym.start()]
        last_boundary = -1
        for bm in _SENTENCE_BOUNDARY_RE.finditer(search_region):
            preceding = search_region[: bm.start()].rstrip()
            if preceding.endswith("et al"):
                continue
            last_boundary = bm.end()
        if last_boundary > 0:
            search_region = search_region[last_boundary:]
        pm = _NARRATIVE_PREFIX_RE.search(search_region)
        surface_kind = "standard"
        if pm is None:
            pm = _SEPARATED_POSSESSIVE_PREFIX_RE.search(search_region)
            surface_kind = "separated_possessive"
        if pm is None:
            continue
        prefix = (
            pm.group("name").strip()
            if surface_kind == "separated_possessive"
            else pm.group(0).strip()
        )
        if not prefix:
            continue
        lead = _LEAD_IN_RE.match(prefix) if rules and surface_kind == "standard" else None
        if lead:
            prefix = prefix[lead.end() :]
        families = _extract_families_from_span(prefix)
        if not families:
            continue
        close = text.find(")", ym.start())
        prefix_start = (
            lookback_start + last_boundary + pm.start()
            if last_boundary > 0
            else lookback_start + pm.start()
        )
        if lead:
            prefix_start += lead.end()
        span_end = close + 1 if close != -1 else ym.end()
        initials = _INITIALS_BEFORE_RE.search(text[max(0, prefix_start - 12) : prefix_start])
        # The years of these names end where another work is named: "Smith
        # (2008, as cited in Jones, 2024)".
        paren_body = ""
        for part in _parenthetical_parts(text[ym.start() : span_end]):
            if paren_body and _EXTRA_YEAR_RE.search(part) and _extract_families_from_span(part):
                break
            paren_body += part + ";"
        seen_years: set[tuple[int, str | None]] = set()
        for yr in _EXTRA_YEAR_RE.finditer(paren_body):
            for suffix in _suffixes(paren_body, yr.end(), yr.group(2)):
                key = (int(yr.group(1)), suffix)
                if key in seen_years:
                    continue
                seen_years.add(key)
                out.append(
                    _Candidate(
                        text_id=text_id,
                        start=prefix_start,
                        end=span_end,
                        raw=text[prefix_start:span_end],
                        year=int(yr.group(1)),
                        year_suffix=suffix,
                        families=families,
                        has_et_al=_has_et_al(prefix, rules=rules),
                        surface_kind=surface_kind,
                        bare=surface_kind == "standard" and _is_bare(prefix),
                        whole_name=_listed_whole_name(search_region, whole_names),
                        initials=initials.group().strip() if initials else "",
                    )
                )

    # Narrative in-press: "Smith (in press)".
    depth = 0
    depth_pos = 0
    for ipm in _IN_PRESS_PAREN_RE.finditer(text):
        pos = ipm.start()
        if pos > depth_pos:
            depth += text.count("(", depth_pos, pos) - text.count(")", depth_pos, pos)
            depth_pos = pos
        if depth > 0:
            continue
        lookback_start = max(0, ipm.start() - 120)
        search_region = text[lookback_start : ipm.start()]
        last_boundary = -1
        for bm in _SENTENCE_BOUNDARY_RE.finditer(search_region):
            preceding = search_region[: bm.start()].rstrip()
            if preceding.endswith("et al"):
                continue
            last_boundary = bm.end()
        if last_boundary > 0:
            search_region = search_region[last_boundary:]
        pm = _NARRATIVE_PREFIX_RE.search(search_region)
        if pm is None:
            continue
        prefix = pm.group(0).strip()
        families = _extract_families_from_span(prefix)
        if not families:
            continue
        out.append(
            _Candidate(
                text_id=text_id,
                start=(
                    lookback_start + last_boundary + pm.start()
                    if last_boundary > 0
                    else lookback_start + pm.start()
                ),
                end=ipm.end(),
                raw=text[
                    (
                        lookback_start + last_boundary + pm.start()
                        if last_boundary > 0
                        else lookback_start + pm.start()
                    ) : ipm.end()
                ],
                year=None,
                year_suffix=None,
                families=families,
                has_et_al=_has_et_al(prefix, rules=rules),
                is_in_press=True,
                bare=_is_bare(prefix),
            )
        )

    return out


def neighbours_in_section(
    sentences: Iterable[PaperSentence],
) -> Iterator[tuple[PaperSentence, PaperSentence]]:
    """Each sentence with the one before it in its section.

    Rows of other sections can stand in between: the keywords and dates at the
    foot of a title page interrupt its last sentence.
    """
    last: dict[int | None, PaperSentence] = {}
    for sent in sentences:
        if (before := last.get(sent.section_id)) is not None:
            yield before, sent
        last[sent.section_id] = sent


# The rows a citation group can run over: two page breaks and a figure between them.
_MAX_GROUP_ROWS = 4
# Two works or more up to the full stop, in a bracket that the paper never closes.
_UNCLOSED_GROUP_RE = re.compile(
    r"\((?:[^;]*(?<!\d)(?:1[5-9]|20)\d{2}[a-z]?\s*;)+[^;]*(?<!\d)(?:1[5-9]|20)\d{2}[a-z]?\s*\.\s*"
)


def _interrupted_groups(
    sentences: list[PaperSentence], *, rules: bool, whole_names: Collection[tuple[str, ...]] = ()
) -> dict[int, list[_Candidate]]:
    """Find complete works in citation groups interrupted by a paragraph break.

    PDF column and page boundaries can leave "(Lee, 2020;" on one row and
    "Shah, 2021)" on the next of the section. Match the group together, then
    restore each span to its own sentence. A work cut by the boundary belongs
    to the sentence that prints its year; with years on both sides it is left
    out.
    """
    fragments: dict[int, list[_Candidate]] = defaultdict(list)
    # The rows of the group left open in each section, from where to where it runs.
    unclosed: dict[int | None, list[tuple[PaperSentence, int, int]]] = {}
    for sent in sentences:
        if not sent.text:
            continue
        if rows := unclosed.pop(sent.section_id, None):
            close = sent.text.find(")")
            if "(" not in sent.text[: close if close >= 0 else None]:
                rows.append((sent, 0, close + 1 if close >= 0 else len(sent.text)))
                if close >= 0:
                    _read_group(rows, fragments, rules=rules, whole_names=whole_names)
                elif len(rows) < _MAX_GROUP_ROWS:
                    unclosed[sent.section_id] = rows
                    continue
        start = sent.text.rfind("(")
        if start >= 0 and ")" not in sent.text[start:]:
            rows = [(sent, start, len(sent.text))]
            if rules and _UNCLOSED_GROUP_RE.fullmatch(sent.text, start):
                _read_group(rows, fragments, rules=rules, whole_names=whole_names, close=")")
            else:
                unclosed[sent.section_id] = rows
    return fragments


def _read_group(
    rows: list[tuple[PaperSentence, int, int]],
    fragments: dict[int, list[_Candidate]],
    *,
    rules: bool,
    whole_names: Collection[tuple[str, ...]],
    close: str = "",
) -> None:
    """Add the works of one group to the *fragments* of the rows that print them.

    *close* is the bracket that the rows do not print.
    """
    group = " ".join(sent.text[start:end] for sent, start, end in rows) + close
    if not _EXTRA_YEAR_RE.search(group):
        return
    for cand in _find_candidates(group, rows[0][0].text_id, rules=rules, whole_names=whole_names):
        at = 0
        printed = []
        for sent, start, end in rows:
            first, last = max(cand.start, at), min(cand.end, at + end - start)
            if first < last and _EXTRA_YEAR_RE.search(group, first, last):
                printed.append((sent, first - at + start, last - at + start))
            at += end - start + 1
        if len(printed) == 1:
            sent, first, last = printed[0]
            fragments[sent.text_id].append(
                replace(
                    cand,
                    text_id=sent.text_id,
                    start=first,
                    end=last,
                    raw=sent.text[first:last],
                )
            )


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def _overlap_exact(cited: frozenset[str], listed: frozenset[str]) -> bool:
    """A cited family and a listed author share a match-key."""
    return not cited.isdisjoint(listed)


def _full_key(keys: frozenset[str]) -> str:
    """The key of the whole family name, from a set ``_family_keys_for`` built.

    The key of a multi-word name's last word, which the set also holds, is a
    tail of the whole name's, so the whole name's is the longest.
    """
    return max(keys, key=len, default="")


_NAME_WORD_SPLIT_RE = re.compile(r"[\s\-\u2010\u2011.]+")
# A prefix needs this many letters, so that "Li" never opens "Lindqvist" (it
# needs a word boundary besides, see ``_overlap_prefix``).
_PREFIX_MIN_LEN = 3


def _name_words(key: str) -> list[str]:
    return [word for word in _NAME_WORD_SPLIT_RE.split(key) if word]


def _compact(key: str) -> str:
    return "".join(_name_words(key))


_HYPHEN_RE = re.compile(r"[\-\u2010\u2011]+")
# A part of a hyphenated name needs this many letters to stand for the name.
_HYPHEN_PART_MIN_LEN = 4


def _is_part_of_hyphenated(name: str, whole: str) -> bool:
    """Whether ``name`` is one of the hyphen-joined parts of ``whole``."""
    parts = [part for part in _HYPHEN_RE.split(whole) if part]
    return (
        len(parts) > 1 and " " not in name and len(name) >= _HYPHEN_PART_MIN_LEN and name in parts
    )


def _overlap_prefix(cited: frozenset[str], listed: frozenset[str]) -> bool:
    """The whole cited family is the listed one printed with other spaces or
    hyphens, or its opening words: "Berg" reaches an entry parsed as the
    family "Berg Anna" (a "Family Given" order), and "Hernandez-Lopez" reaches
    "Hernandez Lopez". A double surname joined by a hyphen reaches either of
    its parts and is reached by it ("Hedman-Lagerlof" and "Lagerlof"). Never
    the opening *letters* of a longer name ("John" of "Johnson") and never the
    last word of a name ("Health Council" of "Ministry of Health"): those are
    other people and other bodies.
    """
    cited_key, listed_key = _full_key(cited), _full_key(listed)
    if not cited_key or not listed_key:
        return False
    if _compact(cited_key) == _compact(listed_key):
        return True
    if _is_part_of_hyphenated(cited_key, listed_key) or _is_part_of_hyphenated(
        listed_key, cited_key
    ):
        return True
    cited_words, listed_words = _name_words(cited_key), _name_words(listed_key)
    return (
        len(cited_words) < len(listed_words)
        and listed_words[: len(cited_words)] == cited_words
        and len(_compact(cited_key)) >= _PREFIX_MIN_LEN
    )


# A misspelt or differently transliterated family ("Kowalczyk" / "Kowalchyk"):
# both names this long and at least this similar. Short names differ by one
# letter and still belong to two people.
_FUZZY_MIN_LEN = 6
_FUZZY_MIN_RATIO = 0.86


def _overlap_fuzzy(cited: frozenset[str], listed: frozenset[str]) -> bool:
    """``_overlap_prefix``, or two long names spelt almost alike."""
    if _overlap_prefix(cited, listed):
        return True
    cited_key, listed_key = _compact(_full_key(cited)), _compact(_full_key(listed))
    if min(len(cited_key), len(listed_key)) < _FUZZY_MIN_LEN:
        return False
    matcher = SequenceMatcher(None, cited_key, listed_key)
    return (
        matcher.real_quick_ratio() >= _FUZZY_MIN_RATIO
        and matcher.quick_ratio() >= _FUZZY_MIN_RATIO
        and matcher.ratio() >= _FUZZY_MIN_RATIO
    )


_Overlap = Callable[[frozenset[str], frozenset[str]], bool]

# Capitalised words that open a sentence or title a name and are no part of it:
# a narrative citation read from "As Okafor (2020)" names "Okafor", not
# "As Okafor". The exact reading gets there through the key of the name's last
# word; the looser ones compare whole names and drop these instead.
_OPENER_WORDS = frozenset(word.lower() for word in _STOP_WORDS) | {
    "as",
    "according",
    "following",
    "like",
    "using",
    "from",
    "with",
    "after",
    "before",
    "under",
    "than",
    "versus",
    "vs",
    "dr",
    "prof",
    "professor",
    "mr",
    "mrs",
    "ms",
}


def _whole_name_keys(family: str) -> frozenset[str]:
    """The key of a cited family as printed, less the words that open the sentence."""
    words = _family_key(family).split()
    while len(words) > 1 and words[0] in _OPENER_WORDS:
        words = words[1:]
    return frozenset({" ".join(words)} if words else ())


@dataclass(frozen=True)
class _Reading:
    """A way of comparing a cited family with a listed author."""

    name: str
    # The keys a cited family is compared by
    cited_keys: Callable[[str], frozenset[str]]
    overlaps: _Overlap
    # Whether it places a citation only when one reference of the year fits
    only_one: bool = False


def _exact_keys(family: str) -> frozenset[str]:
    return frozenset(_family_keys_for(family))


_EXACT = _Reading("exact", _exact_keys, _overlap_exact)
# Looser ways to read a family name, tried in turn only when no listed author
# shares a match-key with the citation.
_LOOSE_READINGS = (
    _Reading("prefix", _whole_name_keys, _overlap_prefix),
    _Reading("fuzzy", _whole_name_keys, _overlap_fuzzy, only_one=True),
)


def _score_ref(
    ref: _RefIdx, cand: _Candidate, reading: _Reading = _EXACT
) -> tuple[int, int, int, int]:
    """Score how well ``ref`` matches ``cand``. Higher is better.

    Returns ``(matched_families, leading_families, et_al_bonus,
    neg_extra_authors)`` for tuple sort. The second element prefers refs that
    list the cited names first and in that order, the last refs with fewer
    extra authors when match counts tie.
    """
    cited = [reading.cited_keys(f) for f in cand.families]
    ref_key_sets = ref.family_key_sets
    if not ref_key_sets or not any(reading.overlaps(keys, ref_key_sets[0]) for keys in cited):
        return (0, 0, 0, 0)
    # Each cited name can account for at most one listed author. A large
    # team with three people called Lee must not outrank "Lee & Park" for a
    # two-name citation merely because Lee appears repeatedly.
    remaining = list(cited)
    for author in ref_key_sets:
        for i, keys in enumerate(remaining):
            if reading.overlaps(keys, author):
                remaining.pop(i)
                break
        if not remaining:
            break
    matched = len(cited) - len(remaining)
    # A citation names the leading authors. A capitalised word before the names
    # ("Model by Lee") holds no place among them.
    names = [keys for keys in cited if any(reading.overlaps(keys, a) for a in ref_key_sets)]
    leading = sum(map(reading.overlaps, names, ref_key_sets))
    et_al_bonus = 0
    if cand.has_et_al:
        # "et al." supports a multi-author ref, but list length is never
        # disambiguating evidence when first family and year collide.
        et_al_bonus = min(ref.author_count, 5) if ref.author_count >= 3 else -2
    extra = ref.author_count - matched
    return (matched, leading, et_al_bonus, -extra)


def _tie_key(ref: _RefIdx, cand: _Candidate, reading: _Reading) -> tuple[bool, int, int]:
    """Rank a reference that ties with others on the same family and year.

    Returns ``(count_ok, order_ok, any_author)``. ``count_ok``: the number of
    listed authors fits how the citation names them: "et al." needs three or
    more, one cited family needs a single-author reference (when nothing but
    the year follows it), otherwise the counts are equal. ``order_ok``: cited families that match the listed author
    at the same position. ``any_author``: cited families that match any listed
    author. Names are compared as *reading* compares them, the reading the tie
    arose in.
    """
    cited = [reading.cited_keys(family) for family in cand.families]
    listed = ref.family_key_sets
    if cand.has_et_al:
        count_ok = ref.author_count >= 3
    elif len(cited) == 1:
        # A single author is the answer only to a bare "Family (year)": the
        # words after the name may be a way of saying "and the others"
        count_ok = ref.author_count == 1 and cand.bare
    else:
        count_ok = ref.author_count == len(cited)
    order_ok = sum(
        1 for keys, author in zip(cited, listed, strict=False) if reading.overlaps(keys, author)
    )
    any_author = sum(1 for keys in cited if any(reading.overlaps(keys, a) for a in listed))
    return count_ok, order_ok, any_author


_PLAIN_INITIALS_RE = re.compile("[A-Z]{1,3}")
_INITIALS_BEFORE_RE = re.compile(r"(?<!\w)(?:[A-Z]\.[\s\-]?){1,3}$")


def _match_first_initials(tied: list[_RefIdx], cand: _Candidate) -> _RefIdx | None:
    """Disambiguate "Park J. et al." or "J. Park et al." by printed initials.

    All competing first authors must print the same family and readable
    initials. A single initial cannot distinguish J. Park from J. A. Park.
    """
    if len(cand.families) != 1 or not cand.has_et_al:
        return None
    family = cand.families[0]
    name = _ET_AL_RE.split(cand.raw, maxsplit=1)[0].strip(" (,")
    before, found, after = name.partition(family)
    initials = after.strip(" ,") or before.strip() or cand.initials
    if not found or not _is_dotted_initials(initials):
        return None
    cited = _folded_alnum(initials)
    matches = []
    for ref in tied:
        if not ref.authors or not ref.authors.startswith((family + ",", family + " ")):
            return None
        printed = ref.authors[len(family) + 1 :].partition(",")[0].strip()
        if not _is_dotted_initials(printed) and not _PLAIN_INITIALS_RE.fullmatch(printed):
            return None
        if _folded_alnum(printed).startswith(cited):
            matches.append(ref)
    return matches[0] if len(matches) == 1 else None


def _opens_with(ref: _RefIdx, families: Sequence[str]) -> bool:
    """Whether the first authors of *ref* are *families*, in this order."""
    return len(families) <= len(ref.family_key_sets) and all(
        _overlap_prefix(_whole_name_keys(family), keys)
        for family, keys in zip(families, ref.family_key_sets, strict=False)
    )


def _break_tie(tied: list[_RefIdx], cand: _Candidate, reading: _Reading) -> _RefIdx | None:
    """The one reference of ``tied`` that fits the citation best, if any.

    A reference whose first author is the first family cited wins when it is
    the only one ("Stanford Digital Education" cited against two entries that
    both end in "Education"). Otherwise the best-ranked reference wins if it
    fits the author count and strictly out-ranks every other on ``_tie_key``;
    two references that fit equally stay tied (a bare "et al." does not tell a
    three-author reference from a six-author one), unless they are one work.
    """
    if cand.families:
        first_cited = _whole_name_keys(cand.families[0])
        first = [
            ref
            for ref in tied
            if ref.family_key_sets and _overlap_prefix(first_cited, ref.family_key_sets[0])
        ]
        if len(first) == 1:
            return first[0]
        tied = first or tied
        # "Brand, Müller, et al." names the second author because another work of the
        # year opens with Brand too; its fourth author can also be a Müller.
        in_order = [ref for ref in tied if _opens_with(ref, cand.families)]
        if len(in_order) == 1:
            return in_order[0]
        if identified := _match_first_initials(tied, cand):
            return identified
    ranked = sorted(
        ((_tie_key(ref, cand, reading), ref) for ref in tied), key=lambda p: p[0], reverse=True
    )
    best_key, best = ranked[0]
    if not best_key[0]:
        return None
    top = [ref for key, ref in ranked if key == best_key]
    if len(top) == 1:
        return best
    # The first of those that fit equally well, when every pair among them is
    # one work listed again (pairwise check prevents nontransitive chains where
    # entry 0 omits a field on which entries 1 and 2 disagree).
    entries = [ref.entry for ref in top if ref.entry is not None]
    if len(entries) == len(top) and all(
        _is_listed_again(a, b) for i, a in enumerate(entries) for b in entries[i + 1 :]
    ):
        return best
    return None


def _match_pool(
    pool: list[_RefIdx],
    cand: _Candidate,
    reading: _Reading,
    *,
    break_ties: bool = True,
) -> tuple[_RefIdx | None, list[int], bool]:
    """Score ``cand`` against the references of its year; see ``_match``.

    Returns ``(ref, tied_bib_ids, by_tie_break)``. With the reading's
    ``only_one``, a reference is linked only when no other reference of the
    year fits the citation, or when ``_break_tie`` picks it from those that do;
    a higher score is not enough. Without ``break_ties`` references that tie
    stay tied.
    """
    # A bare first-family/year citation cannot distinguish references that
    # share that first family and year by the author list alone: a coauthor or
    # year suffix must disambiguate. The one thing the count of authors does
    # settle is a single-author reference against multi-author ones, because a
    # work by several authors is not cited by its first author alone; an
    # "et al." citation separates three or more authors from one or two, never
    # three from six (``_break_tie``).
    if len(cand.families) == 1 and cand.year_suffix is None:
        candidate_keys = reading.cited_keys(cand.families[0])
        same_first = [
            ref
            for ref in pool
            if ref.family_key_sets and reading.overlaps(candidate_keys, ref.family_key_sets[0])
        ]
        if len(same_first) > 1:
            winner = _break_tie(same_first, cand, reading) if break_ties else None
            if winner is not None:
                return winner, [], True
            return None, sorted(ref.bib_id for ref in same_first), False

    scored = [(r, _score_ref(r, cand, reading)) for r in pool]
    scored = [(r, s) for r, s in scored if s[0] > 0]
    if not scored:
        return None, [], False

    scored.sort(key=lambda x: x[1], reverse=True)
    if len(scored) > 1 and (reading.only_one or scored[1][1] == scored[0][1]):
        top_score = scored[0][1]
        top = [r for r, s in scored if reading.only_one or s == top_score]
        winner = _break_tie(top, cand, reading) if break_ties else None
        if winner is not None:
            return winner, [], True
        return None, [r.bib_id for r in top], False
    return scored[0][0], [], False


def _year_pool(
    cand: _Candidate,
    by_year: dict[tuple[int | None, str | None], list[_RefIdx]],
    in_press_refs: list[_RefIdx],
) -> list[_RefIdx]:
    """The references a candidate may cite: those of its exact year (and suffix)."""
    if cand.is_in_press:
        return in_press_refs
    pool: list[_RefIdx] = []
    seen: set[int] = set()
    for key in (
        (cand.year, cand.year_suffix) if cand.year_suffix else None,
        (cand.year, None),
    ):
        if key is None:
            continue
        for r in by_year.get(key, []):
            if r.bib_id not in seen:
                seen.add(r.bib_id)
                pool.append(r)
    return pool


def _lettered_refs(
    cand: _Candidate,
    by_year: dict[tuple[int | None, str | None], list[_RefIdx]],
) -> list[_RefIdx]:
    """The references of a candidate's year that carry a letter it does not print."""
    if cand.year is None or cand.year_suffix:
        return []
    return [
        ref
        for (year, suffix), refs in by_year.items()
        if year == cand.year and suffix
        for ref in refs
    ]


def _listed_compact_names(
    by_year: dict[tuple[int | None, str | None], list[_RefIdx]],
) -> frozenset[str]:
    return frozenset(
        _compact(_full_key(author))
        for refs in by_year.values()
        for other in refs
        for author in other.family_key_sets
    )


def _spelt_as_listed_elsewhere(
    cand: _Candidate,
    ref: _RefIdx,
    by_year: dict[tuple[int | None, str | None], list[_RefIdx]],
    *,
    listed_compact: frozenset[str] | None = None,
) -> bool:
    """Whether a cited family, as spelt, is an author of another year's reference.

    The citation then names that author with the wrong year, or somebody else:
    a guess at the spelling adds nothing. A further cited family that is an
    author of ``ref`` as spelt (the pair "Crockett and Carlo" against
    "Crocket, Carlo") vouches for it all the same.
    """
    cited = [_exact_keys(family) for family in cand.families]
    if any(_overlap_exact(keys, author) for keys in cited for author in ref.family_key_sets):
        return False
    listed = _listed_compact_names(by_year) if listed_compact is None else listed_compact
    return any(_compact(_full_key(keys)) in listed for keys in cited)


# How a candidate was placed: "exact" and "tie_break" are the exact reading of
# the names, the others the looser readings (``_LOOSE_READINGS``). The evidence
# and confidence a receipt records for each: the looser the reading, the less
# it vouches for the link.
_READING_EVIDENCE = {
    "exact": ("family_match", "year_match"),
    "tie_break": ("family_match", "year_match", "author_list_tie_break"),
    "prefix": ("family_prefix_match", "year_match"),
    "fuzzy": ("family_fuzzy_match", "year_match"),
    "family-first": ("family_prefix_match", "year_match", "author_order_match"),
}
_READING_CONFIDENCE = {
    "exact": 0.95,
    "tie_break": 0.9,
    "prefix": 0.8,
    "fuzzy": 0.7,
    "family-first": 0.85,
}


def _family_first_match(cand: _Candidate, ref: _RefIdx) -> bool:
    authors = re.split(r"[\s,，、・;]+", (ref.authors or "").strip())
    if cand.has_et_al:
        if len(authors) <= len(cand.families):
            return False
    elif len(authors) != len(cand.families):
        return False
    return all(
        name.startswith(family) and len(family) < len(name) <= 6
        for name, family in zip(authors, cand.families, strict=False)
    )


def _match_letters(pool: list[_RefIdx], cand: _Candidate) -> _RefIdx | None:
    """The one work whose first author is spelt by all the letters in front of the year.

    An accent set apart splits a name ("Villé ger et al.", for Villéger), and
    a name can go on in lower case ("Al saleh et al.").
    """
    names = _ET_AL_RE if cand.has_et_al else _YEAR_RE
    letters = _folded_alnum(names.split(cand.raw, maxsplit=1)[0])
    if len(letters) < _FUZZY_MIN_LEN:
        return None
    spelt = [ref for ref in pool if ref.families and _folded_alnum(ref.families[0]) == letters]
    return spelt[0] if len(spelt) == 1 else None


_TITLE_CLAUSE_SPLIT_RE = re.compile(r"[.:]")
_MIN_TITLE_MATCH_WORDS = 3


def _ref_title_whole_names(ref: _RefIdx) -> set[tuple[str, ...]]:
    """Whole-name word tuples for a reference's title (full and leading clause)."""
    title = ref.entry.title if ref.entry is not None else None
    if not title:
        return set()
    out: set[tuple[str, ...]] = set()
    full = _whole_name_words(title)
    if len(full) >= _MIN_TITLE_MATCH_WORDS:
        out.add(full)
    lead = _whole_name_words(_TITLE_CLAUSE_SPLIT_RE.split(title, maxsplit=1)[0])
    if len(lead) >= _MIN_TITLE_MATCH_WORDS:
        out.add(lead)
    return out


def _match_by_title(pool: list[_RefIdx], cand: _Candidate) -> tuple[_RefIdx | None, list[int]]:
    """Match a report or document cited by its printed title when author lookup fails."""
    if cand.has_et_al or cand.year is None:
        return None, []
    prefix = _YEAR_RE.split(cand.raw, maxsplit=1)[0]
    by_title: dict[tuple[str, ...], list[_RefIdx]] = defaultdict(list)
    for ref in pool:
        for key in _ref_title_whole_names(ref):
            by_title[key].append(ref)
    if not by_title:
        return None, []
    matched = _listed_whole_name(prefix, by_title, least=_MIN_TITLE_MATCH_WORDS)
    if not matched:
        return None, []
    hits = by_title[matched]
    if len(hits) == 1:
        return hits[0], []
    entries = [ref.entry for ref in hits if ref.entry is not None]
    if len(entries) == len(hits) and all(
        _is_listed_again(a, b) for i, a in enumerate(entries) for b in entries[i + 1 :]
    ):
        return hits[0], []
    return None, sorted(ref.bib_id for ref in hits)


def _match_reading(
    cand: _Candidate,
    by_year: dict[tuple[int | None, str | None], list[_RefIdx]],
    in_press_refs: list[_RefIdx],
    *,
    rules: bool = False,
    listed_compact: frozenset[str] | None = None,
) -> tuple[_RefIdx | None, list[int], str | None]:
    """``_match``, and how the reference was placed (a key of ``_READING_EVIDENCE``)."""
    pool = _year_pool(cand, by_year, in_press_refs)
    named = [ref for ref in pool if cand.whole_name and ref.whole_name == cand.whole_name]
    if rules and not named and cand.whole_name:
        named = [ref for ref in _lettered_refs(cand, by_year) if ref.whole_name == cand.whole_name]
    if len(named) == 1:
        return named[0], [], "exact"
    if len(named) > 1:
        if rules and cand.year_suffix:
            suffixed = [ref for ref in named if ref.year_suffix == cand.year_suffix]
            if len(suffixed) == 1:
                return suffixed[0], [], "exact"
        if rules:
            entries = [ref.entry for ref in named if ref.entry is not None]
            if len(entries) == len(named) and all(
                _is_listed_again(a, b) for i, a in enumerate(entries) for b in entries[i + 1 :]
            ):
                return named[0], [], "tie_break"
        return None, sorted(ref.bib_id for ref in named), None

    if cand.surface_kind == "family-first":
        hits = [ref for ref in pool if _family_first_match(cand, ref)]
        if len(hits) == 1:
            return hits[0], [], "family-first"
        return None, [], None

    pools = [pool]
    if rules:
        # Some papers print the letters of "2020a" and "2020b" only in the list.
        pools.append(_lettered_refs(cand, by_year))
        if cand.year_suffix:
            # An entry with the letter comes before one that prints none.
            pools.insert(0, by_year.get((cand.year, cand.year_suffix), []))
    for refs in pools:
        ref, tied, by_tie_break = _match_pool(refs, cand, _EXACT, break_ties=rules)
        if ref is not None:
            return ref, [], "tie_break" if by_tie_break else "exact"
        if tied:
            return None, tied, None
    if not rules:
        return None, [], None
    if ref := _match_letters(pool, cand):
        return ref, [], "exact"
    loose_tied = False
    for reading in _LOOSE_READINGS:
        ref, tied, _by_tie_break = _match_pool(pool, cand, reading)
        if ref is not None:
            if reading.name == "fuzzy" and _spelt_as_listed_elsewhere(
                cand, ref, by_year, listed_compact=listed_compact
            ):
                return None, [], None
            return ref, [], reading.name
        if tied:
            loose_tied = True
            break
    if not loose_tied:
        ref, title_tied = _match_by_title(pool, cand)
        if ref is not None:
            return ref, [], "exact"
        if title_tied:
            return None, title_tied, None
    return None, [], None


def _match(
    cand: _Candidate,
    by_year: dict[tuple[int | None, str | None], list[_RefIdx]],
    in_press_refs: list[_RefIdx],
    *,
    rules: bool = False,
    listed_compact: frozenset[str] | None = None,
) -> tuple[_RefIdx | None, list[int]]:
    """Resolve a candidate to a ref.

    Returns ``(ref_or_None, tied_bib_ids)``:

    - ``(ref, [])`` — unique top scorer.
    - ``(None, [bib_id, ...])`` — 2+ refs tied at the top score; caller can
      route this to a Tier 3 disambiguator using ``tied_bib_ids`` as a
      shortlist.
    - ``(None, [])`` — no candidate ref scored > 0; nothing to disambiguate.

    Names are compared by their match-keys. With *rules* (a run with no LLM),
    references that tie are told apart by their author lists (``_break_tie``),
    and when no reference of the year shares a match-key with the citation the
    looser readings are tried (``_LOOSE_READINGS``); they link a single
    reference or none, and never offer a shortlist, so a citation the exact
    keys could not place is never narrowed to a wrong pair.
    """
    ref, tied, _reading = _match_reading(
        cand, by_year, in_press_refs, rules=rules, listed_compact=listed_compact
    )
    return ref, tied


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


@dataclass
class AmbiguousCandidate:
    """Candidate citation span where 2+ refs scored equally.

    Surfaced so the caller can route the span to Tier 3 disambiguation
    constrained to ``candidate_bib_ids``.
    """

    text_id: int
    contents: str
    candidate_bib_ids: list[int]


def match_with_candidates(
    body_sents: list[PaperSentence],
    references: list[PaperReference],
    *,
    rules: bool = False,
) -> tuple[list[PaperXref], list[AmbiguousCandidate], list[CitationCandidate]]:
    """Run Tier 2 matching and retain every accepted/rejected source span.

    Caller is responsible for the sentences: those of the body
    (``_get_body_sentences``), or those of captions and footnotes in a call of
    their own, never the reference list.

    *rules*: read the names more loosely, for a run with no LLM to settle
    what the exact reading leaves over. A work listed twice is one work, and
    references that tie are told apart by author count and order
    (``_break_tie``); a family spelt a little differently links when only
    one reference of the year is close to it (``_LOOSE_READINGS``); a
    reference list's leading marker and a surname in capitals are read
    through (``_family_key``, ``_is_initials``). Off, none of it applies and
    the output is that of the exact reading alone.
    """
    if not references:
        return [], [], []

    refs, by_year, in_press_refs = _build_ref_index(references, rules=rules)
    listed_compact = _listed_compact_names(by_year) if rules else None

    xrefs: list[PaperXref] = []
    ambiguous: list[AmbiguousCandidate] = []
    candidates: list[CitationCandidate] = []
    seen: set[tuple[int, int]] = set()
    seen_amb: set[tuple[int, str]] = set()

    whole_names = {ref.whole_name for ref in refs if len(ref.whole_name) > 1 or ref.authors}
    interrupted = _interrupted_groups(body_sents, rules=rules, whole_names=whole_names)
    unmatched: list[tuple[int, _Candidate]] = []
    for sent in body_sents:
        if not sent.text:
            continue
        found = _find_candidates(sent.text, sent.text_id, rules=rules, whole_names=whole_names)
        if sent.text_id in interrupted:
            found.extend(interrupted[sent.text_id])
            found.sort(key=lambda c: c.start)
        for cand in found:
            ref, tied, reading = _match_reading(
                cand, by_year, in_press_refs, rules=rules, listed_compact=listed_compact
            )
            surface_evidence = (
                ("separated_possessive", "work_noun_bridge")
                if cand.surface_kind == "separated_possessive"
                else ()
            )
            if ref is not None:
                candidates.append(
                    CitationCandidate(
                        text_id=cand.text_id,
                        start=cand.start,
                        end=cand.end,
                        raw=cand.raw,
                        style="author-year",
                        bib_ids=(ref.bib_id,),
                        evidence=(*_READING_EVIDENCE[reading or "exact"], *surface_evidence),
                        confidence=_READING_CONFIDENCE[reading or "exact"],
                        accepted=True,
                        rejection_reasons=(),
                    )
                )
                key = (cand.text_id, ref.bib_id)
                if key in seen:
                    continue
                seen.add(key)
                xrefs.append(
                    PaperXref(
                        xref_id=ref.bib_id,
                        xref_type="bib",
                        contents=collapse_ws(cand.raw),
                        text_id=cand.text_id,
                        tier="author-year",
                    )
                )
            elif tied:
                candidates.append(
                    CitationCandidate(
                        text_id=cand.text_id,
                        start=cand.start,
                        end=cand.end,
                        raw=cand.raw,
                        style="author-year",
                        bib_ids=tuple(sorted(tied)),
                        evidence=("family_match", "year_match", *surface_evidence),
                        confidence=0.5,
                        accepted=False,
                        rejection_reasons=("ambiguous_same_surname_year",),
                    )
                )
                amb_key = (cand.text_id, cand.raw)
                if amb_key in seen_amb:
                    continue
                seen_amb.add(amb_key)
                ambiguous.append(
                    AmbiguousCandidate(
                        text_id=cand.text_id,
                        contents=collapse_ws(cand.raw),
                        candidate_bib_ids=tied,
                    )
                )
            else:
                unmatched.append((len(candidates), cand))
                candidates.append(
                    CitationCandidate(
                        text_id=cand.text_id,
                        start=cand.start,
                        end=cand.end,
                        raw=cand.raw,
                        style="author-year",
                        bib_ids=(),
                        evidence=("author_year_surface", *surface_evidence),
                        confidence=0.0,
                        accepted=False,
                        rejection_reasons=("no_reference_match",),
                    )
                )
    if rules:
        cited = {bib_id for found in candidates if found.accepted for bib_id in found.bib_ids}
        for at, cand in unmatched:
            if ref := _match_next_year(cand, refs, cited):
                candidates[at] = replace(
                    candidates[at],
                    bib_ids=(ref.bib_id,),
                    evidence=("family_match", "year_off_by_one"),
                    confidence=0.6,
                    accepted=True,
                    rejection_reasons=(),
                )
                xrefs.append(
                    PaperXref(
                        xref_id=ref.bib_id,
                        xref_type="bib",
                        contents=collapse_ws(cand.raw),
                        text_id=cand.text_id,
                        tier="author-year",
                    )
                )
    return xrefs, ambiguous, candidates


def _match_next_year(cand: _Candidate, refs: list[_RefIdx], cited: set[int]) -> _RefIdx | None:
    """The one work of the authors cited that is listed under the year before or after.

    A preprint is cited by its own year and listed by the journal's, or a year
    is mistyped. Only for a work of several authors that is never cited by the
    year in the list.
    """
    named = len(cand.families)
    if cand.year is None or not (cand.has_et_al or named > 1):
        return None
    near = [
        ref
        for ref in refs
        if ref.bib_id not in cited
        and ref.year in (cand.year - 1, cand.year + 1)
        and (ref.author_count > named if cand.has_et_al else ref.author_count == named)
        and _opens_with(ref, cand.families)
    ]
    return near[0] if len(near) == 1 else None


# "collected in May, 2020": a date, though a reference by May of that year is in the list.
_IN_A_MONTH_RE = re.compile(
    r"\b(?:in|on|since|until|till|from|during|of|to|through|by|and|between|early|mid|late|before"
    r"|after|beg[aiu]n(?:ning|s)?|start(?:ed|ing|s)?|end(?:ed|ing|s)?|\d{1,2})"
    r"[\s\-]+(?:January|February|March|April|May|June|July|August|September|October|November"
    r"|December)$",
    re.IGNORECASE,
)
# The year of a citation that is part of its sentence: "as Eccles, 1985, showed".
_RUNNING_YEAR_RE = re.compile(r"(,?)\s+(1[5-9]\d{2}|20\d{2})([a-z])?(?![\w\-\u2010-\u2015/]|\.\d)")


def match_running_citations(
    sentences: Iterable[PaperSentence], references: list[PaperReference]
) -> list[CitationCandidate]:
    """Link the works that a sentence names outside parentheses.

    eLife prints "as reported in Schurger et al., 2012, the potential ...". A
    name beside a year can mean other things there, so a citation counts only
    when the exact reading places all its names in one reference.
    """
    _refs, by_year, in_press_refs = _build_ref_index(references, rules=True)
    out: list[CitationCandidate] = []
    for sent in sentences:
        text = sent.text or ""
        seen, still_open = 0, [0, 0]
        for year in _RUNNING_YEAR_RE.finditer(text):
            for kind, (left, right) in enumerate((("(", ")"), ("[", "]"))):
                still_open[kind] += text.count(left, seen, year.start()) - text.count(
                    right, seen, year.start()
                )
            seen = year.start()
            if max(still_open) > 0:
                continue
            names = _NARRATIVE_PREFIX_RE.search(text, max(0, year.start() - 120), year.start())
            if names is None:
                continue
            families = _extract_families_from_span(names.group())
            et_al = _has_et_al(names.group(), rules=True)
            # "Reading 1985" is a place or a test as well.
            if not families or not (year[1] or et_al or len(families) > 1):
                continue
            if _IN_A_MONTH_RE.search(text, max(0, year.start() - 30), year.start()):
                continue
            cand = _Candidate(
                text_id=sent.text_id,
                start=names.start(),
                end=year.end(),
                raw=text[names.start() : year.end()],
                year=int(year[2]),
                year_suffix=year[3],
                families=families,
                has_et_al=et_al,
                bare=_is_bare(names.group()),
            )
            ref, _tied, reading = _match_reading(cand, by_year, in_press_refs, rules=True)
            if (
                ref is None
                or reading not in ("exact", "tie_break")
                or _score_ref(ref, cand)[0] < len(families)
            ):
                continue
            out.append(
                CitationCandidate(
                    text_id=cand.text_id,
                    start=cand.start,
                    end=cand.end,
                    raw=cand.raw,
                    style="author-year",
                    bib_ids=(ref.bib_id,),
                    evidence=(*_READING_EVIDENCE[reading], "running_text"),
                    confidence=_READING_CONFIDENCE[reading],
                    accepted=True,
                    rejection_reasons=(),
                )
            )
    return out


def match_with_ambiguous(
    body_sents: list[PaperSentence],
    references: list[PaperReference],
    *,
    rules: bool = False,
) -> tuple[list[PaperXref], list[AmbiguousCandidate]]:
    """Run Tier 2 matching; return unambiguous xrefs and ambiguous ties."""

    xrefs, ambiguous, _candidates = match_with_candidates(body_sents, references, rules=rules)
    return xrefs, ambiguous


def detect_author_year_xrefs(
    body_sents: list[PaperSentence],
    references: list[PaperReference],
    *,
    rules: bool = False,
) -> list[PaperXref]:
    """Detect author-year citations; return only unambiguous matches.

    Thin wrapper around ``match_with_ambiguous``. Use that function directly
    if you also need the ambiguous-tie list for Tier 3 routing.
    """
    xrefs, _ = match_with_ambiguous(body_sents, references, rules=rules)
    return xrefs


# ---------------------------------------------------------------------------
# Tier 3 without an LLM
# ---------------------------------------------------------------------------


def _match_any_author(pool: list[_RefIdx], cand: _Candidate) -> _RefIdx | None:
    """The one reference of the year that lists every cited family, in any position.

    Last resort for a citation whose first family fits no first author: a
    byline in another order, or a name taken from the end of the list. Reads
    names by their match-keys, as the exact reading does: a name that is only
    near another ("Lee" in a list of three, "Freedman" for "Friedman") is not
    evidence of a position the first author does not hold. Links only a single
    reference, or one that ``_break_tie`` picks from several.
    """
    cited = [_EXACT.cited_keys(family) for family in cand.families]
    if not cited:
        return None
    fits = [
        ref
        for ref in pool
        if ref.family_key_sets
        and all(
            any(_overlap_exact(keys, author) for author in ref.family_key_sets) for keys in cited
        )
    ]
    if len(fits) == 1:
        return fits[0]
    if len(fits) > 1:
        return _break_tie(fits, cand, _EXACT)
    return None


# Words an organisation's initials may skip: "Council for Reef Studies" is
# "CfRS" or "CRS".
_ORG_INITIALS_SKIP = frozenset(
    {"of", "the", "for", "and", "de", "la", "des", "du", "del", "in", "on", "et", "und", "y", "e"}
)
# What makes a name an organisation's rather than a person's: a word that names
# a kind of body or a field it works in, or one of the words that join them
# ("Bureau of Coastal Survey"). "Wang Hong Ou" and "Anna Ivanova" have none, and
# the initials "WHO" and "AI" do not reach them.
_ORGANISATION_WORDS = frozenset(
    {
        "academy",
        "administration",
        "agency",
        "alliance",
        "association",
        "authority",
        "board",
        "bureau",
        "center",
        "centre",
        "college",
        "commission",
        "committee",
        "company",
        "conference",
        "consortium",
        "corporation",
        "council",
        "department",
        "directorate",
        "federation",
        "foundation",
        "fund",
        "group",
        "institute",
        "international",
        "laboratory",
        "league",
        "ministry",
        "national",
        "network",
        "observatory",
        "office",
        "organisation",
        "organization",
        "panel",
        "program",
        "programme",
        "research",
        "service",
        "services",
        "society",
        "survey",
        "technology",
        "trust",
        "union",
        "united",
        "university",
        "world",
        # French, Spanish, Portuguese, Italian and German, as folded.
        "agence",
        "agencia",
        "autorite",
        "bundesamt",
        "bundesministerium",
        "centro",
        "comite",
        "conseil",
        "consejo",
        "conselho",
        "gesellschaft",
        "institut",
        "instituto",
        "istituto",
        "kommission",
        "ministere",
        "ministerio",
        "ministero",
        "organizacao",
        "organizacion",
        "sociedad",
        "sociedade",
        "societa",
        "societe",
        "stiftung",
        "universidad",
        "universidade",
        "universitat",
        "universite",
        "verband",
        "zentrum",
    }
)
_ORGANISATION_CONNECTORS = frozenset({"of", "the", "for"})  # "and" joins people too


def _reads_as_organisation(words: list[str]) -> bool:
    """Whether the words of a name (folded) are an organisation's."""
    return any(word in _ORGANISATION_WORDS or word in _ORGANISATION_CONNECTORS for word in words)


def _match_run_on_byline(pool: list[_RefIdx], cand: _Candidate) -> _RefIdx | None:
    """Recover a first surname from a parsed author list that lost its commas.

    "Alice Baker Carl Davis ..." is indexed as one long name. For an
    explicit "Baker et al." accept the surname after the first given name
    and any middle initials, only if a single work of that year fits.
    """
    if not cand.has_et_al or len(cand.families) != 1:
        return None
    cited = _whole_name_keys(cand.families[0])
    hits = []
    for ref in pool:
        words = re.split(r"[,;]", ref.authors or "", maxsplit=1)[0].split()
        if len(words) < 4 or _reads_as_organisation([w.casefold() for w in words]):
            continue
        pos = 1
        while pos < len(words) and len(words[pos].rstrip(".")) == 1:
            pos += 1
        if pos + 2 >= len(words) or not all(w[0].isupper() for w in words[: pos + 3]):
            continue
        if _family_key(words[pos]) in cited:
            hits.append(ref)
    return hits[0] if len(hits) == 1 else None


def _is_initials_of(cited: str, name: str) -> bool:
    """Whether *cited* is the initials of the organisation *name*.

    The cited name must read as initials: at least two capitals, and at least
    half of its letters. A name such as "Ng" never reaches "Nguyen Giang", and
    the entry must read as an organisation's (``_reads_as_organisation``): "WHO"
    never reaches "Wang Hong Ou" nor "AI" "Anna Ivanova".
    """
    letters = [char for char in cited if char.isalpha()]
    capitals = sum(1 for char in letters if char.isupper())
    if not 2 <= len(letters) <= 8 or capitals < 2 or capitals * 2 < len(letters):
        return False
    folded = _fold(name)
    words = re.findall(r"[^\W\d_]+", folded)
    # "Co-operation" gives one letter to "OECD".
    joined = re.findall(r"[^\W\d_]+(?:[-‐‑][^\W\d_]+)*", folded)
    return (
        len(words) > 1
        and _reads_as_organisation(words)
        and _fold("".join(letters))
        in {
            "".join(word[0] for word in read if not skipped or word not in _ORG_INITIALS_SKIP)
            for read in (words, joined)
            for skipped in (False, True)
        }
    )


# The short form an entry prints behind its organisation's name: "Nursing & Midwifery
# Council (NMC)". "(Eds.)" and "(2nd ed.)" have no two capitals.
_SHORT_FORM_RE = re.compile(
    r"\w\s*[(\[]((?=[^()\[\]]*[A-Z][^()\[\]]*[A-Z])[^()\[\]]{2,20})[)\]][\s.,;]*$"
)


def _is_short_form_of(cited: str, name: str) -> bool:
    """Whether the entry itself says that *cited* stands for its organisation."""
    printed = _SHORT_FORM_RE.search(name)
    return printed is not None and _folded_alnum(printed.group(1)) == _folded_alnum(cited)


def _match_by_initials(pool: list[_RefIdx], cand: _Candidate) -> _RefIdx | None:
    """An organisation cited by its initials ("BCS"): the one reference of the
    year whose first author spells them out ("Bureau of Coastal Survey"), or
    whose whole author string does, for a name that itself has an "and" or a
    comma, or that prints them behind the name. Two organisations ("WHO &
    UNHCR") each need their own initials.
    """
    cited = [_POSSESSIVE_RE.sub("", family) for family in cand.families]
    if not cited:
        # An undated candidate can carry only a whole name. If that did not
        # match, there is no family token to try as an abbreviation.
        return None
    hits = []
    for ref in pool:
        if len(cited) > 1:
            fits = len(ref.families) == len(cited) and all(
                map(_is_initials_of, cited, ref.families)
            )
        else:
            fits = any(
                _is_initials_of(cited[0], name) or _is_short_form_of(cited[0], name)
                for name in (*ref.families[:1], ref.authors or "")
            )
        if fits:
            hits.append(ref)
    return hits[0] if len(hits) == 1 else None


# "Harlow (2010, citado en Mendoza et al., 2015)": the work to link is the one the
# paper read, named after the marker. "Cited by" says the opposite ("Harlow
# (2010), cited by Mendoza (2015)": the work before it is the one cited), so it
# is no marker.
_SECONDARY_SOURCE_RE = re.compile(
    r"\b(?:citado\s+en|cited\s+in|as\s+cited\s+in|cit[eé]e?s?\s+dans"
    r"|zitiert\s+nach|apud|citat[oa]\s+in)\b(?=\s*[(\[]?\s*(?-i:[A-ZÀ-Ý]))",
    re.IGNORECASE,
)


def _rule_candidates(
    text: str, text_id: int, *, whole_names: Collection[tuple[str, ...]] = ()
) -> list[_Candidate]:
    """The citations ``text`` names, as ``resolve_citations_by_rules`` reads them.

    A bare "Smith, 2010" is read as if parenthesised. Where a ";"-separated
    citation says it was read through another ("Harlow, 2010, cited in
    Mendoza, 2015"), the work named after the last marker of that citation is
    the one cited, or, when the words after the marker give no year, the work
    before it. Words after a marker that is no name ("cited in many papers")
    leave the text as it is.
    """

    def read(part: str) -> list[_Candidate]:
        return _find_candidates(
            part, text_id, rules=True, whole_names=whole_names
        ) or _find_candidates(f"({part})", text_id, rules=True, whole_names=whole_names)

    segments = text.split(";")
    markers = [list(_SECONDARY_SOURCE_RE.finditer(segment)) for segment in segments]
    if not any(markers):
        return read(text)
    out: list[_Candidate] = []
    for segment, found in zip(segments, markers, strict=True):
        if not found:
            out.extend(read(segment))
            continue
        out.extend(read(segment[found[-1].end() :]) or read(segment[: found[-1].start()]))
    return out


def resolve_citations_by_rules(
    cites: list[tuple[int, str]],
    references: list[PaperReference],
) -> list[tuple[int, str, tuple[int, ...]]]:
    """Resolve citation texts to references with rules only, no LLM.

    Stands in for the Tier-3 LLM when none is available. Each ``(text_id,
    citation_text)`` is read as Tier 2 reads a sentence: a bare "Smith, 2010"
    is read as if parenthesised. Each citation it names is matched with
    ``_match``, then, failing that, to the one reference of the year that lists
    every cited family in any position, or that an organisation's initials
    stand for. A citation that names no reference
    uniquely links nothing. Returns ``(text_id, citation_text, bib_ids)`` per
    input, ``bib_ids`` sorted.
    """
    if not references:
        return [(text_id, text, ()) for text_id, text in cites]
    refs, by_year, in_press_refs = _build_ref_index(references, rules=True)
    whole_names = {ref.whole_name for ref in refs if len(ref.whole_name) > 1 or ref.authors}
    listed_compact = _listed_compact_names(by_year)
    resolved: list[tuple[int, str, tuple[int, ...]]] = []
    for text_id, text in cites:
        linked: set[int] = set()
        for cand in _rule_candidates(text, text_id, whole_names=whole_names):
            ref, _tied = _match(
                cand, by_year, in_press_refs, rules=True, listed_compact=listed_compact
            )
            if ref is None and not _tied:
                pool = _year_pool(cand, by_year, in_press_refs)
                ref = (
                    _match_run_on_byline(pool, cand)
                    or _match_any_author(pool, cand)
                    or _match_by_initials(pool, cand)
                )
            if ref is not None:
                linked.add(ref.bib_id)
        resolved.append((text_id, text, tuple(sorted(linked))))
    return resolved
