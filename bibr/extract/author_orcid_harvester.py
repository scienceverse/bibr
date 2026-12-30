"""Document-wide and PDF-link ORCID harvester for paper authors.

Bridges parsed ``PaperContents`` to extracted authors (shared by both
standard mode and ``--xl``):

1. **Printed-text pass (all non-reference pages, including scans):** scans
   every non-reference section for printed ORCID URLs and bare 16-digit IDs,
   rejoining IDs wrapped across a line break (e.g. Taylor & Francis back-matter
   ``http://orcid.org/0000-0000-\\n1234-002X``), validating every candidate with
   the ISO 7064 (MOD 11-2) check digit, and attributing each ID to the author
   named beside it (full name, surname with given-name disambiguation, or
   unique initials prefix like Royal Society Open Science ``MKS, 0000-...``).

2. **PDF URI-link pass (born-digital PDFs):** reads ``orcid.org`` link
   annotations already collected in ``contents.pdf_uri_links`` alongside the
   same-coordinate-frame ``contents.ref_page_lines`` to attach link-only ORCID
   icons (which ~60% of PMC OA papers print only as clickable badges next to
   byline names, with no ORCID string in the text layer).

Only fills empty ``author.orcid`` slots; never overwrites an existing valid
ORCID and never assigns the same ORCID to two different authors.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from bibr.extract.author_email_harvester import (
    _fold,
    _fold_letters,
    _given_tokens,
    _initials,
    _initials_compatible,
)
from bibr.models import canonicalize_orcid, is_valid_orcid_checksum

if TYPE_CHECKING:
    from bibr.models import PaperAuthor
    from bibr.paper_contents import PaperContents

logger = logging.getLogger(__name__)

# Matches an ORCID URL or bare 16-digit hyphenated ORCID. Allows a single space
# or hyphen between 4-digit groups when preceded by orcid.org/, and strict
# hyphens for bare IDs so spaced table numbers are never scanned.
_ORCID_URL_RE = re.compile(
    r"(?:https?://)?(?:www\.)?orcid\.org/\s*([0-9]{4})[\s-]([0-9]{4})[\s-]([0-9]{4})[\s-]([0-9]{3}[0-9Xx])\b",
    re.IGNORECASE,
)
_ORCID_BARE_RE = re.compile(
    r"(?<![0-9A-Za-z-])([0-9]{4})-([0-9]{4})-([0-9]{4})-([0-9]{3}[0-9Xx])(?![0-9A-Za-z-])"
)
_ORCID_ANY_RE = re.compile(
    rf"(?:{_ORCID_URL_RE.pattern})|(?:{_ORCID_BARE_RE.pattern})",
    re.IGNORECASE,
)

# Rejoin an ORCID split across a line wrap right after a hyphen or slash:
# "http://orcid.org/0000-0000-\n1234-002X" or "http://orcid.org/\n0000-0003-..."
_WRAPPED_ORCID_HYPHEN_RE = re.compile(
    r"(orcid\.org/[0-9-]*-|[0-9]{4}(?:-[0-9]{4}){0,2}-)[ \t\r]*\n[ \t]*([0-9]{3,4}[0-9Xx]?)",
    re.IGNORECASE,
)
_WRAPPED_ORCID_SLASH_RE = re.compile(
    r"(orcid\.org/)[ \t\r]*\n[ \t]*([0-9]{4}-[0-9]{4})",
    re.IGNORECASE,
)

# Strip ORCID badges glued to surnames ("SmithID1") and trailing punctuation.
_ORCID_BADGE_RE = re.compile(r"(?<=[^\W\d_])ID(?=\d|\b)")

# Editorial/reviewer block cues — prevent attaching editor/reviewer ORCID icons
# (e.g. Frontiers "Edited by" / "Reviewed by" sidebars) to paper authors.
_EDITORIAL_CONTEXT_RE = re.compile(
    r"\b(?:edited\s+by|reviewed\s+by|(?:academic|handling|responsible|action|guest|associate|managing|section)\s+editor|editor\s*:)\b",
    re.IGNORECASE,
)

# Trailing labels right before an ORCID that belong to the label, not a name.
_TRAILING_ORCID_LABEL_RE = re.compile(
    r"(?:\b(?:author(?:'?s)?|orcid|i?d|https?|url|link)\b|[:;,(\[\-–—/\s])+$",
    re.IGNORECASE,
)

# Trailing initials token directly before an ORCID (e.g. "MKS, 0000-..." or "O.L.: 0000-...").
_TRAILING_INITIALS_RE = re.compile(
    r"(?:^|[\s;,(\[])([A-Z](?:\.?[ \t]?[A-Z]){1,4}\.?)\s*[,;:\-–—]?\s*$"
)

# What ends one name of a list and starts the next: "Ada Moss1,2, Bea Moss and Cy Moss".
_NAME_SEPARATOR_RE = re.compile(r"[,;&·•\d]|\band\b|\bund\b|\bet\b", re.IGNORECASE)

# A separator and at least two words: a name, not ", MD, PhD".
_NEXT_NAME_RE = re.compile(
    r"(?:[,;&]|\band\b)\s*(?!and\b)[^\W\d_][\w.'’-]*\s+(?!and\b)[^\W\d_]{2}", re.IGNORECASE
)

# The word a name ends in goes on: "Li Wei" is not "Li Weiming".
_WORD_GOES_ON_RE = re.compile(r"[^\W\d_]{2}")
_MAX_NAME_LENGTH = 200
_MIN_LONE_NAME_LENGTH = 8

# The next entry of a list: a name and a dash at the start of a line ("Ada Kell − Department of").
_NEXT_ENTRY_RE = re.compile(r"\n(?=[^\W\d_][^\n−–—]{2,60} [−–—] )")

# An affiliation with its key at the start of a line: "1 Department of Physics", "b. Norland".
_KEYED_AFFILIATION_RE = re.compile(r"^\W{0,2}(?:\d{1,2}|[a-h])[.)\]]{0,2} +(?=[^\W\d_]{2})", re.M)
_MIN_AFFILIATION_LETTERS = 12

# An address right in front of an iD: "ada.kell@norland.example ORCID: ...".
_ADDRESS_BEFORE_RE = re.compile(r"([\w.+-]{1,64}@[\w-]+(?:\.[\w-]+)+)\W*$")

# Word tokenizer for name matching inside context snippets.
_NAME_WORD_RE = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*")

# Horizontal gap (in 0..1000 layout units) across which a separate column's text
# (e.g. a left sidebar's "Accepted: ..." line) is not part of the link's line.
_MAX_COL_GAP_LAYOUT = 90.0

# A link wider than this (in 0..1000 layout units) covers the name itself, not only an icon.
_MIN_NAME_LINK_WIDTH = 40.0

# Maximum vertical center delta (in 0..1000 layout units) for merging split
# link rects that belong to the same ORCID icon on one line.
_MERGE_LINK_Y_TOL = 20.0


def _rejoin_wrapped_orcids(text: str) -> str:
    """Rejoin ORCIDs split across a newline after a hyphen or ``orcid.org/``."""
    if not text or "\n" not in text:
        return text
    prev = None
    cur = _WRAPPED_ORCID_SLASH_RE.sub(r"\1\2", text)
    while cur != prev:
        prev = cur
        cur = _WRAPPED_ORCID_HYPHEN_RE.sub(r"\1\2", cur)
    return cur


def _extract_valid_orcid(match: re.Match[str]) -> str | None:
    """Canonicalize and ISO-7064-validate a regex match from ``_ORCID_ANY_RE``."""
    groups = match.groups()
    parts = groups[0:4] if groups[0] is not None else groups[4:8]
    if any(p is None for p in parts):
        return None
    raw = "-".join(parts).upper()
    canonical = canonicalize_orcid(raw)
    if canonical is None or not is_valid_orcid_checksum(canonical):
        return None
    return canonical


def _without_accents(text: str) -> str:
    letters = unicodedata.normalize("NFKD", text)
    return "".join(char for char in letters if not unicodedata.combining(char))


def _author_family_tokens(family: str | None) -> tuple[str, ...]:
    """Folded word tokens of a surname (handles multi-word, hyphenated, and non-Latin surnames)."""
    folded = _fold_letters(family)
    if not folded:
        return ()
    return tuple(tok for tok in re.split(r"[\W_]+", folded) if tok)


def _author_given_tokens(given: str | None) -> tuple[str, ...]:
    folded = _fold_letters(given)
    if not folded:
        return ()
    return tuple(tok for tok in re.split(r"[\W_]+", folded) if tok)


def _initial_keys(given: str, family: str) -> set[str]:
    """All plausible full-name initialisms (e.g. Milla Karoliina Salonen -> MKS, MS)."""
    given_inits = _initials(_given_tokens(given))
    fam_tokens = _author_family_tokens(family)
    if not given_inits or not fam_tokens:
        return set()
    fam_inits = [t[0] for t in fam_tokens]
    keys = {
        "".join(given_inits + fam_inits),
        given_inits[0] + "".join(fam_inits),
        "".join(given_inits) + fam_inits[-1],
        given_inits[0] + fam_inits[-1],
    }
    return {k.upper() for k in keys if len(k) >= 2}


def _names_of(authors: list[PaperAuthor]) -> tuple[tuple[str, str], ...]:
    return tuple((author.given or "", author.family or "") for author in authors)


@lru_cache(maxsize=4)
def _places_by_family(
    names: tuple[tuple[str, str], ...],
) -> dict[str, list[tuple[tuple[str, ...], list[int]]]]:
    """The family names by their first word, each with the places of its authors in *names*.

    Built once for a paper: a physics collaboration has thousands of authors and icons.
    """
    places: dict[tuple[str, ...], list[int]] = {}
    for place, (_given, family) in enumerate(names):
        tokens = _author_family_tokens(family)
        if sum(map(len, tokens)) >= 2:
            places.setdefault(tokens, []).append(place)
    by_first_word: dict[str, list[tuple[tuple[str, ...], list[int]]]] = {}
    for tokens, group in places.items():
        by_first_word.setdefault(tokens[0], []).append((tokens, group))
    return by_first_word


@lru_cache(maxsize=4)
def _places_by_initials(names: tuple[tuple[str, str], ...]) -> dict[str, list[int]]:
    places: dict[str, list[int]] = {}
    for place, (given, family) in enumerate(names):
        for key in _initial_keys(given, family):
            places.setdefault(key, []).append(place)
    return places


def _disambiguate_by_given(
    candidates: list[PaperAuthor],
    prefix_text: str,
) -> PaperAuthor | None:
    """Pick the best author among same-surname candidates using tokens before the surname."""
    if len(candidates) == 1:
        return candidates[0]
    scored = _scores_by_given(candidates, prefix_text)
    if scored and scored[0][0] > 0 and scored[0][0] > scored[1][0]:
        return scored[0][1]
    return None


def _scores_by_given(
    candidates: list[PaperAuthor],
    prefix_text: str,
) -> list[tuple[int, PaperAuthor]]:
    """How well the words before a surname fit each candidate's given name, the best first."""
    # Inspect the last few tokens directly before the surname, not those of the name before it:
    # "Ada Moss1, Bea-Lou Moss".
    own_part = _NAME_SEPARATOR_RE.split(prefix_text)[-1]
    raw_words = _NAME_WORD_RE.findall(own_part.replace("-", " "))[-5:]
    if not raw_words:
        return []
    folded_words = [_fold(w) for w in raw_words if _fold(w)]
    prefix_inits = _initials(raw_words)

    scored: list[tuple[int, PaperAuthor]] = []
    for author in candidates:
        g_tokens = _author_given_tokens(author.given)
        g_inits = _initials(_given_tokens(author.given))
        score = 0
        # Exact full given-name token match (strongest signal, e.g. "Omid" vs "Fateme").
        for gt in g_tokens:
            if len(gt) >= 2 and gt in folded_words:
                score += 4
        # Initials compatibility (e.g. "O." / "F.").
        if prefix_inits and g_inits:
            if prefix_inits[-len(g_inits) :] == g_inits:
                score += 3
            elif _initials_compatible(prefix_inits[-1:], g_inits):
                score += 1
        scored.append((score, author))
    scored.sort(key=lambda item: -item[0])
    return scored


def _ends_in_a_mark(text: str, end: int) -> bool:
    """Whether the word that ends at *end* can end in an affiliation letter: "Kella,b", "Mossb"."""
    return "a" <= text[end - 1] <= "z" and not text[end : end + 1].isalnum()


def _match_author_in_context(
    context: str,
    authors: list[PaperAuthor],
    *,
    prefer_rightmost: bool = True,
) -> PaperAuthor | None:
    """Find the author named nearest the ORCID edge of *context*.

    When ``prefer_rightmost=True`` (left-of-ORCID context), picks the surname
    ending furthest right; when ``False`` (right-of-ORCID context), picks the
    surname starting furthest left. Shared surnames are disambiguated by the
    given name immediately preceding the matched surname; unresolved ties return
    ``None``.
    """
    # An accent can be a character of its own, which would end the word: "Altinçeli̇k".
    cleaned = _without_accents(_ORCID_BADGE_RE.sub("", context or ""))
    if not cleaned.strip():
        return None

    # Build word spans with folded tokens for multi-word surname matching.
    word_matches = list(_NAME_WORD_RE.finditer(cleaned))
    if not word_matches:
        return None
    # Link geometry uses the original PDF text. Its last word before the
    # badge can still read "AnneSmith", even after a byline space repair.
    # Match the entire nearest name, preserving case and punctuation. Without
    # this check, a surname further left can take this badge and shift the rest.
    last_name = next((m for m in reversed(word_matches) if len(m[0]) > 1), word_matches[-1])
    if prefer_rightmost and any(c.isupper() for c in last_name[0][1:]):
        tail = re.split(r"[,;&]", cleaned[: last_name.end()])[-1]
        joined = {"".join(tail.split()), last_name[0]}
        if _ends_in_a_mark(cleaned, last_name.end()):
            joined |= {name[:-1] for name in joined}
        matches = [
            author
            for author in authors
            if author.family
            and _without_accents("".join(((author.given or "") + author.family).split())) in joined
        ]
        if matches:
            return matches[0] if len(matches) == 1 else None
    # Expand hyphenated words into sub-tokens while preserving character offsets.
    tokens: list[tuple[str, int, int]] = []
    for m in word_matches:
        w = m.group(0)
        sub_pos = m.start()
        for part in re.split(r"([-''’])", w):
            if not part:
                continue
            folded = _fold(part)
            if folded:
                tokens.append((folded, sub_pos, sub_pos + len(part)))
            sub_pos += len(part)
    if not tokens:
        return None

    families = _places_by_family(_names_of(authors))
    hits: list[tuple[int, int, int, tuple[str, ...], list[PaperAuthor]]] = []
    for i, (word, char_start, _end) in enumerate(tokens):
        for fam_toks, places in families.get(word) or families.get(word[:-1]) or ():
            k = len(fam_toks)
            printed = tuple(token[0] for token in tokens[i : i + k])
            if len(printed) < k:
                continue
            char_end = tokens[i + k - 1][2]
            group = [authors[n] for n in places]
            if printed != fam_toks:
                # An affiliation letter stuck to the name: "Ada Kella,b". The given name must fit.
                if (*printed[:-1], printed[-1][:-1]) != fam_toks:
                    continue
                if not _ends_in_a_mark(cleaned, char_end):
                    continue
                scored = _scores_by_given(group, cleaned[:char_start])
                if not scored or scored[0][0] <= 0:
                    continue
            hits.append((char_start, char_end, k, fam_toks, group))

    if not hits:
        return None

    if prefer_rightmost:
        # Furthest right end offset; break ties by longest multi-word surname.
        hits.sort(key=lambda h: (h[1], h[2]), reverse=True)
    else:
        # Furthest left start offset; break ties by longest multi-word surname.
        hits.sort(key=lambda h: (h[0], -h[2]))

    best_start, _best_end, _best_len, _fam, group = hits[0]
    prefix = cleaned[:best_start]
    # Also check suffix for family-first layouts if prefix has no given name.
    chosen = _disambiguate_by_given(group, prefix)
    if chosen is None and len(group) > 1:
        chosen = _disambiguate_by_given(group, cleaned[_best_end:])
    return chosen


def _author_with_address(context: str, authors: list[PaperAuthor]) -> PaperAuthor | None:
    """The author whose email address stands at the end of *context*."""
    address = _ADDRESS_BEFORE_RE.search(context[-_MAX_NAME_LENGTH:])
    if address is None:
        return None
    printed = address[1].casefold()
    return next((author for author in authors if (author.email or "").casefold() == printed), None)


def _match_author_by_initials(context: str, authors: list[PaperAuthor]) -> PaperAuthor | None:
    """Match a trailing initials token (e.g. ``MKS,`` or ``OL``) to a unique author."""
    m = _TRAILING_INITIALS_RE.search(context or "")
    if not m:
        return None
    code = re.sub(r"[^A-Z]", "", m.group(1))
    if len(code) < 2:
        return None
    places = _places_by_initials(_names_of(authors)).get(code, ())
    return authors[places[0]] if len(places) == 1 else None


def _left_and_right_text_from_lines(
    link_bbox: list[float],
    page_lines: list[dict[str, Any]],
) -> tuple[str, str, bool]:
    """Return ``(left_text, right_text, is_editorial)`` around *link_bbox* on its page.

    All coordinates are in the 0..1000 layout frame shared by
    ``contents.pdf_uri_links`` and ``contents.ref_page_lines``.
    """
    lx0, ly0, lx1, ly1 = link_bbox
    lym = (ly0 + ly1) / 2.0

    overlapping: list[dict[str, Any]] = []
    for ln in page_lines:
        bbox = ln.get("bbox")
        if not bbox or len(bbox) < 4:
            continue
        if bbox[1] - 4.0 <= lym <= bbox[3] + 4.0:
            overlapping.append(ln)
    if not overlapping:
        return "", "", False

    overlapping.sort(key=lambda ln: ln["bbox"][0])

    # Check if the row itself or an immediately adjacent line is an editorial block.
    row_full = " ".join(str(ln.get("text") or "") for ln in overlapping)
    if _EDITORIAL_CONTEXT_RE.search(row_full):
        return "", "", True
    # Also check lines directly above (within 30 layout units) in the same column.
    for ln in page_lines:
        bbox = ln.get("bbox")
        if not bbox or len(bbox) < 4:
            continue
        if (
            0.0 < ly0 - bbox[3] <= 30.0
            and bbox[0] <= lx1 + 40.0
            and bbox[2] >= lx0 - 200.0
            and _EDITORIAL_CONTEXT_RE.search(str(ln.get("text") or ""))
        ):
            return "", "", True

    left_parts: list[tuple[float, float, str]] = []
    right_parts: list[tuple[float, float, str]] = []

    for ln in overlapping:
        x0, _y0, x1, _y1 = ln["bbox"]
        text = str(ln.get("text") or "")
        if not text:
            continue
        if x1 <= lx0 + 12.0:
            left_parts.append((x0, x1, text))
        elif x0 >= lx1 - 6.0:
            right_parts.append((x0, x1, text))
        else:
            # Link sits inside this line's horizontal span: estimate char split.
            width = max(x1 - x0, 1.0)
            frac = max(0.0, min(1.0, (lx0 - x0) / width))
            cut = round(frac * len(text))
            # Finish the word directly under the icon without crossing a separator.
            while cut < len(text) and (text[cut].isalnum() or text[cut] in "-'’"):
                cut += 1
            left_slice = text[:cut].strip()
            right_slice = text[cut:].strip()
            if left_slice:
                left_parts.append((x0, lx0, left_slice))
            if right_slice:
                right_parts.append((lx1, x1, right_slice))

    # Drop unrelated left-column segments separated by a wide horizontal gap.
    kept_left: list[str] = []
    anchor_x = lx0
    for x0, x1, text in reversed(left_parts):
        if anchor_x - x1 > _MAX_COL_GAP_LAYOUT:
            break
        kept_left.append(text)
        anchor_x = x0
    kept_left.reverse()

    kept_right: list[str] = []
    anchor_rx = lx1
    for x0, x1, text in right_parts:
        if x0 - anchor_rx > _MAX_COL_GAP_LAYOUT:
            break
        kept_right.append(text)
        anchor_rx = x1

    return " ".join(kept_left).strip(), " ".join(kept_right).strip(), False


def _author_under_link(
    link_bbox: list[float],
    page_lines: list[dict[str, Any]],
    full_names: list[tuple[str, PaperAuthor]],
) -> PaperAuthor | None:
    """The one author whose printed name a wide link covers ("Bo Moss" with an icon behind it)."""
    lx0, ly0, lx1, ly1 = link_bbox
    if lx1 - lx0 < _MIN_NAME_LINK_WIDTH:
        return None
    lym = (ly0 + ly1) / 2.0
    for ln in page_lines:
        bbox = ln.get("bbox")
        text = str(ln.get("text") or "")
        if not text or not bbox or len(bbox) < 4 or not bbox[1] <= lym <= bbox[3]:
            continue
        x0, x1 = bbox[0], bbox[2]
        if x1 <= lx0 or x0 >= lx1 or _EDITORIAL_CONTEXT_RE.search(text):
            continue
        # The place of a letter is an estimate: finish the words at both ends.
        width = max(x1 - x0, 1.0)
        start, end = (round(max(0.0, min(1.0, (x - x0) / width)) * len(text)) for x in (lx0, lx1))
        while start > 0 and text[start - 1].isalpha():
            start -= 1
        while end < len(text) and text[end].isalpha():
            end += 1
        letters = _fold(text[start:end])
        named = {id(author): author for name, author in full_names if name in letters}
        if len(named) == 1:
            return next(iter(named.values()))
    return None


def _names_somebody_behind(text: str, author: PaperAuthor) -> bool:
    """Whether another name stands behind the author's: "Ada Kell1 and Raghu kumar Moss, MD".

    That person is missing in the list of authors, so an icon behind them is nobody's.
    """
    family = _author_family_tokens(author.family)
    if not family:
        return False
    # With or without an affiliation letter stuck to it.
    ends = [
        m.end()
        for m in _NAME_WORD_RE.finditer(text)
        if family[-1] in (_fold(m[0]), _fold(m[0])[:-1])
    ]
    return bool(ends and _NEXT_NAME_RE.search(text, ends[-1]))


def _full_names(authors: list[PaperAuthor]) -> list[tuple[str, PaperAuthor]]:
    """Each author's name as printed, given name first and family name first."""
    names: list[tuple[str, PaperAuthor]] = []
    for author in authors:
        given, family = _fold(author.given or ""), _fold(author.family or "")
        if given and family:
            names += [(given + family, author), (family + given, author)]
        elif len(given + family) >= _MIN_LONE_NAME_LENGTH:
            # A name read as one word: "AdaKell".
            names.append((given + family, author))
    return names


def _starts_with_name(text: str, name: str) -> bool:
    """Whether *text* starts with the folded *name*, and the last word ends there.

    One more letter is an affiliation mark: "Ada Kella,b".
    """
    rest = name
    for place, char in enumerate(text):
        letters = _fold(char)
        if not rest.startswith(letters):
            return False
        rest = rest[len(letters) :]
        if not rest:
            return not _WORD_GOES_ON_RE.match(text, place + 1)
    return False


def _opening_author(text: str, full_names: list[tuple[str, PaperAuthor]]) -> PaperAuthor | None:
    """The author whose full name *text* starts with, the longest that fits."""
    text = text[:_MAX_NAME_LENGTH].lstrip()
    letters = _fold(text)
    fits = [
        (len(name), author)
        for name, author in full_names
        if letters.startswith(name) and _starts_with_name(text, name)
    ]
    return max(fits, key=lambda fit: fit[0])[1] if fits else None


def _first_author_of_line(
    left: str, right: str, full_names: list[tuple[str, PaperAuthor]]
) -> PaperAuthor | None:
    """The first author of a line, when a link seems to stand in the middle of that name.

    The place of a link in its line is an estimate, and icons are wider than letters. So
    the text before the first of many icons can end in "Bea (Beatrix", without a surname.
    """
    if _opening_author(left, full_names) is not None:
        return None
    return _opening_author(f"{left} {right}", full_names)


def _owner_of_entry(
    entry: str, full_names: list[tuple[str, PaperAuthor]]
) -> tuple[PaperAuthor, str] | None:
    """Author and iD of an entry like "Ada Kell, MD: Resident, Ryan Hospital; ORCID: ...".

    It is read as a whole: the name can stand some lines above the iD, with an
    affiliation between them that holds a coauthor's surname.
    """
    ids = list(_ORCID_ANY_RE.finditer(entry))
    if len(ids) != 1 or _EDITORIAL_CONTEXT_RE.search(entry):
        return None
    canonical = _extract_valid_orcid(ids[0])
    owner = _opening_author(entry, full_names)
    if canonical is None or owner is None:
        return None
    letters = _fold(entry[: ids[0].start()])
    if any(name in letters for name, author in full_names if author is not owner):
        return None
    return owner, canonical


def _ids_of_a_column(
    lines: list[str], full_names: list[tuple[str, PaperAuthor]]
) -> list[tuple[str, PaperAuthor | None]]:
    """The iDs of a list whose names and iDs stand in two columns, read one after the other.

    "Ada Kell:", "Bo Moss:", "0000-...", "0000-...": the names and the iDs go together in
    their order, as long as there are as many of both.
    """
    found: list[tuple[str, PaperAuthor | None]] = []
    names: list[PaperAuthor] = []
    ids: list[str] = []
    for line in [*lines, ""]:
        match = _ORCID_ANY_RE.fullmatch(line)
        canonical = _extract_valid_orcid(match) if match else None
        if canonical is not None:
            ids.append(canonical)
            continue
        if ids:
            if len(names) > 1 and len(ids) > 1:
                owners = [author for author in names if not _has_valid_orcid(author)]
                fits = len(owners) == len(ids) and len({id(a) for a in owners}) == len(ids)
                found += zip(ids, owners if fits else [None] * len(ids), strict=True)
            names, ids = [], []
        letters = _fold(line)
        author = next((author for name, author in full_names if name == letters), None)
        names = [*names, author] if author is not None else []
    return found


def _ids_of_affiliations(
    text: str, authors: list[PaperAuthor]
) -> list[tuple[str, PaperAuthor | None]]:
    """The iDs behind a numbered affiliation, each with the one author it belongs to.

    "1 Norland University; ORCID: ...": no name stands beside such an iD, and the line
    above can end with anybody's. It is nobody's when several authors share the affiliation.
    """
    found: list[tuple[str, PaperAuthor | None]] = []
    start = 0
    for match in _ORCID_ANY_RE.finditer(text):
        before, start = text[start : match.start()][-_MAX_NAME_LENGTH * 2 :], match.end()
        canonical = _extract_valid_orcid(match)
        keys = list(_KEYED_AFFILIATION_RE.finditer(before))
        if canonical is None or not keys:
            continue
        printed = _fold(_TRAILING_ORCID_LABEL_RE.sub("", before[keys[-1].end() :]))
        if len(printed) < _MIN_AFFILIATION_LETTERS:
            continue
        holders = [author for author in authors if printed in _fold(author.affiliation or "")]
        if holders:
            found.append((canonical, holders[0] if len(holders) == 1 else None))
    return found


def _deduplicate_orcid_links(
    uri_links: Sequence[dict[str, Any]],
) -> list[tuple[int, str, list[float]]]:
    """Extract checksum-valid ``orcid.org`` links and merge split rects per icon."""
    raw: list[tuple[int, str, list[float]]] = []
    for link in uri_links:
        uri = link.get("uri") or ""
        if "orcid.org" not in uri.lower():
            continue
        canonical = canonicalize_orcid(uri)
        if canonical is None or not is_valid_orcid_checksum(canonical):
            continue
        page = link.get("page")
        bbox = link.get("bbox")
        if not isinstance(page, int) or not bbox or len(bbox) < 4:
            continue
        raw.append((page, canonical, [float(v) for v in bbox[:4]]))

    merged: list[tuple[int, str, list[float]]] = []
    for page, canonical, bbox in raw:
        ym = (bbox[1] + bbox[3]) / 2.0
        combined = False
        for idx, (mp, mc, mb) in enumerate(merged):
            if mp == page and mc == canonical:
                mym = (mb[1] + mb[3]) / 2.0
                if abs(ym - mym) <= _MERGE_LINK_Y_TOL:
                    merged[idx] = (
                        mp,
                        mc,
                        [
                            min(mb[0], bbox[0]),
                            min(mb[1], bbox[1]),
                            max(mb[2], bbox[2]),
                            max(mb[3], bbox[3]),
                        ],
                    )
                    combined = True
                    break
        if not combined:
            merged.append((page, canonical, bbox))

    # Pages 1-2 (byline) first, then back-matter pages, top-to-bottom within page.
    merged.sort(key=lambda item: (0 if item[0] <= 2 else 1, item[0], item[2][1], item[2][0]))
    return merged


def collect_printed_orcid_lines(
    contents: PaperContents,
    *,
    already: str = "",
    max_chars: int = 3000,
) -> list[str]:
    """Collect non-reference lines carrying valid printed ORCIDs not yet in *already*.

    Used to supply back-matter ORCID sections (Taylor & Francis ``ORCID``,
    eLife ``Author ORCIDs``, Ubiquity ``AUTHOR AFFILIATIONS``) to the authors
    LLM context even when ``FrontMatterResolution`` narrows the front matter.
    """
    from bibr.paper_contents import CanonicalSection

    raw_sections = getattr(contents, "sections", None)
    sections = raw_sections if isinstance(raw_sections, (list, tuple)) else ()
    raw_sentences = getattr(contents, "sentences", None)
    sentences = raw_sentences if isinstance(raw_sentences, (list, tuple)) else ()
    if not sentences:
        return []

    ref_section_ids = {
        s.section_id for s in sections if s.section_type == CanonicalSection.REFERENCES
    }
    by_section: dict[int, list[str]] = {}
    for sent in sentences:
        if sent.section_id in ref_section_ids:
            continue
        txt = (sent.text or "").strip()
        if txt:
            by_section.setdefault(sent.section_id, []).append(txt)

    seen_orcids: set[str] = set()
    for m in _ORCID_ANY_RE.finditer(_rejoin_wrapped_orcids(already or "")):
        c = _extract_valid_orcid(m)
        if c:
            seen_orcids.add(c)

    out: list[str] = []
    budget = max_chars
    for sec_texts in by_section.values():
        joined = _rejoin_wrapped_orcids("\n".join(sec_texts))
        if not _ORCID_ANY_RE.search(joined):
            continue
        lines = [ln.strip() for ln in joined.splitlines() if ln.strip()]
        for i, line in enumerate(lines):
            matches = [c for m in _ORCID_ANY_RE.finditer(line) if (c := _extract_valid_orcid(m))]
            new_ids = [c for c in matches if c not in seen_orcids]
            if not new_ids:
                continue
            # Include the previous line when the ORCID line carries no author name.
            snippet = line
            if i > 0 and not _NAME_WORD_RE.search(_ORCID_ANY_RE.sub("", line)):
                snippet = f"{lines[i - 1]} {line}"
            if len(snippet) > budget:
                break
            out.append(snippet)
            budget -= len(snippet) + 1
            seen_orcids.update(new_ids)
    return out


class AuthorOrcidHarvester:
    """Attach printed and PDF-linked ORCID iDs to extracted ``PaperAuthor`` objects."""

    def __init__(self, contents: PaperContents):
        self.contents = contents

    def harvest(self, authors: list[PaperAuthor]) -> int:
        """Backfill ``author.orcid`` from printed text and PDF URI link annotations.

        Mutates *authors* in place. Returns the number of authors updated.
        """
        if not authors:
            return 0

        claimed: set[str] = set()
        for author in authors:
            if author.orcid:
                canonical = canonicalize_orcid(author.orcid)
                if canonical and is_valid_orcid_checksum(canonical):
                    claimed.add(canonical)

        attached = self._harvest_from_printed_text(authors, claimed)
        attached += self._harvest_from_uri_links(authors, claimed)
        if attached:
            logger.info("Harvested %d author ORCID iD(s)", attached)
        return attached

    def _harvest_from_printed_text(self, authors: list[PaperAuthor], claimed: set[str]) -> int:
        from bibr.paper_contents import CanonicalSection

        raw_sections = getattr(self.contents, "sections", None)
        sections = raw_sections if isinstance(raw_sections, (list, tuple)) else ()
        raw_sentences = getattr(self.contents, "sentences", None)
        sentences = raw_sentences if isinstance(raw_sentences, (list, tuple)) else ()
        if not sentences:
            return 0

        ref_section_ids = {
            s.section_id for s in sections if s.section_type == CanonicalSection.REFERENCES
        }
        by_section: dict[int, list[str]] = {}
        for sent in sentences:
            if sent.section_id in ref_section_ids:
                continue
            txt = (sent.text or "").strip()
            if txt:
                by_section.setdefault(sent.section_id, []).append(txt)

        # A list of names and iDs that is set in two columns is read as a table.
        raw_tables = getattr(self.contents, "tables", None)
        tables = raw_tables if isinstance(raw_tables, (list, tuple)) else ()
        blocks = [*by_section.values()]
        blocks += [
            [" ".join(row) for row in table.contents]
            for table in tables
            if _ORCID_ANY_RE.search(table.tbl_html or "")
        ]

        attached = 0
        full_names = _full_names(authors)
        for sec_texts in blocks:
            joined = _rejoin_wrapped_orcids("\n".join(sec_texts))
            if not _ORCID_ANY_RE.search(joined):
                continue
            entries = [_NEXT_ENTRY_RE.split(_rejoin_wrapped_orcids(text)) for text in sec_texts]
            for entry in (entry for parts in entries for entry in parts):
                found = _owner_of_entry(entry, full_names)
                if found and found[1] not in claimed and not _has_valid_orcid(found[0]):
                    found[0].orcid = found[1]
                    claimed.add(found[1])
                    attached += 1
            lines = [ln.strip() for ln in joined.splitlines() if ln.strip()]
            placed = _ids_of_affiliations(joined, authors) + _ids_of_a_column(lines, full_names)
            for orcid, owner in placed:
                if owner is not None and orcid not in claimed and not _has_valid_orcid(owner):
                    owner.orcid = orcid
                    claimed.add(orcid)
                    attached += 1
            not_by_name = {orcid for orcid, _ in placed}
            for line_idx, line in enumerate(lines):
                matches = list(_ORCID_ANY_RE.finditer(line))
                if not matches:
                    continue
                if _EDITORIAL_CONTEXT_RE.search(line):
                    continue
                prev_end = 0
                for idx, match in enumerate(matches):
                    canonical = _extract_valid_orcid(match)
                    if canonical is None or canonical in claimed or canonical in not_by_name:
                        prev_end = match.end()
                        continue
                    left_raw = line[prev_end : match.start()]
                    left_clean = _TRAILING_ORCID_LABEL_RE.sub("", left_raw).strip()
                    next_start = matches[idx + 1].start() if idx + 1 < len(matches) else len(line)
                    right_raw = line[match.end() : next_start].strip()
                    prev_end = match.end()

                    has_left_name = bool(_NAME_WORD_RE.search(left_clean))
                    owner = _author_with_address(left_clean, authors)
                    if owner is None:
                        owner = _match_author_in_context(left_clean, authors, prefer_rightmost=True)
                    if owner is None:
                        owner = _match_author_by_initials(left_clean, authors)
                    if owner is None and idx == 0 and not has_left_name:
                        # Author name printed on the 1-2 lines directly above a bare ORCID line.
                        above = " ".join(
                            lines[j]
                            for j in range(max(0, line_idx - 2), line_idx)
                            if not _EDITORIAL_CONTEXT_RE.search(lines[j])
                        )
                        # What stands behind the iD before this one: "0000-...; Bo Reed".
                        prev_ctx = _ORCID_ANY_RE.split(above)[-1]
                        if prev_ctx:
                            owner = _match_author_in_context(
                                prev_ctx, authors, prefer_rightmost=True
                            )
                            if owner is None:
                                owner = _match_author_by_initials(prev_ctx, authors)
                    # Left-of-name ORCID layout ("[iD1] Jane Smith, [iD2] John Doe"):
                    # when left_clean matched an author who already holds a valid ORCID
                    # (or had no name at all), check right_raw for an unclaimed author.
                    if right_raw and (
                        (owner is None and not has_left_name)
                        or (owner is not None and _has_valid_orcid(owner))
                    ):
                        right_owner = _match_author_in_context(
                            right_raw, authors, prefer_rightmost=False
                        )
                        if right_owner is not None and not _has_valid_orcid(right_owner):
                            owner = right_owner

                    if owner is not None and not _has_valid_orcid(owner):
                        owner.orcid = canonical
                        claimed.add(canonical)
                        attached += 1
        return attached

    def _harvest_from_uri_links(self, authors: list[PaperAuthor], claimed: set[str]) -> int:
        if all(_has_valid_orcid(author) for author in authors):
            return 0
        raw_links = getattr(self.contents, "pdf_uri_links", None)
        uri_links = raw_links if isinstance(raw_links, (list, tuple)) else ()
        raw_lines = getattr(self.contents, "ref_page_lines", None)
        page_lines = raw_lines if isinstance(raw_lines, (list, tuple)) else ()
        if not uri_links or not page_lines:
            return 0

        deduped = _deduplicate_orcid_links(uri_links)
        if not deduped:
            return 0

        lines_by_page: dict[int, list[dict[str, Any]]] = {}
        for ln in page_lines:
            p = ln.get("page")
            if isinstance(p, int):
                lines_by_page.setdefault(p, []).append(ln)

        found: list[tuple[int, str, list[float], str, str]] = []
        for page, canonical, bbox in deduped:
            p_lines = lines_by_page.get(page)
            if not p_lines:
                continue
            left_text, right_text, is_editorial = _left_and_right_text_from_lines(bbox, p_lines)
            if not is_editorial:
                left_clean = _TRAILING_ORCID_LABEL_RE.sub("", left_text).strip()
                found.append((page, canonical, bbox, left_clean, right_text))
        full_names = _full_names(authors)
        # Pages whose icons stand in front of the names: one opens a line, with a name behind it.
        icons_in_front = {
            page
            for page, _canonical, _bbox, left_clean, right_text in found
            if not _NAME_WORD_RE.search(left_clean) and _opening_author(right_text, full_names)
        }

        attached = 0
        for page, canonical, bbox, left_clean, right_text in found:
            if canonical in claimed:
                continue
            has_left_name = bool(_NAME_WORD_RE.search(left_clean))
            owner = _author_under_link(bbox, lines_by_page[page], full_names)
            if owner is None and page in icons_in_front:
                owner = _opening_author(right_text, full_names)
            if owner is None:
                owner = _match_author_in_context(left_clean, authors, prefer_rightmost=True)
                if owner is not None and _names_somebody_behind(left_clean, owner):
                    continue
            if owner is None:
                owner = _match_author_by_initials(left_clean, authors)
            if owner is None and has_left_name:
                owner = _first_author_of_line(left_clean, right_text, full_names)
            if right_text and (
                (owner is None and not has_left_name)
                or (owner is not None and _has_valid_orcid(owner))
            ):
                right_owner = _match_author_in_context(right_text, authors, prefer_rightmost=False)
                if right_owner is not None and not _has_valid_orcid(right_owner):
                    owner = right_owner
            if owner is not None and not _has_valid_orcid(owner):
                owner.orcid = canonical
                claimed.add(canonical)
                attached += 1
        return attached


def _has_valid_orcid(author: PaperAuthor) -> bool:
    if not author.orcid:
        return False
    canonical = canonicalize_orcid(author.orcid)
    return canonical is not None and is_valid_orcid_checksum(canonical)


__all__ = [
    "AuthorOrcidHarvester",
    "collect_printed_orcid_lines",
]
