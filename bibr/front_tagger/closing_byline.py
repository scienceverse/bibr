"""Find the author list of a paper that signs off with it.

Many letters and editorials print their title and go straight to their text. The
names stand behind the last paragraph, their addresses below them. The tagger
reads the first pages: it gives such a paper no author, or the names without the
addresses. Shown the title and this block as one title page, it reads the block
like any other byline.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import accumulate, pairwise
from typing import TYPE_CHECKING

from bibr.extract.front_role_features import FrontRegion

if TYPE_CHECKING:
    from bibr.schemas import AuthorLLM

# How much of the paper's text, references aside, stands in front of the names.
_MIN_TEXT_WORDS = 80
_MIN_TEXT_SHARE = 1 / 3
# The rows read below the first names, and those of a long list of people.
_MAX_REGIONS = 16
_MAX_LISTED_REGIONS = 80
# How far below a single name its address may start.
_ADDRESS_WITHIN = 2
_MAX_ADDRESS_WORDS = 40
_MIN_SENTENCE_WORDS = 5
# Affiliation letters that the text layer glues to a name ("Jacob Gluskia,b").
_MAX_GLUED_LETTERS = 3

_NO_TEXT_LABELS = frozenset(
    {"header", "footer", "number", "table", "image", "chart", "seal", "formula_number"}
    | {"formula", "display_formula", "header_image", "footer_image", "figure_title"}
    | {"vision_footnote", "aside_text"}
)
_HEADING_LABELS = frozenset({"doc_title", "paragraph_title"})
_REFERENCE_LABELS = frozenset({"reference", "reference_content"})
_BETWEEN_NAMES_RE = re.compile(r"[,;&]|\s(?:and|und|et|y)(?=\s|$)")
# A raised key behind a name or in front of an address; a small letter of its own
# is one too. A digit inside a word is none ("NPM1c").
_KEY = r"[\d*∗⁎†‡§¶#✉\u00b9\u00b2\u00b3\u2070-\u2079]{1,24}"
_KEYS_RE = re.compile(rf"(?:(?<!\w){_KEY}|{_KEY}(?!\w)|(?<!\S)[a-z](?!\S))+")
# "PhD", "MMSc"; "DHSca" with the letter of an address behind it.
_DEGREE_RE = re.compile(r"(?:[A-Z][a-z]?){2,6}|[A-Z]{2}(?:[A-Z][a-z]?){0,3}[a-z]{0,3}")
_EMAIL_RE = re.compile(r"\S@\S")
# "1 Department of Physics, …" at the foot of the page, below the names.
_OPENS_WITH_KEY_RE = re.compile(
    r"\s*(?:\d{1,2}|[a-z]|[*∗⁎†‡§¶#\u00b9\u00b2\u00b3\u2070-\u2079])\s*[A-Z]"
)
_GROUP_RE = re.compile(r"(?:on behalf of|for)\s+the\b", re.IGNORECASE)
# "Competing Interests", "Data Availability": two capitalised words that name nobody.
_NOTE_WORDS = frozenset(
    {"acknowledgements", "acknowledgments", "availability", "competing", "conflict", "conflicts"}
    | {"contribution", "contributions", "data", "declaration", "declarations", "disclosure"}
    | {"disclosures", "ethics", "funding", "interest", "interests", "references", "statement"}
    | {"supplementary", "support"}
)
# The heading of an answer to the letter, which its own authors sign: "Dr. Lin replies",
# "Response to Ruiz and colleagues", "Comment on the above". A heading of the paper itself
# can open alike: "Response to treatment in the study by Kim et al.".
_DOCTOR = r"(?:drs?|prof(?:essor)?s?)\b\W.*"
_TEAM = (
    r"(?-i:[^\W\d_a-z])\S*\s+(?:\S+\s+){0,2}"
    r"(?:et\s+al\b\.?|(?:and|&)\s+(?:colleagues|co-?workers)\b)"
)
_ITEM = (
    "(?:article|comment|communication|contribution|correspondence|editorial|letter|note|paper)s?"
)
_ANSWER_RE = re.compile(
    r"\W*+(?:(?:in\s+)?reply(?:\W*|\s+(?:by|from|of|to)\b.*)"
    r"|(?:in\s+)?response(?:\W*|\s+(?:by|from|of)\s+(?:the\s+)?authors?\b.*"
    r"|\s+to\s+(?:the\s+)?(?:comments?|correspondence|editors?|letters?)\b.*"
    rf"|\s+(?:by|from|of|to)\s+(?:{_DOCTOR}|{_TEAM}.*))"
    r"|(?:the\s+)?authors?\W{0,3}s?\W{0,3}(?:reply|replies|respond|response)\b.*"
    rf"|(?:{_DOCTOR}|{_TEAM})\s(?:reply|replies|responds?)\W*"
    rf"|comments?\s+on\s+the\s+(?:above|foregoing|preceding|previous)(?:\s+{_ITEM}\b.*)?\W*)",
    re.IGNORECASE | re.DOTALL,
)
_MAX_ANSWER_WORDS = 20
# A heading over the names of other people, down to the next heading.
_OTHER_PEOPLE_RE = re.compile(
    r"\b(?:board|collaborators|committee|consortium|contributors|(?:academic|associate|guest"
    r"|handling)\s+editor|editors|investigators|members|participants|referees?|reviewers?|staff"
    r"|(?:edited|reviewed)\s+by)\b",
    re.IGNORECASE,
)
# One over people who are thanked: the names right below it are theirs, down to the first
# text, for letters are often signed below their acknowledgements.
_THANKED_RE = re.compile(r"\b(?:acknowledge?ments?|thank(?:s|ed)?|in\s+memory)\b", re.IGNORECASE)
# "We are grateful to the following people." opens the list, and "We thank the University
# of York." is a text, no address.
_LIST_FOLLOWS_RE = re.compile(r"\bfollowing(?:\s+[a-z][\w'’-]*){0,8}\s*[.:]?\s*$|:\s*$")
_TEXT_RE = re.compile(
    r"\b(?:we|our|my|is|are|was|were|has|have|been|thank\w*|grateful|indebted|supported|funded"
    r"|acknowledged?|appreciated?)\b",
    re.IGNORECASE,
)
_MAX_LABEL_WORDS = 20


@dataclass(frozen=True)
class ClosingByline:
    """The rows of names and addresses, and the people they name as printed."""

    names: tuple[str, ...]
    regions: tuple[FrontRegion, ...]

    def names_without(self, rows: Collection[int]) -> tuple[str, ...]:
        """The people that the other rows name, when *rows* are known to be addresses."""
        return _names_in(row for at, row in enumerate(self.regions) if at not in rows)


def _person(text: str) -> str | None:
    """The name that ``text`` prints, without titles and degrees; ``None`` for anything else."""
    from bibr.front_tagger.assemble import _HONORIFICS, _NAME_PARTICLES, _NOT_GIVEN_WORDS

    words = text.split()
    while words and words[0].strip(".").casefold() in _HONORIFICS:
        words.pop(0)
    # In "ANA MARIA RUIZ" the last word is no degree, in "ANA RUIZ PHD" it is.
    capitals = len(words) > 2 and all(word.isupper() for word in words[:2])
    while (
        len(words) > 2 and _is_degree(words[-1], known=capitals) and len(words[-2].strip(".")) > 1
    ):
        words.pop()
    if not 2 <= len(words) <= 6 or not words[0][:1].isupper():
        return None
    for word in words:
        letters = re.sub(r"[.'’‘\-\u2010\u2011]", "", word)
        if word in _NAME_PARTICLES:
            continue
        if not letters.isalpha() or not word[0].isupper():
            return None
        if word.casefold() in _NOT_GIVEN_WORDS or word.casefold() in _NOTE_WORDS:
            return None
    return " ".join(words) if len(words[-1].strip(".")) > 1 else None


def _is_degree(text: str, *, known: bool = False) -> bool:
    """ "PhD", "MMSc" or "M.D.", by its capitals; with ``known`` only the common ones."""
    from bibr.front_tagger.assemble import _CREDENTIALS, _MIXED_CASE_DEGREES

    letters = text.replace(".", "")
    if letters in _MIXED_CASE_DEGREES or letters.casefold() in _CREDENTIALS | {"md", "rn", "do"}:
        return True
    return not known and bool(_DEGREE_RE.fullmatch(letters))


def _names_in_front(text: str) -> tuple[list[str], bool] | None:
    """The names ``text`` starts with, and whether an address follows them in it.

    ``None`` when it opens with anything but names, their keys and degrees.
    """
    from bibr.extract.affiliation_rules import _is_country
    from bibr.front_tagger.assemble import _INSTITUTION_RE

    names: list[str] = []
    line = " ".join(text.split()).lstrip("-–— ")
    ends = [match.span() for match in _BETWEEN_NAMES_RE.finditer(line)]
    for (_, start), (end, _) in pairwise([(0, 0), *ends, (len(line), len(line))]):
        part = line[start:end]
        if _GROUP_RE.match(part.strip()):
            return names, False
        if _EMAIL_RE.search(part):
            return names, True
        pieces = _KEYS_RE.split(part)
        first, *rest = [piece.strip() for piece in pieces]
        if not first and not any(rest):
            continue  # only keys: "2,3"
        address = _INSTITUTION_RE.search(part)
        if not first:
            return names, bool(address)  # a key in front of the words: an address or a note
        if inside := _INSTITUTION_RE.search(first):
            first = first[: inside.start()].strip()
        if _is_country(first):
            return None  # "Los Angeles, CA, USA" ends an address
        if name := _person(first):
            names.append(name)
        elif not (_is_degree(first) and names) or address:
            return (names, True) if names and address else None
        if address or any(rest):
            return names, bool(address)
    return names, False


def _folded(text: str) -> str:
    from bibr.front_tagger.assemble import _fold

    return "".join(ch for ch in _fold(text) if ch.isalpha())


def _names_in(rows: Iterable[FrontRegion]) -> tuple[str, ...]:
    """The people that *rows* start with, each once."""
    found = (_names_in_front(row.text) for row in rows)
    return tuple(dict.fromkeys(name for names in found if names for name in names[0]))


def _is_address(text: str) -> bool:
    """Whether a row has an institution, an e-mail address or a country ("Leeds, UK") in it."""
    from bibr.extract.affiliation_rules import _is_country
    from bibr.front_tagger.assemble import _INSTITUTION_RE

    _place, comma, last = text.rstrip(" .\r\n").rpartition(",")
    return bool(
        _INSTITUTION_RE.search(text)
        or _EMAIL_RE.search(text)
        or comma
        and _is_country(last.strip())
    )


def _is_listed(row: FrontRegion) -> bool:
    """Whether *row* belongs to a list of people: it names some, or gives an address."""
    found = _names_in_front(row.text)
    return bool(found and found[0]) or _is_address(row.text)


def _prose(region: FrontRegion) -> int:
    """How many words of running text *region* holds. Names and addresses are none."""
    if region.label in _HEADING_LABELS | _REFERENCE_LABELS | _NO_TEXT_LABELS:
        return 0
    words = region.text.split()
    if len(words) > _MAX_ADDRESS_WORDS or _is_sentence(words):
        return len(words)
    return 0 if _is_listed(region) else len(words)


def _is_sentence(words: Sequence[str]) -> bool:
    """Whether most *words* are written small, as in a sentence and in no address."""
    small = sum(word[:1].islower() for word in words)
    return len(words) >= _MIN_SENTENCE_WORDS and 2 * small > len(words)


def _own_rows(rows: Sequence[FrontRegion], title: str | None) -> tuple[int, int]:
    """Where the paper starts and ends in *rows*.

    It starts at its *title*, since a file cut from an issue can open with the end of
    the paper before it. The title of the next paper ends it, or an answer to this one.
    """
    key = _folded(title or "")
    start = next((at for at, row in enumerate(rows) if key and key in _folded(row.text)), 0)
    words = 0
    for at in range(start, len(rows)):
        row = rows[at]
        if words >= _MIN_TEXT_WORDS and (
            row.label == "doc_title"
            or (len(row.text.split()) <= _MAX_ANSWER_WORDS and _ANSWER_RE.fullmatch(row.text))
        ):
            return start, at
        words += _prose(row)
    return start, len(rows)


def _running_text(
    regions: Sequence[FrontRegion], first_page_index: int, title: str | None
) -> tuple[list[FrontRegion], int, int]:
    """The rows in reading order, the first one behind the paper's text, and the paper's end."""
    from bibr.front_tagger.assemble import _INSTITUTION_RE

    rows = sorted(
        (
            region
            for region in regions
            if region.page >= first_page_index
            and region.text.strip()
            and (
                (region.label or "") not in _NO_TEXT_LABELS
                or (region.label == "footer" and _OPENS_WITH_KEY_RE.match(region.text))
                and _INSTITUTION_RE.search(region.text)
            )
        ),
        key=lambda region: (region.page, region.index),
    )
    start, end = _own_rows(rows, title)
    words = [_prose(row) for row in rows[start:end]]
    needed = max(_MIN_TEXT_WORDS, sum(words) * _MIN_TEXT_SHARE)
    in_front = accumulate(words, initial=0)
    behind = next((at for at, count in enumerate(in_front, start=start) if count >= needed), end)
    return rows, behind, end


def opening_rows(
    regions: Sequence[FrontRegion], first_page_index: int = 0, title: str | None = None
) -> list[FrontRegion]:
    """The regions of the first page, without those behind the running text of a short paper."""
    rows, behind, _end = _running_text(regions, first_page_index, title)
    closing = {id(row) for row in rows[behind:]}
    return [r for r in regions if r.page == first_page_index and id(r) not in closing]


def _is_heading(row: FrontRegion) -> bool:
    """Whether *row* is a heading, or a line that opens a list: "Reviewed by:", "Academic Editor"."""
    if row.label in _HEADING_LABELS:
        return True
    named = _OTHER_PEOPLE_RE.search(row.text) or _THANKED_RE.search(row.text)
    if named is None:
        return False
    words = row.text.split()
    label = len(words) <= _MAX_LABEL_WORDS and words[-1].endswith(":")
    return label or named.group() == row.text.strip()


def _block_from(rows: Sequence[FrontRegion], start: int, stop: int) -> Sequence[FrontRegion] | None:
    """The rows from *start* on, as many as the list of people has; ``None`` for an endless one."""
    end = min(stop, start + _MAX_REGIONS)
    while end < stop and any(map(_is_listed, rows[end : min(stop, end + 2)])):
        if end - start >= _MAX_LISTED_REGIONS:
            return None
        end += 1
    return rows[start:end]


def closing_bylines(
    regions: Sequence[FrontRegion], first_page_index: int = 0, title: str | None = None
) -> Iterator[ClosingByline]:
    """The blocks behind the running text that open with a list of names.

    A row must hold nothing but names, their keys and degrees in front of the
    first address. One name alone needs an address in its row or right below it.
    The rows end where another paper, or an answer to this one, begins; *title*
    tells where they start. Reviewers, editors and people who are thanked are
    left out by the heading over their names.
    """
    rows, behind, end = _running_text(regions, first_page_index, title)
    others = thanked = False
    for position in range(behind, end):
        region = rows[position]
        if _is_heading(region):
            others = _OTHER_PEOPLE_RE.search(region.text) is not None
            thanked = not others and _THANKED_RE.search(region.text) is not None
            continue
        found = None if others else _names_in_front(region.text)
        # The first text ends the list of people who are thanked: the thanks themselves.
        thanked = thanked and (
            bool(found and found[0])
            or _LIST_FOLLOWS_RE.search(region.text) is not None
            or (_is_address(region.text) and not _TEXT_RE.search(region.text))
        )
        if thanked or not found or not found[0]:
            continue
        stop = next(
            (
                later
                for later in range(position + 1, end)
                if _is_heading(rows[later]) or rows[later].page > region.page + 1
            ),
            end,
        )
        block = _block_from(rows, position, stop)
        if block is None:
            return
        names, address = found
        if (
            len(names) == 1
            and not address
            and not any(_is_address(below.text) for below in block[1 : 1 + _ADDRESS_WITHIN])
        ):
            continue
        yield ClosingByline(_names_in(block), tuple(block))


def _is_name_of(printed: str, author: AuthorLLM) -> bool:
    read = _folded(f"{author.given or ''}{author.family or ''}")
    printed = _folded(printed)
    return (
        bool(read) and printed.startswith(read) and len(printed) - len(read) <= _MAX_GLUED_LETTERS
    )


def names_all(names: Sequence[str], authors: Sequence[AuthorLLM]) -> bool:
    """Whether ``authors`` are the people in ``names``, each once and in the same order."""
    return len(names) == len(authors) and all(map(_is_name_of, names, authors))


def addressed(authors: Iterable[AuthorLLM]) -> int:
    """How many of *authors* have an address."""
    return sum(bool(author.affiliation) for author in authors)


def names_each(names: Sequence[str], authors: Sequence[AuthorLLM]) -> bool:
    """Whether every one of ``authors`` is among the people in ``names``."""
    return all(any(_is_name_of(name, author) for name in names) for author in authors)


def printed_in(regions: Iterable[FrontRegion], authors: Sequence[AuthorLLM]) -> bool:
    """Whether ``regions`` print the whole name of one of ``authors``."""
    text = _folded(" ".join(region.text for region in regions))
    names = [_folded(f"{author.given or ''}{author.family or ''}") for author in authors]
    return any(name and name in text for name in names)


__all__ = [
    "ClosingByline",
    "addressed",
    "closing_bylines",
    "names_all",
    "names_each",
    "opening_rows",
    "printed_in",
]
