"""Finds the names a byline prints that are missing from the list of authors.

A row of the byline holds more than names: affiliations, degrees, dates, the first line of a box.
Whatever an author of the list carries (the name, the affiliation) is taken out first. A name is
two to five capitalised words of what is left, unless they stand in the title.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from itertools import chain, pairwise

from bibr.extract.core_metadata import (
    _BYLINE_SUFFIX_STOP_WORDS,
    _NAME_TOKEN_RE,
    BylineGroup,
    _author_token_variants,
    _find_token_sequences,
    _name_text,
    _name_tokens,
)
from bibr.front_tagger.assemble import _NAME_PARTICLES, _is_connective, _is_name_word
from bibr.paper import PaperAuthor

# Between two words of one name: spaces, and the full stop of an initial or of "Wm.".
_INSIDE_A_NAME_RE = re.compile(r"\s*|(?<!\w{4})[.\s]*")
_MIN_WORDS = 2
_MAX_WORDS = 5
# "PhD", "MSc", "MBChB", also with the letter of an affiliation behind it ("PhDc").
_DEGREE_RE = re.compile(
    r"\b(?:Ph\.?\s?D|D\.?\s?Phil|M\.?\s?Phil|[BM]\.?\s?H?Sc|[BM]A?Sc|MBCh?B|M\.?\s?Ed|Ed\.?\s?D|"
    r"Pharm\.?\s?D|Dr\.?\s?PH|Psy\.?\s?D|D\.?\s?Sc|Dipl?|Prof|Dr)[a-z]?\b\.?"
)
# Behind these words a row names no author any more: "Received: 27 April", "Department of".
_BELOW_THE_NAMES = _BYLINE_SUFFIX_STOP_WORDS | {"cite", "key", "keywords"}


def unlisted_names(
    byline: BylineGroup, authors: Sequence[PaperAuthor], title: str = ""
) -> dict[str, str]:
    """The names the byline prints that no author of the list has, each with its place.

    ``behind``: after the last author of the list, which was cut short then. ``title``: in one
    row with the title, where names count from the first author of the list on. Else ``gap``.
    """
    found: dict[str, str] = {}
    printed: set[int] = set()
    rows = [_in_row(row, authors) for row in byline.missing_inference_raw_texts]
    for names, listed in rows:
        if listed <= printed or any(listed < others for _, others in rows):
            continue  # A heading, or a citation or contact line that repeats an author.
        printed |= listed
        found = names | dict.fromkeys(found, "gap")
    for row in filter(None, byline.title_bounded_raw_texts):
        names, _ = _in_row(row, authors, has_title=True)
        found = dict.fromkeys(names, "title") | found
    # The title, and "Gloria Balbo" where the list has "Gloria Balboa": in "Balboa,b" the
    # last letter looks like the key of an affiliation.
    texts = [_name_tokens(title), *chain.from_iterable(map(_author_token_variants, authors))]
    return {
        name: place
        for name, place in found.items()
        if not any(
            _find_token_sequences(text, _name_tokens(name), glued_keys=True) for text in texts
        )
    }


def _in_row(
    row: str, authors: Sequence[PaperAuthor], has_title: bool = False
) -> tuple[dict[str, str], set[int]]:
    """The unlisted names of one row with their places, and which authors of the list it prints."""
    text = _name_text(_DEGREE_RE.sub(";", row))
    words = list(_NAME_TOKEN_RE.finditer(text))
    tokens = tuple(word.group().casefold() for word in words)
    printed = {
        number: places
        for number, author in enumerate(authors)
        if (places := _places(tokens, author))
    }
    if not printed:
        return {}, set()
    listed = {
        index for places in printed.values() for start, end in places for index in range(start, end)
    }
    in_address = _in_affiliations(tokens, authors)
    first = min(listed) if has_title else 0
    # A contact line can print an author once more, below the names.
    last = max(min(places)[1] - 1 for places in printed.values())
    in_capitals = all(words[index].group().isupper() for index in listed)
    runs: list[list[int]] = [[]]
    others = 0
    for index in range(first, len(words)):
        word = words[index].group()
        is_known = index in listed or index in in_address
        if index > last and not is_known and tokens[index] in _BELOW_THE_NAMES:
            break
        if index and not _INSIDE_A_NAME_RE.fullmatch(
            text, words[index - 1].end(), words[index].start()
        ):
            runs.append([])
        if is_known or not _can_be_in_a_name(word):
            if not is_known and word.islower() and len(word) > 2 and not _is_connective(word):
                runs[-1].clear()  # "Objective We evaluated"
            runs.append([])
            others += index < last and not (is_known or _is_connective(word) or len(word) < 3)
        else:
            runs[-1].append(index)
    names = {}
    for run in runs if others <= len(listed) else ():  # else it is running text
        if name := _name([words[index].group() for index in run], in_capitals):
            names[_as_printed(name, row)] = "behind" if run[0] > last else "gap"
    return names, set(printed)


def _places(row: tuple[str, ...], author: PaperAuthor) -> list[tuple[int, int]]:
    """Where the row prints the author, also without the middle name."""
    given, family = _name_tokens(author.given or ""), _name_tokens(author.family or "")
    names = {*_author_token_variants(author), (*given[:1], *family)}
    return [
        place
        for name in names
        if len(name) > 1 or name in _author_token_variants(author)
        for place in _find_token_sequences(row, name, glued_keys=True)
    ]


def _in_affiliations(row: tuple[str, ...], authors: Sequence[PaperAuthor]) -> set[int]:
    """The words of the row that stand side by side in an affiliation bibr has read."""
    affiliations = {author.affiliation for author in authors if author.affiliation}
    pairs = {pair for text in affiliations for pair in pairwise(_name_tokens(text))}
    return {
        index + side for index, pair in enumerate(pairwise(row)) if pair in pairs for side in (0, 1)
    }


def _can_be_in_a_name(word: str) -> bool:
    return (
        word in _NAME_PARTICLES
        or (len(word) == 1 and word.isupper())
        or (_is_name_word(word) and not _is_connective(word))
    )


def _name(words: list[str], in_capitals: bool) -> list[str]:
    """The run of words as a name, without the degree behind it; empty when it is none."""
    while (
        len(words) > _MIN_WORDS and len(words[-1]) > 1 and words[-1].isupper() and not in_capitals
    ):
        words = words[:-1]  # "Wayne Martini MD"
    full = [word for word in words if word not in _NAME_PARTICLES]
    is_name = _MIN_WORDS <= len(full) <= _MAX_WORDS and any(
        len(word) > 1 and (in_capitals or not word.isupper()) for word in full
    )
    return words if is_name else []


def _as_printed(name: Sequence[str], row: str) -> str:
    """The name with the accents and full stops of the row."""
    letters = (r"[\u0300-\u036f]*".join(map(re.escape, word)) for word in name)
    match = re.search(r"[\u0300-\u036f]*[.\s]*".join(letters), unicodedata.normalize("NFKD", row))
    printed = match.group() if match else " ".join(name)
    return unicodedata.normalize("NFC", " ".join(printed.split()))
