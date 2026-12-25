"""Surnames as printed, without the raised keys behind them.

Print raises an affiliation key behind a name, and the text of a PDF or a scan
runs the two together: "Marshall" with a raised "d,e" reads "Marshalld,e". The
styled source of a row still tells which characters are raised, and so where the
name ends. An LLM sees the text alone. It can keep a key as the end of a surname
("Marshallde"), or take a letter of the name for a key and cut it off ("Madalis"
for "Madaliso" with a raised "d").
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import islice

from bibr.paper import PaperAuthor
from bibr.paper_contents import PaperSentence
from bibr.utils.inline_markup import SUP, parse

# The byline is among these first rows, also behind a cover page.
_FRONT_ROWS = 80
_WORD_RE = re.compile(r"[^\W\d_]+(?:[-‐‑'’ʼ][^\W\d_]+)*")
# The most letters an LLM keeps of the keys, or cuts from the end of a name.
_MAX_LETTERS = 3
# The most words of a surname ("van der Berg").
_MAX_WORDS = 4
# Stands where raised characters were taken out of a row. Not whitespace.
_KEY = "\x00"
_NAME_GAP_RE = re.compile(r"[\s.]*")


@dataclass(frozen=True)
class PrintedRow:
    """One front-matter row, with its raised characters taken out."""

    text: str  # _KEY where raised characters stood
    keys: tuple[str, ...]  # those characters, one entry per _KEY
    from_ocr: bool

    @property
    def names(self) -> str:
        """The row as a reader sees its names: nothing raised, and no key glued to a word."""
        return self.text.replace(_KEY, " ")


def _is_raised(ch: str, style: int) -> bool:
    return bool(style & SUP) or unicodedata.decomposition(ch).startswith("<super>")


def printed_rows(sentences: Iterable[PaperSentence]) -> list[PrintedRow]:
    """The first rows of a paper; a paragraph split into several sentences is one row."""
    rows: list[PrintedRow] = []
    seen: set[str] = set()
    for sentence in islice(sentences, _FRONT_ROWS):
        source = sentence.styled_source
        if source in seen:
            continue
        if source:
            seen.add(source)
            text, styles = parse(source)
        else:
            text = sentence.text or ""
            styles = [0] * len(text)
        out: list[str] = []
        keys: list[str] = []
        for ch, style in zip(text.replace(_KEY, " "), styles, strict=True):
            if not _is_raised(ch, style):
                out.append(ch)
            elif out and out[-1] == _KEY:
                keys[-1] += ch
            else:
                out.append(_KEY)
                keys.append(ch)
        plain = unicodedata.normalize("NFC", "".join(out))
        rows.append(PrintedRow(plain, tuple(keys), sentence.from_ocr))
    return rows


def _letters(value: str) -> str:
    """The letters of *value* without case and accents, one character for each."""
    return "".join(unicodedata.normalize("NFD", ch)[0].lower()[:1] for ch in value if ch.isalpha())


@dataclass(frozen=True)
class _Surname:
    """The words printed behind an author's given name."""

    printed: str  # its letters, folded
    text: str
    key: str  # the raised characters directly behind it; empty when there are none
    from_ocr: bool
    row_keys: frozenset[str]  # every letter that is raised in the row


def _surnames_behind(given: str, rows: Sequence[PrintedRow]) -> list[_Surname]:
    """What the paper prints behind *given*, in every length a surname can have."""
    given_words = _WORD_RE.findall(given)
    if not given_words:
        return []
    last_given = _letters(given_words[-1])
    found = []
    for row in rows:
        words = list(_WORD_RE.finditer(row.text))
        row_keys = frozenset(ch for key in row.keys for ch in _key_letters(key))
        for index, word in enumerate(words):
            if _letters(word[0]) != last_given:
                continue
            for end in range(index + 1, min(index + 1 + _MAX_WORDS, len(words))):
                # Anything but a space or the dot of an initial ends the name.
                if not _NAME_GAP_RE.fullmatch(row.text, words[end - 1].end(), words[end].start()):
                    break
                stop = words[end].end()
                key = ""
                if (
                    row.text[stop : stop + 1] == _KEY
                    and not row.text[stop + 1 : stop + 2].isalpha()
                ):
                    key = row.keys[row.text.count(_KEY, 0, stop)]
                text = row.text[words[index + 1].start() : stop]
                found.append(_Surname(_letters(text), text, key, row.from_ocr, row_keys))
    return found


def _key_letters(key: str) -> str:
    """The lower-case letters of a raised key: "de" of "d,e*"."""
    folded = unicodedata.normalize("NFKC", key)
    return "".join(ch for ch in folded if ch.isalpha() and ch.islower())


def _without_last_letters(value: str, count: int) -> str:
    end = len(value)
    while count and end:
        end -= 1
        count -= value[end].isalpha()
    return value[:end].rstrip(" ,;")


def _may_be_keys(letters: str, row_keys: frozenset[str]) -> bool:
    """Whether *letters* can be keys of this row that OCR read as ordinary letters."""
    return all(any(abs(ord(ch) - ord(key)) <= 1 for key in row_keys) for ch in letters)


def _as_printed(family: str, surname: _Surname) -> str | None:
    """*family* with the end that *surname* prints; None when they are different names."""
    read, printed = _letters(family), surname.printed
    if not surname.key or not read or not printed or read == printed:
        return None
    if read.startswith(printed):
        extra = read[len(printed) :]
        if len(extra) <= _MAX_LETTERS and _key_letters(surname.key).startswith(extra):
            return _without_last_letters(family, len(extra)) or None
        return None
    if len(read) < 3 or not printed.startswith(read) or len(printed) - len(read) > _MAX_LETTERS:
        return None
    missing = printed[len(read) :]
    if surname.from_ocr and _may_be_keys(missing, surname.row_keys):
        return None  # the LLM may be right: OCR can read a raised letter as a plain one
    tail = [ch for ch in surname.text if ch.isalpha()][-len(missing) :]
    return family + "".join(ch.upper() if family.isupper() else ch.lower() for ch in tail)


def restore_printed_surnames(
    authors: list[PaperAuthor], rows: Sequence[PrintedRow]
) -> list[PaperAuthor]:
    """Give the surnames that an LLM read with a key, or cut short, their printed end.

    A surname changes only when the paper prints the author's given name and right
    behind it the same surname with another end and a raised key. The authors that
    changed are returned.
    """
    if not any(row.keys for row in rows):
        return []
    changed = []
    for author in authors:
        if not author.given or not author.family or "organization" in (author.role or []):
            continue
        surnames = _surnames_behind(author.given, rows)
        if any(surname.printed == _letters(author.family) for surname in surnames):
            continue  # it is printed like this
        ends = {end for surname in surnames if (end := _as_printed(author.family, surname))}
        if len(ends) == 1:
            author.family = ends.pop()
            changed.append(author)
    return changed
