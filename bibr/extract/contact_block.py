"""Reads whom a paper names for correspondence, from the block that prints names and addresses.

"*CORRESPONDENCE Ada Kell, bmoss@x.org Cleo Orr, akell@y.org" says who the corresponding authors
are and which address is whose, also where an address spells somebody else. A block without a
name ("✉email: a@x.org; b@y.org") goes with the authors who carry its mark in the byline.
"""

from __future__ import annotations

import re
from collections.abc import Container, Sequence
from typing import NamedTuple

from bibr.extract.author_email_harvester import (
    _EMAIL_RE,
    _NON_CORR_STAR_NOTE_RE,
    _OFFICE_ADDRESS_RE,
    _SERIES_ADDRESS_RE,
    _WORD_RE,
    _fold,
    _names_another_author,
    _repair_wrapped_emails,
    _spells,
)
from bibr.models import PaperAuthor

# "Correspondence", "*CORRESPONDENCE", "Corresponding authors:", "CONTACT", "Address for
# correspondence". What stands behind it has to be an author's name.
_CUE_RE = re.compile(
    r"[\W\d_]*(?:(?:co-?)?corresponding\s+authors?\b|(?-i:CONTACT)\b"
    r"|(?:author\s+for\s+|for\s+|address(?:\s+for)?\s+)?correspondence\b"
    r"|to\s+whom\s+correspondence\s+(?:may|should)\s+be\s+addressed\b)",
    re.IGNORECASE,
)
# What makes the cue a label, when no address follows: not "Correspondence between A. Kell and".
_LABEL_END_RE = re.compile(r"\s*(?:[:.\n]|to\b)", re.IGNORECASE)
_MARK_RE = re.compile(r"[*∗⁎✉]")
# All that can stand with the addresses behind a mark: "* E-mail: a@x.org (A.K.) and b@y.org".
_BESIDE_ADDRESSES_RE = re.compile(
    r"\b(?:e-?\s?mails?(?:\s+address(?:es)?)?|corresponding\s+authors?|correspondence|and)\b"
    r"|\([^()@]{1,12}\)|[\W_]",
    re.IGNORECASE,
)
# "ada." in "Correspondence to Dr Ada Kell; ada.", before the line with "kell@x.org".
_FIRST_LINE_RE = re.compile(r"(?:^|[\s;,:(])([^\W\d_]{2,30}[.-])\s+$")
_INSIDE_A_NAME_RE = re.compile(r"[\s.\-\u2010-\u2015'’]*")
_MAX_ROWS_TO_AN_ADDRESS = 3
_MAX_ENTRIES = 8
_MAX_WORDS_TO_THE_NAME = 4  # "Correspondence to: Prof. Dr. Ada Kell"
_MAX_MIDDLE_NAMES = 2


class Contact(NamedTuple):
    author: PaperAuthor
    email: str | None


class _Name(NamedTuple):
    start: int
    end: int
    author: PaperAuthor


def printed_contacts(
    rows: Sequence,
    authors: list[PaperAuthor],
    headings: Sequence[str] = (),
    front: Container[int] | None = None,
) -> list[Contact]:
    """The authors the paper names for correspondence, each with the address printed for them.

    Empty when no block names an author, or when names and addresses cannot be paired.
    ``headings`` can hold the byline, which is read as a heading at times. A block opens in one
    of the ``front`` rows (their places in ``rows``, by default all) and can go on behind them.
    """
    front = range(len(rows)) if front is None else front
    found: dict[int, Contact] = {}
    for at in range(len(rows)):
        for contact in _named_in_block(rows, at, authors) if at in front else ():
            held = found.get(id(contact.author))
            if held is None or (held.email is None and contact.email):
                found[id(contact.author)] = contact
    return list(found.values()) or _with_the_mark(
        [row.text or "" for n, row in enumerate(rows) if n in front], authors, headings
    )


def _named_in_block(rows: Sequence, first: int, authors: list[PaperAuthor]) -> list[Contact]:
    """Whom the block that opens in the row names."""
    opening = rows[first].text or ""
    if not (cue := _CUE_RE.match(opening)):
        return _starred_name(opening, authors)
    block = rows[first + 1 : _end_of_block(rows, first, authors)]
    text = _repair_wrapped_emails("\n".join([opening[cue.end() :], *(r.text or "" for r in block)]))
    if address := _EMAIL_RE.search(text):
        # "Bo Moss b@x.org † Present address: Ada Kell, East College"
        text = text[: address.end()] + re.split(r"[†‡§¶‖]", text[address.end() :], maxsplit=1)[0]
    names = _names(text, authors)
    if not names:
        return _spelled(text, authors)
    contacts = _paired(text, names, authors)
    is_contact = any(contact.email for contact in contacts) or _LABEL_END_RE.match(text)
    words_before = _WORD_RE.findall(text, 0, names[0].start)
    return contacts if is_contact and len(words_before) <= _MAX_WORDS_TO_THE_NAME else []


def _starred_name(row: str, authors: list[PaperAuthor]) -> list[Contact]:
    """ "* Ada Kell a@x.org": the names below it, without a star, are no contacts."""
    text = _repair_wrapped_emails(row)
    if (
        "@" not in text
        or not _MARK_RE.match(text.lstrip())
        or _NON_CORR_STAR_NOTE_RE.search(text)
        or len(names := _names(text, authors)) != 1
    ):
        return []
    (name,) = names
    is_alone = _fold(_EMAIL_RE.split(text, maxsplit=1)[0]) == _fold(text[name.start : name.end])
    contacts = _paired(text, names, authors)
    addresses = [m.group(1) for m in _EMAIL_RE.finditer(text)]
    if is_alone and not any(_names_another_author(name.author, a, authors) for a in addresses):
        return contacts
    return []


def _end_of_block(rows: Sequence, first: int, authors: list[PaperAuthor]) -> int:
    """The row behind the block: behind its first address and each entry that follows it.

    An entry is a name and, some rows below it, an address. It can be a footnote of its own.
    """
    end = _behind_address(rows, first)
    for _ in range(_MAX_ENTRIES if end else 0):
        text = (rows[end].text or "") if end < len(rows) else ""
        names = _names(text, authors)
        if not names or _WORD_RE.search(text, 0, names[0].start):
            break
        if not (behind := _behind_address(rows, end)):
            break
        end = behind
    return end or first + 1


def _behind_address(rows: Sequence, first: int) -> int:
    """The row behind the next address of the same section, 0 when there is none close by."""
    for n in range(first, min(len(rows), first + 1 + _MAX_ROWS_TO_AN_ADDRESS)):
        text = rows[n].text or ""
        if n > first and (rows[n].section_id != rows[first].section_id or _CUE_RE.match(text)):
            break
        if "@" in text:
            return n + 1
    return 0


def _spelled(text: str, authors: list[PaperAuthor]) -> list[Contact]:
    """The addresses of a block without a name, when each spells one author and no two the same."""
    contacts: list[Contact] = []
    for match in _EMAIL_RE.finditer(text):
        owners = [author for author in authors if _spells(author, match.group(1))]
        if len(owners) != 1 or any(owners[0] is contact.author for contact in contacts):
            return []
        contacts.append(Contact(owners[0], match.group(1)))
    return contacts


def _with_the_mark(
    rows: Sequence[str], authors: list[PaperAuthor], headings: Sequence[str]
) -> list[Contact]:
    """The authors with a star or an envelope in the byline, and the addresses behind that mark."""
    if any(map(_SERIES_ADDRESS_RE.search, rows)):
        return []  # "* a@x.org", "† b@x.org": the star is only the first of the marks
    mark, emails = next(filter(None, map(_marked_addresses, rows, [*rows[1:], ""])), ("", []))
    if emails and len(authors) == 1:
        return [Contact(authors[0], emails[0])]
    for texts in ([row for row in rows if "@" not in row], headings) if emails else ():
        marked = _marked(texts, authors, "✉" if mark == "✉" else "*∗⁎")
        contacts = _shared_out(marked, emails) if len(marked) == len(emails) else []
        if contacts and not any(
            contact.email and _names_another_author(contact.author, contact.email, authors)
            for contact in contacts
        ):
            return contacts
    return []


def _marked_addresses(row: str, below: str) -> tuple[str, list[str]] | None:
    """The mark and the addresses of a row that holds nothing else behind it.

    "These authors contributed equally: Ada Kell. ✉email: a@x.org; b@y.org". The address of
    "*Correspondence:" can stand in the row below.
    """
    for mark in _MARK_RE.finditer(row):
        note = _repair_wrapped_emails(row[mark.end() :])
        if "@" not in note and not _BESIDE_ADDRESSES_RE.sub("", note) and "orrespond" in note:
            note = _repair_wrapped_emails(below)
        emails = [m.group(1) for m in _EMAIL_RE.finditer(note)]
        if emails and not _BESIDE_ADDRESSES_RE.sub("", _EMAIL_RE.sub(" ", note)):
            return mark.group(), emails
    return None


def _marked(texts: Sequence[str], authors: list[PaperAuthor], mark: str) -> list[PaperAuthor]:
    """The authors with the mark behind their name, in the order of the byline."""
    # "Kell1,2*", "Kell a,b,*"; the star of "Kell, *Bo Moss" is the next author's.
    behind = re.compile(
        rf"[^\w{mark}]*(?:\d+[^\w{mark}]*)*(?:[a-z]\s*,\s*)*"
        rf"(?:(?<!\s)[{mark}]|[{mark}](?![^\W\d_]))"
    )
    marked: list[PaperAuthor] = []
    for text in texts:
        for name in _names(text, authors) if any(sign in text for sign in mark) else ():
            if behind.match(text, name.end) and not any(name.author is a for a in marked):
                marked.append(name.author)
    return marked


def _names(text: str, authors: list[PaperAuthor]) -> list[_Name]:
    """Where the text prints the full name of an author, in order, outside the addresses.

    "J. Wang" is nobody's name when two authors fit.
    """
    text = _EMAIL_RE.sub(lambda address: " " * len(address.group()), text)
    words = [(_fold(m.group()), m.start(), m.end()) for m in _WORD_RE.finditer(text)]
    # Up to which word the words from each one on are parted by nothing but spaces and dots.
    joined = [len(words)] * len(words)
    for n in range(len(words) - 2, -1, -1):
        goes_on = _INSIDE_A_NAME_RE.fullmatch(text, words[n][2], words[n + 1][1])
        joined[n] = joined[n + 1] if goes_on else n + 1
    found: dict[int, list[_Name]] = {}
    for author in authors:
        given, family = (
            [_fold(word) for word in _WORD_RE.findall(name or "")]
            for name in (author.given, author.family)
        )
        at = 0
        while family and at < len(words):
            run = [word for word, *_ in words[at : joined[at]]]
            size = _size(run, given, family)
            if size:
                found.setdefault(at, []).append(
                    _Name(words[at][1], words[at + size - 1][2], author)
                )
            at += size or 1
    return [names[0] for _, names in sorted(found.items()) if len(names) == 1]


def _size(run: list[str], given: list[str], family: list[str]) -> int:
    """How many words the name has that opens the run: "Ada B. Kell", "A. Kell", "Kell Ada"."""
    if not given:
        return len(family) if run[: len(family)] == family and len("".join(family)) >= 4 else 0
    if run[0] == given[0] or (len(run[0]) == 1 and given[0].startswith(run[0])):
        for behind in range(1, len(given) + 1 + _MAX_MIDDLE_NAMES):
            if run[behind : behind + len(family)] == family:
                return behind + len(family)
    backwards = [*family, given[0]]
    return len(backwards) if run[: len(backwards)] == backwards else 0


def _paired(text: str, names: list[_Name], authors: list[PaperAuthor]) -> list[Contact]:
    """Each name with the address behind it; several names in a row share those behind them."""
    emails = [
        (m.start(), _with_first_line(text[: m.start()], m.group(1), authors))
        for m in _EMAIL_RE.finditer(text)
        if not _OFFICE_ADDRESS_RE.search(m.group(1).split("@", 1)[0])
    ]
    contacts: list[Contact] = []
    waiting: list[PaperAuthor] = []
    for n, name in enumerate(names):
        until = names[n + 1].start if n + 1 < len(names) else len(text)
        own = [email for at, email in emails if name.start < at < until]
        if own or not any(name.author is a for a in [*waiting, *(c.author for c in contacts)]):
            waiting.append(name.author)
        if own:
            contacts += _shared_out(waiting, own)
            waiting = []
    return contacts + [Contact(author, None) for author in waiting]


def _with_first_line(before: str, email: str, authors: list[PaperAuthor]) -> str:
    """The address with its start from the line above: "Dr Ada Kell; ada." and "kell@x.org"."""
    start = _FIRST_LINE_RE.search(before)
    names = {_fold(word) for a in authors for word in _WORD_RE.findall(f"{a.given} {a.family}")}
    return start.group(1) + email if start and _fold(start.group(1)) in names else email


def _shared_out(authors: list[PaperAuthor], emails: list[str]) -> list[Contact]:
    """Names printed in a row before their addresses: whom each address spells, else in order."""
    if len(authors) == 1:
        return [Contact(authors[0], emails[0])]
    left = list(emails)
    owners: dict[int, str] = {}
    for author in authors:
        spelled = [email for email in left if _spells(author, email)]
        if len(spelled) == 1:
            owners[id(author)] = spelled[0]
            left.remove(spelled[0])
    rest = [author for author in authors if id(author) not in owners]
    if len(rest) == len(left):
        owners |= {id(author): email for author, email in zip(rest, left, strict=True)}
    return [Contact(author, owners.get(id(author))) for author in authors]
