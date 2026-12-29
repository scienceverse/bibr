"""Reads which address a paper prints for which author, also where it spells nobody.

"Ada Kell, West Institute (kell@x.org); Bo Moss, East College (sepa45@y.org)" gives each name and
then the address, so the second one is Moss's. Numbers ("2 East College; sepa45@y.org" below
"Bo Moss2") and initials ("B.M.: sepa45@y.org") say it as well.

Nothing here says who is corresponding: see :mod:`bibr.extract.contact_block`.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Iterator, Sequence
from itertools import chain

from bibr.extract.author_email_harvester import (
    _EMAIL_RE,
    _OFFICE_ADDRESS_RE,
    _match_unique_by_initials,
    _names_another_author,
    _repair_wrapped_emails,
    _spells,
)
from bibr.extract.contact_block import CONTACT_CUE_RE, Contact, names_in
from bibr.models import PaperAuthor

# From a name to its address: department, university, street, town and country.
_MAX_LETTERS_TO_AN_ADDRESS = 300
_STAR_RE = re.compile(r"\s*[*∗⁎✉]")
# ACM prints such a list in a footnote.
_LIST_LABEL_RE = re.compile(
    r"\s*authors?['’]?\s+(?:contact\s+information|addresses)\s*:", re.IGNORECASE
)
_MAX_ROWS_OF_A_LIST = 20
# "T. L. K.: a@x.org", "TLK: a@x.org"
_INITIALS_RE = re.compile(
    r"(?:^|(?<=[\s;,(]))((?:[A-Z]\.[ -]?){2,5}|[A-Z]{2,5})\s*:\s*" + _EMAIL_RE.pattern
)
_RAISED_DIGITS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
# "Kell1,2*" and "Kell*1", not "Kell 2026".
_KEYS_BEHIND_RE = re.compile(r"[\s,*∗⁎†‡§¶]*(\d{1,2}(?:\s*,\s*\d{1,2})*)(?![\w.])")
_KEY_IN_FRONT_RE = re.compile(r"\s*\(?(\d{1,2})[.)]?\s*(?=[^\W\d_])")


def listed_addresses(
    rows: Sequence, authors: list[PaperAuthor], front: Collection[int]
) -> list[Contact]:
    """The address that a list in the ``front`` rows, or behind a label, prints for each author.

    At least one address of a list has to spell its author, and none another one.
    """
    front = set(front)
    for at, row in enumerate(rows):
        if _LIST_LABEL_RE.match(row.text or ""):
            until = min(len(rows), at + _MAX_ROWS_OF_A_LIST)
            front |= {n for n in range(at, until) if rows[n].section_id == row.section_id}
    texts = [_repair_wrapped_emails(rows[at].text or "") for at in sorted(front)]
    if not any("@" in text for text in texts):
        return []
    found: dict[int, Contact] = {}
    for contact in chain(
        _behind_initials(texts, authors),
        _behind_numbers(texts, authors),
        *(_behind_names(block, authors) for block in _blocks(rows, front)),
    ):
        found.setdefault(id(contact.author), contact)
    printed_for = Counter((contact.email or "").lower() for contact in found.values())
    return [c for c in found.values() if printed_for[(c.email or "").lower()] == 1]


def _blocks(rows: Sequence, front: Collection[int]) -> Iterator[str]:
    """The text of each section, cut where a contact line begins: that is no part of a list."""
    block: list[str] = []
    section = None
    for at in sorted(front):
        text = rows[at].text or ""
        is_contact_line = CONTACT_CUE_RE.match(text) or _STAR_RE.match(text)
        if block and (is_contact_line or rows[at].section_id != section):
            yield _repair_wrapped_emails("\n".join(block))
            block = []
        block.append(text)
        section = rows[at].section_id
    yield _repair_wrapped_emails("\n".join(block))


def _if_a_list(pairs: list[Contact], authors: list[PaperAuthor]) -> list[Contact]:
    """The pairs, if they are a list: one address shows it, and none speaks against it."""
    pairs = [p for p in pairs if not _OFFICE_ADDRESS_RE.search((p.email or "").split("@", 1)[0])]
    is_list = (
        len({id(pair.author) for pair in pairs}) > 1
        and any(_spells(pair.author, pair.email or "") for pair in pairs)
        and not any(_names_another_author(p.author, p.email or "", authors) for p in pairs)
    )
    return pairs if is_list else []


def _behind_names(text: str, authors: list[PaperAuthor]) -> list[Contact]:
    """ "Ada Kell, West Institute (kell@x.org); Bo Moss, East College (sepa45@y.org)".

    An address that spells nobody can be that of either name in "Ada Kell, Bo Moss, sepa45@y.org".
    """
    addresses = [(m.start(), m.group(1)) for m in _EMAIL_RE.finditer(text)]
    names = [name for name in names_in(text, authors) if name.in_full] if addresses else []
    pairs: list[Contact] = []
    is_first_to_come = True  # no name without an address stands before this one
    for n, name in enumerate(names):
        until = names[n + 1].start if n + 1 < len(names) else len(text)
        until = min(until, name.end + _MAX_LETTERS_TO_AN_ADDRESS)
        own = [email for at, email in addresses if name.end <= at < until]
        spelled = [email for email in own if _spells(name.author, email)]
        if spelled or (len(own) == 1 and is_first_to_come):
            pairs.append(Contact(name.author, (spelled or own)[0]))
        is_first_to_come = bool(own)
    return _if_a_list(pairs, authors)


def _behind_numbers(texts: Sequence[str], authors: list[PaperAuthor]) -> list[Contact]:
    """ "2 East College, Bergen; sepa45@y.org" is the address of the only author with a 2."""
    with_number: dict[str, dict[int, PaperAuthor]] = {}
    for text in texts:
        for name in names_in(text, authors) if "@" not in text else ():
            keys = _KEYS_BEHIND_RE.match(text.translate(_RAISED_DIGITS), name.end)
            for key in re.findall(r"\d+", keys[1]) if keys else ():
                with_number.setdefault(key, {})[id(name.author)] = name.author
    pairs: list[Contact] = []
    for text in texts if with_number else ():
        key = _KEY_IN_FRONT_RE.match(text.translate(_RAISED_DIGITS))
        owners = list(with_number.get(key[1], {}).values()) if key else []
        emails = _EMAIL_RE.findall(text) if len(owners) == 1 else []
        if len(emails) == 1:
            pairs.append(Contact(owners[0], emails[0]))
    return _if_a_list(pairs, authors)


def _behind_initials(texts: Sequence[str], authors: list[PaperAuthor]) -> list[Contact]:
    """ "T. L. K.: a@x.org; B. M.: b@x.org"."""
    pairs = []
    for match in chain.from_iterable(map(_INITIALS_RE.finditer, texts)):
        author = _match_unique_by_initials(match[1], authors)
        if author and not _names_another_author(author, match[2], authors):
            pairs.append(Contact(author, match[2]))
    return pairs
