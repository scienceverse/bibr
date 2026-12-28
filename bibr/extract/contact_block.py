"""Reads whom a paper names for correspondence, from the block that prints names and addresses.

"*CORRESPONDENCE Ada Kell, bmoss@x.org Cleo Orr, akell@y.org" says who the corresponding authors
are and which address is whose, also where an address spells somebody else. A block without a
name ("✉email: a@x.org; b@y.org") goes with the authors who carry its mark in the byline.

The block is on the title page (:func:`printed_contacts`) or, in short papers, behind the text
(:func:`late_contacts`). A letter can print all its authors there (:func:`late_byline`).
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Sequence
from functools import lru_cache
from itertools import islice, pairwise
from typing import NamedTuple

from bibr.extract.author_email_harvester import (
    _EMAIL_LABEL_RE,
    _EMAIL_RE,
    _INITIALS_AFTER_EMAIL_RE,
    _NAMED_EMAIL_RE,
    _NON_CORR_STAR_NOTE_RE,
    _OFFICE_ADDRESS_RE,
    _SERIES_ADDRESS_RE,
    _STAR_CORRESPONDENCE_CUE_RE,
    _UNMARKED_EQUAL_NOTE_RE,
    _WORD_RE,
    _are_contact_details,
    _fold,
    _match_unique_by_initials,
    _names_another_author,
    _repair_wrapped_emails,
    _spells,
    _strip_titles,
    whose_address,
)
from bibr.models import PaperAuthor

# "Correspondence", "*CORRESPONDENCE", "Corresponding authors:", "CONTACT", "Address for
# correspondence", "Correspondência". What stands behind it has to be an author's name.
CONTACT_CUE_RE = re.compile(
    r"[\W\d_]*(?:(?:address\s+for\s+)?(?:co-?)?corresponding\s+authors?\b|(?-i:CONTACT)\b"
    r"|contact\s+(?:e-?mails?|authors?|person)\b"
    r"|(?:(?:author|autor(?:es)?|address|endere[cç]o|direcci[oó]n)\s+(?:for|para|de)\s+"
    r"|for\s+|address\s+)?correspond(?:ence|ance|[eê]ncia)\b"
    r"|aut(?:or|eur)(?:e?s)?\s+correspond(?:i?ente|ant)s?\b"
    r"|to\s+whom\s+correspondence\s+(?:may|should)\s+be\s+addressed\b)",
    re.IGNORECASE,
)
# "Correspondence concerning this article should be addressed to", as the APA words it.
_ADDRESSED_TO_RE = re.compile(
    r"(?:\s+(?:concerning|regarding|about)\s+this\s+\w+)?\s+(?:should|may|can)\s+be\s+"
    r"(?:addressed|directed|sent)\s+to\b",
    re.IGNORECASE,
)
# What makes the cue a label, when no address follows: not "Correspondence between A. Kell and".
_LABEL_END_RE = re.compile(
    rf"\s*(?:\(s\))?\s*(?:[:.\n]|to\b)|{_ADDRESSED_TO_RE.pattern}", re.IGNORECASE
)
# "Corresponding authors:" introduces several people, each with their own street and town.
_FOR_SEVERAL_RE = re.compile(r"\b(?:authors|autores|auteurs)\b", re.IGNORECASE)
# "a@x.org ORCID: 0000-0001-... corresponding author b@y.org": the label is that of the address
# before it. "a@x.org Corresponding author: Bo Moss" is none of these.
_LABEL_BEHIND_RE = re.compile(
    _EMAIL_RE.pattern
    + r"(?:[\s,;|]|orcid(?:\s+id)?:?|(?:https?://)?orcid\.org/|(?:\d{4}-\s?){3}\d{3}[\dX])*"
    r"\(?\s*corresponding\s+author\s*\)?(?=\s*(?:$|[;,.\n]|[\w.+-]+@))",
    re.IGNORECASE,
)
_MARK_RE = re.compile(r"[*∗⁎✉]")
# Springer's mark behind a name: "A. Kell · B. Moss (*) West Institute, Perth e-mail: b@x.org".
_BRACKETED_MARK_RE = re.compile(r"\s{0,3}\(\s{0,3}[*∗⁎✉]\s{0,3}\)")
# All that can stand with the addresses behind a mark: "* E-mail: a@x.org (A.K.) and b@y.org".
_BESIDE_ADDRESSES_RE = re.compile(
    r"\b(?:e-?\s?mails?(?:\s+address(?:es)?)?|corresponding\s+authors?|correspondence|and)\b"
    r"|\([^()@]{1,12}\)|[\W_]",
    re.IGNORECASE,
)
# "* These authors contributed equally", and the same without the star.
_OTHER_STAR_RE = re.compile(
    f"{_NON_CORR_STAR_NOTE_RE.pattern}|{_UNMARKED_EQUAL_NOTE_RE.pattern}", re.I | re.M
)
# "ada." in "Correspondence to Dr Ada Kell; ada.", before the line with "kell@x.org". The line
# break can have become a space.
_FIRST_LINE_RE = re.compile(
    r"(?:^|[\s;,:(])(?:([^\W\d_]{2,30}[.-])[ \t]*[\r\n]\s*|([a-z]{2,30}\.)[ \t]+)$"
)
# The degrees between a name and its mark: "Ada Kell, MD, MA, PhD*".
_DEGREES = r"(?:\s*,\s*(?=[A-Z][a-z./]{0,6}[A-Z])[A-Z][A-Za-z./]{1,7}(?![\w./]))*+"
# The key of an affiliation glued to a surname: "Kella,*", "Mossb ,".
_GLUED_KEY_RE = re.compile(r"[a-z]\s*[,*∗⁎†‡§¶]")
_OFFICE_RE = re.compile(r"\b(?:editor\w*|office)\W*$", re.IGNORECASE)
# "B. M.: b@x.org *Corresponding author.": the note ends a row that began with something else.
_STAR_NOTE_AT_THE_END_RE = re.compile(r"[*∗⁎]\s*corresponding\s+authors?\W*$", re.IGNORECASE)
_INSIDE_A_NAME_RE = re.compile(r"[\s.\-\u2010-\u2015'’]*")
_MAX_ROWS_TO_AN_ADDRESS = 3
_MAX_ROWS_BELOW_A_LABEL = 6  # the name, department, university, street, town and country
_MAX_ROWS_TO_A_NAME = 4  # "Ada Kell, MD", "Department of Tides", "Hill College", "Bo Moss, PhD"
_MAX_ROWS_BELOW_NAMES = 10
_MAX_ROWS_OF_DETAILS = 8  # phone, department, building, university, street, town, country
_MAX_ENTRIES = 8
_MAX_WORDS_TO_THE_NAME = 4  # "Correspondence to: Prof. Dr. Ada Kell"
_MAX_MIDDLE_NAMES = 2


class Contact(NamedTuple):
    author: PaperAuthor
    email: str | None
    further: tuple[str, ...] = ()  # "a.kell@x.org or kell7@home.org"


class _Name(NamedTuple):
    start: int
    end: int
    author: PaperAuthor
    in_full: bool  # not "A. Kell" for Ada Kell


def printed_contacts(
    rows: Sequence,
    authors: list[PaperAuthor],
    headings: Sequence[str] = (),
    front: Collection[int] | None = None,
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
    if found:
        return list(found.values())
    texts = [row.text or "" for at, row in enumerate(rows) if at in front]
    contacts = _with_the_label_behind(texts, authors) or _with_the_mark(texts, authors, headings)
    if contacts or any(_OTHER_STAR_RE.search(row.text or "") for row in rows):
        return contacts
    only_star = _with_the_only_star(texts, authors, headings)
    return only_star or starred_contacts([*texts, *headings], authors)


def late_contacts(
    rows: Sequence, authors: list[PaperAuthor], front: Collection[int]
) -> list[Contact]:
    """The contacts of a row behind the opening page: "Address for correspondence: Ada Kell, ...".

    Short papers print it below their references. The row itself has to hold the label and the
    full name: "Correspondence" alone can head a journal's letters, "A. Kell" be somebody else.
    """
    contacts: list[Contact] = []
    for at in _behind_the_opening_page(rows, front):
        text = rows[at].text or ""
        if not has_contact_label(text):
            continue
        end = at + 1
        while end < len(rows) and _EMAIL_LABEL_RE.match(rows[end].text or ""):
            end += 1
        contacts += _named_in_block(rows[at:end], 0, authors, in_full=True)
    return contacts


def starred_contacts(rows: Sequence[str], authors: list[PaperAuthor]) -> list[Contact]:
    """The authors with a star in the byline, when a note says "* Corresponding author"."""
    cues = (_STAR_CORRESPONDENCE_CUE_RE, _STAR_NOTE_AT_THE_END_RE)
    if not any(cue.search(row) for row in rows for cue in cues):
        return []
    return [Contact(author, None) for author in _marked(rows, authors, "*∗⁎")]


def share_the_star(
    contacts: list[Contact],
    rows: Sequence,
    authors: list[PaperAuthor],
    headings: Sequence[str],
    front: Collection[int],
) -> list[PaperAuthor]:
    """The authors with an address and the star that all contacts wear in the byline.

    The layout can cut the block in two, so that its last entries stand elsewhere.
    """
    if any(_OTHER_STAR_RE.search(row.text or "") for row in rows):
        return []
    byline = [rows[at].text or "" for at in sorted(front) if "@" not in (rows[at].text or "")]
    starred = _marked([*byline, *headings], authors, "*∗⁎")
    has_star = all(any(contact.author is a for a in starred) for contact in contacts)
    if not has_star or len(starred) == len(authors) > 2:
        return []
    return [author for author in starred if author.email]


def lists_addresses(text: str, authors: list[PaperAuthor]) -> bool:
    """Whether a row is a list of all authors: "a@x.org (A. Kell), b@x.org (B. Moss)"."""
    return any(names_in(m[2], authors) for m in _NAMED_EMAIL_RE.finditer(text))


def _behind_the_opening_page(rows: Sequence, front: Collection[int]) -> list[int]:
    """The rows of the later pages. On the opening one, a row outside the front matter can be
    another paper's."""
    pages = [getattr(row, "page_number", None) or 0 for row in rows]
    opening = min((pages[at] for at in front if pages[at]), default=1)
    return [at for at, page in enumerate(pages) if page > opening]


def has_contact_label(text: str) -> bool:
    """Whether a row starts with "Correspondence:", "Corresponding author" or the like."""
    cue = CONTACT_CUE_RE.match(text)
    return bool(cue and ("@" in text or _LABEL_END_RE.match(text, cue.end())))


def opens_contact_block(text: str) -> bool:
    """Whether a row has such a label, or a mark that says the same.

    "✉e-mail: a@x.org" with nothing else, or "A. Kell (*)" with an address.
    """
    if "@" not in text or CONTACT_CUE_RE.match(text):
        return has_contact_label(text)
    has_mark = _MARK_RE.match(text.lstrip()) and _marked_addresses(text, "")
    return bool(has_mark or _BRACKETED_MARK_RE.search(text))


def late_byline(
    rows: Sequence, authors: list[PaperAuthor], front: Collection[int]
) -> Collection[int]:
    """The places of the authors in a letter that prints them behind its text, and none else.

    The rows below the names belong to it: the addresses, and what a star stands for.
    """

    def named(places: Iterable[int]) -> dict[int, set[int]]:
        found = {
            at: {id(n.author) for n in names_in(rows[at].text or "", authors)} for at in places
        }
        return {at: names for at, names in found.items() if names}

    if 2 * len(set().union(*named(front).values())) >= len(authors):
        return ()  # the byline is there
    late: set[int] = set()
    group: list[int] = []
    places = named(_behind_the_opening_page(rows, front))
    for at, below in pairwise([*sorted(places), len(rows) + _MAX_ROWS_TO_A_NAME + 1]):
        group.append(at)
        if below - at > _MAX_ROWS_TO_A_NAME:
            if 5 * len(set().union(*(places[n] for n in group))) >= 4 * len(authors):
                late.update(range(group[0], min(len(rows), at + 1 + _MAX_ROWS_BELOW_NAMES)))
                late -= {n for n in late if lists_addresses(rows[n].text or "", authors)}
            group = []
    return late


def _named_in_block(
    rows: Sequence, first: int, authors: list[PaperAuthor], *, in_full: bool = False
) -> list[Contact]:
    """Whom the block that opens in the row names, ``in_full`` or also as "A. Kell"."""
    opening = rows[first].text or ""
    if not (cue := CONTACT_CUE_RE.match(opening)):
        return _starred_name(opening, authors) or _with_bracketed_mark(opening, authors)
    block = rows[first + 1 : _end_of_block(rows, first, authors)]
    label = _ADDRESSED_TO_RE.match(opening, cue.end()) or cue
    opening = opening[label.end() :]
    text = _repair_wrapped_emails("\n".join([opening, *(row.text or "" for row in block)]))
    if address := _EMAIL_RE.search(text):
        # "Bo Moss b@x.org † Present address: Ada Kell, East College"
        text = text[: address.end()] + re.split(r"[†‡§¶‖]", text[address.end() :], maxsplit=1)[0]
    if lists_addresses(text, authors):
        return []
    names = [n for n in names_in(text, authors) if n.in_full or not in_full]
    if not names:
        return [] if in_full else _spelled(text, authors)
    contacts = _paired(text, names, authors)
    has_label = label is not cue or _LABEL_END_RE.match(text)
    is_contact = has_label or any(contact.email for contact in contacts)
    words_before = _WORD_RE.findall(text, 0, names[0].start)
    return contacts if is_contact and len(words_before) <= _MAX_WORDS_TO_THE_NAME else []


def _starred_name(row: str, authors: list[PaperAuthor]) -> list[Contact]:
    """ "* Ada Kell a@x.org": the names below it, without a star, are no contacts."""
    text = _repair_wrapped_emails(row)
    if (
        "@" not in text
        or not _MARK_RE.match(text.lstrip())
        or _NON_CORR_STAR_NOTE_RE.search(text)
        or len(names := names_in(text, authors)) != 1
    ):
        return []
    (name,) = names
    is_alone = _fold(_EMAIL_RE.split(text, maxsplit=1)[0]) == _fold(text[name.start : name.end])
    contacts = _paired(text, names, authors)
    addresses = [m.group(1) for m in _EMAIL_RE.finditer(text)]
    if is_alone and not any(_names_another_author(name.author, a, authors) for a in addresses):
        return contacts
    return []


def _with_bracketed_mark(row: str, authors: list[PaperAuthor]) -> list[Contact]:
    """ "A. Kell · B. Moss (*) West Institute, Perth e-mail: b@x.org" names Moss."""
    if "@" not in row or not _BRACKETED_MARK_RE.search(row):
        return []
    text = _repair_wrapped_emails(row)
    marked = [n.author for n in names_in(text, authors) if _BRACKETED_MARK_RE.match(text, n.end)]
    emails = [
        m.group(1)
        for m in _EMAIL_RE.finditer(text)
        if not any(_names_another_author(author, m.group(1), authors) for author in marked)
    ]
    return _shared_out(marked, emails) if marked and emails else []


def _end_of_block(rows: Sequence, first: int, authors: list[PaperAuthor]) -> int:
    """The row behind the block: behind its first address and each entry that follows it.

    An entry is a name and, some rows below it, an address. It can be a footnote of its own.
    """

    def text_of(at: int) -> str:
        return (rows[at].text or "") if at < len(rows) else ""

    def is_entry(at: int, *, is_for_several: bool = False) -> bool:
        text = text_of(at)
        if not (names := names_in(text, authors)):
            return False
        # Of several, a name can end the row of the last one's address: "Leeds, UK Dr Bo Moss".
        ends_the_row = len(names) == 1 and not text[names[0].end :].strip()
        before = _strip_titles(_WORD_RE.findall(text, 0, names[0].start))
        return not before or (is_for_several and ends_the_row)

    def has_next_name(at: int) -> bool:  # "a@x.org Bo Moss", with his address in the next row
        return bool(names_in(_EMAIL_RE.split(text_of(at))[-1], authors))

    def next_entry(at: int) -> int | None:
        """The row of the next entry. Under "Corresponding authors:", details of the last one
        can stand before it: phone, street, town."""
        if is_entry(at) or not is_for_several:
            return at if is_entry(at) else None
        for n in range(at, min(len(rows), at + 1 + _MAX_ROWS_OF_DETAILS)):
            if rows[n].section_id != rows[at].section_id:
                break
            if is_entry(n, is_for_several=True):
                return n if _are_contact_details([text_of(k) for k in range(at, n)]) else None
        return None

    label = CONTACT_CUE_RE.match(text_of(first))
    stands_alone = label and not _WORD_RE.search(text_of(first), label.end())
    is_for_several = bool(label and _FOR_SEVERAL_RE.search(label.group()))
    reach = _MAX_ROWS_BELOW_A_LABEL if stands_alone else _MAX_ROWS_TO_AN_ADDRESS
    end = _behind_address(rows, first, reach)
    for _ in range(_MAX_ENTRIES if end else 0):
        if has_next_name(end - 1) and _EMAIL_RE.match(text_of(end).lstrip()):
            end += 1
            continue
        if (entry := next_entry(end)) is None:
            break
        # The address of one entry can be lost, with the next entry in the row below.
        behind = _behind_address(rows, entry, reach if is_for_several else _MAX_ROWS_TO_AN_ADDRESS)
        if not behind and is_entry(entry + 1):
            behind = _behind_address(rows, entry + 1)
        if not behind:
            break
        end = behind
    return end or first + 1


def _behind_address(rows: Sequence, first: int, reach: int = _MAX_ROWS_TO_AN_ADDRESS) -> int:
    """The row behind the next address, 0 when there is none close by.

    The rows are in one section, or the address opens the next one, in a box of its own.
    """
    for n in range(first, min(len(rows), first + 1 + reach)):
        text = rows[n].text or ""
        is_elsewhere = rows[n].section_id != rows[first].section_id
        if n > first and (
            CONTACT_CUE_RE.match(text) or (is_elsewhere and not _EMAIL_RE.match(text.lstrip()))
        ):
            break
        if "@" in text:
            return n + 1
    return 0


def _spelled(text: str, authors: list[PaperAuthor]) -> list[Contact]:
    """The addresses of a block without a name, when each spells one author.

    The initials behind an address outrank what it spells: "kell.lab@x.org (B.M.)".
    """
    found: dict[int, Contact] = {}
    for match in islice(_EMAIL_RE.finditer(text), _MAX_ENTRIES + 1):
        initials = _INITIALS_AFTER_EMAIL_RE.match(text[match.end() :])
        owner = _match_unique_by_initials(initials.group(1), authors) if initials else None
        owner = owner or whose_address(match.group(1), authors)
        if owner is None or len(found) >= _MAX_ENTRIES:
            return []
        held = found.get(id(owner))
        further = (*held.further, match.group(1)) if held else ()
        found[id(owner)] = Contact(owner, held.email if held else match.group(1), further)
    return list(found.values())


def _with_the_label_behind(rows: Sequence[str], authors: list[PaperAuthor]) -> list[Contact]:
    """ "a.kell@x.org ORCID: 0000-... corresponding author": the one whom the address spells."""
    labelled = [m.group(1) for row in rows for m in _LABEL_BEHIND_RE.finditer(row)]
    contacts = [Contact(owner, e) for e in labelled if (owner := whose_address(e, authors))]
    return contacts if len(contacts) == len(labelled) else []


def _with_the_mark(
    rows: Sequence[str], authors: list[PaperAuthor], headings: Sequence[str]
) -> list[Contact]:
    """The authors with a star or an envelope in the byline, and the addresses behind that mark."""
    if not rows or any(map(_SERIES_ADDRESS_RE.search, rows)):
        return []  # "* a@x.org", "† b@x.org": the star is only the first of the marks
    beside = zip(rows, ["", *rows[:-1]], [*rows[1:], ""], strict=True)
    marked_addresses = (_marked_addresses(row, below, above) for row, above, below in beside)
    mark, emails = next(filter(None, marked_addresses), ("", []))
    if emails and len(authors) == 1:
        return [Contact(authors[0], emails[0])]
    for texts in ([row for row in rows if "@" not in row], headings) if emails else ():
        marked = _marked(texts, authors, "✉" if mark == "✉" else "*∗⁎")
        is_one_person = len(marked) == 1 and any(_spells(marked[0], email) for email in emails)
        fits = is_one_person or len(marked) == len(emails)
        contacts = _shared_out(marked, emails) if fits else []
        if contacts and not any(
            _names_another_author(contact.author, email, authors)
            for contact in contacts
            for email in filter(None, (contact.email, *contact.further))
        ):
            return contacts
    return []


def _with_the_only_star(
    rows: Sequence[str], authors: list[PaperAuthor], headings: Sequence[str]
) -> list[Contact]:
    """The one author with a star and the only address: nothing has to say what the star means."""
    emails = {m.group(1).lower(): m.group(1) for r in rows for m in _EMAIL_RE.finditer(r)}
    marked = _marked([*rows, *headings], authors, "*∗⁎")
    if len(emails) != 1 or len(marked) != 1:
        return []
    (email,) = emails.values()
    is_office = _OFFICE_ADDRESS_RE.search(email.split("@", 1)[0])
    if is_office or _names_another_author(marked[0], email, authors):
        return []
    return [Contact(marked[0], email)]


def _marked_addresses(row: str, below: str, above: str = "") -> tuple[str, list[str]] | None:
    """The mark and the addresses of a row that holds nothing else behind it.

    "These authors contributed equally: Ada Kell. ✉email: a@x.org; b@y.org". The address of
    "*Correspondence:" can stand in the row below, those of "*Corresponding authors" above.
    """
    for mark in _MARK_RE.finditer(row):
        note = _repair_wrapped_emails(row[mark.end() :])
        if "@" not in note and not _BESIDE_ADDRESSES_RE.sub("", note) and "orrespond" in note:
            note = _repair_wrapped_emails(below if "@" in below else above)
        emails = [m.group(1) for m in _EMAIL_RE.finditer(note)]
        if emails and not _BESIDE_ADDRESSES_RE.sub("", _EMAIL_RE.sub(" ", note)):
            return mark.group(), emails
    return None


def _marked(texts: Sequence[str], authors: list[PaperAuthor], mark: str) -> list[PaperAuthor]:
    """The authors with the mark behind their name, in the order of the byline.

    Or in front of it at the start of a line: "*Ada Kell, MD".
    """
    # "Kell1,2*", "Kell a,b,*", "Kell *a"; the star of "Kell, *Bo Moss" is the next author's.
    behind = re.compile(
        rf"{_DEGREES}[^\w{mark}]*(?:\d++[^\w{mark}]*)*+(?:[a-z]\s*,\s*)*"
        rf"(?:(?<!\s)[{mark}]|[{mark}](?=[a-z]{{0,3}}(?![^\W\d_])))"
    )
    in_front = re.compile(rf"(?:^|[\r\n])\s*[{mark}]\s*$")
    marked: list[PaperAuthor] = []
    for text in texts:
        names = names_in(text, authors) if any(sign in text for sign in mark) else []
        for n, name in enumerate(names):
            own = behind.match(text, name.end)
            if own and n + 1 < len(names):
                left = names[n + 1].start - own.end()
                if left < 0 or (left == 0 and text[own.end() - 2].isspace()):
                    own = None  # "Kell, *de Vries"
            has_mark = own or in_front.search(text[: name.start])
            if has_mark and not any(name.author is a for a in marked):
                marked.append(name.author)
    return marked


def names_in(text: str, authors: list[PaperAuthor]) -> list[_Name]:
    """Where the text prints the full name of an author, in order, outside the addresses.

    "J. Wang" is nobody's name when two authors fit.
    """
    opened_by, families = _known_words(tuple((a.given or "", a.family or "") for a in authors))
    if "@" in text:
        text = _EMAIL_RE.sub(lambda address: " " * len(address.group()), text)
    words = [(_fold(m.group()), m.start(), m.end()) for m in _WORD_RE.finditer(text)]
    if not any(word in opened_by for word, *_ in words):
        return []
    for n, (word, start, end) in enumerate(words):
        if word[:-1] in families and word not in families and _GLUED_KEY_RE.match(text, end - 1):
            words[n] = (word[:-1], start, end)
    # Up to which word the words from each one on are parted by nothing but spaces and dots.
    joined = [len(words)] * len(words)
    for n in range(len(words) - 2, -1, -1):
        goes_on = _INSIDE_A_NAME_RE.fullmatch(text, words[n][2], words[n + 1][1])
        joined[n] = joined[n + 1] if goes_on else n + 1
    found: dict[int, list[_Name]] = {}
    behind: dict[int, int] = {}  # each author's last name ends before this word
    for at, (first, start, _end) in enumerate(words):
        for place, given, family in opened_by.get(first, ()):
            longest = len(given) + _MAX_MIDDLE_NAMES + len(family) + 1
            run = [word for word, *_ in words[at : min(joined[at], at + longest)]]
            if at >= behind.get(place, 0) and (size := _size(run, given, family)):
                behind[place] = at + size
                in_full = first in (*given[:1], *family[:1])
                name = _Name(start, words[at + size - 1][2], authors[place], in_full)
                found.setdefault(at, []).append(name)
    return [names[0] for names in found.values() if len(names) == 1]


@lru_cache(maxsize=8)
def _known_words(
    authors: tuple[tuple[str, str], ...],
) -> tuple[dict[str, list[tuple[int, list[str], list[str]]]], set[str]]:
    """The words that can open each author's name ("ada", "a", "kell"), and the last of each."""
    opened_by: dict[str, list[tuple[int, list[str], list[str]]]] = {}
    families = set()
    for place, names in enumerate(authors):
        given, family = ([_fold(w) for w in _WORD_RE.findall(name)] for name in names)
        families.update(family[-1:])
        for word in {*given[:1], *(w[:1] for w in given[:1]), *family[:1]} if family else ():
            opened_by.setdefault(word, []).append((place, given, family))
    return opened_by, families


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
        (m.start(), _with_first_line(text[: m.start()], m.group(1), names, authors))
        for m in _EMAIL_RE.finditer(text)
        if not _OFFICE_ADDRESS_RE.search(m.group(1).split("@", 1)[0])
        and not _OFFICE_RE.search(text[: m.start()])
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


def _with_first_line(
    before: str, email: str, names: list[_Name], authors: list[PaperAuthor]
) -> str:
    """The address with its start from the line above: "Dr Ada Kell; ada." and "kell@x.org"."""
    start = _FIRST_LINE_RE.search(before)
    if not start:
        return email
    group = 1 if start.group(1) else 2
    first = start.group(group)
    # The line above can also end with the name itself: "Ada Kell." and "kell@x.org".
    if any(name.start <= start.start(group) < name.end for name in names):
        return email
    words = {_fold(word) for a in authors for word in _WORD_RE.findall(f"{a.given} {a.family}")}
    letters = _fold(first)  # "SimonJan." of Simon J. Kell
    is_name = letters in words or any(letters.startswith(word) for word in words if len(word) > 3)
    return first + email if is_name else email


def _shared_out(authors: list[PaperAuthor], emails: list[str]) -> list[Contact]:
    """Names printed in a row before their addresses: whom each address spells, else in order."""
    if len(authors) == 1:
        return [Contact(authors[0], emails[0], tuple(emails[1:]))]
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
