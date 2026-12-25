"""Lists of addresses that name the people of each address in brackets behind it.

JAMA's journals and the CDC's print them with a label: "Author Affiliations: West University,
Perth (Kell, B. Till); East Institute, Oslo (Kell)." The Lancet's have none: "West University,
Perth, Australia (Prof A Kell PhD, B Till MD); East Institute, Oslo, Norway (A Kell)".
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from bibr.extract.author_email_harvester import (
    _fold,
    _index_authors_by_family,
    _initials,
    _initials_compatible,
    _strip_titles,
)

if TYPE_CHECKING:
    from bibr.paper import PaperAuthor

_LABEL_RE = re.compile(r"\baffiliations?\s*:\s*", re.IGNORECASE)
_PEOPLE_RE = re.compile(r"\((?P<people>[^()]+)\)\s*(?:[;.]|$)")
# A page or a column can end within the names: the end of a group, the start of another.
_CUT_PEOPLE_RE = re.compile(r"^[^()]+(?=\))|(?<=\()[^()]+$")
# "PhD", "MBBS", "FRCPsych": one word with two capitals or more.
_DEGREE_RE = re.compile(r"(?:[^\W\d_]*[A-Z]){2}[^\W\d_]*")
_SEPARATOR_RE = re.compile(r"\s*,\s*|\s+(?:and|&)\s+")
# Prose has verbs, and asides in lower case ("(lost productivity)").
_PROSE_RE = re.compile(r"@|\([a-z]|\b(?:is|are|was|were|has|have|had)\b")
# How many of the names in brackets must be authors: not all, a byline can be read in part.
_MIN_KNOWN_SHARE = 0.5


class _People:
    """The authors of a paper, found by the forms their names take in such a list."""

    def __init__(self, authors: Sequence[PaperAuthor], *, family_alone: bool) -> None:
        self._position = {id(author): n for n, author in enumerate(authors)}
        self._families = _index_authors_by_family(list(authors))
        self._family_alone = family_alone
        full = {" ".join(f"{author.given} {author.family}".split()) for author in authors}
        self._full_name_re = re.compile("|".join(map(re.escape, sorted(full, reverse=True))))

    def _fits(self, name: str) -> list[int]:
        """The authors *name* fits; where several do, those it is printed most like."""
        fits: list[tuple[tuple[bool, bool, bool], int]] = []
        # "M.D. Nichols" is no doctor without a given name.
        for tokens in (name.split(), _strip_titles(name.split())):
            for k in range(1, len(tokens)):
                given, printed = "".join(tokens[:k]), _initials(tokens[:k])
                for author, initials in self._families.get(_fold("".join(tokens[k:])), ()):
                    if _initials_compatible(printed, initials):
                        alike = (
                            _fold(given) == _fold(author.given),
                            printed == initials,
                            # "H.-Y. Park" is Hyun-Young and "H. Y. Park" is Hye Yun.
                            ("-" in given) == ("-" in author.given),
                        )
                        fits.append((alike, self._position[id(author)]))
            if fits:
                break
        if not fits and self._family_alone:
            return [self._position[id(a)] for a, _ in self._families.get(_fold(name), ())]
        best = max((alike for alike, _ in fits), default=None)
        return [position for alike, position in fits if alike == best]

    def find(self, name: str) -> int | None:
        """The one author "Prof A B Kell PhD" or, in a list with a label, "Kell" stands for."""
        while not (fits := self._fits(name)):
            name, _, last = name.rpartition(" ")
            if not name or not _DEGREE_RE.fullmatch(last):
                return None
        return fits[0] if len(fits) == 1 else None

    def named(self, group: str) -> list[int | None]:
        """Who each name of a group is; a degree behind a comma ("A Kell MD, MPH") is no name."""
        names = [name.strip(" .") for name in _SEPARATOR_RE.split(group) if name.strip(" .")]
        found = [(name, self.find(name)) for name in names]
        return [who for name, who in found if who is not None or not _DEGREE_RE.fullmatch(name)]

    def cut_from(self, address: str) -> str:
        """*address* without a byline in front of it: "Ada Kell, Omar Moss* West University"."""
        end = max((name.end() for name in self._full_name_re.finditer(address)), default=0)
        return re.sub(r"^(?:[^\w(]+|and\s+)+", "", address[end:]).rstrip(" ,;.")

    def are_in(self, text: str) -> bool:
        """Whether *text* has a group with an author, be it cut."""
        groups = [m["people"] for m in _PEOPLE_RE.finditer(text)] + _CUT_PEOPLE_RE.findall(text)
        return any(who is not None for group in groups for who in self.named(group))


def _read(text: str, people: _People) -> list[tuple[str, list[int | None]]]:
    """Each address in *text* with the people behind it.

    Brackets that end no address ("INSERM (U1018), Paris") stay a part of it, and brackets
    without an author do not count.
    """
    entries = []
    start = 0
    for group in _PEOPLE_RE.finditer(text):
        address = people.cut_from(text[start : group.start()])
        start = group.end()
        found = people.named(group["people"])
        if not _PROSE_RE.search(address) and any(who is not None for who in found):
            entries.append((address, found))
    return entries


def _by_author(entries: list[tuple[str, list[int | None]]], authors: int) -> dict[int, list[str]]:
    """The addresses by the position of their author; nothing if this is not their list.

    A name that fits no author, or two, gets no address.
    """
    listed: dict[int, list[str]] = {}
    for address, found in entries:
        for who in found:
            if who is not None and address not in listed.setdefault(who, []):
                listed[who].append(address)
    people = [who for _, found in entries for who in found]
    known = len(people) - people.count(None)
    if len(listed) < 2 or 2 * len(listed) < authors or known < _MIN_KNOWN_SHARE * len(people):
        return {}
    return listed


def listed_addresses(
    rows: Sequence[tuple[float, str]],
    authors: Sequence[PaperAuthor],
    is_institution: Callable[[str], bool],
) -> dict[int, list[str]]:
    """The addresses of such a list by the position of the author; *rows* are pages and texts.

    With a label, family names alone count, and the list can stand anywhere. Without one, it
    starts on the first page, and most of its addresses must name an institution. Between two
    parts of a list, a page can have other text.
    """
    people = _People(authors, family_alone=True)
    for position, (_, text) in enumerate(rows):
        if (label := _LABEL_RE.search(text)) is None:
            continue
        text = text[label.end() :]
        for _, following in rows[position + 1 : position + 6]:
            if re.search(r"\)\s*\.\s*$", text):
                break
            if people.are_in(following):
                text = f"{text}{'; ' if text.endswith(')') else ' '}{following}"
        if listed := _by_author(_read(text, people), len(authors)):
            return listed
    people = _People(authors, family_alone=False)
    first = min((page for page, _ in rows), default=0)
    parts = [text for page, text in rows if page <= first + 2 and people.are_in(text)]
    entries = _read(" ".join(parts), people)
    if 2 * sum(is_institution(address) for address, _ in entries) < len(entries):
        return {}
    return _by_author(entries, len(authors))
