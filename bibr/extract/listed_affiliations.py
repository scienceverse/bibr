"""Lists of addresses that name the people of each address in brackets behind it.

JAMA's journals and the CDC's print them with a label: "Author Affiliations: West University,
Perth (Kell, B. Till); East Institute, Oslo (Kell)." The Lancet's have none: "West University,
Perth, Australia (Prof A Kell PhD, B Till MD); East Institute, Oslo, Norway (A Kell)". There,
departments can share an address: "Department of Law (A Kell) and Department of Music (B Till),
West University, Perth, Australia; ...".
"""

from __future__ import annotations

import re
from collections.abc import Callable, Container, Iterable, Sequence
from difflib import SequenceMatcher
from typing import TYPE_CHECKING

from bibr.extract.affiliation_rules import _DEPT, _is_country
from bibr.extract.author_email_harvester import (
    _fold,
    _index_authors_by_family,
    _initials,
    _initials_compatible,
    _strip_titles,
)

if TYPE_CHECKING:
    from bibr.paper import PaperAuthor

# Not "these industry affiliations:" and not "Current affiliation:".
_LABEL_RE = re.compile(
    r"(?:^\W*|\bauthor\W?s?\W?\s*(?:and\s+)?)affiliations?\s*:\s*", re.IGNORECASE
)
_PEOPLE_RE = re.compile(r"\((?P<people>[^()]+)\)\s*(?:;|\.?\s*$)")
# The people of a department, with more of the address behind them.
_SHARING_RE = re.compile(r"\(([^()]+)\)(?=\s*,|\s+and\b)")
# "Prof A-M van der Kell PhD", also where bibr has no author of this name.
_WITH_INITIALS_RE = re.compile(
    r"(?:(?:Prof|Dr|Mrs?|Ms)\.?\s+)?(?:[A-ZÀ-Þ](?:\.\s?|\s|-)){1,4}(?:[a-zß-ÿ]+\s+){0,2}[A-ZÀ-Þ]\w*[a-zß-ÿ]"
)
# "Kell Jr." is printed as "Kell".
_SUFFIX_RE = re.compile(r"(?:,\s*|\s+)(?:Jr|Sr|II|III|IV)\.?$")
# "... Oslo (Kell). Corresponding Author: ...": the end of a list with a label.
_END_RE = re.compile(r"(?<=\))\s*\.(?!\w).*", re.DOTALL)
# A page or a column can end within the names: the end of a group, the start of another.
_CUT_PEOPLE_RE = re.compile(r"^[^()]+(?=\))|(?<=\()[^()]+$")
# "Author affiliation: West University, Perth": one address, whole and without names.
_ONE_ADDRESS_RE = re.compile(
    r"\W*author\W?s?\W?\s*affiliation(?:s?\s*:\s*([^;()]+)\.|\s*:\s*([^;()]*[^\s;(),]))\s*",
    re.IGNORECASE,
)
# "PhD", "MBBS", "FRCPsych": one word with two capitals or more.
_DEGREE_RE = re.compile(r"(?:(?:(?![A-Z])[^\W\d_])*[A-Z]){2}[^\W\d_]*")
_SEPARATOR_RE = re.compile(r"\s*,\s*(?:(?:and|&)\s+)?|\s+(?:and|&)\s+")
# Other text of the page has verbs, colons and asides in lower case ("(lost productivity)").
_PROSE_RE = re.compile(r":|\((?!formerly\b|[^\s()]+\))[a-z]|\b(?:is|are|was|were|has|have|had)\b")
# "Genetics Unit, Mass General" at the end of a page, and no page head, heading or sentence.
_BEGINNING_RE = re.compile(r"[A-ZÀ-Þ][^\d.;:,]*,[^\d.;:]*")
# The names of the last address go on in another box, and how that box begins.
_CUT_OFF_RE = re.compile(r"\([^()]+$")
_REST_RE = re.compile(r"[^()]+\)")
# "Undcrhill" for Underhill: one letter in seven can be wrong.
_MISPRINT_RATIO = 0.85
# How many of the names in brackets must be authors: not all, a byline can be read in part.
_MIN_KNOWN_SHARE = 0.5
# "Prof A B van der Kell PhD MBBS FRCP": more words than this are no name.
_MAX_NAME_WORDS = 12
# How many rows of other text can stand between two parts of a list.
_MAX_ROWS_BETWEEN = 5
# "Author Contributions: ...": the next note.
_NOTE_LABEL_RE = re.compile(r"\W*[A-Z][^\W\d_]*(?:[\s/-]+[^\W\d_]+){0,5}\s*:\s")
# "1Department of Law, ... 2School of Music, ...": the first of several.
_FIRST_KEY_RE = re.compile(r"\W*1\W?\s*[A-Z]")


class _People:
    """The authors of a paper, found by the forms their names take in such a list."""

    def __init__(self, authors: Sequence[PaperAuthor], *, family_alone: bool) -> None:
        self._position = {id(author): n for n, author in enumerate(authors)}
        self._families = _index_authors_by_family(list(authors))
        for entry in [entry for entries in self._families.values() for entry in entries]:
            if (short := _SUFFIX_RE.sub("", entry[0].family)) != entry[0].family:
                self._families.setdefault(_fold(short), []).append(entry)
        self._words = [
            [_fold(word) for word in f"{author.given or ''} {author.family or ''}".split()]
            for author in authors
        ]
        self._family_alone = family_alone
        full = {
            " ".join(f"{author.given} {author.family}".split())
            for author in authors
            if author.given and author.family
        }
        names = "|".join(map(re.escape, sorted(full, reverse=True))) or r"(?!)"
        self._in_front_re = re.compile(rf"(?<!\w)(?:{names})(?!\w)|\)\s*\.(?!\w)")

    def _fits(self, name: str) -> list[int]:
        """The authors *name* fits; where several do, those it is printed most like."""
        fits: list[tuple[tuple[bool, ...], int]] = []
        # "M.D. Nichols" is no doctor without a given name.
        for tokens in (name.split(), _strip_titles(name.split())):
            for k in range(1, len(tokens)):
                given, printed = "".join(tokens[:k]), _initials(tokens[:k])
                family = _fold("".join(tokens[k:]))
                # "Y Zhang MA" is not Yan Ma: only initials can be more than the author has.
                whole = any(not token.isupper() for token in tokens[1:k])
                for author, initials in self._families.get(family, ()):
                    more = len(printed) > len(initials)
                    if _initials_compatible(printed, initials) and not (more and whole):
                        alike = (
                            family == _fold(author.family),  # "A Kell" is not A Kell Jr.
                            _fold(given) == _fold(author.given),
                            # "Quang H. Nguyen" is Quang Huy and not Quoc Hung.
                            _fold(author.given).startswith(_fold(tokens[0])),
                            printed == initials,
                            # "H.-Y. Park" is Hyun-Young and "H. Y. Park" is Hye Yun.
                            ("-" in given) == ("-" in author.given),
                        )
                        fits.append((alike, self._position[id(author)]))
            if fits:
                break
        words = [_fold(token) for token in tokens]
        if not fits and self._family_alone:
            alone = self._families.get(_fold("".join(tokens)), ())  # without "Dr"
            if alone:
                return [self._position[id(author)] for author, _ in alone]
            # "Vale da Luz" is Eva Vale da Luz, however bibr parted the name.
            alone = [
                n for n, own in enumerate(self._words) if words and own[-len(words) :] == words
            ]
            if alone:
                return alone
        if not fits:
            # "N.A. Rahim" is Nur Al Rahim.
            return [
                n
                for k in range(1, len(tokens))
                for n, own in enumerate(self._words)
                if own[k - len(words) :] == words[k:]
                and [word[:1] for word in own[: k - len(words)]] == _initials(tokens[:k])
            ]
        best = max((alike for alike, _ in fits), default=None)
        return [position for alike, position in fits if alike == best]

    def find(self, name: str) -> int | None:
        """The one author "Prof A B Kell PhD" or, in a list with a label, "Kell" stands for."""
        if len(name.split()) > _MAX_NAME_WORDS:
            return None
        shorter, _, last = name.rpartition(" ")
        # "T Doyle DO" is Tim Doyle and not Tim D. Do.
        if " " in shorter and _DEGREE_RE.fullmatch(last) and self._fits(shorter):
            name = shorter
        while not (fits := self._fits(name)):
            name, _, last = name.rpartition(" ")
            if not name or not _DEGREE_RE.fullmatch(last):
                return None
        return fits[0] if len(fits) == 1 else None

    def close_to(self, name: str, named: Container[int]) -> int | None:
        """The one author who is not in *named* and whom a misprint can have made *name*.

        "A.-R. Holt" is Ada-Mae Holt, and "I.T. Undcrhill" is Ivo T. Underhill.
        """
        tokens = _strip_titles(name.split())
        fits: set[int] = set()
        for k in range(1, len(tokens) if len(tokens) <= _MAX_NAME_WORDS else 0):
            printed, family = _initials(tokens[:k]), _fold("".join(tokens[k:]))
            letters = SequenceMatcher(None, "", family)
            for own, authors in self._families.items():
                # The first initial for the same family name, and all of them for a misprint.
                compared = 1 if own == family else None
                alike = [
                    self._position[id(author)]
                    for author, initials in authors
                    if printed[:compared] == initials[:compared]
                ]
                if alike and own != family:
                    letters.set_seq1(own)
                    # The quick ratios are never lower than the last one.
                    ratios = (letters.real_quick_ratio, letters.quick_ratio, letters.ratio)
                    if any(ratio() < _MISPRINT_RATIO for ratio in ratios):
                        continue
                fits.update(alike)
        fits = {position for position in fits if position not in named}
        return fits.pop() if len(fits) == 1 else None

    def named(self, group: str) -> list[tuple[str, int | None]]:
        """The names of a group and who they are; a degree behind a comma ("A Kell MD, MPH")
        is no name.
        """
        names = [name.strip(" .") for name in _SEPARATOR_RE.split(group) if name.strip(" .")]
        found = [(name, self.find(name)) for name in names]
        return [
            (name, who) for name, who in found if who is not None or not _DEGREE_RE.fullmatch(name)
        ]

    def cut_from(self, address: str) -> str:
        """*address* without a byline or a sentence with brackets at its end in front of it.

        "Ada Kell, Omar Moss* West University", "We used one form (REDCap). West University".
        """
        end = max((part.end() for part in self._in_front_re.finditer(address)), default=0)
        return re.sub(r"^(?:[^\w(]+|and\s+)+", "", address[end:]).rstrip(" ,;.")

    def are_in(self, text: str) -> bool:
        """Whether *text* has a group with an author, be it cut."""
        groups = [m["people"] for m in _PEOPLE_RE.finditer(text)] + _CUT_PEOPLE_RE.findall(text)
        if not _PROSE_RE.search(text):  # "Two readers (A Kell, B Till), who were ..."
            groups += _SHARING_RE.findall(text)
        return any(who is not None for group in groups for _, who in self.named(group))


_Entry = tuple[str, list[tuple[str, int | None]]]


def _of_people(names: list[tuple[str, int | None]]) -> bool:
    """Whether a group in brackets names people: "(A Kell, Moss)" with authors, or "(B Till MD)".

    One author among other words can be a town, as in "Hill College (London, Reed)".
    """
    known = sum(who is not None for _, who in names)
    if 2 * known > len(names):
        return True
    return bool(names) and all(_WITH_INITIALS_RE.match(name) for name, _ in names)


def _departments(parts: list[str], people: _People) -> list[_Entry]:
    """Take the departments that share an address from the start of *parts*.

    "Department of Law (A Kell) and Department of Music (B Till), West University, Perth" has two.
    With a country behind the first one ("West University, Perth, Australia (A Kell), East
    Institute, Oslo"), a semicolon is missing, and nothing says whose the second one is.
    """
    entries: list[_Entry] = []
    while parts:
        groups = [
            (group, names)
            for group in re.finditer(r"\(([^()]+)\)", parts[0])
            if _of_people(names := people.named(group[1]))
        ]
        behind = parts[0][groups[-1][0].end() :].strip() if groups else ""
        shared = behind[1:].strip(" .")
        if behind[:1] != "," or not shared or re.match(r"and\b", shared):
            break
        found: list[_Entry] = []
        start = 0
        for group, names in groups:
            found.append((people.cut_from(parts[0][start : group.start()]), names))
            start = group.end()
        if any(
            _PROSE_RE.search(department)
            or not _DEPT.search(department)  # "Professor (Dr Kell), School of Law"
            or _is_country(department.rpartition(",")[2].strip())
            for department, _ in found
        ):
            break
        entries += [(f"{department}, {shared}", names) for department, names in found]
        del parts[0]
    return entries


def _read(text: str, people: _People) -> list[_Entry]:
    """Each address in *text* with the people behind it.

    Brackets that end no address ("INSERM (U1018), Paris") stay a part of it, and brackets
    without an author do not count. One address with a full stop behind it is a sentence.
    """
    entries: list[_Entry] = []
    start = 0
    for group in _PEOPLE_RE.finditer(text):
        *before, last = text[start : group.start()].split(";")
        entries += _departments(before, people)
        address = people.cut_from(";".join([*before, last]))
        start = group.end()
        found = people.named(group["people"])
        # The names of another address, which has no semicolon behind them.
        unread = any(map(_of_people, map(people.named, re.findall(r"\(([^()]*)", address))))
        if (
            not unread
            and not _PROSE_RE.search(address)
            and any(who is not None for _, who in found)
        ):
            entries.append((address, found))
    entries += _departments(text[start:].split(";"), people)
    return entries if len(entries) > 1 or not text.endswith(".") else []


def _joined(rows: Iterable[str]) -> str:
    """The parts of a list as one text: a part can end within an address or within its names."""
    text = ""
    for row in rows:
        text = f"{text}{'; ' if text.endswith(')') else ' '}{row}"
    return text.strip()


def _by_author(entries: list[_Entry], people: _People, authors: int) -> dict[int, list[str]]:
    """The addresses by the position of their author; nothing if this is not their list.

    A name that fits no author, or two, gets no address, unless it is a misprint.
    """
    names = [(address, *name) for address, found in entries for name in found]
    named = {who for _, _, who in names if who is not None}
    known = sum(who is not None for _, _, who in names)
    if len(named) < 2 or 2 * len(named) < authors or known < _MIN_KNOWN_SHARE * len(names):
        return {}
    listed: dict[int, list[str]] = {}
    for address, name, exact in names:
        who = people.close_to(name, named) if exact is None else exact
        if who is not None and address not in listed.setdefault(who, []):
            listed[who].append(address)
    return listed


def _with_label(texts: Sequence[str], people: _People, before: Sequence[str] = ()) -> str:
    """The list that begins with the first of *texts*, up to its end.

    Between two parts of a list, a page can have other text. Where the list breaks off
    within the names, its rest can stand in another column, which passes for body text and
    comes *before* the notes.
    """
    parts: list[str] = []
    between = 0
    for text in texts:
        if parts and (between == _MAX_ROWS_BETWEEN or _NOTE_LABEL_RE.match(text)):
            break
        between += 1
        if not parts or people.are_in(_END_RE.sub("", text)):
            parts.append(text)
            between = 0
        if _END_RE.search(parts[-1]):
            break
    found = _END_RE.sub("", _joined(parts))
    if _CUT_OFF_RE.search(found):
        for n, text in enumerate(before):
            if _REST_RE.match(text) and people.are_in(text):
                return _joined([found, _with_label(before[n:], people)])
    return found


def _without_label(texts: Sequence[str], people: _People) -> str:
    """All rows that name people in brackets, and a row in which an address of the next begins."""
    parts: list[str] = []
    for n, text in enumerate(texts):
        begins = parts and parts[-1].endswith(";") and _BEGINNING_RE.fullmatch(text)
        if people.are_in(text) or (begins and people.are_in("".join(texts[n + 1 : n + 2]))):
            parts.append(text)
    return _joined(parts)


def shared_address(texts: Iterable[str], is_institution: Callable[[str], bool]) -> str | None:
    """The address behind "Author affiliation:" where it is the only one: it is everybody's.

    It is not when several stand there with keys, or when a second letter has its own.
    """
    addresses = set()
    for text in texts:
        if found := _ONE_ADDRESS_RE.fullmatch(text):
            address = found[1] or found[2]
            if not _PROSE_RE.search(address) and is_institution(address):
                addresses.add(address)
    address = addresses.pop() if len(addresses) == 1 else None
    return None if address is None or _FIRST_KEY_RE.match(address) else address


def listed_addresses(
    rows: Sequence[tuple[float, str]],
    authors: Sequence[PaperAuthor],
    is_institution: Callable[[str], bool],
) -> dict[int, list[str]]:
    """The addresses of such a list by the position of the author; *rows* are pages and texts.

    With a label, family names alone count, and the list can stand anywhere; of two, the one
    with more of the authors is theirs. Without one, it stands on the first three pages, and at
    least half of its addresses name an institution.
    """
    people = _People(authors, family_alone=True)
    texts = [text for _, text in rows]
    best: dict[int, list[str]] = {}
    for n, text in enumerate(texts):
        if label := _LABEL_RE.search(text):
            before = [other for page, other in rows[:n] if page == rows[n][0]]
            found = _with_label([text[label.end() :], *texts[n + 1 :]], people, before)
            entries = _read(found, people)
            # "Professor (Dr Kell); Statistician (Ms Moss)" lists posts.
            if 2 * sum("," in address for address, _ in entries) < len(entries):
                continue
            best = max(best, _by_author(entries, people, len(authors)), key=len)
    if best:
        return best
    people = _People(authors, family_alone=False)
    first = min((page for page, _ in rows), default=0)
    front = [text for page, text in rows if page <= first + 2]
    entries = _read(_without_label(front, people), people)
    if 2 * sum(is_institution(address) for address, _ in entries) < len(entries):
        return {}
    return _by_author(entries, people, len(authors))
