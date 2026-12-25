"""Read the volume and the pages a paper prints in its running heads.

Most journals print a paper's own citation on its pages, short and without a
label: "BMC Psychology (2026) 14:1934" above the text, "J. Clin. Med. 2026, 15,
9498" below it. A standard run asks no model for these values, and few journals
print the labelled line on page 1 that ``bibr.extract.self_citation`` reads, so for
most papers the heads are the only place that gives them.

:func:`read_locators` reads the volume, the issue and the pages (or the article
number) in the forms journals print them. :func:`read_page_heads` collects them
from the running heads after parsing; :func:`apply_page_heads` runs in the identity
stage, after the labelled line, and fills what is still empty.

The heads of a paper are nearly always about the paper itself, but a footer can
name another work ("Reprinted from ...", "See related article ..."). So a line is
taken only when it also prints the paper's DOI or its journal, or when it stands
on two pages; when its year is the paper's, give or take one; and when no other
line that qualifies as well gives another volume. A page range that starts at 1
counts the pages of the PDF ("2026, 7, 1-16" beside the article number) and is
not taken, and neither is volume 0, which stands for "not in an issue yet".

The journal's name stands before the volume, often in its short form ("J. Clin.
Med."). It is taken when the extraction found no journal.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace

from bibr.utils.printed_locator import read_prefixed_locator
from bibr.utils.text import collapse_ws, normalize_doi

logger = logging.getLogger(__name__)

LOCATOR_FIELDS = ("volume", "issue", "first_page", "last_page")

_DASH = r"[-\u2010-\u2015]"
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]{0,6}\.?"
_YEAR = r"(?P<year>(?:19|20)\d\d)"
_VOLUME = r"(?P<volume>\d{1,4})"
_ISSUE_NUMBER = rf"(?P<issue>\d{{1,3}}(?:\s?(?:{_DASH}|/)\s?\d{{1,3}})?|s\d{{1,3}}|suppl[a-z.]{{0,7}}\s?\d{{0,3}})"
_IN_BRACKETS = rf"\s?\({_ISSUE_NUMBER}\)"
_ISSUE = rf"(?:{_IN_BRACKETS})?"
_FIRST = r"(?P<first>[a-z]{0,6}\d{1,17})"
_PAGES = rf"{_FIRST}(?:\s?{_DASH}\s?(?P<last>[a-z]{{0,3}}\d{{1,7}}))?"
# After nothing but a space, a short number is the page of the PDF ("2026:22   7").
_CLEAR_PAGES = (
    rf"(?:(?P<first_of>[a-z]{{0,3}}\d{{1,7}})\s?{_DASH}\s?(?P<last>[a-z]{{0,3}}\d{{1,7}})"
    rf"|(?P<first>[a-z]{{1,6}}\d{{1,17}}|\d{{4,17}}))"
)
_BAR = r"\s?[,|\u2022\u00b7]\s?"
_START = r"(?<![\w./:-])"
_END = rf"(?!\w|(?:[./]|\s?{_DASH}\s?)\w)"
_VOLUME_WORD = rf"vol(?:ume|\.)?\s?{_VOLUME}"
_ISSUE_WORD = (
    rf"(?:{_IN_BRACKETS}|(?:{_BAR}|\s)(?:no|iss|issue|number)\.?\s?"
    rf"{_ISSUE_NUMBER.replace('issue>', 'issue_no>')})"
)
_BEFORE_DOI = r"[.,;]?\s*(?=doi\b|https?://|10\.\d{4}|$)"

# One form per line, each with the line of a journal that prints it.
_FORMS = tuple(
    re.compile(form, re.IGNORECASE)
    for form in (
        # BMC Psychology (2026) 14:1934 / Eur Heart J Digit Health (2026) 7, ztag193
        rf"\({_YEAR}\)\s?{_VOLUME}{_ISSUE}\s?[:,]\s?{_PAGES}{_END}",
        # Regenerative Therapy 34 (2027) 101209
        rf"{_START}{_VOLUME}{_ISSUE}\s?\({_YEAR}\)[,:]?\s?{_PAGES}{_END}",
        # J. Clin. Med. 2026, 15, 9498 / Brain Communications, 2026, 8(6), fcag439
        rf"{_START}{_YEAR},\s?{_VOLUME}{_ISSUE},\s?{_PAGES}{_END}",
        # Medicine 2026;105:49(e51782)
        rf"{_START}{_YEAR}\s?;\s?{_VOLUME}:(?P<issue>\d{{1,3}})\({_FIRST}\)",
        # BMJ Open 2026;16:e122811 / Korean J Med Educ 2026 Dec; 38(4): 316-323
        rf"{_START}{_YEAR}(?:\s{_MONTH}(?:\s\d{{1,2}})?)?\s?;\s?{_VOLUME}{_ISSUE}\s?:\s?{_PAGES}{_END}",
        # Vascular Health and Risk Management 2026:22 638981
        rf"{_START}{_YEAR}\s?:\s?{_VOLUME}\s{_CLEAR_PAGES}{_END}",
        # Sci. Adv. 12, eaek0033 (2026)
        rf"{_START}{_VOLUME}{_ISSUE},\s?{_PAGES}\s?\({_YEAR}\)",
        # iScience 29, 118292 December 22, 2026
        rf"{_START}{_VOLUME}{_ISSUE},\s?{_PAGES},?\s{_MONTH}\s\d{{1,2}},\s?{_YEAR}{_END}",
        # Molecular Medicine Reports 35: 30, 2027
        rf"{_START}{_VOLUME}{_ISSUE}\s?:\s?{_PAGES},\s?{_YEAR}{_END}",
        # Medical Education Online 2026, VOL. 31, NO. 1, 2769635 / JMIR Form Res 2026 | vol. 10 | e96104
        rf"{_START}{_YEAR}(?:{_BAR}|\s){_VOLUME_WORD}{_ISSUE_WORD}?"
        rf"(?:{_BAR}(?:e?article\s|pp?\.\s?)?{_PAGES}|\s{_CLEAR_PAGES.replace('first>', 'first_b>').replace('last>', 'last_b>')})?{_END}",
        # Imaging Neuroscience, Volume 4, 2026 / Nature Aging | Volume 6 | December 2026 | 1234-1245
        rf"\b{_VOLUME_WORD}{_ISSUE_WORD}?(?:{_BAR}|\s?\()(?:\d{{1,2}}\s)?(?:{_MONTH}\s)?{_YEAR}\)?"
        rf"(?:{_BAR}(?:e?article\s|pp?\.\s?)?{_PAGES})?{_END}",
        # Front. Neurol. 17:1989778. doi: ... / Journal of Cognition 9(1): 12, 1-20. DOI: ...
        rf"{_START}{_VOLUME}{_ISSUE}\s?:\s?{_FIRST},\s?(?:pp?\.\s?)?\d{{1,4}}\s?{_DASH}\s?\d{{1,4}}{_BEFORE_DOI}",
        rf"{_START}{_VOLUME}{_ISSUE}\s?:\s?{_PAGES}{_BEFORE_DOI}",
        # Medical Education Online, 31:1, 2769635, DOI: ...
        rf"{_START}{_VOLUME}:(?P<issue>\d{{1,2}}),\s?{_PAGES}{_BEFORE_DOI}",
    )
)

# A line about another work than the paper it is printed in.
_OTHER_WORK_RE = re.compile(
    r"\b(?:re-?print(?:s|ed)?\s+(?:of|from)|re-?published|"
    r"(?:see|related)\s+(?:the\s+)?(?:also|related|accompanying|companion|article|commentary|"
    r"comment|editorial|page|pp?\.)|"
    r"comment(?:ary)?\s+on|respon(?:se|ds?)\s+to|reply\s+to|in\s+reply|refers?\s+to|"
    r"correct(?:ion|s)\s+(?:to|of|for)|corrigendum|erratum|retract(?:s|ion|ed)|"
    r"(?:originally|previously|first)\s+(?:published|appeared)\s+(?:in|as)|presented\s+at)\b",
    re.IGNORECASE,
)
# Longer lines are no running heads. With a licence printed beside it a real one has 850 characters.
_MAX_LINE_CHARS = 2_000
# The words before the citation that can hold the journal's name, and the most it has.
_MAX_NAME_WORDS = 14
_MAX_JOURNAL_WORDS = 10
_SMALL_WORDS_RE = re.compile(
    r"(?:an?|and|at|by|de[rs]?|di|du|el?|en|et|for|für|in?|la|le|of|on|the|to|und|y|&)",
    re.IGNORECASE,
)
# What stands before the name in a running head: the authors, codes, a page number.
_NOT_A_NAME_RE = re.compile(
    r"\bet\s?al\b\.?|\b(?:[pe]-?)?ISSN\b[\s:]*[\dX-]+|\b(?:doi\b|https?://|10\.\d{4})\S*|"
    r"(?:19|20)\d\d\b|^\d+\s|[|©\u2022\u00b7/]",
    re.IGNORECASE,
)
# The year on the page can be the volume's, one after the year of publication.
_YEAR_TOLERANCE = 1

_BY_DOI, _BY_JOURNAL, _BY_REPETITION = 3, 2, 1


@dataclass(frozen=True)
class PrintedLocator:
    """The volume, issue and pages a line prints; an article number is a first page alone."""

    volume: str
    issue: str | None = None
    first_page: str | None = None
    last_page: str | None = None
    year: int | None = None


@dataclass(frozen=True)
class PageHead:
    """A running head that prints a volume: the words before it, and what it says."""

    line: str
    name: str
    locator: PrintedLocator


def _pages(first: str | None, last: str | None) -> tuple[str | None, str | None]:
    if not first or not last:
        return first, None
    if first == "1":
        # The pages of the PDF, not the place in the volume.
        return None, None
    pair = read_prefixed_locator(first, last)
    if pair is not None:
        return pair.first, pair.last
    if first.isdigit() and last.isdigit() and len(last) >= len(first) and int(last) < int(first):
        return first, None
    return first, last


def _locator(match: re.Match[str]) -> PrintedLocator | None:
    groups = match.groupdict()

    def one_of(*names: str) -> str | None:
        return next((groups[name] for name in names if groups.get(name)), None)

    volume, year = groups["volume"], groups.get("year")
    if int(volume) == 0:
        return None
    if len(volume) == 4 and volume[:2] in ("19", "20") and volume != year:
        # A year, unless the journal numbers its volumes by the year ("2026; 2026:4378460").
        return None
    first, last = _pages(one_of("first", "first_b", "first_of"), one_of("last", "last_b"))
    return PrintedLocator(
        volume=volume.lstrip("0"),
        issue=(one_of("issue", "issue_no") or "").strip() or None,
        first_page=first,
        last_page=last,
        year=int(year) if year else None,
    )


def _matches(text: str) -> Iterator[tuple[int, PrintedLocator]]:
    taken: list[tuple[int, int]] = []
    for form in _FORMS:
        for match in form.finditer(text):
            start, end = match.span()
            if any(start < other_end and other_start < end for other_start, other_end in taken):
                continue
            taken.append((start, end))
            locator = _locator(match)
            if locator is not None:
                yield start, locator


def read_locators(text: str) -> list[PrintedLocator]:
    """The volume, issue and pages printed in *text*, in the order they stand there."""
    found = sorted(_matches(collapse_ws(text)), key=lambda item: item[0])
    return [locator for _, locator in found]


def read_page_heads(lines: Iterable[str]) -> tuple[PageHead, ...]:
    """The running heads and feet among *lines* that print a volume."""
    heads = []
    for raw in lines:
        line = collapse_ws((raw or "")[:_MAX_LINE_CHARS])
        if not line or _OTHER_WORK_RE.search(line):
            continue
        for start, locator in _matches(line):
            name = " ".join(line[:start].split()[-_MAX_NAME_WORDS:])
            heads.append(PageHead(line, name, locator))
    return tuple(heads)


def _names_journal(name: str, journal: str | None) -> bool:
    from bibr.enrich.check import journal_coherent

    if not re.search(r"[A-Za-z]{2}", name) or not re.search(r"[A-Za-z]{2}", journal or ""):
        return False
    return journal_coherent(name, journal)


def _agreed(ranked: list[tuple[int, tuple]]) -> tuple | None:
    """The one value the best-ranked lines give; None when they give several."""
    for rank in (_BY_DOI, _BY_JOURNAL, _BY_REPETITION):
        values = {value for line_rank, value in ranked if line_rank == rank}
        if len(values) == 1:
            return values.pop()
        if values:
            return None
    return None


def choose_page_head(
    heads: Iterable[PageHead], *, doi: str | None, journal: str | None, year: int | None
) -> PrintedLocator | None:
    """The volume, issue and pages of the paper itself; None when the heads don't settle it."""
    heads = [
        head
        for head in heads
        if year is None
        or head.locator.year is None
        or abs(head.locator.year - year) <= _YEAR_TOLERANCE
    ]
    own_doi = (normalize_doi(doi) or "").casefold()
    printed: dict[PrintedLocator, int] = {}
    for head in heads:
        printed[head.locator] = printed.get(head.locator, 0) + 1
    ranked: list[tuple[int, PrintedLocator]] = []
    for head in heads:
        if own_doi and own_doi in re.sub(r"\s+", "", head.line).casefold():
            ranked.append((_BY_DOI, head.locator))
        elif _names_journal(head.name, journal):
            ranked.append((_BY_JOURNAL, head.locator))
        elif head.locator.year is not None and (
            printed[head.locator] > 1 or (not journal and year is not None and head.name)
        ):
            ranked.append((_BY_REPETITION, head.locator))
    volume = _agreed([(rank, (locator.volume,)) for rank, locator in ranked])
    if volume is None:
        return None
    same = [(rank, locator) for rank, locator in ranked if locator.volume == volume[0]]
    issue = _agreed([(rank, (locator.issue,)) for rank, locator in same if locator.issue])
    first = _agreed([(rank, (locator.first_page,)) for rank, locator in same if locator.first_page])
    last = (
        _agreed(
            [
                (rank, (locator.last_page,))
                for rank, locator in same
                if locator.last_page and locator.first_page == first[0]
            ]
        )
        if first
        else None
    )
    return PrintedLocator(
        volume=volume[0],
        issue=issue[0] if issue else None,
        first_page=first[0] if first else None,
        last_page=last[0] if last else None,
    )


def fill_locator(metadata, locator: PrintedLocator) -> list[str]:
    """Write what *locator* gives into the empty ones of the four fields; return their names.

    The volume, issue and pages go together: when the citation and the record
    disagree on one they both carry, it names another version, and none is taken.
    """
    from bibr.extract.self_citation import _same_locator

    printed = {name: getattr(locator, name) for name in LOCATOR_FIELDS}
    current = {name: getattr(metadata, name, None) for name in LOCATOR_FIELDS}
    if any(
        current[name] and printed[name] and not _same_locator(current[name], printed[name])
        for name in LOCATOR_FIELDS
    ):
        return []
    # One producer each, not decided fields: written here directly.
    fills = {name: printed[name] for name in LOCATOR_FIELDS if printed[name] and not current[name]}
    if "volume" in fills:
        metadata.volume = fills["volume"]
    if "issue" in fills:
        metadata.issue = fills["issue"]
    if "first_page" in fills:
        metadata.first_page = fills["first_page"]
    if "last_page" in fills:
        metadata.last_page = fills["last_page"]
    return list(fills)


def _printed_journal(name: str, families: Iterable[str | None]) -> str | None:
    """The journal's name in the words before a citation; None when they are not just a name.

    The authors of a short running head ("Jiang et al., Sci. Adv.") and the
    codes printed before the name are cut off. Words that name an author of the
    paper are not a journal's.
    """
    from bibr.extract.self_citation import _plain

    name = re.sub(r"^\W+|[^\w.]+$", "", _NOT_A_NAME_RE.split(name)[-1])
    words = name.split()
    if not words or len(words) > _MAX_JOURNAL_WORDS or not re.search(r"[^\W\d_]{3}", name):
        return None
    if any(
        re.search(r"[\d?!:;()\[\]]", word)
        or not (word[0].isupper() or _SMALL_WORDS_RE.fullmatch(word))
        for word in words
    ):
        return None
    plain = set(_plain(name).split())
    if any(plain & set(_plain(family).split()) for family in families):
        return None
    # The full stop of an abbreviated last word stays where the name has others ("J. Clin. Med.").
    return name if "." in name.rstrip(".") else name.rstrip(".")


def _fill_journal(metadata, heads: Iterable[PageHead], locator: PrintedLocator) -> bool:
    from bibr.extract.field_decisions import FieldCandidate, fill_empty

    families = [author.family for author in metadata.authors]
    names = {
        name
        for head in heads
        if head.locator.volume == locator.volume
        and (name := _printed_journal(head.name, families)) is not None
    }
    if len(names) != 1:
        return False
    candidate = FieldCandidate("journal", "self_citation", names.pop())
    return fill_empty(metadata, candidate, "self_citation_fill", "the paper's running heads")


def apply_page_heads(paper) -> list[str]:
    """Fill the paper's empty volume, issue and pages from its running heads; return their names.

    Runs in the identity stage, once the paper's DOI is known and after its
    labelled citation line. The four go together: when the heads and the record
    disagree on one they both carry, none is taken. The journal is filled from
    the name printed before them when the record has none.
    """
    from bibr.extract.self_citation import _abstained, _same_locator, _year_of

    contents, metadata = paper.contents, paper.metadata
    heads = getattr(contents, "page_heads", ()) if contents is not None else ()
    if not heads or metadata is None or _abstained(paper):
        return []
    locator = choose_page_head(
        heads, doi=metadata.doi, journal=metadata.journal, year=_year_of(metadata.published)
    )
    if locator is None:
        return []
    named = not (metadata.journal or "").strip() and _fill_journal(metadata, heads, locator)
    if metadata.issue and locator.first_page and _same_locator(metadata.issue, locator.first_page):
        # "Medicine (2026) 105:49" prints the issue where others print the page.
        locator = replace(locator, first_page=None, last_page=None)
    filled = [*(["journal"] if named else []), *fill_locator(metadata, locator)]
    if filled:
        logger.info("Running heads filled %s", ", ".join(filled))
    return filled


__all__ = [
    "LOCATOR_FIELDS",
    "PageHead",
    "PrintedLocator",
    "apply_page_heads",
    "choose_page_head",
    "fill_locator",
    "read_locators",
    "read_page_heads",
]
