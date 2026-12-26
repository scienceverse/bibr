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
Med."). It is taken when the extraction found no journal, and the year when it
found no date.

An author manuscript of PubMed Central prints all of it once, above its title:
"Published in final edited form as: Polar Rec. 2017 March ; 9(2): 101-120. doi:
...". Where that line is no head but text, :func:`manuscript_lines` finds it. A
manuscript without that line still names the journal at the foot of every page:
"Polar Rec. Author manuscript; available in PMC 2017 June 11."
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

_DASH = r"[-\u2010-\u2015\u2212\uff0d~\uff5e]"
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]{0,6}\.?"
_YEAR = r"(?P<year>(?:19|20)\d\d)"
_VOLUME = r"(?P<volume>\d{1,4})"
_ISSUE_NUMBER = rf"(?P<issue>\d{{1,3}}(?:\s?(?:{_DASH}|/)\s?\d{{1,3}})?|s\d{{1,3}}|suppl[a-z.]{{0,7}}\s?\d{{0,3}})"
_IN_BRACKETS = rf"\s?\({_ISSUE_NUMBER}\)"
_ISSUE = rf"(?:{_IN_BRACKETS})?"
# A double issue is printed with a dash or a slash: "3–4", "3/4".
_SHORT_ISSUE = rf"(?P<issue>\d{{1,2}}(?:\s?(?:{_DASH}|/)\s?\d{{1,2}})?)"
_ISSUE_NAME = r"(?:nos?|nr|iss|issue|number|heft|n[uú]m|n\.?\s?[º°]|n(?=\.))\.?"
_FIRST = r"(?P<first>[a-z]{0,6}\d{1,17})"
_PAGES = rf"(?:pp\.?\s?|pages\s)?{_FIRST}(?:\s?{_DASH}\s?(?P<last>[a-z]{{0,3}}\d{{1,7}}))?"
# After nothing but a space, a short number is the page of the PDF ("2026:22   7").
_CLEAR_PAGES = (
    rf"(?:(?P<first_of>[a-z]{{0,3}}\d{{1,7}})\s?{_DASH}\s?(?P<last>[a-z]{{0,3}}\d{{1,7}})"
    rf"|(?P<first>[a-z]{{1,6}}\d{{1,17}}|\d{{5,17}}))"
)
_BAR = r"\s?[,|\u2022\u00b7]\s?"
_START = r"(?<![\w./:-])"
# "68 (2026) 3, 211-220", "2026, 35, 3, 345-351": a number with a page range after it is the issue.
# So is the one before the "<" of an old DOI: "10.1002/(SICI)1097-0193(1999)8:4<194::AID-HBM4>3.0.CO;2-C".
_END = (
    rf"(?!\w|\s?<|(?:[./]|\s?{_DASH}\s?)\w)"
    rf"(?!\s?[,:]\s?(?:pp?\.?\s?|S\.\s?)?(?!1\s?{_DASH})\d+\s?{_DASH}\s?\d)"
)
_VOLUME_WORD = rf"vol(?:ume|\.)?\s?{_VOLUME}"
_ISSUE_WORD = (
    rf"(?:{_IN_BRACKETS}|(?:{_BAR}|\s){_ISSUE_NAME}\s?"
    rf"{_ISSUE_NUMBER.replace('issue>', 'issue_no>')})"
)
_BEFORE_DOI = r"[.,;]?\s*(?=doi\b|https?://|10\.\d{4}|$)"

# Pages after an issue: a range that starts at 1 counts the pages of the PDF, after an article number.
_RANGE = (
    rf"(?!1\s?{_DASH})(?P<first>[a-z]{{0,3}}\d{{1,7}})\s?{_DASH}\s?(?P<last>[a-z]{{0,3}}\d{{1,7}})"
)

# One form per line, each with the line of a journal that prints it.
_FORMS = tuple(
    re.compile(form, re.IGNORECASE)
    for form in (
        # HemaSphere (2026) 10:3(e521)
        rf"\({_YEAR}\)\s?{_VOLUME}:(?P<issue>\d{{1,3}})\({_FIRST}\)",
        # Tijdschrift voor Psychiatrie 68 (2026) 3, 211-220
        rf"{_START}{_VOLUME}\s?\({_YEAR}\),?\s{_SHORT_ISSUE}[,:]\s?{_RANGE}{_END}",
        # Central European History 98, 3 (2026), 211-230
        rf"{_START}{_VOLUME},\s?{_SHORT_ISSUE}\s?\({_YEAR}\)[,:]?\s?{_RANGE}{_END}",
        # Adv Clin Exp Med 2026, 35, 3, 345-351 / Arch Med Sci 2026; 22, 3: 433-438
        rf"{_START}{_YEAR}\s?[,;]\s?{_VOLUME},\s?{_SHORT_ISSUE}\s?[,:]\s?{_RANGE}{_END}",
        # Health Science Reports 9, no. 3 (2026): e73524 / Int. J. Neural Syst. Vol. 36, No. 3 (2026) 2650012
        rf"{_START}{_VOLUME},?\s{_ISSUE_NAME}\s?{_ISSUE_NUMBER}\s?\({_YEAR}\)"
        rf"\s?[:,]?\s?{_PAGES}{_END}",
        # J. Glaciol., Vol. 45, No. 3, 211-230 (2026)
        rf"{_START}{_VOLUME},?\s{_ISSUE_NAME}\s?{_ISSUE_NUMBER}[,:]\s?{_PAGES}"
        rf"(?:\s?\({_YEAR}\)|,\s{_YEAR.replace('year>', 'year_b>')}){_END}",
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
        rf"{_START}{_VOLUME}{_ISSUE},\s?{_PAGES}\s?\({_YEAR}\){_END}",
        # iScience 29, 118292 December 22, 2026
        rf"{_START}{_VOLUME}{_ISSUE},\s?{_PAGES},?\s{_MONTH}\s\d{{1,2}},\s?{_YEAR}{_END}",
        # Atmos. Chem. Phys., 26, 1234-1250, 2026
        rf"(?<=[a-z.],\s){_VOLUME},\s?{_PAGES},\s?{_YEAR}{_END}",
        # Molecular Medicine Reports 35: 30, 2027
        rf"{_START}{_VOLUME}{_ISSUE}\s?:\s?{_PAGES},\s?{_YEAR}{_END}",
        # Medical Education Online 2026, VOL. 31, NO. 1, 2769635 / JMIR Form Res 2026 | vol. 10 | e96104
        rf"{_START}{_YEAR}(?:{_BAR}|\s){_VOLUME_WORD}{_ISSUE_WORD}?"
        rf"(?:{_BAR}(?:e?article\s|pp?\.\s?)?{_PAGES}|\s{_CLEAR_PAGES.replace('first>', 'first_b>').replace('last>', 'last_b>')})?{_END}",
        # Imaging Neuroscience, Volume 4, 2026 / Nature Aging | Volume 6 | December 2026 | 1234-1245
        rf"\b{_VOLUME_WORD}{_ISSUE_WORD}?(?:{_BAR}|\s?\()(?:\d{{1,2}}\s)?(?:{_MONTH}\s)?{_YEAR}\)?"
        rf"(?:(?:{_BAR}|(?<=\)):?\s?)(?:e?article\s|pp?\.\s?)?{_PAGES})?{_END}",
        # Glacier Letters Vol. 45, Issue 3: 211-230. https://doi.org/...
        rf"\b{_VOLUME_WORD}{_ISSUE_WORD}\s?[:,]\s?{_PAGES}{_BEFORE_DOI}",
        # Journal of Open Psychology Data, 14: 11, pp. 1-21. DOI: ...
        rf"{_START}{_VOLUME}\s?:\s?{_FIRST},\s?pp?\.\s?1\s?{_DASH}\s?\d{{1,4}}{_BEFORE_DOI}",
        # Front. Neurol. 17:1989778. doi: ... / Journal of Cognition 9(1): 12, 1-20. DOI: ...
        rf"{_START}{_VOLUME}(?:{_IN_BRACKETS}\s?:\s?{_FIRST}|\s?:\s?(?P<first_b>[a-z]{{1,6}}\d{{1,17}}|\d{{3,17}}))"
        rf",\s?(?:pp?\.\s?)?1\s?{_DASH}\s?\d{{1,4}}{_BEFORE_DOI}",
        rf"{_START}{_VOLUME}{_ISSUE}\s?:\s?{_PAGES}{_BEFORE_DOI}",
        # Medical Education Online, 31:1, 2769635, DOI: ...
        rf"{_START}{_VOLUME}:(?P<issue>\d{{1,2}}),\s?{_PAGES}{_BEFORE_DOI}",
    )
)

# The number a form would take for the volume is the issue: "Vol. 36, No. 3 (2026) 2650012",
# "98, no. 3 (2026): 211", "2026; 22, 3: 433", "68 (2026) 3: 211". Whatever a language calls the
# issue, the volume stands before it: "Cilt 45, Sayı 3 (2026)", "45. Jg., H. 3 (2026)", "XLV, 3 (2026)".
# Or it is the second number of a double volume: "306–307 (2026) 237".
_ISSUE_BEFORE_RE = re.compile(
    r"(?:(?:\b(?:nos?|nr|num|n[uú]mero|num[eé]ro|nummer|number|iss|issue|heft|fasc|suppl|supplement|"
    r"part|pt)\.?|\bn[.º°o]|№)\s?"
    # Four letters at most: "Atlas 3. NeuroImage 206" is a title and a journal.
    r"|(?:(?<![\w./:-])(?!(?:19|20)\d\d\b)(?:\d{1,4}|(?-i:[IVXLC]{2,8}))|\bvol(?:ume|\.)?\s?[ivxlc]{1,8})"
    r"\s?[,;.]\s?(?:jg\.?,?\s?|jahrgang,?\s)?(?:[^\W\d_]{1,4}[.º°]{0,2},?\s?)?"
    rf"|\d\s?{_DASH}\s?)$",
    re.IGNORECASE,
)
_VOLUME_BEFORE_RE = re.compile(rf"(?:^|[\s,]|{_DASH})\d{{1,4}}\s?$")
# The text of a template that its users left standing.
_TEMPLATE_RE = re.compile(r"latex\s+class\s+files|journal\s+not\s+specified", re.IGNORECASE)

# A line about another work than the paper it is printed in.
_OTHER_WORK_RE = re.compile(
    r"\b(?:re-?print(?:s|ed)?\s+(?:of|from)|re-?published|"
    r"(?:see|related)\s+(?:the\s+)?(?:also|related|accompanying|companion|article|commentary|"
    r"comment|editorial|page|pp?\.)|"
    r"(?:linked|companion|the\s+original)\s+(?:article|paper|research|editorial|comment(?:ary)?)|"
    r"comment\s+in|discussion\s+of|has\s+been\s+corrected|"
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
# What stands before the name in a running head: the authors, the kind of article, codes, a page number.
_NOT_A_NAME_RE = re.compile(
    r"\bet\s?al\b\.?|\b(?:(?:original|research|review)\s(?:article|paper|report)|original\sresearch|"
    r"(?:brief|short)\s(?:report|communication)|case\sreport|systematic\sreview)\b|\b(?:[pe]-?)?ISSN\b[\s:]*[\dX-]+|\b(?:doi\b|https?://|10\.\d{4})\S*|"
    r"(?:19|20)\d\d\b|^\d+\s|[|©\u2022\u00b7]|\s/|/\s",
    re.IGNORECASE,
)
# A publisher before the name ("Rockefeller University Press J. Exp. Med."), not "Publications of the ...".
_PUBLISHER_RE = re.compile(
    r"\b(?:university\spress|publishers?|publications(?!\s(?:of|in|on)\b)|inc|ltd|llc)\b\.?",
    re.IGNORECASE,
)
# The same right before the citation ("© 2026 American Psychological Association 2026, Vol. 111").
_SOCIETY_RE = re.compile(
    r"(?:©|\bcopyright\b)\W{0,3}(?:(?:19|20)\d\d\W{1,3})?(?:[^\W\d_]+\s+){0,8}"
    r"(?:association|society|college|academy|institute|federation|university|foundation|union)\W*$",
    re.IGNORECASE,
)
# The kind of article before the name ("Editorial Psychiatry Investig", "REVIEW Journal of Neurology"),
# not "Review of Psychology", "Review and Expositor" or "Review Journal of Autism".
_KIND_RE = re.compile(
    r"^\W*(?!(?-i:Review)\sJournal\b)(?:editorial|commentary|(?:invited\s|mini-?\s?|narrative\s|scoping\s)?review|"
    r"perspective|letters?\sto\sthe\seditors?|meta-?analysis)\b\W*(?=(?!(?:of|and)\b)[^\W\d_][\w.]*\s+\w)",
    re.IGNORECASE,
)
# The months of the issue after the name ("AERA Open January-December 2026, Vol. 12") or without
# one ("March 2021 | Volume 12 | Article 643093"). "Mar." alone after a name is part of it ("Sci. Mar.").
_FULL_MONTH = (
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"spring|summer|autumn|fall|winter)"
)
_ISSUE_MONTHS_RE = re.compile(
    rf"(?:(?:^|[\s,]+)(?:{_FULL_MONTH}|{_MONTH}\s?(?:{_DASH}|/)\s?{_MONTH}"
    rf"|{_FULL_MONTH}\s?(?:{_DASH}|/)\s?{_FULL_MONTH})|^{_MONTH})[\s,]*$",
    re.IGNORECASE,
)
# Who holds the copyright ("© 2026 American College of Surgery. ") is not the journal.
_HOLDER_RE = re.compile(
    r"(?:©|\bcopyright\b)\W{0,3}(?:(?:19|20)\d\d\W{1,3})?(?:[^\W\d_]+\s+)+[^\W\d_]{3,}\.\s",
    re.IGNORECASE,
)
# The year on the page can be the volume's, one after the year of publication.
_YEAR_TOLERANCE = 1

_BY_DOI, _BY_JOURNAL, _BY_REPETITION = 3, 2, 1


# The line of an author manuscript. PubMed Central prints it in this order and leaves out what it
# doesn't know: "ESMO Rare Cancers. 2026 March ; 5: . doi:10.1016/..." has no issue and no page.
_MANUSCRIPT_LABEL_RE = re.compile(
    r"^\W*published\s+in\s+final\s+edited\s+form\s+as\b\W*", re.IGNORECASE
)
# The last year is the volume's: the name can end with one ("Spine (Phila Pa 1976)", "Periodontol 2000").
_MANUSCRIPT_RE = re.compile(
    _MANUSCRIPT_LABEL_RE.pattern
    + r"(?P<name>[^;]{2,150}?)\.?\s*\b(?P<year>(?:19|20)\d\d)\b(?![^;]*\b(?:19|20)\d\d\b)[^;:]{0,20};"
    r"\s*(?P<volume>[^\s:;()]{1,12})\s*(?:\((?P<issue>[^()]{1,20})\))?\s*:"
    r"\s*(?:(?P<first>\w[\w.]*?)(?:\s?[-–]\s?(?P<last>\w[\w.]*?))?|[^.]{0,40})\s*\.\s*doi\b",
    re.IGNORECASE,
)
_MANUSCRIPT_FOOT_RE = re.compile(
    r"(?:.*\bauthor\s+manuscript\s+)?(?P<name>[^;]{2,150}?)\.?"
    r"\s+author\s+manuscript\s?;\s+available\s+in\s+PMC\b",
    re.IGNORECASE,
)
# PubMed Central tells journals of one name apart by their place or first year: "Health Aff (Millwood)".
_JOURNAL_PLACE_RE = re.compile(r"\s*\([^()]*\)\s*$")
_YEAR_IN_NAME_RE = re.compile(r"(?<=[^\W\d_])\s(?:19|20)\d\d$")
_PREPRINT_SERVER_RE = re.compile(
    r"(?:ar|bio|med|chem|psyar)xiv|res(?:earch)?\ssq(?:uare)?", re.IGNORECASE
)


@dataclass(frozen=True)
class PrintedLocator:
    """The volume, issue and pages a line prints; an article number is a first page alone.

    The volume is empty where a line only names the journal.
    """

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
    # PubMed Central printed the line; it starts with the journal's name.
    manuscript: bool = False


def _pages(first: str | None, last: str | None) -> tuple[str | None, str | None]:
    if not first or not last:
        return first, None
    if first == "1":
        # The pages of the PDF, not the place in the volume.
        return None, None
    pair = read_prefixed_locator(first, last)
    if pair is not None:
        return pair.first, pair.last
    if first.isdigit() and last.isdigit():
        if len(last) < len(first):
            # "316-23" is printed for 316-323.
            whole = first[: -len(last)] + last
            return (first, whole) if int(whole) > int(first) else (first, None)
        if int(last) < int(first):
            return first, None
    return first, last


def _locator(match: re.Match[str]) -> PrintedLocator | None:
    groups = match.groupdict()

    def one_of(*names: str) -> str | None:
        return next((groups[name] for name in names if groups.get(name)), None)

    volume, year = groups["volume"], one_of("year", "year_b")
    if int(volume) == 0:
        return None
    if len(volume) == 4 and volume[:2] in ("19", "20") and volume != year:
        # A year, unless the journal numbers its volumes by the year ("2026; 2026:4378460").
        return None
    first, last = _pages(one_of("first", "first_b", "first_of"), one_of("last", "last_b"))
    if first and first.isdigit() and int(first) == 0:
        # "Sensors 2023, 1, 0" stands in the publisher's template.
        return None
    if (
        first
        and last is None
        and first.isdigit()
        and len(first) <= 4
        and (
            re.match(r"(?:\d{4}.{0,3})?vol", match[0], re.IGNORECASE)
            # "Cognitive Science 50 (2026) 3 of 35"; "JHEP 03 (2026) 045" is an article number.
            or re.search(r"\)\s?(?!0)\d{1,4}$", match[0])
            # "45, 3, 2026", "48, 3 (2026)": the issue.
            or re.search(r",\s?\d{1,2}(?:,\s?(?:19|20)\d\d|\s?\((?:19|20)\d\d\))$", match[0])
        )
        and not re.search(r"article\s|\bpp?\.", match[0], re.IGNORECASE)
    ):
        # The page it is printed on ("Nature | Vol 649 | 4 January 2026 | 47"), or the issue.
        first = None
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
            opens_with_volume = match.start("volume") == start
            if opens_with_volume and _ISSUE_BEFORE_RE.search(text[:start]):
                continue
            if text[start] == "(" and _VOLUME_BEFORE_RE.search(text[:start]):
                continue
            taken.append((start, end))
            locator = _locator(match)
            if locator is not None:
                yield start, locator


def read_locators(text: str) -> list[PrintedLocator]:
    """The volume, issue and pages printed in *text*, in the order they stand there."""
    found = sorted(_matches(collapse_ws(text)), key=lambda item: item[0])
    return [locator for _, locator in found]


def _manuscript_locator(match: re.Match[str]) -> PrintedLocator:
    if not match["volume"].strip("0"):
        # "2026 ; 0(0): 1-10" is in no volume yet.
        return PrintedLocator("")
    first, last = match["first"], match["last"]
    if first == last and not re.fullmatch(r"\d{1,4}", first or ""):
        # An article number is printed as a range too, "8(12): 101070-101070".
        last = None
    return PrintedLocator(match["volume"], match["issue"], first, last, int(match["year"]))


def read_page_heads(lines: Iterable[str]) -> tuple[PageHead, ...]:
    """The running heads and feet among *lines* that print a volume, or a manuscript's journal."""
    heads = []
    for raw in lines:
        line = collapse_ws((raw or "")[:_MAX_LINE_CHARS])
        manuscript = _MANUSCRIPT_RE.match(line)
        if found := manuscript or _MANUSCRIPT_FOOT_RE.match(line):
            name = _JOURNAL_PLACE_RE.sub("", found["name"])
            locator = _manuscript_locator(manuscript) if manuscript else PrintedLocator("")
            if locator.volume or not _PREPRINT_SERVER_RE.fullmatch(name):
                heads.append(PageHead(line, name, locator, manuscript=True))
            continue
        if not line or _OTHER_WORK_RE.search(line) or _TEMPLATE_RE.search(line):
            continue
        for start, locator in _matches(line):
            name = " ".join(line[:start].split()[-_MAX_NAME_WORDS:])
            heads.append(PageHead(line, name, locator))
    return tuple(heads)


def manuscript_lines(contents) -> list[str]:
    """The line on the first page that says where an author manuscript was published."""
    rows = [row for row in contents.sentences if row.text and row.page_number]
    first_page = min((row.page_number for row in rows), default=None)
    lines = []
    for n, row in enumerate(rows):
        if row.page_number == first_page and _MANUSCRIPT_LABEL_RE.match(row.text):
            place = (row.section_id, row.paragraph_id)
            rest = [r.text for r in rows[n + 1 :] if (r.section_id, r.paragraph_id) == place]
            lines.append(" ".join([row.text, *rest]))
    return lines


def _names_journal(name: str, journal: str | None) -> bool:
    from bibr.enrich.check import journal_coherent

    if not re.search(r"[A-Za-z]{2}", name) or not re.search(r"[A-Za-z]{2}", journal or ""):
        return False
    return journal_coherent(name, journal)


def _prints_doi(line: str, doi: str) -> bool:
    """Whether the line prints this DOI, not a longer one; it can be broken anywhere."""
    return re.search(r"\s*".join(map(re.escape, doi)) + r"(?!\w)", line, re.IGNORECASE) is not None


def _prints_another_doi(line: str, doi: str) -> bool:
    """Whether the first DOI of the line is another one; the line can break off inside it."""
    found = re.search(r"\b10\.\d{4,9}/\S+", line)
    printed = (normalize_doi(found.group()) or "").casefold() if found else ""
    return bool(printed) and not doi.startswith(printed) and not printed.startswith(doi)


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
        if head.locator.volume
        and (
            year is None
            or head.locator.year is None
            or abs(head.locator.year - year) <= _YEAR_TOLERANCE
        )
    ]
    own_doi = (normalize_doi(doi) or "").casefold()
    printed: dict[PrintedLocator, int] = {}
    for head in heads:
        printed[head.locator] = printed.get(head.locator, 0) + 1
    ranked: list[tuple[int, PrintedLocator]] = []
    for head in heads:
        if own_doi and _prints_doi(head.line, own_doi):
            ranked.append((_BY_DOI, head.locator))
        elif own_doi and _prints_another_doi(head.line, own_doi):
            continue
        elif _names_journal(head.name, journal):
            ranked.append((_BY_JOURNAL, head.locator))
        elif head.locator.year is not None and (
            # "VOLUME 4, 2016" alone, without any journal, is the text of a template.
            (printed[head.locator] > 1 and (head.name or journal))
            or (not journal and year is not None and head.name)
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

    if _HOLDER_RE.search(name) or _SOCIETY_RE.search(name):
        return None
    name = re.sub(r"[\s,]*\bvol(?:ume|\.)?\s*$", "", name, flags=re.IGNORECASE)
    name = _ISSUE_MONTHS_RE.sub("", name)
    name = _PUBLISHER_RE.split(_NOT_A_NAME_RE.split(name)[-1])[-1]
    authors, slash, behind = name.rpartition("/")
    if slash and re.search(r"\b[A-Z]\.", authors):
        # "A. Baddeley, B.A. Wilson/Neuropsychologia", not "IEEE/ACM Transactions on Networking".
        name = behind
    if re.match(r"\W*REVIEW JOURNAL\b", name):
        # The kind of article before "Journal of ...", or a journal called "Review Journal of ...".
        return None
    name = _KIND_RE.sub("", name)
    name = re.sub(r"^\W+|[^\w.]+$", "", name)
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


def _head_journal(head: PageHead, families: Iterable[str | None]) -> str | None:
    """The journal's name that a running head prints; a manuscript's can end with a year."""
    year = _YEAR_IN_NAME_RE.search(head.name) if head.manuscript else None
    if year is None:
        return _printed_journal(head.name, families)
    name = _printed_journal(head.name[: year.start()], families)
    return None if name is None else name + year.group()


def _fill_journal(metadata, heads: Iterable[PageHead], locator: PrintedLocator) -> bool:
    from bibr.extract.field_decisions import FieldCandidate, fill_empty

    families = [author.family for author in metadata.authors]
    names = {
        name
        for head in heads
        if head.locator.volume == locator.volume
        and (name := _head_journal(head, families)) is not None
    }
    if len(names) != 1:
        return False
    candidate = FieldCandidate("journal", "self_citation", names.pop())
    return fill_empty(metadata, candidate, "self_citation_fill", "the paper's running heads")


def _fill_year(metadata, heads: Iterable[PageHead], locator: PrintedLocator) -> bool:
    from bibr.extract.field_decisions import FieldCandidate, fill_empty

    years = {head.locator.year for head in heads if head.locator.volume == locator.volume} - {None}
    if len(years) != 1:
        return False
    candidate = FieldCandidate("published", "self_citation", str(years.pop()))
    return fill_empty(metadata, candidate, "self_citation_fill", "the paper's running heads")


def apply_page_heads(paper) -> list[str]:
    """Fill the paper's empty volume, issue and pages from its running heads; return their names.

    Runs in the identity stage, once the paper's DOI is known and after its
    labelled citation line. The four go together: when the heads and the record
    disagree on one they both carry, none is taken. The journal is filled from
    the name printed before them when the record has none, and the year when it
    has no date.
    """
    from bibr.extract.self_citation import _abstained, _plain, _same_locator, _year_of

    contents, metadata = paper.contents, paper.metadata
    heads = getattr(contents, "page_heads", ()) if contents is not None else ()
    if not heads or metadata is None or _abstained(paper):
        return []
    locator = choose_page_head(
        heads, doi=metadata.doi, journal=metadata.journal, year=_year_of(metadata.published)
    )
    unnamed = not (metadata.journal or "").strip()
    if locator is None:
        # An author manuscript that is in no volume yet names its journal.
        named = unnamed and _fill_journal(metadata, heads, PrintedLocator(""))
        return ["journal"] if named else []
    named = unnamed and _fill_journal(metadata, heads, locator)
    dated = not (metadata.published or "").strip() and _fill_year(metadata, heads, locator)
    if (
        _plain(metadata.journal) in {"medicine", "medicine baltimore"}
        and (locator.first_page or "").isdigit()
        and locator.last_page is None
    ):
        # "Medicine (2026) 105:49": this journal prints the issue there on every page.
        locator = replace(locator, issue=locator.issue or locator.first_page, first_page=None)
    if metadata.issue and locator.first_page and _same_locator(metadata.issue, locator.first_page):
        # "Medicine (2026) 105:49" prints the issue where others print the page.
        locator = replace(locator, first_page=None, last_page=None)
    filled = [
        *(["journal"] if named else []),
        *(["published"] if dated else []),
        *fill_locator(metadata, locator),
    ]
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
    "manuscript_lines",
    "read_locators",
    "read_page_heads",
]
