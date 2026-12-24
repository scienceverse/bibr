"""Statements on data, conflicts of interest, funding and ethics: which heading names one, and
whether a reader's text holds it.

The headings of the publisher's XML, of a bibr export and of GROBID's output are matched with the
same patterns.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from rapidfuzz import fuzz

from evaluation.jats_text import key, norm

# Headings of each kind of section, by the section_type of the export. "conf?l?icts?": some fonts
# lose the letters of a ligature, so that "Conflicts" reads "Conficts" or "Conicts".
_INTEREST = r"(?:conf?l?icts? of interests?|(?:competing|conflicting) (?:financial )?interests?)"
_HEADINGS = {
    "data_availability": r".*\b(?:data|code|materials?)\b.*\b(?:availab\w*|accessib\w*|sharing|deposition)\b.*"
    r"|(?:availability|accessibility) of (?:\w+ )?(?:data|code|materials?)\b.*",
    "coi": rf"(?:declarations? of )?(?:potential )?{_INTEREST}(?: statement| disclosure| declaration)?s?"
    r"|declarations? of interests?",
    "funding": r"(?:study |project )?funding(?: informations?| statement| sources?)?"
    r"|financial support(?: and sponsorship)?|sources? of (?:funding|support)",
    "ethics": r".*\bethic(?:s|al)?\b.*|.*\binstitutional review board\b.*|.*\bconsents? to participate\b.*"
    r"|(?:informed|participant|patient) consents?(?: statement)?|.*\banimal rights\b.*"
    r"|standard protocol approvals.*",
    "acknowledgment": r"acknowledge?ments?",
    "author_contributions": r"(?:credit )?(?:authors?'? |authorship )?contributions?(?: statement)?",
}
# The roles of the CRediT list. PLOS prints a statement in lines such as "Data curation: Ada Quill."
_CONTRIBUTOR_ROLE = re.compile(
    r"(?:conceptuali[sz]ation|data curation|formal analysis|funding acquisition|investigation"
    r"|methodology|project administration|resources|software|supervision|validation"
    r"|visuali[sz]ation|writing\b[^:]*)(?::|$)"
)
# "Disclosure" can also head a note on transparency: it counts only where no clearer heading stands.
_WEAK_HEADINGS = {"coi": r"(?:financial )?disclosures?(?: statement)?s?"}


def _heading_text(heading: str | None) -> str:
    s = norm(heading).strip(" .:").lower().replace("’", "'")
    return re.sub(r"^[\d.]+\s*\|?\s*|^\|\s*", "", s)


def names_statement(kind: str, heading: str | None, *, weak: bool = False) -> bool:
    """Whether this heading names a statement of this kind (a section_type of the export)."""
    s, pattern = _heading_text(heading), (_WEAK_HEADINGS if weak else _HEADINGS).get(kind)
    return pattern is not None and 0 < len(s) < 90 and bool(re.fullmatch(pattern, s))


def names_contributor_role(heading: str | None) -> bool:
    """Whether this is a line of a contributions statement: a role and the names after it."""
    return bool(_CONTRIBUTOR_ROLE.match(_heading_text(heading)))


def under_heading(kind: str, headings: Sequence[str | None]) -> list[int]:
    """The places in *headings* of those that name a statement of this kind."""
    clear = [i for i, h in enumerate(headings) if names_statement(kind, h)]
    return clear or [i for i, h in enumerate(headings) if names_statement(kind, h, weak=True)]


def after_heading(statements: Sequence[tuple[str, str]], given: str) -> list[str]:
    """The parts of a reader's text that stand right after the printed heading of a statement. A reader
    that takes a heading for text still gives both in this order, often inside a longer paragraph.

    *statements* has the printed heading and text of each. The heading may have spaces between its
    letters ("F U N D I N G"). What follows has to begin as the statement does, because "funding" is
    also a word inside such a text."""
    out: list[str] = []
    given = norm(given)
    for heading, content in statements:
        begin = key(content)[:20]
        letters = r"[\W_]*".join(map(re.escape, key(heading)))
        for m in re.finditer(letters, given, re.IGNORECASE) if letters else ():
            following = given[m.end() : m.end() + 2 * len(content)]
            if fuzz.ratio(key(following)[: len(begin)], begin) >= 80:
                out.append(following)
    return out


# ---------------------------------------------------------------------------
# Is the statement there?
# ---------------------------------------------------------------------------


def _letters(s: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", norm(s).lower()))


def letter_runs(*texts: str) -> set[str]:
    """Runs of five letters. Runs of words would miss a statement in a font that loses letters
    ("conict"), and "None declared" is too short for them."""
    return {t[i : i + 5] for t in map(_letters, texts) for i in range(len(t) - 4)}


def holds(printed: Sequence[str], given: Sequence[str]) -> bool:
    """Whether the printed statement stands in the given text: at least half of its runs of letters,
    or, if it is as short as "None declared." or "Not applicable.", its words in a row."""
    asked = letter_runs(*printed)
    if len(asked) >= 15:
        return len(asked & letter_runs(*given)) >= 0.5 * len(asked)
    words = f" {_letters(' '.join(given))} "
    return any(f" {short} " in words for p in printed if (short := _letters(p)))


def holds_little_else(printed: Sequence[str], given: Sequence[str]) -> bool:
    """Whether most of the given text is the statement: the other text, counted in runs of letters, is at
    most as long. Up to 150 always pass, so that the heading and a short sentence beside a statement
    such as "None declared." do not count."""
    asked, there = letter_runs(*printed), letter_runs(*given)
    return len(there - asked) <= max(len(asked), 150)
