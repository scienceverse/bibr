"""Rows that end with the box they are printed in.

The parser joins the text boxes of a page to one paragraph while none of them ends with a
full stop: "Jane Doe1 and John Roe2" + "1 West University, Perth" + "* jane@west.edu".
Nothing in the joined text shows the sentence model where one item ends, but the boxes do.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from itertools import pairwise
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bibr.paper_contents import Provenance
    from bibr.structure.assembler import DeferredText, DocumentAssembler

# A box can overlap the one above it by a few units (of 1000 for the page).
_OVERLAP = 12
# A capital, or a letter of a script that has none.
_CAPITAL = r"[^\W\d_a-zß-ÿ]"
_CAPITAL_RE = re.compile(_CAPITAL)
# The number of an address or an item: "1 West University", "2Centre", "3.1 Sample", "(4) Yes".
_NUMBER_RE = re.compile(rf"\(?\d{{1,3}}(?:\.\d{{1,3}}){{0,4}}[.)]?(?:\s*(?={_CAPITAL})|\r?\n)")
# The letter of an address: "a West University", "bUniversité".
_LETTER_RE = re.compile(rf"([a-z])\s*(?={_CAPITAL})")
# The mark of a note or a contact line: "* jane@west.edu", "†These authors contributed".
_NOTE_RE = re.compile(r"[*∗⁎†‡§¶‖#☯✉©]")
# The bullet of a list whose items open with a capital.
_BULLET_RE = re.compile(rf"[-–•∙●▪■►‣]\s*(?=[(“\"]?(?:\d|{_CAPITAL}))")
# What stands alone whatever is printed above it.
_OWN_LINE_RE = re.compile(
    r"(?:Received|Revised|Accepted|Published|Submitted|Key ?[Ww]ords?|Correspond(?:ence|ing)|E-?mail)\b"
    r"|(?:received|revised|accepted|published|submitted|keywords?|correspondence|e-?mail)\s?:"
)
# A link or an address does too, unless the line above asks for it: "The data are at".
_LINK_RE = re.compile(r"https?://|(?:www|orcid)\.\w|[\w.+-]+@\w")
# A contact line, which some journals print in the margin beside the addresses.
_CONTACT_RE = re.compile(
    rf"(?:{_NOTE_RE.pattern}\s*)?"
    r"(?:(?:For|Address)\s+correspondence|Correspond(?:ence|ing)|CORRESPOND(?:ENCE|ING))\b"
)
# A phrase that goes on: "Doe, Jane and", "a line of the", "Breitner,".
_GOES_ON_RE = re.compile(
    r"(?:[,;:(–&/-]|\b(?:a|an|and|as|at|by|for|from|in|into|is|of|on|or|than|that|the|to|via|vs?\.?"
    r"|was|were|with|de|des|di|du|et|la|le|und|van|von|y))\s*$",
    re.IGNORECASE,
)
# The country or state at the end of an address, "Stuttgart, DE", is no "de" that goes on.
_PLACE_CODE_RE = re.compile(r",\s*[A-Z]{2}\s*$")
_LONGEST_NAME = 80
_NAMES_WITH_MARKS_RE = re.compile(r"[^\W\d_]\s?\d{1,2}(?:\s?,\s?\d{1,2})*\s*[*∗†‡]?\s*,")
_ENDS_WITHOUT_MARK_RE = re.compile(r"[,&]\s*[^\W\d_][^\d,&]*$")
# "Jane Doe, John Q. Roe, Richard" + "Miles, ": two whole names, half of one, and the rest of it.
_NAME_PART = rf"{_CAPITAL}[^\W\d_]*(?:['’.-][^\W\d_]*)*"
_BREAKS_IN_A_NAME_RE = re.compile(
    rf"(?:,|^)(?:\s*{_NAME_PART}(?:\s+{_NAME_PART}){{1,3}},){{2}}\s*{_NAME_PART}\s*$"
)
_REST_OF_A_NAME_RE = re.compile(rf"{_NAME_PART}(?:\s+{_NAME_PART})?\s*(?:,|and\b|&)")


def _is_below(above: Provenance, below: Provenance) -> bool:
    """Whether the second box follows the first in the same column of the same page."""
    if above.page_no != below.page_no or not above.bbox or not below.bbox:
        return False
    left, _, right, bottom = above.bbox
    x0, top, x1, _ = below.bbox
    shared = min(right, x1) - max(left, x0)
    return top >= bottom - _OVERLAP and shared > 0.5 * min(right - left, x1 - x0)


def _counts_on(letter: str, before: str, after: str) -> bool:
    """Whether "a" is an address's letter and no article: the addresses count on from it."""
    if letter == "a":
        return re.search(rf"(?:^|\s)b\s*(?={_CAPITAL})", after) is not None
    return re.search(rf"(?:^|\s){chr(ord(letter) - 1)}\s*(?={_CAPITAL})", before) is not None


def _goes_on(text: str, begin: int, start: int) -> bool:
    """Whether the end of what is printed between *begin* and *start* calls for more."""
    begin = max(begin, start - _LONGEST_NAME)
    return _GOES_ON_RE.search(text, begin, start) is not None and not _PLACE_CODE_RE.search(
        text, begin, start
    )


def _opens_item(text: str, begin: int, start: int) -> bool:
    """Whether the box at *start* opens an item of its own; *begin* is where the one above does."""
    if _NOTE_RE.match(text, start) or _OWN_LINE_RE.match(text, start):
        return True
    if _NUMBER_RE.match(text, start):
        return True
    if letter := _LETTER_RE.match(text, start):
        return _counts_on(letter[1], text[:start], text[start:])
    if _goes_on(text, begin, start):
        return False
    if _BULLET_RE.match(text, start) or _LINK_RE.match(text, start):
        return True
    if not _CAPITAL_RE.match(text, start):
        return False
    # "Marco Schlosser 3,4, Tim" + "Whitfield 3": a line of names, broken inside a name.
    last = text[max(begin, start - _LONGEST_NAME) : start].rstrip()
    if _NAMES_WITH_MARKS_RE.search(last) and _ENDS_WITHOUT_MARK_RE.search(last):
        return False
    return not (_BREAKS_IN_A_NAME_RE.search(last) and _REST_OF_A_NAME_RE.match(text, start))


def _item_starts(entry: DeferredText) -> Iterator[int]:
    """Where a box inside a paragraph begins an item of its own."""
    text, boxes = entry.text, entry.provenance
    if len(boxes) != len(entry.box_starts) + 1:
        return
    for (above, below), (begin, start) in zip(
        pairwise(boxes), pairwise([0, *entry.box_starts]), strict=True
    ):
        # Without a space before it, the box goes on inside a word or a link.
        if not (0 < start < len(text) and text[start - 1].isspace()):
            continue
        if _CONTACT_RE.match(text, start) or (
            _is_below(above, below) and _opens_item(text, begin, start)
        ):
            yield start


# Some journals print these, not spaces, between two addresses.
_INVISIBLE = "\u200b\u200c\u200d\ufeff"
# The number or letter of an address in the middle of a box. After a comma without a space
# it belongs to a name ("Doe1,2 John Roe"). "4" can stand on a line of its own above
# "3rd Department".
_ADDRESS_MARK_RE = re.compile(
    rf"(?:(?<=[\s{_INVISIBLE}])|^)(\d{{1,2}}|[a-z])[.)]?(?:\s*(?={_CAPITAL})|\r?\n)"
)
# A line can begin with "1" for other reasons; so many are tried in one paragraph.
_MOST_LISTS = 20


def _address_starts(entry: DeferredText) -> list[int]:
    """Where the addresses of a list begin: "1 West University, Perth; 2East Institute, Oslo".

    The list opens a paragraph, a box or a line, and counts on from "1" or "a". Each of
    its items names an institution and a place.
    """
    from bibr.extract.affiliation_rules import _DEPT, _names_org

    text = entry.text
    marks = [(m[1], m.start(1)) for m in _ADDRESS_MARK_RE.finditer(text)]
    openings = {0, *entry.box_starts}
    first_marks = [
        i
        for i, (mark, start) in enumerate(marks)
        if mark in ("1", "a") and (start in openings or text[start - 1] == "\n")
    ]
    for i in first_marks[:_MOST_LISTS]:
        first, start = marks[i]
        starts = [start]
        for mark, position in marks[i + 1 :]:
            count = len(starts)
            if mark == (str(count + 1) if first == "1" else chr(ord("a") + count)):
                starts.append(position)
        items = [text[a:b] for a, b in pairwise([*starts, len(text)])]
        if len(items) > 1 and all(
            "," in item and (_names_org(item) or _DEPT.search(item)) for item in items
        ):
            return starts
    return []


# A person of a list, with an address below in some journals: "Jane Doe orcid.org/0000-0002-...".
_PERSON_RE = re.compile(
    rf"(?:\A|(?<=\n))(?!ORCID)(?:(?:{_CAPITAL}[\w'’.-]*:?|[a-z]{{1,3}})[^\S\n]+){{1,6}}"
    r"(?:https?://)?orcid\.org/\d"
)


def _person_starts(text: str) -> Iterator[int]:
    """Where a line with a person's name and ORCID iD begins."""
    for person in _PERSON_RE.finditer(text):
        start = person.start()
        if not _goes_on(text, 0, start):
            yield start


def _cut(text: str, segments: list[str], starts: list[int]) -> list[str]:
    """*segments* of *text*, cut at *starts* too."""
    cuts = {len(text), *starts}
    cursor = 0
    for segment in filter(None, map(str.strip, segments)):
        cursor = text.find(segment, cursor)
        if cursor < 0:  # not a piece of the text as it stands
            return segments
        cuts.add(cursor)
        cursor += len(segment)
    return [text[start:end].rstrip(_INVISIBLE) for start, end in pairwise(sorted(cuts))]


def end_rows_with_boxes(assembler: DocumentAssembler, segments: list[list[str]]) -> list[list[str]]:
    """The sentences of each paragraph, cut where an item of a title page or a list begins."""
    entries = (entry for entry in assembler if entry.needs_segmentation)
    result = segments.copy()
    for i, (entry, parts) in enumerate(zip(entries, segments, strict=False)):
        starts = [*_item_starts(entry), *_address_starts(entry), *_person_starts(entry.text)]
        if starts:
            result[i] = _cut(entry.text, parts, starts)
    return result
