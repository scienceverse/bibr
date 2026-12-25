"""High-precision structural boundaries for reference lists."""

import re
from typing import TYPE_CHECKING

from bibr.ocr.ref_patterns import (
    _REF_HEADER_RE,
    _YEAR,
    SOURCE_LOCATOR_RE,
    _looks_like_author_date_start,
)
from bibr.structure.keyword_lists import KEYWORD_LIST

if TYPE_CHECKING:
    from bibr.ocr.types import OcrRegionResult

# Exact publisher boilerplate, not a bare keyword match. A bibliography can
# legitimately contain titles beginning with "Publisher's note on ..."; the
# Springer neutrality clause is the evidence that a plain content row is back
# matter. The shorter whole-heading form remains available to RefLocator,
# which additionally requires two credible reference starts before cutting.
_PUBLISHER_NOTE_STRONG_PATTERN = (
    r"publisher[’']s note\s+springer nature remains neutral with regard to\b"
)
_PUBLISHER_NOTE_SHORT_HEADING_PATTERN = r"publisher[’']s note(?:\s*:\s*$|\s*$)"

# Require the statement as well as a label. A title like "Supplementary
# material: a methodological review" can genuinely be a bibliography entry.
_SUPPLEMENT_NOUN = r"supplement(?:al|ary)\s+(?:materials?|information|data)"
_SUPPLEMENT_STATEMENT = (
    rf"({_SUPPLEMENT_NOUN})\s*[:.\u2013\u2014-]\s*this\s+(?:article|paper)\s+"
    rf"(?:contains|includes)\s+{_SUPPLEMENT_NOUN}\b"
)
_SUPPORTING_INFO = r"(?:supporting\s+information\s+)?additional\s+supporting\s+information\s+can\s+be\s+found\s+online\b"
# Publisher notices printed directly after the last source. Require an
# ownership mark or an explicit licensing statement, never a mention of
# copyright or a Creative Commons URL inside a reference.
_RIGHTS = (
    r"(?:(?:copyright\s*)?©\s*(?:(?:19|20)\d{2}\b|the authors?\b)"
    r"|this is an open[ -]access article (?:distributed|published|under)\b"
    r"|esta obra está bajo una licencia creative commons\b)"
)
_AUTHOR_NOTE = (
    r"(?:corresponding authors?\s*:\s+\S"
    r"|biographies of the authors (?:are|can)\b"
    # An unlabelled biography needs a name, an explicit professional
    # description and an ORCID locator on the same row.
    r"|(?:[^\W\d_][\w'’-]*\s+){2,6}(?:is|was|es|é)\s+(?:an?\s+|un[a]?\s+)?"
    r"(?:professor|profesor[a]?|doctor[a]?|researcher|investigador[a]?)\b"
    r"(?=[\s\S]{1,1200}\borcid\.org/\d{4}-\d{4}-\d{4}-\d{3}[\dx]\b))"
)
_TAIL_RE = re.compile(
    rf"^\s*(?:{_SUPPLEMENT_STATEMENT}|({_SUPPORTING_INFO})|{_PUBLISHER_NOTE_STRONG_PATTERN}"
    rf"|(?P<rights>{_RIGHTS})|(?P<author>{_AUTHOR_NOTE})"
    rf"|(?P<keywords>{KEYWORD_LIST}))",
    re.IGNORECASE,
)
SUPPORTING_MATERIAL_RE = re.compile(
    rf"^\s*(?:{_SUPPORTING_INFO}|supporting\s+file(?:\s+\d+)?\s*:)", re.IGNORECASE
)

# Other explicit terminal headings consumed by RefLocator. These remain
# row-initial and whole-heading shaped so reference titles containing the same
# words do not become cuts.
TERMINAL_REFERENCE_BOUNDARY_RE = re.compile(
    rf"^\s*(?:"
    rf"{_PUBLISHER_NOTE_STRONG_PATTERN}"
    rf"|{_PUBLISHER_NOTE_SHORT_HEADING_PATTERN}"
    rf"|{_SUPPLEMENT_STATEMENT}|{_SUPPORTING_INFO}"
    rf"|{_RIGHTS}|{_AUTHOR_NOTE}"
    rf"|{KEYWORD_LIST}"
    r"|authors?\s+and\s+affiliations?\s*:?\s*$"
    r"|(?:about\s+the\s+)?authors?\s+(?:information|biograph(?:y|ies)|details)\s*:?\s*$"
    r"|affiliations?\s*:?\s*$"
    r"|(?:article|additional)\s+information\s*:?\s*$"
    r"|correspondence\s+and\s+requests\s*:?\s*$"
    r")",
    re.IGNORECASE,
)


def terminal_reference_header(text: str) -> str | None:
    """Identify article back matter printed directly after the references."""
    if not (match := _TAIL_RE.match(text)):
        return None
    if match["keywords"]:
        return "Keywords"
    if match["rights"]:
        return "Copyright"
    if match["author"]:
        return "Author information"
    if match[1]:
        return " ".join(match[1].split())
    return "Supporting Information" if match[2] else "Publisher's Note"


_NUMBERED_SOURCE = re.compile(r"^[\s.,]*(\d{1,3})[.)]\s+")
_SOURCE_BYLINE = re.compile(r"^[^\W\d_][\w'’-]+\s+[A-Z]{1,4},\s+[^\W\d_]")
_SOURCE_LINKS = re.compile(r"^[\s.,]*(?:PubMed Abstract|Publisher Full Text)\s*\|", re.I)
_ENTRY_NUMBER = re.compile(r"^\s*(?:\[\d{1,4}\]|\(?\d{1,3}[.)])\s*")


def bibliographic_entries(rows: list[str]) -> bool:
    """Is there a list of sources inside the reference layout rectangle?

    A second set of boxes for the same entries may be labelled ordinary
    paragraphs. Require both a date and a separate bibliographic cue on
    most rows before treating them as reference children.
    """
    supported = sum(
        1
        for row in rows
        if _YEAR.search(row)
        and (
            _looks_like_author_date_start(row)
            or _ENTRY_NUMBER.match(row)
            or SOURCE_LOCATOR_RE.search(row)
        )
    )
    return supported >= 3 and 3 * supported >= 2 * len(rows)


def reference_footnotes(regions: list["OcrRegionResult"], enclosed: set[int]) -> set[int]:
    """Recover a column of bibliography entries boxed as 'footnote'.

    A printed list heading must be followed by several sources on this
    page. Without a heading, require consecutive entry numbers and at
    least three boxes inside a reference envelope. This also covers a
    preceding column when the envelope covers only the second column.
    """
    labelled: set[int] = set()
    numbered: dict[int, int] = {}
    after_heading = False
    for i, region in enumerate(regions):
        label = region.native_label or region.label
        text = (region.content or "").strip()
        if label in {"paragraph_title", "doc_title"}:
            after_heading = bool(_REF_HEADER_RE.fullmatch(text))
        elif label in {"figure_title", "table", "image"}:
            after_heading = False
        elif label == "footnote" and text:
            if after_heading:
                labelled.add(i)
            if enclosed and (match := _NUMBERED_SOURCE.match(text)):
                numbered[i] = int(match[1])

    def sourced(i: int) -> bool:
        return bool(SOURCE_LOCATOR_RE.search(regions[i].content or ""))

    if (
        len(enclosed.intersection(numbered)) >= 3
        and list(numbered.values()) == list(range(1, len(numbered) + 1))
        and sum(map(sourced, numbered)) * 2 >= len(numbered)
    ):
        return set(numbered)
    if sum(map(sourced, labelled)) < 3:
        return set()
    return {
        i
        for i in labelled
        if sourced(i)
        or _SOURCE_BYLINE.match((regions[i].content or "").strip())
        or _SOURCE_LINKS.match(regions[i].content or "")
    }
