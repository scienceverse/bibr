"""Lines of the text that the layout model took for running heads or feet.

PP-DocLayout labels a short line at the top or bottom of a page ``header`` or
``footer``. Now and then it is a line of the paper: a heading ("Discussion"), the
label of a figure, or the end of a paragraph or reference that began on the page before.
Nothing reads these boxes, so the line was lost. Without its heading, the text of a
section counted as part of the one before.

A running head stands above the text of its page, and other pages have it, too. So a box
between the first and last line of the text, with words that no other margin has, is part
of the text.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator, Sequence
from itertools import pairwise
from statistics import median
from typing import TYPE_CHECKING

from bibr.structure.float_labels import opening_label
from bibr.structure.footnote_buffer import printed_marker
from bibr.structure.printed_headings import (
    LetterType,
    label_of,
    letter_type,
    names_section,
    text_of,
    types_of_headings,
)
from bibr.structure.text_repair import bbox_to_tuple

if TYPE_CHECKING:
    from bibr.ocr.types import OcrRegionResult

    Page = Sequence[OcrRegionResult]

_MARGINS = frozenset({"header", "footer"})
_HEADING = "paragraph_title"
_BODY = frozenset({"text", "abstract", "reference", "reference_content", _HEADING})
_PICTURES = frozenset({"chart", "image"})
# The text of two pages begins at the same height when it is this near, in thousandths of
# the page. The box of a line is not drawn more exactly.
_SAME_HEIGHT = 6
# A line of the text and the box next to it are no more than this many line heights apart,
# or no further than the other boxes of the page. The letters of the line are not smaller
# than those in the box by more than this factor.
_NEXT_LINE_MAX = 2.5
_SMALLER_MAX = 1.2
_LETTERS_RE = re.compile(r"[^\W\d_]+")
_LINK_RE = re.compile(r"https?:|www\.|\bdoi\b|\b10\.\d{4,9}/", re.IGNORECASE)
# The address that PLOS prints below a table or figure.
_FLOAT_LINK_RE = re.compile(r"\S+\.[gt]\d{3}")
# "3 | Results", "2.1 Participants"
_NUMBERED_RE = re.compile(r"\d{1,2}(?:(?:\.\d{1,2}){1,4}\.?(?:\s*\|)?|\.?\s*\|)\s*(?=[^\W\d_a-z])")
# "Table 2 (Continued)", which the parts of a table are joined by.
_GOES_ON_RE = re.compile(r"\(\s*cont", re.IGNORECASE)
_APPENDIX_RE = re.compile(r"(?:appendi(?:x|ces)|supplement(?:s|al|ary)?)\b", re.IGNORECASE)
# What goes on from the page before in a list of references: words, or the rest of a journal's
# name with its volume ("Processing, 29, 2986-2999"). "Cite this article as" doesn't.
_REFERENCE_PART_RE = re.compile(
    r"\W*[a-z\d]|[^\d.:]{2,60}, ?\d{1,4}(?: ?\([^()]{1,12}\))? ?(?:[,:] ?[\de]|\.?$)"
)


def _words(region: OcrRegionResult) -> str:
    """The text without the numbers, which change from page to page, or a whole link."""
    text = text_of(region)
    if not _LINK_RE.search(text):
        text = "".join(_LETTERS_RE.findall(text))
    return text.replace(" ", "").casefold()


def _usual(heights: list[float]) -> float:
    """The most common height, give or take."""
    return max(heights, key=lambda one: sum(abs(one - y) <= _SAME_HEIGHT for y in heights))


def _edges(pages: Sequence[Page], labels: frozenset[str] = _BODY) -> tuple[float, float]:
    """The heights at which the text of most pages begins and ends."""
    boxes = [
        [box for r in page if label_of(r) in labels and (box := bbox_to_tuple(r.bbox_2d))]
        for page in pages
    ]
    boxes = [page for page in boxes if page]
    if not boxes:
        return float("inf"), float("-inf")
    return (
        _usual([min(box[1] for box in page) for page in boxes]),
        _usual([max(box[3] for box in page) for page in boxes]),
    )


def limits_of_text(pages: Sequence[Page]) -> tuple[float, float]:
    """The heights between which the text of most pages stands.

    Headings don't count here, because a running head can be labelled as one.
    """
    top, bottom = _edges(pages, _BODY - {_HEADING})
    return top - _SAME_HEIGHT, bottom + _SAME_HEIGHT


def _is_heading(region: OcrRegionResult, types: frozenset[LetterType]) -> bool:
    """Is it a name of a section, a numbered one, or one in a type of the headings?"""
    text = text_of(region)
    if text[-1] in ".,;" or _LINK_RE.search(text):
        return False
    return bool(
        _NUMBERED_RE.match(text)
        or _APPENDIX_RE.match(text)
        or letter_type(region.print_style) in types
        or names_section(text)
    )


def _neighbour(region: OcrRegionResult, box: Sequence[float], regions: Page) -> tuple:
    """The nearest region in the column of *region*, on the side of the text, and its distance."""
    header = label_of(region) == "header"
    nearest = None
    distance = float("inf")
    for other in regions:
        bounds = bbox_to_tuple(other.bbox_2d)
        if other is region or not bounds or min(box[2], bounds[2]) <= max(box[0], bounds[0]):
            continue
        gap = bounds[1] - box[3] if header else box[1] - bounds[3]
        if -_SAME_HEIGHT <= gap < distance:
            nearest, distance = other, gap
    return nearest, distance


def _usual_gap(box: Sequence[float], regions: Page) -> float:
    """The distance between the boxes of text in the column of *box*, 0 with less than three.

    The references of a manuscript can stand further apart than the lines within them.
    """
    column = sorted(
        (bounds[1], bounds[3])
        for other in regions
        if label_of(other) in _BODY
        and (bounds := bbox_to_tuple(other.bbox_2d))
        and min(box[2], bounds[2]) > max(box[0], bounds[0])
    )
    gaps = [below[0] - above[1] for above, below in pairwise(column)]
    return median(gaps) if len(gaps) > 1 else 0.0


def _kind(
    region: OcrRegionResult,
    box: Sequence[float],
    regions: Page,
    types: frozenset[LetterType],
) -> str | None:
    """The label for a line between the lines of the text. None where it isn't one."""
    if _is_heading(region, types):
        return _HEADING
    other, distance = _neighbour(region, box, regions)
    label = label_of(other) if other is not None else ""
    text = text_of(region)
    if (
        label not in _BODY
        or distance
        > max(_NEXT_LINE_MAX * (box[3] - box[1]), _usual_gap(box, regions) + _SAME_HEIGHT)
        or _FLOAT_LINK_RE.fullmatch(text)
        or (label_of(region) == "footer" and printed_marker(text))
    ):
        return None
    if region.font_size and region.font_size * _SMALLER_MAX < (other.font_size or 0):
        return None
    if label.startswith("reference"):
        return "reference_content" if _REFERENCE_PART_RE.match(text) else None
    return "text"


def _is_covered(box: Sequence[float], regions: Page) -> bool:
    """Does the box of another text hold the line, too? Nothing reads the text in a picture."""
    return any(
        2
        * max(0, min(box[2], bounds[2]) - max(box[0], bounds[0]))
        * max(0, min(box[3], bounds[3]) - max(box[1], bounds[1]))
        >= (box[2] - box[0]) * (box[3] - box[1])
        for other in regions
        if label_of(other) not in _MARGINS | _PICTURES and (bounds := bbox_to_tuple(other.bbox_2d))
    )


def lines_in_margins(
    pages: Sequence[Page], first_page: int = 0
) -> Iterator[tuple[int, int, str | None]]:
    """Every header or footer of *pages* that is part of the text: page, region, right label.

    The label is None for a line that the box of another text holds, too. It is read there,
    and as a running head it would pass its DOI off as that of the paper.
    *first_page*, on which the paper begins, has a layout of its own, and what stands above
    and below its text is looked at elsewhere.
    """
    margins = [region for regions in pages for region in regions if label_of(region) in _MARGINS]
    words_of_margins, labels = Counter(map(_words, margins)), Counter(map(text_of, margins))
    types = types_of_headings(pages)
    top, bottom = _edges(pages)
    for page_idx, regions in enumerate(pages):
        for region_idx, region in enumerate(regions):
            box = bbox_to_tuple(region.bbox_2d)
            if page_idx <= first_page or not box or label_of(region) not in _MARGINS:
                continue
            text, words = text_of(region), _words(region)
            if len(words) < 2 or _GOES_ON_RE.search(text):
                continue
            kind = None
            if opening_label(text, "table") or opening_label(text, "figure"):
                # The head of every page can name the table that fills them.
                kind = "figure_title" if labels[text] == 1 else None
            elif words_of_margins[words] == 1 and (
                box[1] >= top - _SAME_HEIGHT
                if label_of(region) == "header"
                else box[3] <= bottom + _SAME_HEIGHT
            ):
                kind = _kind(region, box, regions, types)
            if kind is not None:
                yield page_idx, region_idx, None if _is_covered(box, regions) else kind
