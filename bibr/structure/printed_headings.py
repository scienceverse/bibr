"""Headings that the layout model took for text, known by their print.

PP-DocLayout names a line by its look and its place. A heading at the foot of a page has no
text below it, and a short text can lie in one box with its heading ("Funding", and below it
"None"). These came out as text, and what follows them counted as part of the section before.

A paper sets its headings in types of their own. A line in the type of two or more of them is
a heading, too, unless it reads like something else: an entry of a list, a sentence, the
label of a figure. The first lines of a box are also one if they stand out from the text below
and are a usual name of a section.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from bibr.structure.caption_continuations import is_bare_label, is_title_at_float
from bibr.structure.float_labels import opening_label
from bibr.structure.page_labels import is_in_title, repeats_title
from bibr.structure.section_classifier import _classify_lookup_full
from bibr.structure.text_repair import bbox_to_tuple
from bibr.utils.inline_markup import BOLD, ITALIC, parse, render
from bibr.utils.text import normalize_text

if TYPE_CHECKING:
    from bibr.ocr.types import OcrRegionResult

    Page = Sequence[OcrRegionResult]

# The size in points, the weight and whether the letters are upright.
LetterType = tuple[float, int, bool]

_TITLE = "doc_title"
_HEADING = "paragraph_title"
_TEXT = "text"
_CAPTION = "figure_title"
_FLOATS = frozenset({"table", "chart", "image", _CAPTION})
# Running heads end above this height, in thousandths of the page.
_RUNNING_HEAD_END = 100
_REGULAR_WEIGHT = 4
_BOLD_WEIGHT = 6
# In the regular type of a text, headings are so many times more frequent than other lines.
_PLAIN_TYPE_RATIO = 5
_MAX_WORDS = 25
_OPENING_QUOTES = "“‘\"'«„"
_NUMBER_RE = re.compile(r"^\d{1,2}(?:\.\d{1,2})*[.:]?(?:\s*\|\s*|\s+)")
_SUBSECTION_NUMBER_RE = re.compile(r"\d{1,2}(?:\.\d{1,2})+[.:]?(?:\s*\||\s)")
_NO_HEADING_RE = re.compile(
    r"(?i:https?:|www\.|\bdoi\b|@)"
    # "Doe, J. (1999). A title", "Doe, J. (1999, May 4). A title", "Doe, Jane. 1999. A title"
    r"|\((?:19|20)\d\d(?:[a-z]|,[^()]*)?\)|\.\s(?:19|20)\d\d[a-z]?\."
    # "Jane Doe1,2 and John Roe3"
    r"|(?:(?<!\S)[A-Z]\S* [A-Z]\S*[a-z]\d(?!\w).*){2}"
    # "Keywords: a, b", "Word count: 4,200", "Insert Table 1 about here"
    r"|^(?i:key ?words?\b)|:\s*[\d.,]+$|\babout here\b"
    # The first words of a paragraph with its heading: "Assays. The content of"
    r"|[^\W\d_]{3}\)?\.\s+[^\W\d_a-z]|[。；]"
)
_SENTENCE_END = frozenset(".!?:;)]”’\"'")
# The first word of a second line. "a) First", "v FIRST" and "k-means" begin with none.
_WORD_RE = re.compile(r"[^\W\d_]{2,}\b")


def letter_type(print_style: Sequence | None) -> LetterType | None:
    """The type a heading or a single line is set in, its size to half a point."""
    if not print_style:
        return None
    size, weight, upright = print_style[:3]
    return round(2 * size) / 2, weight, upright


def _is_running_head(region: OcrRegionResult) -> bool:
    box = bbox_to_tuple(region.bbox_2d)
    return box is not None and box[3] <= _RUNNING_HEAD_END


def types_of_headings(pages: Iterable[Page]) -> frozenset[LetterType]:
    """The types of two different headings or more, but not the one of most single lines.

    Running heads that the layout model took for headings have a type of their own.
    """
    headings: defaultdict[LetterType, set[str]] = defaultdict(set)
    lines: Counter[LetterType] = Counter()
    for region in (region for regions in pages for region in regions):
        own, label = letter_type(region.print_style), label_of(region)
        if own is None:
            continue
        if label == _HEADING and not _is_running_head(region):
            headings[own].add(text_of(region))
        elif label == _TEXT:
            lines[own] += 1
    usual = {own for own, _count in lines.most_common(1)}
    return frozenset(own for own, texts in headings.items() if len(texts) >= 2) - usual


def label_of(region: OcrRegionResult) -> str:
    return region.native_label or region.label or ""


def text_of(region: OcrRegionResult) -> str:
    return " ".join((region.content or "").split())


def names_section(text: str) -> bool:
    """Is it a usual name of a section, such as "Funding"?"""
    _section, _score, trusted = _classify_lookup_full(normalize_text(text))
    return trusted


def _reads_as_heading(text: str, ends_with_stop: bool = False) -> bool:
    name = _NUMBER_RE.sub("", text, count=1)
    if not name or len(name.split()) > _MAX_WORDS or text[-1] in ",;:":
        return False
    if text[-1] == "." and not ends_with_stop:
        return False
    if name[0].islower() or not (name[0].isalpha() or name[0] in _OPENING_QUOTES):
        return False
    return not (_NO_HEADING_RE.search(text) or opening_label(name, "figure"))


def _stands_alone(regions: Page, region_idx: int, own: LetterType) -> bool:
    """Is the line no part of a list, of the paragraph around it or of a table or figure?"""
    above = regions[region_idx - 1] if region_idx else None
    below = regions[region_idx + 1] if region_idx + 1 < len(regions) else None
    if any(
        other is not None and label_of(other) == _TEXT and letter_type(other.print_style) == own
        for other in (above, below)
    ):
        return False
    if above is not None and (text := text_of(above)):
        goes_on = label_of(above) == _TEXT and text[-1] not in _SENTENCE_END
        if goes_on or is_bare_label(text):
            return False
    return below is None or not (
        label_of(below) in _FLOATS or (label_of(below) == _TEXT and text_of(below)[:1].islower())
    )


def _types_with_stop(pages: Sequence[Page], types: frozenset[LetterType]) -> frozenset[LetterType]:
    """The types in which two or more headings end with a full stop."""
    stops = Counter(
        letter_type(region.print_style)
        for regions in pages
        for region in regions
        if label_of(region) == _HEADING and text_of(region).endswith(".")
    )
    return frozenset(own for own in types if stops[own] >= 2)


def _whole_boxes(
    pages: Sequence[Page], types: frozenset[LetterType], with_stop: frozenset[LetterType]
) -> Iterator[tuple[int, int]]:
    """The text boxes that hold a heading and nothing else."""
    headings: Counter[LetterType] = Counter()
    others: Counter[LetterType] = Counter()
    found = []
    for page_idx, regions in enumerate(pages):
        for region_idx, region in enumerate(regions):
            label, own = label_of(region), letter_type(region.print_style)
            if own not in types or region.first_lines:
                continue
            if label == _HEADING:
                headings[own] += 1
            elif label == _TEXT and _reads_as_heading(text_of(region), own in with_stop):
                found.append((page_idx, region_idx, own))
            elif label == _TEXT:
                others[own] += 1
    for page_idx, region_idx, own in found:
        region = pages[page_idx][region_idx]
        _size, weight, upright = own
        ratio = _PLAIN_TYPE_RATIO if upright and weight <= _REGULAR_WEIGHT else 1
        if _SUBSECTION_NUMBER_RE.match(text_of(region)) or (
            headings[own] > ratio * others[own] and _stands_alone(pages[page_idx], region_idx, own)
        ):
            yield page_idx, region_idx


def _part(
    region: OcrRegionResult, types: frozenset[LetterType], with_stop: frozenset[LetterType]
) -> list[OcrRegionResult] | None:
    """The heading in the first lines of a text, and the text. None where they hold none."""
    box = bbox_to_tuple(region.bbox_2d)
    if not (region.first_lines and region.styled and box):
        return None
    size, weight, upright, centred, end = region.first_lines
    is_bold = weight >= _BOLD_WEIGHT
    face = (BOLD if is_bold else 0) | (0 if upright else ITALIC)
    text, styles = parse(region.styled)
    start = count = 0
    for line in text.split("\n"):
        stop = start + len(line)
        if any(
            styles[i] & (BOLD | ITALIC) != face for i in range(start, stop) if text[i].isalnum()
        ):
            break
        start = stop + 1
        count += 1
    lines = (region.content or "").split("\n")
    heading, rest = "\n".join(lines[:count]), "\n".join(lines[count:])
    name, own = " ".join(heading.split()), letter_type(region.first_lines)
    if (
        name.split() != text[:start].split()
        or not (own in types or names_section(name))
        or not _reads_as_heading(name, own in with_stop)
        or rest.lstrip()[:1].islower()
    ):
        return None
    x1, y1, x2, y2 = box
    return [
        replace(
            region,
            label=_HEADING,
            native_label=_HEADING,
            content=heading,
            styled=None,
            bbox_2d=[x1, y1, x2, end],
            bbox_pdf_pts=None,
            print_style=(size, weight, upright, centred),
            first_lines=None,
            font_bold=is_bold,
            font_weight=100 * weight,
            is_italic=not upright,
        ),
        replace(
            region,
            content=rest,
            styled=render(text[start:], styles[start:]),
            bbox_2d=[x1, end, x2, y2],
            bbox_pdf_pts=None,
            print_style=None,
            first_lines=None,
        ),
    ]


def _goes_on(heading: OcrRegionResult, below: OcrRegionResult, title: str) -> bool:
    """Is a box the next line of the heading in front of it?"""
    first, second = text_of(heading), text_of(below)
    own, word, both = letter_type(heading.print_style), _WORD_RE.match(second), f"{first} {second}"
    return (
        {label_of(heading), label_of(below)} <= {_HEADING, _TITLE}
        and own is not None
        and own == letter_type(below.print_style)
        and bool(
            (word and word[0].islower())
            or (repeats_title(both, title) and not repeats_title(first, title))
            or is_in_title(both, title)
        )
    )


def _joined(regions: Page, title: str) -> list[OcrRegionResult]:
    """The boxes of a page, with one for a heading that the layout model cut into two."""
    boxes: list[OcrRegionResult] = []
    for region in regions:
        if not boxes or not _goes_on(boxes[-1], region, title):
            boxes.append(region)
        elif not text_of(boxes[-1]).endswith(text_of(region)):  # else the line was read twice
            boxes[-1] = replace(boxes[-1], content=f"{boxes[-1].content}\n{region.content}")
    return boxes


def _without_titles(regions: Page) -> list[OcrRegionResult]:
    """The boxes of a page. The title of a table or figure is none of its headings."""
    return [
        replace(region, label=_CAPTION, native_label=_CAPTION)
        if label_of(region) == _HEADING
        and not names_section(text_of(region))
        and not _SUBSECTION_NUMBER_RE.match(text_of(region))
        and is_title_at_float(region, regions)
        else region
        for region in regions
    ]


def with_printed_headings(
    pages: Sequence[Page], first_page: int = 0
) -> list[list[OcrRegionResult]]:
    """The pages, with a box of its own for each heading that lies in a box of text.

    *first_page* is the page on which the paper begins.
    """
    types = types_of_headings(pages)
    with_stop = _types_with_stop(pages, types)
    whole = set(_whole_boxes(pages, types, with_stop))
    # The first page has other lines like these: the authors, "Word count", "Correspondence".
    result = [list(regions) for regions in pages[: first_page + 1]]
    title = " ".join(
        text_of(region) for page in result for region in page if label_of(region) == _TITLE
    )
    for page_idx, regions in enumerate(pages[first_page + 1 :], start=first_page + 1):
        changed: list[OcrRegionResult] = []
        for region_idx, region in enumerate(regions):
            if (page_idx, region_idx) in whole:
                changed.append(replace(region, label=_HEADING, native_label=_HEADING))
            elif (
                label_of(region) == _TEXT
                and (parts := _part(region, types, with_stop)) is not None
                and not any(text_of(other) == text_of(parts[0]) for other in regions)
            ):
                changed += parts
            else:
                changed.append(region)
        result.append(
            [
                replace(region, index=i)
                for i, region in enumerate(_without_titles(_joined(changed, title)))
            ]
        )
    return result
