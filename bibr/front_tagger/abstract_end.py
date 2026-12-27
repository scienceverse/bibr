"""Reads an abstract on to where the page ends it: past a box, a column or a page break.

The tagger marks the words of an abstract, and the assembly takes the run it marked
first. A box set beside the text, the notes at the foot of the page or a sidebar can
part that run from the rest, and the rest may carry no tag at all.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from bibr.front_tagger.assemble import (
    _ABSTRACT_WORDS,
    _CLOSERS,
    _COMPANION_HEADING_RE,
    _FURNITURE_LABELS,
    _SECTION_HEADING_RE,
    _SENTENCE_MARKS,
    _field,
    _opens_companion,
    _region_runs,
)
from bibr.front_tagger.contract import FrontRegion, TaggerInput

_HEADING_LABELS = frozenset({"doc_title", "paragraph_title"})
_TEXT_LABELS = frozenset({"text", "abstract"})
# "(continued)" at the foot of the page, "Abstract (continued)" above the rest.
_CONTINUED_RE = re.compile(
    rf"\W*(?:(?:{_ABSTRACT_WORDS})\W+)?(?:continued|cont[’']?d)\W*", re.IGNORECASE
)
# Parts that an abstract with labelled parts can end with. The tagger often leaves them out.
_LAST_PART_RE = re.compile(
    r"\W*(?:trial\s+registration(?:\s+number)?|registration|(?:clinical|practice|policy)\s+"
    r"implications?|conclusions?(?:\s+and\s+relevance)?|interpretation)\b\s*"
    r"(?:[:.–—]|(?-i:(?=[A-Z\d])))",
    re.IGNORECASE,
)
# The headings of such parts, and the first heading that is none of them.
_PART_HEADING_RE = re.compile(
    r"\W*(?:(?:principal\s+|main\s+)?(?:results|findings)|discussion|conclusions?(?:\W+significance)?|"
    r"significance|trial\s+registration)\W*",
    re.IGNORECASE,
)
_NEXT_HEADING_RE = re.compile(
    r"\W*(?:(?:1|i)[.)]?\s+)?(?:introduction|author\s+summary|key\s?words?)\W*",
    re.IGNORECASE,
)
# A large first letter, in the print of the box: "S<sup>ince</sup> March".
_DROP_CAP_RE = re.compile(r"\s*(?:<[bi]>)*[A-ZÀ-Þ]<sup>[^\W\d_]")
# A line with fewer words is a note or a caption, not a part of a text.
_MIN_PROSE_WORDS = 8
_MIN_TAGGED = 0.8
# How many boxes behind the abstract are looked at, and how many are added to it. Two pages
# have fewer, and no abstract needed more than four: the limits keep a page that is made of
# thousands of boxes from taking minutes.
_MAX_BOXES_AHEAD = 200
_MAX_BOXES_ADDED = 12
# A box left of the abstract's column on another page is a sidebar when it is this much narrower.
_SIDEBAR_WIDTH = 0.7
# How far down a full page is printed, in the 0..1 page frame.
_PAGE_END = 0.89


def before_drop_cap(inp: TaggerInput, words: list[int]) -> list[int]:
    """``words`` up to the box that opens with a drop cap: there the paper's text begins.

    An abstract can open with one itself, under its heading or a line.
    """
    before = 0
    for run in _region_runs(inp, words):
        styled = inp.regions[inp.words[run[0]].region].styled or ""
        if before >= _MIN_PROSE_WORDS and _DROP_CAP_RE.match(styled):
            return words[:before]
        before += len(run)
    return words


def read_on(inp: TaggerInput, tags: Sequence[str], words: list[int]) -> list[int]:
    """``words`` with the rest of the abstract that stands behind them."""
    boxes: dict[int, list[int]] = {}
    for i, word in enumerate(inp.words):
        boxes.setdefault(word.region, []).append(i)
    picked = [
        i for i in words if not _CONTINUED_RE.fullmatch(inp.regions[inp.words[i].region].text)
    ]
    if not picked:
        return words
    for _ in range(_MAX_BOXES_ADDED):
        rest = _rest(inp, tags, boxes, picked)
        if not rest:
            break
        picked += rest
    return picked


def _rest(
    inp: TaggerInput,
    tags: Sequence[str],
    boxes: dict[int, list[int]],
    picked: list[int],
) -> list[int]:
    """The words of the next box of the abstract, none when it has come to its end."""
    regions = inp.regions
    last = inp.words[picked[-1]].region
    if picked[-1] != boxes[last][-1]:
        return []
    column = regions[last]
    breaks_off = not _closes_sentence(inp, picked)
    later = [
        k
        for k in range(last + 1, min(len(regions), last + 1 + _MAX_BOXES_AHEAD))
        if k in boxes and regions[k].label not in _FURNITURE_LABELS
    ]
    if breaks_off:
        for before, k in zip([last, *later], later, strict=False):
            if _tagged(tags, boxes[k]) and _goes_on(inp, boxes, last, before, k):
                return boxes[k]
    boxed = False
    before = last
    for k in later:
        region, text = regions[k], regions[k].text.strip()
        if _is_sidebar(region, column):
            continue
        if region.label in _HEADING_LABELS:
            if _COMPANION_HEADING_RE.match(text):
                break
            if _opens_companion(text, True):
                boxed = True
            elif not boxed or _SECTION_HEADING_RE.match(text):
                break
        elif _is_free(tags, boxes[k]):
            if _LAST_PART_RE.match(text) or (breaks_off and _goes_on(inp, boxes, last, before, k)):
                return boxes[k]
            if not boxed and not _is_line(boxes[k]):
                break
        before = k
    return _up_to_next_heading(inp, tags, boxes, last, later)


def _up_to_next_heading(
    inp: TaggerInput,
    tags: Sequence[str],
    boxes: dict[int, list[int]],
    last: int,
    later: list[int],
) -> list[int]:
    """What the next page prints in the abstract's column above the first heading of the paper.

    "Introduction", or the heading of the authors' own summary, has not come yet: the
    text above it still belongs to the abstract. That text can have headings of its own
    when the abstract has them.
    """
    regions = inp.regions
    column = regions[last]
    if column.y1 < _PAGE_END:
        return []
    rest: list[int] = []
    for k in later:
        region, text = regions[k], regions[k].text.strip()
        if _is_sidebar(region, column):
            continue
        if region.label in _HEADING_LABELS:
            if _NEXT_HEADING_RE.fullmatch(text):
                return rest
            if not _PART_HEADING_RE.fullmatch(text):
                break
        elif region.label not in _TEXT_LABELS or not _is_free(tags, boxes[k]):
            break
        rest += boxes[k]
    return []


def _is_sidebar(region: FrontRegion, column: FrontRegion) -> bool:
    """Whether a box stands left of the abstract's column. On the next page, a box as wide
    as that column is the left column of the page."""
    return region.x1 <= column.x0 and (
        region.page == column.page
        or region.x1 - region.x0 < _SIDEBAR_WIDTH * (column.x1 - column.x0)
    )


def _is_line(box: list[int]) -> bool:
    return len(box) < _MIN_PROSE_WORDS


def _closes_sentence(inp: TaggerInput, words: Sequence[int]) -> bool:
    end = next((i for i in reversed(words) if inp.words[i].text not in _CLOSERS), words[-1])
    return inp.words[end].text in _SENTENCE_MARKS


def _is_free(tags: Sequence[str], box: list[int]) -> bool:
    """Whether the tagger read nothing but abstract in the box."""
    return all(_field(tags[i]) in (None, "ABSTRACT") for i in box)


def _tagged(tags: Sequence[str], box: list[int]) -> bool:
    return sum(_field(tags[i]) == "ABSTRACT" for i in box) >= _MIN_TAGGED * len(box)


def _goes_on(inp: TaggerInput, boxes: dict[int, list[int]], last: int, before: int, k: int) -> bool:
    """Whether box ``k`` opens in the middle of a sentence of the abstract, whose text ends in
    box ``last``, and not of the text in front of it in box ``before``."""
    return (
        inp.regions[k].label in _TEXT_LABELS
        and inp.words[boxes[k][0]].text.islower()
        and (before == last or _is_line(boxes[before]) or _closes_sentence(inp, boxes[before]))
    )
