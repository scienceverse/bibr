"""Take up printed lines that no layout box holds.

The boxes of the layout model can leave a line out: the first or last line of a
paragraph whose box is a little too small, or a heading alone between two
paragraphs. No region reads such a line, so it would be lost. In manuscripts
with wide line spacing this happens above all to the DOI at the end of a
reference. :func:`take_up_lines` gives the line to the text it goes on, or a
box of its own where it is a heading, before any region is read.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Sequence
from functools import cached_property
from itertools import islice, pairwise, takewhile
from statistics import median
from typing import TYPE_CHECKING, Any

from bibr.structure.float_labels import opening_label

if TYPE_CHECKING:
    from bibr.ocr.native_text import PageTextCache

Box = tuple[float, float, float, float]
_ReadType = Callable[[Box], tuple[float, int, bool] | None]

_RUNNING_LABELS = frozenset({"text", "abstract", "reference_content"})
_TITLE_LABELS = frozenset({"paragraph_title", "doc_title"})
_NOTE_LABELS = frozenset({"footnote", "vision_footnote", "figure_title"})
_TEXT_LABELS = _RUNNING_LABELS | _TITLE_LABELS | _NOTE_LABELS
# Running heads and page numbers stand in these margins, as a share of the page's height.
_MARGIN = 0.07
# A line goes on with a text at most this many of the text's line distances away, and a
# heading stands this close to one.
_MAX_DISTANCE = 1.5
_MAX_TITLE_DISTANCE = 4.0
# A line stands closer to one of two texts from this difference on, in line distances.
_CLOSER = 0.15
# The usual line distance, an indent and a gap between two columns, in font sizes.
_USUAL_DISTANCE = 1.3
_MIN_INDENT = 0.5
_MAX_GAP = 4.0
# Lines of one print differ in size by no more than this share.
_MAX_SIZE_GAP = 0.05
_BOLD = 6  # font_weight in bibr.ocr.char_styles: 4 is regular, 7 bold
_MIN_SIGNS = 4
# The next line of a caption stands this many font sizes further down at most.
_CAPTION_STEP = 2.5
# A page with more lost lines than this is left alone, for it would take long.
_MAX_LOST_LINES = 1000
# A line that ends this share of its column before the margin is not full, and a heading in
# the size and weight of the text takes no more than this share.
_SHORT_LINE = 0.1
_MAX_TITLE_WIDTH = 0.67

_SENTENCE_ENDS = frozenset(".!?。！？")
_LINE_NUMBER_RE = re.compile(r"\d{4}")  # shorter ones have too few signs
_LINK_RE = re.compile(r"https?:|www\.|doi\b|10\.\d{4}", re.IGNORECASE)
_ENDS_WITH_LINK_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|10\.\d{4,9}/\S+)(?<![),;\"'”’])$",
    re.IGNORECASE,
)
_SHORT_LINK_TAIL_RE = re.compile(r"^[A-Za-z0-9._/()-]{1,3}$")
_TITLE_START_RE = re.compile(r"(?:\d+\.?\s+)?[^\W\d_a-z]")
_NUMBERED_TITLE_RE = re.compile(r"\d+(?:\.\d+)+\.?\s+[^\W\d_a-z]")


class _Line:
    """A printed line, in PDF points from the top left corner of the page."""

    def __init__(self, page: _Page, glyphs: list[tuple[str, Box]]) -> None:
        printed = [box for char, box in glyphs if not char.isspace()]
        self.page, self.glyphs = page, glyphs
        self.text = "".join(char for char, _box in glyphs).strip()
        self.left, self.right = min(box[0] for box in printed), max(box[2] for box in printed)
        self.top = page.top - max(box[3] for box in printed)
        self.bottom = page.top - min(box[1] for box in printed)
        self.base = page.top - median(box[1] for box in printed)
        self.boxes = printed

    @cached_property
    def type(self) -> tuple[float, int, bool]:
        """Size, weight and whether the line is upright, as most of its letters are."""
        found = self.page.read_type(
            (self.left, self.page.top - self.bottom, self.right, self.page.top - self.top)
        )
        return found or (self.bottom - self.top, 4, True)

    @property
    def size(self) -> float:
        return self.type[0]

    @property
    def is_bold(self) -> bool:
        return self.type[1] >= _BOLD

    @property
    def is_finished(self) -> bool:
        return self.text.rstrip(")]\"'”’")[-1:] in _SENTENCE_ENDS

    @property
    def has_word(self) -> bool:
        return sum(char.isalpha() for char in self.text) >= _MIN_SIGNS

    @property
    def gap(self) -> float:
        """The widest gap between two signs."""
        return max((b[0] - a[2] for a, b in pairwise(sorted(self.boxes))), default=0.0)

    def indent(self, other: _Line) -> int:
        """1 where the line begins to the right of *other*, -1 to the left, 0 at the same place."""
        gap = self.left - other.left
        return 0 if abs(gap) <= _MIN_INDENT * self.size else 1 if gap > 0 else -1

    def is_followed_by(self, other: _Line) -> bool:
        """Does *other* go on where this line ends, as behind a raised number?

        Not if one is far higher: a word that is divided between two columns makes one line
        as high as both.
        """
        height = max(self.bottom - self.top, other.bottom - other.top)
        shared = min(self.bottom, other.bottom) - max(self.top, other.top)
        return shared > height / 2 and abs(other.left - self.right) <= height

    def is_beside(self, other: _Line) -> bool:
        """Is *other* longer and at the same height?"""
        shared = min(self.bottom, other.bottom) - max(self.top, other.top)
        return (
            other.right - other.left > self.right - self.left
            and shared > (self.bottom - self.top) / 2
        )


class _Text:
    """A text region and the printed lines in its box, from top to bottom."""

    def __init__(self, region: dict[str, Any], box: Box, lines: list[_Line]) -> None:
        self.region = region
        self.label = region.get("label")
        self.box = box
        self.left, self.right = min(line.left for line in lines), max(line.right for line in lines)
        self.top = lines[0].base
        # Without what stands beside a longer line, such as an index in a formula.
        self.lines = [
            line
            for k, line in enumerate(lines)
            if not any(line.is_beside(other) for other in lines[max(0, k - 2) : k + 3])
        ]

    @cached_property
    def print(self) -> tuple[float, float, float]:
        """Size, weight and whether they are upright, of the first and last lines."""
        types = [line.type for line in {*self.lines[:2], *self.lines[-2:]}]
        size, weight, upright = (median(values) for values in zip(*types, strict=True))
        return size, weight, upright

    @property
    def size(self) -> float:
        return self.print[0]

    @property
    def has_first_line(self) -> bool:
        """Does the first line begin at another place than the second one?"""
        return len(self.lines) > 1 and self.lines[0].indent(self.lines[1]) != 0

    @cached_property
    def distance(self) -> float | None:
        """From one line to the next, for a text of three lines or more."""
        steps = [b.base - a.base for a, b in pairwise(self.lines)]
        return median(steps) if len(steps) >= 2 else None


class _Page:
    """The printed lines of a page and the texts in its boxes."""

    def __init__(
        self,
        chars: Sequence[tuple[str, Box]],
        crop_box: Box,
        regions: list[dict[str, Any]],
        read_type: _ReadType,
    ) -> None:
        self.crop_box, self.top = crop_box, crop_box[3]
        self.regions, self.read_type = regions, read_type
        self.lines: list[_Line] = []
        glyphs: list[tuple[str, Box]] = []
        for char, box in [*chars, ("\n", crop_box)]:
            if char not in ("\n", "\r"):
                glyphs.append((char, box))
                continue
            if any(not char.isspace() for char, _box in glyphs):
                line = _Line(self, glyphs)
                if self.lines and self.lines[-1].is_followed_by(line):
                    line = _Line(self, self.lines.pop().glyphs + glyphs)
                self.lines.append(line)
            glyphs = []
        self.lines.sort(key=lambda line: line.base)
        boxes = [
            (region, self.in_points(region["bbox_2d"]))
            for region in regions
            if region.get("bbox_2d")
        ]
        self.texts = [
            _Text(region, box, own)
            for region, box in boxes
            if region.get("label") in _TEXT_LABELS
            and (own := [line for line in self.lines if _holds(box, line)])
        ]
        self.running = [text for text in self.texts if text.label in _RUNNING_LABELS]
        self.title_box = next(
            (box for region, box in boxes if region["label"] == "doc_title"), None
        )
        self.held: list[_Line] = []
        self.free: list[_Line] = []
        for line in self.lines:
            is_held = any(_holds(box, line) or self.touches(box, line) for _region, box in boxes)
            (self.held if is_held else self.free).append(line)

    @cached_property
    def distance(self) -> float:
        """From one line to the next in most texts."""
        steps = [text.distance for text in self.running if text.distance]
        return median(steps) if steps else 0.0

    def in_points(self, bbox: Sequence[float]) -> Box:
        x0, y0, x1, y1 = self.crop_box
        width, height = (x1 - x0) / 1000, (y1 - y0) / 1000
        return x0 + bbox[0] * width, bbox[1] * height, x0 + bbox[2] * width, bbox[3] * height

    def to_layout(self, box: Box) -> list[float]:
        x0, y0, x1, y1 = self.crop_box
        width, height = (x1 - x0) / 1000, (y1 - y0) / 1000
        return [(box[0] - x0) / width, box[1] / height, (box[2] - x0) / width, box[3] / height]

    def touches(self, box: Box, line: _Line) -> bool:
        """Does the box hold a letter of the line, whose middle it may not hold?"""
        if box[0] > line.right or box[2] < line.left or box[1] > line.bottom or box[3] < line.top:
            return False
        return any(
            box[0] <= (x0 + x1) / 2 <= box[2] and box[1] <= self.top - (y0 + y1) / 2 <= box[3]
            for x0, y0, x1, y1 in line.boxes
        )

    def lost_lines(self) -> list[_Line]:
        """The lines that no box holds, without margins and numbers."""
        margin = _MARGIN * (self.crop_box[3] - self.crop_box[1])
        low, high = margin, self.crop_box[3] - self.crop_box[1] - margin
        out: list[_Line] = []
        for line in self.free:
            if not (low <= (line.top + line.bottom) / 2 <= high):
                continue
            signs = sum(not char.isspace() for char in line.text)
            if (signs >= _MIN_SIGNS and not _LINE_NUMBER_RE.fullmatch(line.text)) or (
                0 < signs < _MIN_SIGNS and _is_link_tail(line, _nearest(line, True, self))
            ):
                out.append(line)
        return out


class _Place:
    """A line and the text above or below it in the same column."""

    def __init__(self, line: _Line, text: _Text, above: bool, page: _Page) -> None:
        self.line, self.text, self.above, self.page = line, text, above, page
        self.edge = text.lines[-1] if above else text.lines[0]

    @cached_property
    def away(self) -> float:
        """How far away the text is, in its line distances."""
        distance = self.text.distance or max(self.page.distance, _USUAL_DISTANCE * self.text.size)
        return abs(self.line.base - self.edge.base) / distance

    @cached_property
    def column(self) -> tuple[float, float]:
        """The left and right edge of the column, by the nearest text of three lines or more."""
        line, text = self.line, self.text
        wide = min(
            (
                other
                for other in self.page.texts
                if len(other.lines) >= 3 and _is_in_column(other, line)
            ),
            key=lambda other: abs(other.top - line.base),
            default=text,
        )
        return min(text.left, line.left), max(text.right, line.right, wide.right)

    def is_short(self, line: _Line) -> bool:
        left, right = self.column
        return right - line.right > _SHORT_LINE * (right - left)

    def goes_on(self) -> bool:
        """May the line be one more line of the text?"""
        line, text = self.line, self.text
        if self.above and _is_link_tail(line, self):
            return True
        if (
            self.away > _MAX_DISTANCE
            or abs(line.size - text.size) > _MAX_SIZE_GAP * text.size
            or (line.left > sum(self.column) / 2 and not line.has_word)  # such as "(12)"
            or (not self.above and text.label == "reference_content" and text.has_first_line)
        ):
            return False
        return text.label not in _TITLE_LABELS or line.type[1:] == self.edge.type[1:]


def _is_link_tail(line: _Line, before: _Place | None) -> bool:
    """Whether a short unboxed line (1-3 chars) continues a wrapped DOI/URL directly above it."""
    if (
        before is None
        or before.text.label not in _RUNNING_LABELS
        or not _SHORT_LINK_TAIL_RE.fullmatch(line.text)
        or not any(ch.isalnum() for ch in line.text)
        or not _ENDS_WITH_LINK_RE.search(before.edge.text)
    ):
        return False
    return (
        before.away <= _MAX_DISTANCE
        and abs(line.size - before.text.size) <= _MAX_SIZE_GAP * before.text.size
        and before.text.left - line.size <= line.left
        and line.right <= before.text.right + line.size
    )


def _holds(box: Box, line: _Line) -> bool:
    x, y = (line.left + line.right) / 2, (line.top + line.bottom) / 2
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def _is_in_column(text: _Text, line: _Line) -> bool:
    return min(line.right, text.right) > max(line.left, text.left)


def _is_title(line: _Line, before: _Place | None, after: _Place | None, page: _Page) -> bool:
    text = line.text
    if (
        not line.has_word
        or text[0].islower()
        or _LINK_RE.search(text)
        or text.lower() == "open access"  # runs over the pages of some journals
        or (before is not None and before.text.label == "doc_title")  # the authors
        or (page.title_box and line.top < page.title_box[1])
        or (after is not None and after.edge.text[:1].islower())
    ):
        return False
    near = [
        place
        for place in (before, after)
        if place and place.away <= _MAX_TITLE_DISTANCE and place.text.label not in _NOTE_LABELS
    ]
    if not near or any(  # one more line of the heading above or below it
        place.text.label in _TITLE_LABELS
        and place.goes_on()
        and not place.is_short(place.edge if place.above else line)
        for place in near
    ):
        return False
    texts = [place.text for place in near if place.text.label in _RUNNING_LABELS]
    if not texts and page.running:
        texts = [max(page.running, key=lambda other: len(other.lines))]
    prints = [other.print for other in texts]
    if _NUMBERED_TITLE_RE.match(text) or all(
        line.size > (1 + _MAX_SIZE_GAP) * size or (line.is_bold and weight < _BOLD)
        for size, weight, _upright in prints
    ):
        return True
    left, right = near[0].column
    if (
        text.endswith(".")
        or line.right - line.left > _MAX_TITLE_WIDTH * (right - left)
        or (before is not None and before.text.label == "reference_content")
    ):
        return False
    if not line.type[2] and all(upright for _size, _weight, upright in prints):
        return True
    # In the print of the text: after the end of a paragraph.
    return before in near and before.edge.is_finished and bool(_TITLE_START_RE.match(text))


def _belongs_above(line: _Line, before: _Place, after: _Place) -> bool:
    """Is the line the last one of the text above it, not the first of the text below?"""
    if abs(before.away - after.away) > _CLOSER:
        return before.away < after.away
    if after.text.has_first_line or line.text[0].islower():
        return True
    from_last, from_next = line.indent(before.edge), line.indent(after.edge)
    if from_last < 0 or (from_last > 0 and from_next > 0):  # an entry or a paragraph begins
        return False
    return not before.is_short(before.edge)


def _goes_on_caption(line: _Line, caption: _Line) -> bool:
    step = line.base - caption.base
    return 0 < step <= _CAPTION_STEP * caption.size and line.indent(caption) == 0


def _is_caption(line: _Line, before: _Place | None) -> bool:
    """Does the line open a caption, and is no line of a paragraph?

    The text layer looks for it beside a table or a figure, see _box_missed_captions there.
    """
    if not (opening_label(line.text, "table") or opening_label(line.text, "figure")):
        return False
    return not (
        before
        and before.text.label in _RUNNING_LABELS
        and before.goes_on()
        and not before.edge.is_finished
    )


def _nearest(line: _Line, above: bool, page: _Page) -> _Place | None:
    found: tuple[float, _Text] | None = None
    for text in page.texts:
        away = line.base - text.lines[-1].base if above else text.lines[0].base - line.base
        if away > 0 and _is_in_column(text, line) and (found is None or away < found[0]):
            found = away, text
    return _Place(line, found[1], above, page) if found else None


def _join(place: _Place, page: _Page) -> bool:
    """Widen the box of the text to hold the line, unless it would hold print of another box."""
    text, line = place.text, place.line
    left, top, right, bottom = text.box
    # What the text's own lines print outside of its box is not part of it, such as line numbers.
    if left - text.left <= line.size:
        left = min(left, line.left - 1)
    if text.right - right <= line.size:
        right = max(right, line.right + 1)
    box = left, min(top, line.top - 1), right, max(bottom, line.bottom + 1)
    if any(page.touches(box, other) and not page.touches(text.box, other) for other in page.held):
        return False
    text.box = box
    text.region["bbox_2d"] = page.to_layout(box)
    text.lines.insert(len(text.lines) if place.above else 0, line)
    text.left, text.right = min(text.left, line.left), max(text.right, line.right)
    return True


def _add_title(place: _Place, page: _Page) -> None:
    line, text = place.line, place.text
    box = line.left - 1, line.top - 1, line.right + 1, line.bottom + 1
    title = {"label": "paragraph_title", "task_type": "text", "bbox_2d": page.to_layout(box)}
    at = next(k for k, region in enumerate(page.regions) if region is text.region)
    step = 1 if place.above else -1
    while 0 <= at + step < len(page.regions) and _is_on_the_way(
        place, page.regions[at + step], page
    ):
        at += step
    page.regions.insert(at + 1 if place.above else at, title)
    page.texts.append(_Text(title, box, [line]))


def _is_on_the_way(place: _Place, region: dict[str, Any], page: _Page) -> bool:
    """Is the region on the same side of the line as the text, and in the text's column?"""
    if not region.get("bbox_2d"):
        return False
    left, top, right, _bottom = page.in_points(region["bbox_2d"])
    is_above = top < place.line.top
    return is_above == place.above and min(right, place.text.right) > max(left, place.text.left)


def _find_place(line: _Line, captions: list[_Line], page: _Page, is_last: bool) -> bool:
    """Give the line to a text, box it as a heading or leave it to its caption. Is it settled?"""
    if any(page.touches(text.box, line) for text in page.texts):  # widened for a line beside it
        return True
    before, after = _nearest(line, True, page), _nearest(line, False, page)
    if _is_caption(line, before) or any(_goes_on_caption(line, other) for other in captions):
        captions.append(line)
        return True
    if _is_title(line, before, after, page):
        places = [place for place in (after, before) if place]
        # Not beside a note if there is another text: notes come at the end of the page's order.
        _add_title(min(places, key=lambda place: place.text.label in _NOTE_LABELS), page)
        return True
    above = before if before and before.goes_on() else None
    below = after if after and after.goes_on() else None
    place = above or below
    if above and below:
        place = above if _belongs_above(line, above, below) else below
    elif above and not is_last and above.is_short(above.edge):
        return False  # the lines below it come first
    return place is not None and line.gap <= _MAX_GAP * line.size and _join(place, page)


def _take_up(page: _Page) -> None:
    lost = page.lost_lines()
    if len(lost) > _MAX_LOST_LINES:
        return
    captions: list[_Line] = []
    # Downwards, upwards and once more: a text can go on over several lines.
    for turn, order in enumerate((lost[:], lost[::-1], lost[:])):
        for line in order:
            if line in lost and _find_place(line, captions, page, is_last=turn == 2):
                lost.remove(line)
                page.held.append(line)


def take_up_lines(
    textpage: Any,
    crop_box: Box,
    regions: list[dict[str, Any]],
    page_cache: PageTextCache,
) -> None:
    """Give a line that no box holds to the text it goes on, or a heading its own box.

    Captions, lines that stand alone, very short ones and the margins of the page stay out.
    Changes *regions* in place, before their text is read. Must run under
    ``pdfium_lock``. For a page that is not turned.
    """
    from bibr.ocr.char_styles import dominant_type
    from bibr.ocr.native_text import _normalized_bbox_to_pdf_points
    from bibr.ocr.pdf_inspection import _break_wrapped_lines
    from bibr.ocr.ref_geometry import _extract_page_chars

    codes, boxes = page_cache.get("codes"), page_cache.get("boxes")
    held = [
        _normalized_bbox_to_pdf_points(region["bbox_2d"], crop_box)
        for region in regions
        if region.get("bbox_2d")
    ]
    if not codes or not boxes or not held or not _is_word_free(codes, boxes, held, crop_box):
        return
    chars = _extract_page_chars(
        textpage,
        codes=codes,
        char_boxes=boxes,
        has_legacy_math_font=page_cache.get("has_legacy_math_font"),
    )
    types: dict[int, tuple[float, int, bool]] = {}
    heights = sorted((box[1] + box[3], index) for index, box in enumerate(boxes) if box)

    def read_type(box: Box) -> tuple[float, int, bool] | None:
        rows = slice(
            bisect_left(heights, (2 * box[1],)), bisect_right(heights, (2 * box[3], len(boxes)))
        )
        among = sorted(index for _height, index in heights[rows])
        return dominant_type(textpage, box, boxes, among=among, cache=types)

    _take_up(_Page(_break_wrapped_lines(chars), crop_box, regions, read_type))


def _is_letter(code: int) -> bool:
    """Is the code a letter or a digit? A broken PDF has codes past the end of Unicode."""
    return code <= 0x10FFFF and chr(code).isalnum()


def _is_word_free(
    codes: Sequence[int], boxes: Sequence[Box | None], held: Sequence[Box], crop_box: Box
) -> bool:
    """Does the page print a word outside of all boxes and margins?"""
    margin = _MARGIN * (crop_box[3] - crop_box[1])
    low, high = crop_box[1] + margin, crop_box[3] - margin
    last = held[0]
    begins, free = True, 0
    has_short_free = False
    for index, code in enumerate(codes):
        if code <= 32:
            begins = True
        elif begins and _is_letter(code) and (box := boxes[index]) is not None:
            begins = False  # the other signs of a word stand where its first one does
            x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            if last[0] <= x <= last[2] and last[1] <= y <= last[3]:
                continue
            inside = [b for b in held if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
            if inside:
                last = inside[0]
            elif low <= y <= high:
                word = takewhile(lambda sign: sign > 32, islice(codes, index, None))
                count = sum(map(_is_letter, word))
                free += count
                if count > 0:
                    has_short_free = True
                if free >= _MIN_SIGNS:
                    return True
    if has_short_free:
        page_text = "".join(chr(c) for c in codes if 0 <= c <= 0x10FFFF)
        if _LINK_RE.search(page_text):
            return True
    return False
