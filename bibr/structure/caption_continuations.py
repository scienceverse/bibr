"""Join caption fragments the layout model split into separate regions.

Every layout region is parsed on its own, so a caption printed in two
columns under a full-width figure, or a bare "FIGURE 1" label above its
title line, reaches the parser as two regions. The labelled fragment becomes
the caption; the other has no label, so it either competes as a caption of
its own and loses (and is replayed into the body), or it is a ``text`` or
``vision_footnote`` region and goes straight to the body or the footnotes.
A lowercase second column even joins the paragraph before the figure.

:func:`find_caption_continuations` runs before dispatch, on geometry and the
cleaned region text, and returns the regions that continue an explicit
caption so :class:`~bibr.structure.pdf_parser.PDFParser` can parse each
caption as one region. Boxes are 0..1000 page space (``bbox_2d``).
"""

from __future__ import annotations

import functools
import math
import re
from collections.abc import Callable, Collection, Iterable

from bibr.ocr.types import OcrRegionResult
from bibr.paper_contents import CaptionCandidate
from bibr.structure.caption_matcher import Box, box_gap, box_union
from bibr.structure.float_labels import (
    OTHER_FLOAT_CAPTION_RE,
    FloatKind,
    caption_label,
    is_continuation_caption,
    opening_label,
)
from bibr.structure.float_labels import is_bare_label as _is_bare_float_label
from bibr.structure.footnote_buffer import printed_marker
from bibr.structure.text_repair import bbox_to_tuple

RegionKey = tuple[int, int]

# Labels a caption region can carry, and the ones the content re-router turns
# into a caption when the text reads as one (``PDFParser._FIGURE_CAPTION_RE``).
_CAPTION_LABELS = frozenset({"figure_title"})
_CONTENT_LABELS = frozenset({"text", "content"})
# What a continuation can be: a caption region, or the text and footnote
# regions a caption's second column is often read as. ``text`` only beside
# the caption: below it, a ``text`` region is the next body paragraph, unless
# it opens like a note (``_NOTE_RE``).
_SIDE_LABELS = frozenset({"figure_title", "text", "content", "vision_footnote"})
_BELOW_LABELS = frozenset({"figure_title", "vision_footnote"})
_PARAGRAPH_LABELS = frozenset({"text", "content", "abstract"})
_NOTE_LABELS = frozenset({"vision_footnote"})
_FIGURE_LABELS = frozenset({"image", "chart"})
_TABLE_LABELS = frozenset({"table"})
_FLOAT_LABELS = _FIGURE_LABELS | _TABLE_LABELS
_KINDS: dict[FloatKind, frozenset[str]] = {"table": _TABLE_LABELS, "figure": _FIGURE_LABELS}

# A fragment that opens with a float label starts a caption of its own.
_DOI_OR_URL_ONLY_RE = re.compile(r"^\s*(?:doi:\s*|https?://)\S+\s*$", re.IGNORECASE)
_TERMINAL_RE = re.compile(r"[.!?][\"'”’)\]]*\s*$")


def _has_float_label(text: str) -> bool:
    return caption_label(text, "figure") is not None or caption_label(text, "table") is not None


def _is_continuation(text: str) -> bool:
    return is_continuation_caption(text, "table") or is_continuation_caption(text, "figure")


# How the text opens that explains a figure's title: "Note.", "Panel A:".
_NOTE_RE = re.compile(r"\s*(?:Notes?|Panels? [A-Z])\s*[.:]")

# A caption that ends like this stops inside a sentence, whatever comes next.
_STOPS_INSIDE_RE = re.compile(
    r"(?:[,;:–-]|\b(?:and|or|of|the|an|in|on|at|to|by|for|from|with|as|than|between|that|which"
    r"|is|are|was|were))\s*$"
)
# A number or a bracket goes on with a sentence, unless it counts a list ("2.", "(1)").
_OPENS_INSIDE_RE = re.compile(r"(?!\(?\w{1,2}[.)]\s)[\d(\[]")
# How the sentences open that explain a finished title: "*Note.", "Abbreviations:", "A–B Maps".
_EXPLAINS_RE = re.compile(
    r"\W*(?:Notes?|Abbreviations?)\s*[.:]|\(?[Aa](?:[),:]|\s*[–-]\s*[A-Za-z]\b)"
)
# The letter of a figure's panel: "b, Timing", "(B) Timing", "b Timing" (not "B. subtilis").
_PANEL_RE = re.compile(r"\(?([A-Za-z])(?:[),:]|\.?\s(?=[A-Z]))")
# A paragraph of a legend that opens with its panels: "(B) Timing", "(C and D) Scores".
_LEGEND_PARAGRAPH_RE = re.compile(r"\([A-Za-z](?:\s*(?:[,&–-]|and)\s*[A-Za-z])*\)")

# Side fragment: top-aligned with the caption, starting just right of it,
# ending about where it ends, under (or over) one float spanning both. Two
# caption regions can also lie under (or over) the figures of one row.
_SIDE_TOP_TOLERANCE = 15.0
_SIDE_MAX_GAP = 60.0
_SIDE_BOTTOM_TOLERANCE = 40.0
_FLOAT_SPAN_TOLERANCE = 15.0
_FLOAT_MAX_GAP = 60.0
# A manuscript in double spacing can leave two empty lines under the title of a figure.
_TITLED_FLOAT_MAX_GAP = 90.0
_FIGURE_MIN_OVERLAP = 0.2
# Below fragment: directly under the caption and mostly overlapping it. The boxes of two
# lines printed close together overlap by up to a small letter's height.
_BELOW_MIN_GAP = -8.0
_BELOW_MAX_GAP = 20.0
_BELOW_MIN_OVERLAP = 0.6
# A paragraph under a bare label stands a little lower than a caption's next line. Where the
# figure stands over the label, only the next line is sure to be its caption.
_PARAGRAPH_MAX_GAP = 30.0
_NEXT_LINE_MAX_GAP = 6.0
# A note printed at its figure, away from the caption.
_NOTE_MAX_GAP = 30.0
# How far a note can stick out from its caption and the figures at the caption.
_NOTE_MAX_OVERHANG = 30.0
# A panel marker or a stray glyph is not caption prose.
_MIN_FRAGMENT_CHARS = 15
_MAX_CHAIN = 3


def _horizontal_overlap(left: Box, right: Box) -> float:
    width = max(0.0, min(left[2], right[2]) - max(left[0], right[0]))
    return width / max(1.0, min(left[2] - left[0], right[2] - right[0]))


def stands_directly_under(below: Box, above: Box) -> bool:
    """Is a box printed right below another one, in the same column?"""
    return (
        _BELOW_MIN_GAP <= below[1] - above[3] <= _BELOW_MAX_GAP
        and _horizontal_overlap(above, below) >= _BELOW_MIN_OVERLAP
    )


def is_bare_label(text: str | None, kind: FloatKind | None = None) -> bool:
    """Whether a text is no more than the label of a figure or table ("Table 3")."""
    if kind is not None:
        return _is_bare_float_label(text, kind)
    return _is_bare_float_label(text, "figure") or _is_bare_float_label(text, "table")


def is_title_at_float(title: OcrRegionResult, regions: Iterable[OcrRegionResult]) -> bool:
    """Does a line stand between the bare label of a table or figure and that table or figure?

    Manuscripts print "Table 2", under it the title in italics and then the table. A
    label can also stand under its figure. What comes next is not its title then.
    """
    box = bbox_to_tuple(title.bbox_2d)
    if box is None:
        return False
    boxes = [
        (other, bounds)
        for other in regions
        if other is not title and (bounds := bbox_to_tuple(other.bbox_2d)) is not None
    ]
    for label, above in boxes:
        kind = next((kind for kind in _KINDS if is_bare_label(label.content, kind)), None)
        apart = min(abs(box[0] - above[0]), abs(box[0] + box[2] - above[0] - above[2]) / 2)
        if (
            kind is None
            or not _BELOW_MIN_GAP <= box[1] - above[3] <= _PARAGRAPH_MAX_GAP
            or _horizontal_overlap(above, box) < _BELOW_MIN_OVERLAP
            or apart > _FLOAT_SPAN_TOLERANCE
        ):
            continue
        floats = [
            bounds
            for other, bounds in boxes
            if (other.native_label or other.label) in _KINDS[kind]
            and _horizontal_overlap(bounds, box) >= _FIGURE_MIN_OVERLAP
        ]
        return any(-8 <= item[1] - box[3] <= _TITLED_FLOAT_MAX_GAP for item in floats) and not any(
            -8 <= above[1] - item[3] <= _FLOAT_MAX_GAP for item in floats
        )
    return False


def is_bare_figure_label(text: str) -> bool:
    """Whether a text is no more than a figure's label ("FIGURE 7", "Fig. 2.")."""
    return is_bare_label(text, "figure") and opening_label(text, "figure") is not None


def is_paragraph_of_figure(label: Box, box: Box, text: str, floats: Iterable[Box]) -> bool:
    """Is a paragraph the title or the description of the figure whose bare label is above it?

    Manuscripts print it like the text of the paper, from the left edge of the label. The
    figure stands directly over the label or under the paragraph. A small letter goes on with
    a sentence whose last line began with "Fig. 2".

    The label can also be all that is printed under a figure. What follows at a distance is
    the text of the paper then, unless it is the title of another figure below it.
    """
    both = box_union(label, box)
    gap = box[1] - label[3]
    if (
        len(text.strip()) < _MIN_FRAGMENT_CHARS
        or not _BELOW_MIN_GAP <= gap <= _PARAGRAPH_MAX_GAP
        or abs(box[0] - label[0]) > _FLOAT_SPAN_TOLERANCE
        or _starts_lowercase(text)
    ):
        return False
    near = [item for item in floats if _horizontal_overlap(item, both) >= _FIGURE_MIN_OVERLAP]
    over = any(-8 <= both[1] - item[3] <= _FLOAT_MAX_GAP for item in near)
    reach = _FLOAT_MAX_GAP if over else _TITLED_FLOAT_MAX_GAP
    under = any(-8 <= item[1] - both[3] <= reach for item in near)
    if over and gap > _NEXT_LINE_MAX_GAP:
        return under and not _TERMINAL_RE.search(text)
    return over or under


def is_caption_permalink(caption: CaptionCandidate, line: CaptionCandidate) -> bool:
    """A DOI line directly under a labelled caption, separate from its prose."""
    box, below = caption.bbox, line.bbox
    return bool(
        box
        and below
        and caption.page_number is not None
        and caption.page_number == line.page_number
        and line.source_index == caption.source_index + 1
        and _has_float_label(caption.text)
        and re.fullmatch(r"https?://doi\.org/10\.\d{4,9}/\S+", line.text, re.I)
        and stands_directly_under(below, box)
        and abs(box[0] - below[0]) <= _FLOAT_SPAN_TOLERANCE
    )


def _starts_lowercase(text: str) -> bool:
    first = next((character for character in text if character.isalnum()), "")
    return first.islower()


def _reads_on(caption: str, text: str) -> bool:
    """Does *text* clearly go on where *caption* stops?

    A missing full stop alone does not show it, as a title often has none. Nor does
    a small letter alone: a paragraph can go on from another column.
    """
    panel = _PANEL_RE.match(text)
    if panel and re.search(rf"\b{re.escape(chr(ord(panel[1]) - 1))}\b", caption):
        return True
    return not _TERMINAL_RE.search(caption) and bool(
        _starts_lowercase(text) or _OPENS_INSIDE_RE.match(text) or _STOPS_INSIDE_RE.search(caption)
    )


def find_caption_continuations(
    pages: list[list[OcrRegionResult]],
    text_of: Callable[[RegionKey], str],
    effective_label: Callable[[OcrRegionResult], str],
    skip: set[RegionKey],
    is_content_caption: Callable[[str], bool],
    unmarked: Collection[RegionKey] = (),
) -> dict[RegionKey, list[RegionKey]]:
    """Map each explicit caption region to the regions that continue it.

    *text_of* gives a region's cleaned text, *effective_label* its dispatch
    label, *skip* the regions dispatch never parses as content (running
    headers, shadowed references), *is_content_caption* whether a body region's
    text is re-routed as a caption, and *unmarked* the other body and note
    regions that are. A bare table label is left to the parser's own
    label/fragment staging, which confirms it against the table that follows.

    A region continues caption X when it does not open with a float label
    and either

    * **beside:** it is top-aligned with X and starts just right of it, ends
      about where X ends, and lies with X under (or over) one float, or
      under the figures of one row, whose caption the two can be (see
      ``_Page.is_second_column``);
    * **below:** it is a caption or footnote region directly under X and
      mostly overlapping it, and X is a bare label, or X stops mid-sentence
      and the fragment reads on in lowercase;
    * **paragraph:** X is a figure's bare label at the figure and the paragraph under
      it opens at the same left edge (see ``is_paragraph_of_figure``);
    * **legend:** X is a figure's caption and the regions under it explain the
      figure's panels, one after the other (see ``_Page.legend``);
    * **sentences:** X is a figure's title and the caption region under it
      holds the sentences that explain the figure (see ``_Page.sentences``);
    * **note:** X is a figure's caption and the region under it, or at the
      figure, is its note (see ``_Page.note``).

    Fragments below chain (a title in two lines).
    """
    continuations: dict[RegionKey, list[RegionKey]] = {}
    for page_idx, regions in enumerate(pages):
        page = _Page()
        for region_idx, region in enumerate(regions):
            box = bbox_to_tuple(region.bbox_2d)
            # A float region has no text; it still counts for geometry.
            if box is None or (page_idx, region_idx) in skip:
                continue
            text = text_of((page_idx, region_idx)).strip()
            page.boxes[region_idx] = box
            page.labels[region_idx] = effective_label(region)
            page.texts[region_idx] = text
        page.captions = [
            index
            for index, label in page.labels.items()
            if (
                (label in _CAPTION_LABELS and _has_float_label(page.texts[index]))
                or (label in _CONTENT_LABELS and is_content_caption(page.texts[index]))
                or (page_idx, index) in unmarked
            )
            and not is_bare_label(page.texts[index], "table")
            and not is_continuation_caption(page.texts[index], "table")
        ]
        for caption, joined in page.continuations().items():
            continuations[(page_idx, caption)] = [(page_idx, index) for index in joined]
    return continuations


class _Page:
    """One page's usable regions, by region index."""

    def __init__(self) -> None:
        self.boxes: dict[int, Box] = {}
        self.labels: dict[int, str] = {}
        self.texts: dict[int, str] = {}
        self.captions: list[int] = []
        self.claimed: set[int] = set()

    def is_fragment(self, index: int) -> bool:
        text = self.texts[index]
        return (
            index not in self.claimed
            and index not in self.captions
            and len(text) >= _MIN_FRAGMENT_CHARS
            and not _has_float_label(text)
            and not _is_continuation(text)
            and not OTHER_FLOAT_CAPTION_RE.match(text)
            and not _DOI_OR_URL_ONLY_RE.match(text)
        )

    def adjoining(self, left: Box, right: Box, labels: frozenset[str]) -> list[list[Box]]:
        """The floats printed directly above both boxes, and those directly below."""
        top, bottom = min(left[1], right[1]), max(left[3], right[3])
        floats = [box for index, box in self.boxes.items() if self.labels[index] in labels]
        return [
            [box for box in floats if -8 <= top - box[3] <= _FLOAT_MAX_GAP],
            [box for box in floats if -8 <= box[1] - bottom <= _FLOAT_MAX_GAP],
        ]

    def spanned(self, left: Box, right: Box) -> bool:
        """Does one float directly above or below span both boxes?"""
        low, high = min(left[0], right[0]), max(left[2], right[2])
        return any(
            item[0] <= low + _FLOAT_SPAN_TOLERANCE and item[2] >= high - _FLOAT_SPAN_TOLERANCE
            for row in self.adjoining(left, right, _FLOAT_LABELS)
            for item in row
        )

    def over_one_table(self, left: Box, right: Box) -> bool:
        """Does one table directly below span both boxes?"""
        low, high = min(left[0], right[0]), max(left[2], right[2])
        return any(
            box[0] <= low + _FLOAT_SPAN_TOLERANCE and box[2] >= high - _FLOAT_SPAN_TOLERANCE
            for box in self.adjoining(left, right, _TABLE_LABELS)[1]
        )

    def figures_over(self, left: Box, right: Box) -> tuple[bool, bool]:
        """Does one figure directly above or below reach over both boxes, and
        does each of them have a figure there?"""
        one = each = False
        for row in self.adjoining(left, right, _FIGURE_LABELS):
            over_left, over_right = (
                [box for box in row if _horizontal_overlap(box, side) >= _FIGURE_MIN_OVERLAP]
                for side in (left, right)
            )
            one = one or any(box in over_right for box in over_left)
            each = each or bool(over_left and over_right)
        return one, each

    def is_second_column(self, caption_box: Box, caption_text: str, index: int) -> bool:
        """Is region *index*, printed beside a caption, the caption's second column?

        A figure that reaches across the gap between the two is wider than a
        column, so its caption is too. The panels of one figure can also end at the
        gap, but so do two figures side by side: then the text has to read on. So it
        has to for a body region, as a paragraph can stand beside a caption, too.
        Beside a table's title, a body region goes on with the text of its page,
        unless one table is under both and the title stops where no title ends.
        A caption region without a label that opens inside a sentence belongs to the
        caption that stops inside one, whatever stands over the two.
        """
        box, label = self.boxes[index], self.labels[index]
        reads_on = _reads_on(caption_text, self.texts[index])
        one_figure, a_figure_each = self.figures_over(caption_box, box)
        if label in _CONTENT_LABELS:
            return (reads_on and one_figure) or bool(
                _STOPS_INSIDE_RE.search(caption_text) and self.over_one_table(caption_box, box)
            )
        if label in _CAPTION_LABELS and one_figure:
            return True
        if label in _CAPTION_LABELS and reads_on:
            cut = not _TERMINAL_RE.search(caption_text) and _starts_lowercase(self.texts[index])
            if a_figure_each or cut:
                return all(self.below(self.boxes[other]) != index for other in self.captions)
        return self.spanned(caption_box, box) and (
            not _TERMINAL_RE.search(caption_text) or _starts_lowercase(self.texts[index])
        )

    def beside(self, caption_box: Box, caption_text: str) -> int | None:
        """The caption's second column, if one is printed beside it."""
        for index in sorted(self.boxes, key=lambda item: self.boxes[item][0]):
            box = self.boxes[index]
            if (
                self.labels[index] in _SIDE_LABELS
                and self.is_fragment(index)
                and abs(box[1] - caption_box[1]) <= _SIDE_TOP_TOLERANCE
                and 0 <= box[0] - caption_box[2] <= _SIDE_MAX_GAP
                and abs(box[3] - caption_box[3]) <= _SIDE_BOTTOM_TOLERANCE
                and self.is_second_column(caption_box, caption_text, index)
            ):
                return index
        return None

    def below(
        self,
        caption_box: Box,
        opens: Callable[[str], object] = bool,
        labels: frozenset[str] = _BELOW_LABELS,
    ) -> int | None:
        """The fragment printed directly under the caption, if any."""
        below = [
            index
            for index, box in self.boxes.items()
            if self.labels[index] in labels
            and self.is_fragment(index)
            and opens(self.texts[index])
            and stands_directly_under(box, caption_box)
        ]
        return min(below, key=lambda index: self.boxes[index][1]) if below else None

    def paragraph(self, caption: int) -> int | None:
        """The paragraph under a figure's bare label that belongs to it, if any."""
        if opening_label(self.texts[caption], "figure") is None:
            return None
        floats = [box for index, box in self.boxes.items() if self.labels[index] in _FLOAT_LABELS]
        found = [
            index
            for index, box in self.boxes.items()
            if self.labels[index] in _PARAGRAPH_LABELS | _CAPTION_LABELS
            and self.is_fragment(index)
            and is_paragraph_of_figure(self.boxes[caption], box, self.texts[index], floats)
        ]
        return min(found, key=lambda index: self.boxes[index][1]) if found else None

    def figures_at(self, box: Box) -> tuple[list[Box], list[Box]]:
        """The figures directly above a region, and those directly below it."""
        above, below = (
            [figure for figure in row if _horizontal_overlap(figure, box) >= _FIGURE_MIN_OVERLAP]
            for row in self.adjoining(box, box, _FIGURE_LABELS)
        )
        return above, below

    def note_at_figure(self, caption: int, caption_box: Box) -> int | None:
        """The one float's note printed at the figure directly under the caption.

        Where captions stand below, the figure under a caption is the next one. So
        neither may a figure stand directly over this caption nor another caption
        directly under that figure.
        """
        above, figures = self.figures_at(caption_box)
        if above or any(
            figure in self.figures_at(self.boxes[other])[0]
            for other in self.captions
            if other != caption
            for figure in figures
        ):
            return None
        others = [
            box
            for index, box in self.boxes.items()
            if self.labels[index] in _FLOAT_LABELS and box not in figures
        ]
        notes = []
        for index, box in self.boxes.items():
            if (
                self.labels[index] in _NOTE_LABELS
                and self.is_fragment(index)
                and not printed_marker(self.texts[index])
            ):
                gap = min((box_gap(box, figure) for figure in figures), default=math.inf)
                if gap <= _NOTE_MAX_GAP and all(gap <= box_gap(box, other) for other in others):
                    notes.append(index)
        return notes[0] if len(notes) == 1 else None

    def note_under_figure(self, caption: int, caption_box: Box) -> int | None:
        """The "Note." under a figure whose title stands over it, as in APA style.

        Nothing but the parts of the figure and their letters stands between the two. The
        label of another figure or table can be as short as such a letter.
        """
        notes = [
            index
            for index, box in self.boxes.items()
            if self.labels[index] in _SIDE_LABELS
            and self.is_fragment(index)
            and _NOTE_RE.match(self.texts[index])
            and box[1] >= caption_box[3]
        ]
        if not notes or self.figures_at(caption_box)[0]:
            return None
        note = min(notes, key=lambda index: self.boxes[index][1])
        both = box_union(caption_box, self.boxes[note])
        between = [
            index
            for index, box in self.boxes.items()
            if index not in (caption, note)
            and caption_box[3] <= (box[1] + box[3]) / 2 <= self.boxes[note][1]
            and _horizontal_overlap(box, both) > 0
        ]
        figure = [index for index in between if self.labels[index] in _FLOAT_LABELS]
        words = [index for index in between if index not in figure]
        if figure and all(
            len(self.texts[index]) < _MIN_FRAGMENT_CHARS
            and not any(opening_label(self.texts[index], kind) for kind in ("figure", "table"))
            for index in words
        ):
            return note
        return None

    def sentences(self, caption: int, caption_box: Box, caption_text: str) -> int | None:
        """The sentences under a figure's title, boxed as a caption of their own.

        They start at the title's left edge, below the figure. Over another figure
        such a text is the title of that one. Under a title with a full stop they say
        what they are ("Abbreviations: …"), as layout can box a paragraph of the text so.
        """
        if opening_label(self.texts[caption], "figure") is None:
            return None
        finished = _TERMINAL_RE.search(caption_text)

        def explains(text: str) -> bool:
            opens = not finished or _EXPLAINS_RE.match(text)
            return bool(opens and _TERMINAL_RE.search(text))

        index = self.below(caption_box, explains, _CAPTION_LABELS)
        if index is None or not self.figures_at(caption_box)[0]:
            return None
        box = self.boxes[index]
        aligned = abs(box[0] - caption_box[0]) <= _FLOAT_SPAN_TOLERANCE
        return index if aligned and not self.figures_at(box)[1] else None

    def legend(self, caption: int, caption_box: Box) -> list[int]:
        """The paragraphs directly under a figure's caption that go through its panels.

        Each opens with a letter in brackets. The first is (A), or follows a letter that
        the caption names, and they go up from there. Layout reads such a paragraph as a
        caption, a note or body text.
        """
        text = self.texts[caption]
        if opening_label(text, "figure") is None:
            return []
        found: list[int] = []
        last = max((letter.upper() for letter in re.findall(r"\(([A-Za-z])\)", text)), default="@")
        while (
            index := self.below(caption_box, _LEGEND_PARAGRAPH_RE.match, _SIDE_LABELS)
        ) is not None:
            letter = self.texts[index][1].upper()
            if letter <= last or (not found and ord(letter) != ord(last) + 1):
                break
            found.append(index)
            self.claimed.add(index)
            last, caption_box = letter, self.boxes[index]
        return found

    def note(self, caption: int, caption_box: Box, caption_text: str) -> int | None:
        """The note that explains a figure's caption: it is part of the legend.

        It stands directly under the caption and says so ("Note. Bars show …"), or
        layout took it for a float's note and the caption is a title without a full
        stop. Both can also stand at the figure under the title. (Under a
        table's caption comes the table.) A body region that is wider than the
        figure and its caption is a remark in the text.
        """
        if opening_label(self.texts[caption], "figure") is None:
            return None
        note = self.below(caption_box, _NOTE_RE.match, _SIDE_LABELS)
        if note is not None and self.labels[note] in _CONTENT_LABELS:
            above, below = self.adjoining(caption_box, caption_box, _FIGURE_LABELS)
            left, _, right, _ = functools.reduce(box_union, above + below, caption_box)
            box = self.boxes[note]
            if box[0] < left - _NOTE_MAX_OVERHANG or box[2] > right + _NOTE_MAX_OVERHANG:
                return None
        if note is None:
            note = self.note_under_figure(caption, caption_box)
        if note is None and not _TERMINAL_RE.search(caption_text):
            note = self.below(caption_box, lambda text: not printed_marker(text), _NOTE_LABELS)
            if note is None:
                note = self.note_at_figure(caption, caption_box)
        return note

    def continuations(self) -> dict[int, list[int]]:
        found: dict[int, list[int]] = {}
        for caption in self.captions:
            caption_box, caption_text = self.boxes[caption], self.texts[caption]
            if _is_continuation(caption_text):
                index = None
            else:
                index = self.beside(caption_box, caption_text)
            # A bare label ("FIGURE 1", "Figure 3.") is continued by its title
            # even though it may end in a full stop, and also where the title is
            # printed like a paragraph. A titled caption that
            # stops mid-sentence is continued only by a fragment that reads
            # on in lowercase; a capitalised line under it is a heading or
            # the next block ("Appendix E").
            if index is None and (
                is_bare_label(caption_text, "figure") or is_bare_label(caption_text, "table")
            ):
                index = self.below(caption_box)
                if index is None:
                    index = self.paragraph(caption)
            elif (
                index is None
                and not _is_continuation(caption_text)
                and not _TERMINAL_RE.search(caption_text)
            ):
                index = self.below(caption_box, _starts_lowercase)
            joined: list[int] = []
            while index is not None:
                joined.append(index)
                self.claimed.add(index)
                caption_box = box_union(caption_box, self.boxes[index])
                caption_text = self.texts[index]
                if len(joined) >= _MAX_CHAIN or _TERMINAL_RE.search(caption_text):
                    break
                index = self.below(caption_box, _starts_lowercase)
            legend = self.legend(caption, caption_box)
            if (
                not legend
                and (index := self.sentences(caption, caption_box, caption_text)) is not None
            ):
                joined.append(index)
                self.claimed.add(index)
                caption_box, caption_text = self.boxes[index], self.texts[index]
                legend = self.legend(caption, caption_box)
            if legend:
                joined += legend
                caption_box = self.boxes[legend[-1]]
                caption_text = self.texts[legend[-1]]
            note = self.note(caption, caption_box, caption_text)
            if note is not None:
                joined.append(note)
                self.claimed.add(note)
            if joined:
                found[caption] = joined
        return found
