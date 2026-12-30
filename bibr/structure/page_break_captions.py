"""Find the captions that a page break parts from their table or figure.

A manuscript can print "Table 3. Means" as the last line of a page and the table at the
top of the next one, or a figure at the foot of a page and its caption at the top of the
next one. Captions are matched page by page, so such a caption finds nothing on its own
page, and the table or figure stays without a label.

:func:`find_page_break_captions` runs before dispatch. It looks only at what stands
directly before and after a page break, in reading order. Whether the two belong together
is decided when both have found nothing on their own page
(``ParseMediaMixin._take_captions_at_page_breaks``).
"""

from __future__ import annotations

import itertools
import re
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field

from bibr.ocr.types import OcrRegionResult
from bibr.structure.float_labels import FloatKind, is_bare_label, opening_label

RegionKey = tuple[int, int]

_KINDS: dict[FloatKind, frozenset[str]] = {
    "table": frozenset({"table"}),
    "figure": frozenset({"image", "chart"}),
}
_FLOAT_LABELS = frozenset().union(*_KINDS.values())
# What the margins print, and the notes at the foot of a page: they stand between the last
# line of a page and the first line of the next one, and are part of neither.
_MARGIN_LABELS = frozenset(
    {"header", "footer", "number", "header_image", "footer_image", "aside_text", "footnote"}
)
# A line that can be the title under a bare label ("Table 5").
_TITLE_LABELS = frozenset({"text", "content", "abstract", "paragraph_title", "figure_title"})
# A longer text under a bare label is a paragraph of the paper.
_TITLE_MAX_CHARS = 600
_SHORT_TITLE_MAX_CHARS = 120
_TERMINAL_RE = re.compile(r"[.!?:][\"'”’)\]]*\s*$")
_NO_LETTERS_RE = re.compile(r"[\W\d_]+")


@dataclass(frozen=True)
class PageBreakCaption:
    """A caption at a page break, and the table or figure on the other side of it."""

    kind: FloatKind
    caption: RegionKey
    float_region: RegionKey
    # Does the caption stand on the page before the table or figure?
    comes_first: bool
    # Another caption right before it (or right after it, on the page behind). If that one
    # belongs to nothing either, the two are part of a list of captions.
    neighbour: RegionKey | None = None
    # Does a figure stand right below it, too? Then only the paper's other captions can tell
    # which of the two it names.
    contested: bool = False


@dataclass
class PageBreakCaptions:
    """The captions at page breaks, and the regions with the rest of their text."""

    captions: list[PageBreakCaption] = field(default_factory=list)
    titles: dict[RegionKey, list[RegionKey]] = field(default_factory=dict)


@dataclass
class _Line:
    """A region of a page that is neither empty nor printed in the margins."""

    key: RegionKey
    label: str
    text: str
    # What the regions print that already go on with this caption, such as its title.
    rest: str = ""

    def opens(self) -> FloatKind | None:
        """The kind of the table or figure whose caption opens here, if any."""
        if self.label in _FLOAT_LABELS:
            return None
        return next((kind for kind in _KINDS if opening_label(self.text, kind)), None)

    def is_bare(self) -> bool:
        return not self.rest and any(is_bare_label(self.text, kind) for kind in _KINDS)

    def can_be_title(self, labels: Collection[str] = _TITLE_LABELS) -> bool:
        return (
            self.label in labels
            and self.opens() is None
            and 3 <= len(self.text) <= _TITLE_MAX_CHARS
        )


def _own_heads(
    pages: Sequence[Sequence[OcrRegionResult]],
    text_of: Callable[[RegionKey], str],
    label_of: Callable[[OcrRegionResult], str],
) -> list[_Line | None]:
    """The lowest line in the head of each page that no other page has.

    A running title stands on many pages. The title of a figure on top of a page can look
    like one, but it stands there once.
    """
    heads = [
        [
            _Line((page_idx, region_idx), "header", text_of((page_idx, region_idx)).strip())
            for region_idx, region in enumerate(page)
            if label_of(region) == "header"
        ]
        for page_idx, page in enumerate(pages)
    ]
    # Without the page number.
    names = [
        [_NO_LETTERS_RE.sub(" ", line.text).strip().casefold() for line in page] for page in heads
    ]
    count = Counter(itertools.chain.from_iterable(names))
    return [
        next(
            (
                line
                for line, name in zip(reversed(page), reversed(own), strict=True)
                if name and count[name] == 1 and line.can_be_title({"header"})
            ),
            None,
        )
        for page, own in zip(heads, names, strict=True)
    ]


def find_page_break_captions(
    pages: Sequence[Sequence[OcrRegionResult]],
    text_of: Callable[[RegionKey], str],
    label_of: Callable[[OcrRegionResult], str],
    skip: Collection[RegionKey],
    continuations: Mapping[RegionKey, Sequence[RegionKey]],
    is_lost_table: Callable[[RegionKey], bool],
) -> PageBreakCaptions:
    """Find the captions whose table or figure stands on the other side of a page break.

    *text_of* gives a region's cleaned text, *label_of* its dispatch label, *skip* the
    regions that dispatch never parses as content (running heads, shadowed references),
    *continuations* the regions that go on with a caption, and *is_lost_table* whether a
    table region is too small to be kept, like the names of a table that a page break
    parts from its rows.
    """
    joined = {key for parts in continuations.values() for key in parts}

    def lines(page_idx: int) -> list[_Line]:
        found = []
        for region_idx, region in enumerate(pages[page_idx]):
            key = (page_idx, region_idx)
            label, text = label_of(region), text_of(key).strip()
            rest = " ".join(text_of(part).strip() for part in continuations.get(key, ()))
            line = _Line(key, label, text, rest.strip())
            if (
                key in skip
                or key in joined
                or not (text or label in _FLOAT_LABELS)
                or (label in _MARGIN_LABELS and line.opens() is None)
            ):
                continue
            found.append(line)
        return found

    result = PageBreakCaptions()
    read = [lines(page_idx) for page_idx in range(len(pages))]
    heads = _own_heads(pages, text_of, label_of)
    for (before, after), head in zip(itertools.pairwise(read), heads[1:], strict=True):
        for found in (_at_foot(before, after, head, is_lost_table), _on_top(before, after)):
            if found is None:
                continue
            caption, title = found
            result.captions.append(caption)
            if title:
                result.titles[caption.caption] = [
                    *continuations.get(caption.caption, ()),
                    *(line.key for line in title),
                ]
    return result


def _at_foot(
    before: list[_Line],
    after: list[_Line],
    head: _Line | None,
    is_lost_table: Callable[[RegionKey], bool],
) -> tuple[PageBreakCaption, list[_Line]] | None:
    """The caption that ends a page whose next page begins with a table or figure.

    *head* is the line over that table or figure if the layout model took it for a head.
    """
    end = len(before)
    while end and before[end - 1].label == "table" and is_lost_table(before[end - 1].key):
        end -= 1
    if not end:
        return None
    at = end - 1
    if before[at].opens() is None:
        # The title under a bare label, and perhaps the name of the first panel under that.
        at -= 1 if at and before[at - 1].opens() else 2
        if at < 0 or not before[at].is_bare():
            return None
    caption, title = before[at], before[at + 1 : end]
    if not all(line.can_be_title() for line in title) or (
        len(title) > 1 and any(len(line.text) > _SHORT_TITLE_MAX_CHARS for line in title)
    ):
        return None
    kind = caption.opens()
    if kind is None or (end < len(before) and kind != "table"):
        return None
    # The label right under a figure can be all that is printed there. What follows it is
    # the text of the paper then.
    whole = kind == "table" or not at or before[at - 1].label not in _KINDS[kind]
    if title and not whole:
        return None
    neighbour = before[at - 1].key if at and before[at - 1].opens() else None
    for line in after:
        if line.label in _KINDS[kind]:
            if whole and caption.is_bare() and not title and head is not None:
                title = [head]
            pair = PageBreakCaption(kind, caption.key, line.key, True, neighbour)
            return pair, title
        text = title[-1].text if title else caption.rest or caption.text
        if line.label in _FLOAT_LABELS or line.opens() is not None:
            return None
        if (
            whole
            and line.can_be_title()
            and (
                (caption.is_bare() and not title)
                or (line.text[:1].islower() and not _TERMINAL_RE.search(text))
            )
        ):
            title = [*title, line]
        elif line.label != "figure_title":
            return None
    return None


def _on_top(before: list[_Line], after: list[_Line]) -> tuple[PageBreakCaption, list[_Line]] | None:
    """The caption that begins a page whose page before ends with its table or figure."""
    kind = after[0].opens() if after else None
    if kind is None:
        return None
    caption, rest = after[0], [line for line in after[1:] if line.text != after[0].text]
    title = []
    if caption.is_bare() and rest and rest[0].can_be_title():
        title, rest = [rest[0]], rest[1:]
    # It can be the caption of what stands right below it. Under a bare label, any short
    # lines can part the two.
    following = next(
        (
            line
            for line in rest
            if line.label != "figure_title"
            and not (
                caption.is_bare()
                and line.can_be_title()
                and len(line.text) <= _SHORT_TITLE_MAX_CHARS
            )
        ),
        None,
    )
    contested = following is not None and following.label in _KINDS[kind]
    if contested and (kind == "table" or caption.is_bare()):
        return None
    last = next(
        (
            line
            for line in reversed(before)
            if (line.label != "figure_title" or line.opens())
            # A table without text is a panel of the figure.
            and (line.label != "table" or line.text or kind == "table")
        ),
        None,
    )
    if last is None or last.label not in _KINDS[kind]:
        return None
    neighbour = rest[0].key if rest and rest[0].opens() else None
    return PageBreakCaption(kind, caption.key, last.key, False, neighbour, contested), title
