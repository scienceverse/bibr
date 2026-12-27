"""Find figure regions that belong to one explicit caption on a PDF page.

Geometry is optional in OCR and in the caption receipt. Only regions with
a known page and box take part here. The parser owns the figures and
applies the groups in reading order before matching the remaining captions.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import NamedTuple

from bibr.paper_contents import CaptionCandidate, PaperFigure
from bibr.structure.caption_matcher import Box, _horizontal_overlap, printed_side

# Distances in 0..1000 layout coordinates.
_SEED_GAP = 60.0
_GROW_GAP = 100.0
_LABEL_MARGIN = 30.0


# Where a figure lies from its caption, by the side the page prints captions on.
_FIGURE_SIDES = {"caption_after": ("above",), "caption_before": ("below",)}


class _Anchor(NamedTuple):
    caption: CaptionCandidate
    page: int
    box: Box
    sides: tuple[str, ...] = ("above", "below")


def single_figure_regions(figures: list[PaperFigure]) -> Iterator[tuple[PaperFigure, int, Box]]:
    """Yield the geometry of figures that have not already been grouped."""
    for figure in figures:
        if len(figure.parts) == 1:
            part = figure.parts[0]
            if part.page_number is not None and part.bbox is not None:
                yield figure, part.page_number, part.bbox


def _located(captions: list[CaptionCandidate]) -> list[_Anchor]:
    return [
        _Anchor(item, item.page_number, item.bbox)
        for item in captions
        if item.page_number is not None and item.bbox is not None
    ]


def _side_gap(box: Box, caption: Box, side: str) -> float | None:
    """Gap to a caption above or below a figure, allowing a small overlap."""
    if side == "above":
        return caption[1] - box[3] if box[3] <= caption[1] + 8 else None
    return box[1] - caption[3] if box[1] >= caption[3] - 8 else None


def _beside_gap(box: Box, caption: Box, reach: float = _SEED_GAP) -> float | None:
    """Gap to a side legend that overlaps the figure vertically."""
    height = max(0.0, min(box[3], caption[3]) - max(box[1], caption[1]))
    if height < 0.5 * max(1.0, caption[3] - caption[1]):
        return None
    gap = max(caption[0] - box[2], box[0] - caption[2])
    return gap if 0 <= gap <= reach else None


def _nearest_caption(box: Box, page: int, captions: list[_Anchor]) -> str | None:
    """Keep the original candidate order for ties, including overlapping captions."""
    best: tuple[float, str] | None = None
    for candidate, number, bounds, sides in captions:
        if number != page:
            continue
        if _horizontal_overlap(box, bounds) < 0.2:
            gap = _beside_gap(box, bounds)
            if gap is None:
                continue
        else:
            gaps = (_side_gap(box, bounds, side) for side in sides)
            gap = next((gap for gap in gaps if gap is not None), None)
        distance = float("inf") if gap is None else gap
        if best is None or distance < best[0]:
            best = (distance, candidate.caption_id)
    return best[1] if best else None


def _stacked(anchor: _Anchor, other: _Anchor, group: Box, side: str) -> bool:
    """Whether two captions sit together on the same side of one group."""
    if other.caption is anchor.caption or other.page != anchor.page:
        return False
    box = other.box
    if _horizontal_overlap(box, group) < 0.2:
        return False
    same_side = group[3] <= box[1] + 8 if side == "above" else group[1] >= box[3] - 8
    gap = max(0.0, max(box[1], anchor.box[1]) - min(box[3], anchor.box[3]))
    return same_side and gap <= _SEED_GAP


def _union(cluster: list[tuple[PaperFigure, Box]]) -> Box:
    return (
        min(box[0] for _, box in cluster),
        min(box[1] for _, box in cluster),
        max(box[2] for _, box in cluster),
        max(box[3] for _, box in cluster),
    )


def _cluster(
    pool: list[tuple[PaperFigure, Box]],
    caption: Box,
    barriers: list[Box],
    sides: tuple[str, ...],
) -> tuple[list[PaperFigure], Box, str] | None:
    """Seed on the first of *sides* that has a figure. Expand on that same side."""

    def blocked(first: Box, second: Box) -> bool:
        low, high = min(first[3], second[3]), max(first[1], second[1])
        if high <= low:
            return False
        span = (min(first[0], second[0]), 0.0, max(first[2], second[2]), 0.0)
        return any(
            other[1] >= low - 2 and other[3] <= high + 2 and _horizontal_overlap(other, span) >= 0.3
            for other in barriers
        )

    for side in sides:
        cluster = [
            (figure, box)
            for figure, box in pool
            if (gap := _side_gap(box, caption, side)) is not None
            and gap <= _SEED_GAP
            and _horizontal_overlap(box, caption) >= 0.2
            and not blocked(box, caption)
        ]
        if cluster:
            break
    else:
        return None

    # Recompute the union after each pass so membership is independent of
    # the order in which the remaining regions expand the current bounds.
    figures = [figure for figure, _ in cluster]
    while True:
        union = _union(cluster)
        size = len(cluster)
        for figure, box in pool:
            if figure in figures or _side_gap(box, caption, side) is None:
                continue
            vertical_gap = max(0.0, max(box[1], union[1]) - min(box[3], union[3]))
            horizontal_gap = max(0.0, max(box[0], union[0]) - min(box[2], union[2]))
            if (
                vertical_gap <= _GROW_GAP
                and horizontal_gap <= _GROW_GAP
                and not blocked(box, union)
            ):
                cluster.append((figure, box))
                figures.append(figure)
        if len(cluster) == size:
            return figures, union, side


def figure_groups(
    figures: list[PaperFigure],
    captions: list[CaptionCandidate],
    rivals: list[CaptionCandidate],
    body_boxes: dict[int, list[Box]],
    taken: dict[str, int],
) -> Iterator[tuple[CaptionCandidate, list[PaperFigure], Box]]:
    """Yield a caption, its figures and the area that can contain panel labels.

    Captions already assigned and captions for other kinds of floats can
    block an intervening region even though they cannot start a group.
    """
    anchors = _located(captions)
    boxes = [(page, box) for _, page, box in single_figure_regions(figures)]
    for index, anchor in enumerate(anchors):
        side = printed_side(
            anchor.box,
            [other.box for other in anchors if other.page == anchor.page],
            [box for page, box in boxes if page == anchor.page],
        )
        if side is not None:
            anchors[index] = anchor._replace(sides=_FIGURE_SIDES[side])
    free = sorted(
        (item for item in anchors if item.caption.caption_id not in taken),
        key=lambda item: item.caption.source_index,
    )
    if not free:
        return
    all_captions = anchors + _located(rivals)
    used = set(taken.values())
    regions = [
        (figure, page, box, _nearest_caption(box, page, all_captions))
        for figure, page, box in single_figure_regions(figures)
        if id(figure) not in used
    ]
    for anchor in free:
        pool = [
            (figure, box)
            for figure, page, box, preferred in regions
            if id(figure) not in used
            and page == anchor.page
            and preferred in (None, anchor.caption.caption_id)
        ]
        if not pool:
            continue
        barriers = [
            *body_boxes.get(anchor.page, []),
            *(
                item.box
                for item in all_captions
                if item.page == anchor.page and item.caption is not anchor.caption
            ),
        ]
        result = _cluster(pool, anchor.box, barriers, anchor.sides)
        if result is None:
            continue
        cluster, union, side = result
        if any(
            _stacked(anchor, other, union, side)
            # A caption printed beside a figure is that figure's.
            and all(
                _beside_gap(box, other.box, _GROW_GAP) is None
                for page, box in boxes
                if page == anchor.page
            )
            for other in anchors
        ):
            # A legend list beside a block does not identify which panel
            # belongs to which caption. Leave it to the global matcher.
            continue
        used.update(id(item) for item in cluster)
        # Panel labels between the group and the caption count too.
        reach = (
            union[0] - _LABEL_MARGIN,
            (min(union[1], anchor.box[3]) if side == "below" else union[1]) - _LABEL_MARGIN,
            union[2] + _LABEL_MARGIN,
            (max(union[3], anchor.box[1]) if side == "above" else union[3]) + _LABEL_MARGIN,
        )
        yield anchor.caption, cluster, reach
