"""A table the layout model boxed cell by cell, as formulas.

A table of values such as "0.78 ± 0.01" or "12.4ᵃ" can come back from the
layout model with no table region at all: every cell is a small formula box,
in rows under the table's caption. Read as they are labelled, the cells become
dozens of equations and the table is lost. :func:`recover_formula_grid_tables`
finds such a grid before the page is read and turns it back into one table
region, which the text-layer backend then rebuilds from the glyph positions
like any other table.

A grid is taken for a table only when all of this holds:

- it starts right under a table caption, or right under a table region (a
  further block of the table above);
- it has at least :data:`_MIN_CELLS` formula boxes, and at least
  :data:`_MIN_ROWS` rows hold two or more of them side by side, with most of
  the boxes in such rows. Display equations stand one to a row, so a
  derivation is never a grid;
- no other region (text, a formula number, a figure) sits among the boxes.

Coordinates are the 0..1000 layout space of the rendered page, y down.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from statistics import median
from typing import Any

_FORMULA_LABELS = frozenset({"formula", "display_formula", "inline_formula"})
_CAPTION_LABELS = frozenset({"figure_title", "table_title"})
# The label the dropped cell boxes take: a region the pipeline discards.
_DISCARD_LABEL = "aside_text"

_TABLE_CAPTION_RE = re.compile(
    r"^\s*(?:(?:supplementary|extended\s+data|supporting)\s+)?"
    r"(?:tab(?:le)?s?|tabelle|tableau|tabla|tabela)\.?\s*[\dA-Z]",
    re.IGNORECASE,
)

_MIN_CELLS = 8
_MIN_ROWS = 3
# Share of the boxes that must stand in a row with another box.
_MIN_SHARE_IN_ROWS = 0.6
# How far under its caption or the table above the first row may start.
_MAX_ANCHOR_GAP = 60.0
# How far outside the anchor's sides a cell's centre may sit.
_SIDE_MARGIN = 20.0

Box = tuple[float, float, float, float]


def _box(region: dict[str, Any]) -> Box | None:
    bbox = region.get("bbox_2d")
    if not bbox or len(bbox) < 4:
        return None
    x0, y0, x1, y1 = (float(v) for v in bbox[:4])
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _rows(boxes: Sequence[Box]) -> list[list[Box]]:
    """*boxes* grouped into rows by their vertical centres."""
    height = median(box[3] - box[1] for box in boxes)
    rows: list[list[Box]] = []
    centre = 0.0
    for box in sorted(boxes, key=lambda b: (b[1] + b[3]) / 2.0):
        cy = (box[1] + box[3]) / 2.0
        if rows and cy - centre <= 0.6 * height:
            rows[-1].append(box)
            centre += (cy - centre) / len(rows[-1])
        else:
            rows.append([box])
            centre = cy
    return rows


def _is_grid(boxes: Sequence[Box]) -> bool:
    if len(boxes) < _MIN_CELLS:
        return False
    shared = [row for row in _rows(boxes) if len(row) >= 2]
    return len(shared) >= _MIN_ROWS and sum(len(row) for row in shared) >= _MIN_SHARE_IN_ROWS * len(
        boxes
    )


def may_hold_formula_grid(regions: Sequence[dict[str, Any]]) -> bool:
    """Whether a page's *regions* have enough formula boxes, and an anchor, for a grid.

    A cheap test for the caller, which must load the page's glyph boxes
    before a grid on it can be rebuilt as a table.
    """
    formulas = 0
    anchored = False
    for region in regions:
        label = region.get("label")
        if label in _FORMULA_LABELS:
            formulas += 1
        elif label == "table" or label in _CAPTION_LABELS:
            anchored = True
    return anchored and formulas >= _MIN_CELLS


def recover_formula_grid_tables(
    regions: list[dict[str, Any]],
    read_text: Callable[[Sequence[float]], str],
    glyphs: Sequence[tuple[str, Sequence[float]]] = (),
) -> int:
    """Turn each grid of formula boxes under a table caption into one table region.

    *regions* is one page's layout regions and is changed in place: the first
    box of a grid becomes the table, with the grid's box widened to its
    anchor, and the other boxes become regions the pipeline discards.
    *read_text* reads the page's text inside a box; it is asked only for
    captions. *glyphs* are the page's characters with their boxes: row labels
    are plain text, which the layout model leaves outside every box when it
    takes the cells for formulas, so the table is widened to the unboxed text
    beside its rows. Returns the number of tables made.
    """
    cells = [
        (region, box)
        for region in regions
        if region.get("label") in _FORMULA_LABELS and (box := _box(region)) is not None
    ]
    if len(cells) < _MIN_CELLS:
        return 0
    others = [
        (region, box)
        for region in regions
        if region.get("label") not in _FORMULA_LABELS and (box := _box(region)) is not None
    ]
    made = 0
    taken: set[int] = set()
    for anchor, (ax0, _ay0, ax1, ay1) in sorted(others, key=lambda item: item[1][1]):
        label = anchor.get("label")
        if label != "table" and not (
            label in _CAPTION_LABELS and _TABLE_CAPTION_RE.match(read_text(anchor["bbox_2d"]))
        ):
            continue
        # The band under the anchor ends at the next region in its column.
        below = [
            box
            for region, box in others
            if region is not anchor and box[1] >= ay1 - 2.0 and min(box[2], ax1) > max(box[0], ax0)
        ]
        stop = min(below, key=lambda box: box[1], default=None)
        floor = stop[1] if stop is not None else 1000.0
        column = [
            (region, box)
            for region, box in cells
            if id(region) not in taken
            and (box[1] + box[3]) / 2.0 >= ay1
            and ax0 - _SIDE_MARGIN <= (box[0] + box[2]) / 2.0 <= ax1 + _SIDE_MARGIN
        ]
        grid = [(region, box) for region, box in column if (box[1] + box[3]) / 2.0 <= floor]
        boxes = [box for _region, box in grid]
        if not _is_grid(boxes) or min(box[1] for box in boxes) - ay1 > _MAX_ANCHOR_GAP:
            continue
        if stop is not None:
            # A region with formula boxes on both sides stands among them
            # (a formula number, a line of text): these are no cells.
            reach = stop[3] + 2.0 * median(box[3] - box[1] for box in boxes)
            if any(floor < (box[1] + box[3]) / 2.0 and box[1] <= reach for _region, box in column):
                continue
        cells_box = (
            min(box[0] for box in boxes),
            min(box[1] for box in boxes),
            max(box[2] for box in boxes),
            max(box[3] for box in boxes),
        )
        x0, x1 = _with_row_labels(
            min(ax0, cells_box[0]),
            max(ax1, cells_box[2]),
            cells_box,
            glyphs,
            [box for region, box in others if region is not anchor],
        )
        y0 = ay1 + 1.0
        y1 = min(floor - 1.0, cells_box[3] + 2.0)
        if any(
            region is not anchor
            and x0 <= (box[0] + box[2]) / 2.0 <= x1
            and y0 <= (box[1] + box[3]) / 2.0 <= y1
            for region, box in others
        ):
            continue
        first, *rest = (region for region, _box in grid)
        _reset(first, label="table", task_type="table")
        first["bbox_2d"] = [round(x0), round(y0), round(x1), round(y1)]
        for region in rest:
            _reset(region, label=_DISCARD_LABEL, task_type="abandon")
        taken.update(id(region) for region, _box in grid)
        made += 1
    return made


def _with_row_labels(
    x0: float,
    x1: float,
    cells: Box,
    glyphs: Sequence[tuple[str, Sequence[float]]],
    owned: Sequence[Box],
) -> tuple[float, float]:
    """The sides *x0*, *x1* moved out to the unboxed text beside the rows of *cells*.

    Only text level with the rows counts, no further out than the grid is
    wide, and only text no other region holds: a neighbouring column's
    paragraph stays where it is.
    """
    cx0, cy0, cx1, cy1 = cells
    reach = cx1 - cx0
    left, right = x0, x1
    for char, (gx0, gy0, gx1, gy1) in glyphs:
        if char.isspace():
            continue
        x, y = (gx0 + gx1) / 2.0, (gy0 + gy1) / 2.0
        if not cy0 <= y <= cy1 or x0 <= x <= x1 or not cx0 - reach <= x <= cx1 + reach:
            continue
        if any(box[0] <= x <= box[2] and box[1] <= y <= box[3] for box in owned):
            continue
        left, right = min(left, gx0), max(right, gx1)
    return left, right


def _reset(region: dict[str, Any], *, label: str, task_type: str) -> None:
    """Make *region* a fresh region of another kind, as layout would have returned it."""
    for key in [key for key in region if key not in {"index", "score", "read_order", "bbox_2d"}]:
        del region[key]
    region["label"] = label
    region["task_type"] = task_type
