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

import logging
import re
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from statistics import median
from typing import Any

logger = logging.getLogger(__name__)

_FORMULA_LABELS = frozenset({"formula", "display_formula", "inline_formula"})
_CAPTION_LABELS = frozenset({"figure_title", "table_title", "header"})
_FOOTNOTE_LABELS = frozenset({"vision_footnote", "footnote", "table_footnote"})
# The label the dropped cell boxes take: a region the pipeline discards.
_DISCARD_LABEL = "aside_text"

# Formula/text-reading keys cleared when a proposal commits as a table or discard.
# Page-geometry and identity keys (``index``, ``score``, ``read_order``,
# ``bbox_2d``, ``_page_w``, ``_page_h``, ``_bbox_pdf_pts``, etc.) stay intact.
_FORMULA_STATE_KEYS = frozenset(
    {
        "content",
        "_native_text_used",
        "_formula_source",
        "_text_layer_kind",
        "_text_layer_formula_plain",
        "_private_use_dropped",
        "_private_use_inside",
        "_unmapped_glyphs",
        "_native_gate",
        "_text_layer_unread",
        "_styled",
        "_text_layer_table",
        "_text_layer_table_rows",
        "_text_layer_table_header_rows",
        "_text_layer_table_doubtful",
        "_text_layer_table_tsr_meta",
    }
)

_TABLE_CAPTION_RE = re.compile(
    r"^\s*(?:(?:supplementary|supplemental|extended\s+data|supporting)\s+)?"
    r"(?:(?:tables?|tbl\.?|tabella|tabelle|tabela|tabell|tabel|tableau|tabla)(?![A-Za-z])\s*"
    r"|tab\.\s*|tab\s+(?=\d))"
    r"(?:[Ss]\s?|[A-Za-z][.-]?)?(?:\d+(?:\.\d+)*|(?-i:[IVXLCDM]+|[A-Z])(?![A-Za-z0-9]))"
    r"(?:\s*(?:$|[.:|—–\-(\[]|(?-i:[A-Z]\w|\d)))",
    re.IGNORECASE,
)

# An independent algebraic equation cell (e.g. ``x1 = a + b``, ``f(x) = 2x + 3``,
# ``E = mc^2``), as distinct from a scalar statistic like ``p = 0.05`` or ``n = 12``.
_ALGEBRAIC_EQ_RE = re.compile(r"^\s*[^=]*[A-Za-z\u0370-\u03ff][^=]*=\s*(?P<rhs>.+?)\s*$")
_ALGEBRAIC_RHS_OPERATOR_RE = re.compile(r"[+\-\u2212*/^×÷]")
_LETTER_RE = re.compile(r"[A-Za-z\u0370-\u03ff]")

_MIN_CELLS = 8
_MIN_ROWS = 3
# Share of the boxes that must stand in a row with another box.
_MIN_SHARE_IN_ROWS = 0.6
# How far under its caption or the table above the first row may start.
_MAX_ANCHOR_GAP = 60.0
# How far outside the anchor's sides a cell's centre may sit.
_SIDE_MARGIN = 20.0
# Horizontal reach beside the grid where a ``formula_number`` still belongs to its rows.
_FORMULA_NUMBER_SIDE_REACH = 80.0

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class FormulaGridProposal:
    """Provisional, reversible table proposal built from a grid of formula boxes.

    ``originals`` snapshots every candidate region before any mutation so
    rejection, exceptions, or a failed page verdict leave all formulas untouched.
    """

    anchor_index: int
    cell_indices: tuple[int, ...]
    originals: tuple[dict[str, Any], ...]
    table_bbox: list[int]
    candidate_region: dict[str, Any]
    stop_index: int | None = None


def _is_table_caption(text: str) -> bool:
    return bool(text and _TABLE_CAPTION_RE.match(text))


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


def _has_repeated_columns(shared_rows: Sequence[Sequence[Box]]) -> bool:
    """Whether *shared_rows* align vertically into at least two repeated column bands."""
    entries = sorted(
        ((box[0], box[2], row_idx) for row_idx, row in enumerate(shared_rows) for box in row),
        key=lambda item: (item[0], item[1]),
    )
    if not entries:
        return False
    band_end = entries[0][1]
    band_rows: set[int] = {entries[0][2]}
    repeated_cols = 0
    for x0, x1, row_idx in entries[1:]:
        if x0 < band_end:
            band_end = max(band_end, x1)
            band_rows.add(row_idx)
        else:
            if len(band_rows) >= 2:
                repeated_cols += 1
            band_end = x1
            band_rows = {row_idx}
    if len(band_rows) >= 2:
        repeated_cols += 1
    return repeated_cols >= 2


def _is_grid(boxes: Sequence[Box]) -> bool:
    if len(boxes) < _MIN_CELLS:
        return False
    shared = [row for row in _rows(boxes) if len(row) >= 2]
    return (
        len(shared) >= _MIN_ROWS
        and sum(len(row) for row in shared) >= _MIN_SHARE_IN_ROWS * len(boxes)
        and _has_repeated_columns(shared)
    )


def _is_algebraic_equation_cell(text: str) -> bool:
    match = _ALGEBRAIC_EQ_RE.match(text)
    if match is None:
        return False
    rhs = match.group("rhs")
    letters = _LETTER_RE.findall(rhs)
    if not letters:
        return False
    return bool(_ALGEBRAIC_RHS_OPERATOR_RE.search(rhs)) or len(letters) >= 2


def _is_matrix_of_equations(grid: Sequence[Sequence[str]]) -> bool:
    """True when *grid* is predominantly a multi-column matrix of algebraic equations."""
    ncols = max((len(row) for row in grid), default=0)
    if ncols < 2:
        return False
    col_eq_counts = [0] * ncols
    non_empty = 0
    eq_cells = 0
    for row in grid:
        for col_idx, cell in enumerate(row):
            stripped = str(cell).strip()
            if not stripped:
                continue
            non_empty += 1
            if _is_algebraic_equation_cell(stripped):
                eq_cells += 1
                col_eq_counts[col_idx] += 1
    if non_empty < _MIN_CELLS:
        return False
    eq_cols = sum(1 for count in col_eq_counts if count >= 2)
    return eq_cols >= 2 and eq_cells >= 0.6 * non_empty


def is_valid_formula_grid_table(grid: Sequence[Sequence[str]]) -> bool:
    """Validate that a rebuilt candidate table has real repeated row/column content."""
    if len(grid) < _MIN_ROWS:
        return False
    ncols = max((len(row) for row in grid), default=0)
    if ncols < 2:
        return False
    rows_with_multi = sum(1 for row in grid if sum(1 for c in row if str(c).strip()) >= 2)
    if rows_with_multi < 2:
        return False
    col_non_empty = [
        sum(1 for row in grid if col_idx < len(row) and str(row[col_idx]).strip())
        for col_idx in range(ncols)
    ]
    if sum(1 for count in col_non_empty if count >= 2) < 2:
        return False
    readable_chars = sum(
        sum(1 for ch in str(cell) if not ch.isspace()) for row in grid for cell in row
    )
    if readable_chars < _MIN_CELLS:
        return False
    return not _is_matrix_of_equations(grid)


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
            if label == "header":
                content = region.get("content")
                if isinstance(content, str) and content.strip() and not _is_table_caption(content):
                    continue
            anchored = True
    return anchored and formulas >= _MIN_CELLS


def _candidate_table_region(original: dict[str, Any], table_bbox: list[int]) -> dict[str, Any]:
    """Provisional table region built from *original* without mutating it."""
    candidate = {
        key: deepcopy(value) for key, value in original.items() if key not in _FORMULA_STATE_KEYS
    }
    candidate["label"] = "table"
    candidate["task_type"] = "table"
    candidate["bbox_2d"] = list(table_bbox)
    return candidate


def _discarded_region(original: dict[str, Any]) -> dict[str, Any]:
    """Abandoned sibling region preserving non-formula identity and page geometry keys."""
    discarded = {
        key: deepcopy(value) for key, value in original.items() if key not in _FORMULA_STATE_KEYS
    }
    discarded["label"] = _DISCARD_LABEL
    discarded["task_type"] = "abandon"
    return discarded


def propose_formula_grid_tables(
    regions: Sequence[dict[str, Any]],
    read_text: Callable[[Sequence[float]], str],
    glyphs: Sequence[tuple[str, Sequence[float]]] = (),
) -> list[FormulaGridProposal]:
    """Build provisional, read-only table proposals for candidate formula grids on a page.

    Does not mutate *regions* or any dict in *regions*. Callers validate each
    proposal (e.g. table reconstruction and page checks) before calling
    :func:`commit_formula_grid_proposal`.
    """
    cells = [
        (idx, region, box)
        for idx, region in enumerate(regions)
        if region.get("label") in _FORMULA_LABELS and (box := _box(region)) is not None
    ]
    if len(cells) < _MIN_CELLS:
        return []
    others = [
        (idx, region, box)
        for idx, region in enumerate(regions)
        if region.get("label") not in _FORMULA_LABELS and (box := _box(region)) is not None
    ]
    formula_numbers = [
        box for _idx, region, box in others if region.get("label") == "formula_number"
    ]
    proposals: list[FormulaGridProposal] = []
    for anchor_idx, anchor, (ax0, _ay0, ax1, ay1) in sorted(others, key=lambda item: item[2][1]):
        label = anchor.get("label")
        if label != "table" and not (
            label in _CAPTION_LABELS and _is_table_caption(read_text(anchor["bbox_2d"]))
        ):
            continue
        # The band under the anchor ends at the next region in its column.
        below = [
            (idx, region, box)
            for idx, region, box in others
            if idx != anchor_idx and box[1] >= ay1 - 2.0 and min(box[2], ax1) > max(box[0], ax0)
        ]
        stop_item = min(below, key=lambda item: item[2][1], default=None)
        stop_idx = stop_item[0] if stop_item is not None else None
        stop_region = stop_item[1] if stop_item is not None else None
        stop = stop_item[2] if stop_item is not None else None
        floor = stop[1] if stop is not None else 1000.0
        column = [
            (idx, region, box)
            for idx, region, box in cells
            if (box[1] + box[3]) / 2.0 >= ay1
            and ax0 - _SIDE_MARGIN <= (box[0] + box[2]) / 2.0 <= ax1 + _SIDE_MARGIN
        ]
        grid = [
            (idx, region, box) for idx, region, box in column if (box[1] + box[3]) / 2.0 <= floor
        ]
        boxes = [box for _idx, _region, box in grid]
        if not _is_grid(boxes) or min(box[1] for box in boxes) - ay1 > _MAX_ANCHOR_GAP:
            continue
        if (
            stop is not None
            and stop_region is not None
            and stop_region.get("label") not in _FOOTNOTE_LABELS
        ):
            # A region with formula boxes on both sides stands among them
            # (a formula number, a line of text): these are no cells.
            # Footnotes legitimately end a table, so a body equation below a
            # footnote does not invalidate the grid above it.
            reach = stop[3] + 2.0 * median(box[3] - box[1] for box in boxes)
            if any(
                floor < (box[1] + box[3]) / 2.0 and box[1] <= reach for _idx, _region, box in column
            ):
                continue
        cells_box = (
            min(box[0] for box in boxes),
            min(box[1] for box in boxes),
            max(box[2] for box in boxes),
            max(box[3] for box in boxes),
        )
        # Numbered equations in the same horizontal band are never a table grid,
        # even when the equation number sits in the right margin outside the caption box.
        if any(
            cells_box[1] - 4.0 <= (fbox[1] + fbox[3]) / 2.0 <= cells_box[3] + 4.0
            and cells_box[0] - _FORMULA_NUMBER_SIDE_REACH
            <= (fbox[0] + fbox[2]) / 2.0
            <= max(ax1, cells_box[2]) + _FORMULA_NUMBER_SIDE_REACH
            for fbox in formula_numbers
        ):
            continue
        x0, x1 = _with_row_labels(
            min(ax0, cells_box[0]),
            max(ax1, cells_box[2]),
            cells_box,
            glyphs,
            [box for idx, _region, box in others if idx != anchor_idx],
        )
        y0 = ay1 + 1.0
        y1 = min(floor - 1.0, cells_box[3] + 2.0)
        if any(
            idx != anchor_idx
            and x0 <= (box[0] + box[2]) / 2.0 <= x1
            and y0 <= (box[1] + box[3]) / 2.0 <= y1
            for idx, _region, box in others
        ):
            continue
        table_bbox = [round(x0), round(y0), round(x1), round(y1)]
        if table_bbox[2] <= table_bbox[0] or table_bbox[3] <= table_bbox[1]:
            continue
        cell_indices = tuple(idx for idx, _region, _box in grid)
        originals = tuple(deepcopy(region) for _idx, region, _box in grid)
        candidate = _candidate_table_region(originals[0], table_bbox)
        proposals.append(
            FormulaGridProposal(
                anchor_index=anchor_idx,
                cell_indices=cell_indices,
                originals=originals,
                table_bbox=table_bbox,
                candidate_region=candidate,
                stop_index=stop_idx,
            )
        )
    return proposals


def commit_formula_grid_proposal(
    regions: list[dict[str, Any]],
    proposal: FormulaGridProposal,
    *,
    table_region: dict[str, Any] | None = None,
) -> None:
    """Commit a validated *proposal* onto *regions* in place."""
    first_idx, *rest_indices = proposal.cell_indices
    chosen = proposal.candidate_region if table_region is None else table_region
    regions[first_idx].clear()
    regions[first_idx].update(deepcopy(chosen))
    for idx, orig in zip(rest_indices, proposal.originals[1:], strict=True):
        regions[idx].clear()
        regions[idx].update(_discarded_region(orig))


def rollback_formula_grid_proposals(
    regions: list[dict[str, Any]],
    proposals: Sequence[FormulaGridProposal],
) -> None:
    """Restore every original formula region snapshot for *proposals* in place."""
    for proposal in reversed(proposals):
        for idx, orig in zip(proposal.cell_indices, proposal.originals, strict=True):
            regions[idx].clear()
            regions[idx].update(deepcopy(orig))


def recover_formula_grid_tables(
    regions: list[dict[str, Any]],
    read_text: Callable[[Sequence[float]], str],
    glyphs: Sequence[tuple[str, Sequence[float]]] = (),
    *,
    validate: Callable[[dict[str, Any], list[dict[str, Any]]], bool] | None = None,
    committed: list[FormulaGridProposal] | None = None,
) -> int:
    """Turn each validated grid of formula boxes under a table caption into one table region.

    *regions* is one page's layout regions and is modified only after a
    proposal passes validation (when *validate* is supplied). If *validate*
    returns ``False`` or raises, all original formula dicts remain untouched
    and their indices stay unconsumed so a later non-failing proposal can still
    be evaluated. *committed*, when provided, collects each committed
    :class:`FormulaGridProposal` so callers can roll back on a failed page gate.
    Returns the number of tables committed.
    """
    proposals = propose_formula_grid_tables(regions, read_text, glyphs)
    if not proposals:
        return 0
    made = 0
    taken: set[int] = set()
    for proposal in proposals:
        if any(idx in taken for idx in proposal.cell_indices):
            continue
        candidate = deepcopy(proposal.candidate_region)
        if validate is not None:
            provisional_regions = list(regions)
            provisional_regions[proposal.cell_indices[0]] = candidate
            for idx, orig in zip(proposal.cell_indices[1:], proposal.originals[1:], strict=True):
                provisional_regions[idx] = _discarded_region(orig)
            try:
                ok = bool(validate(candidate, provisional_regions))
            except Exception:  # noqa: BLE001 - failed validation must leave all formulas untouched
                logger.warning(
                    "Provisional formula-grid table rebuild failed; keeping original formulas",
                    exc_info=True,
                )
                ok = False
            if not ok:
                continue
        commit_formula_grid_proposal(regions, proposal, table_region=candidate)
        taken.update(proposal.cell_indices)
        if committed is not None:
            committed.append(proposal)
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
