"""Pure deterministic scoring and document-wide caption ownership."""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from bibr.paper_contents import CaptionAssignment, CaptionCandidate
from bibr.structure.float_labels import (
    FIGURE_WORD,
    LABEL,
    OTHER_FIGURE_WORD,
    OTHER_TABLE_WORD,
    SUPPLEMENT_WORD,
    TABLE_WORD,
    FloatKind,
    caption_label,
    normalize_label,
    reserved_numeric_id,
    roman_value,
)

Box = tuple[float, float, float, float]

_NUMBERED_CAPTION_RE = re.compile(
    rf"^(?:{SUPPLEMENT_WORD})?(?:{FIGURE_WORD}|{TABLE_WORD}|{OTHER_FIGURE_WORD}|{OTHER_TABLE_WORD})"
    rf"\s*(?P<number>{LABEL})(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def _roman_value(value: str) -> int | None:
    return roman_value(value)


def _caption_kind(object_type: str) -> FloatKind:
    return "table" if object_type == "table" else "figure"


def _caption_printed_label(caption: CaptionCandidate) -> str | None:
    return caption_label(caption.text, _caption_kind(caption.object_type))


def _caption_numeric_id(caption: CaptionCandidate) -> int | None:
    return reserved_numeric_id(caption.text, _caption_kind(caption.object_type), allow_roman=True)


@dataclass(frozen=True)
class CaptionTarget:
    """A physical/logical media object eligible to own one caption."""

    object_id: str
    object_type: str
    page_number: int | None
    bbox: tuple[float, float, float, float] | None
    source_index: int


@dataclass(frozen=True)
class _ScoredEdge:
    score: float
    reasons: tuple[str, ...]


def _horizontal_overlap(
    left: tuple[float, float, float, float], right: tuple[float, float, float, float]
) -> float:
    overlap = max(0.0, min(left[2], right[2]) - max(left[0], right[0]))
    denominator = max(1.0, min(left[2] - left[0], right[2] - right[0]))
    return overlap / denominator


def _vertical_overlap(
    left: tuple[float, float, float, float], right: tuple[float, float, float, float]
) -> float:
    overlap = max(0.0, min(left[3], right[3]) - max(left[1], right[1]))
    denominator = max(1.0, min(left[3] - left[1], right[3] - right[1]))
    return overlap / denominator


def _horizontal_gap(
    left: tuple[float, float, float, float], right: tuple[float, float, float, float]
) -> float:
    if left[2] <= right[0]:
        return right[0] - left[2]
    if right[2] <= left[0]:
        return left[0] - right[2]
    return 0.0


def _vertical_gap(
    caption: tuple[float, float, float, float],
    target: tuple[float, float, float, float],
    page_delta: int,
) -> tuple[float, str]:
    if page_delta == 1:
        return max(0.0, 1000.0 - caption[3]) + max(0.0, target[1]), "caption_before"
    if page_delta == -1:
        return max(0.0, 1000.0 - target[3]) + max(0.0, caption[1]), "caption_after"
    if caption[3] <= target[1]:
        return target[1] - caption[3], "caption_before"
    if target[3] <= caption[1]:
        return caption[1] - target[3], "caption_after"
    return 0.0, "vertical_overlap"


def box_gap(left: Box, right: Box) -> float:
    """Distance between two boxes on a page; zero when they overlap."""
    return math.hypot(_vertical_gap(left, right, 0)[0], _horizontal_gap(left, right))


def box_union(left: Box, right: Box) -> Box:
    """The smallest box that holds both."""
    return (
        min(left[0], right[0]),
        min(left[1], right[1]),
        max(left[2], right[2]),
        max(left[3], right[3]),
    )


def printed_side(box: Box, captions: list[Box], figures: list[Box]) -> str | None:
    """Where the captions printed in one column with *box* stand, if that shows.

    Captions and figures take turns down a page. A figure over the first caption
    and none under the last means that each caption is under its figure
    ("caption_after"); the other way round, each is over it ("caption_before").
    """
    column = sorted((c for c in captions if _horizontal_overlap(c, box) >= 0.2), key=lambda c: c[1])
    in_column = [f for f in figures if any(_horizontal_overlap(f, c) >= 0.2 for c in column)]

    def figure_between(top: float, bottom: float) -> bool:
        return any(f[1] >= top - 8 and f[3] <= bottom + 8 for f in in_column)

    if len(column) < 2 or not all(
        figure_between(upper[3], lower[1]) for upper, lower in itertools.pairwise(column)
    ):
        return None
    over, under = figure_between(0, column[0][1]), figure_between(column[-1][3], math.inf)
    if over == under:
        return None
    return "caption_after" if over else "caption_before"


def _intervening_count(
    caption: CaptionCandidate, target: CaptionTarget, targets: tuple[CaptionTarget, ...]
) -> int:
    if caption.bbox is None or target.bbox is None or caption.page_number != target.page_number:
        return 0
    caption_y = (caption.bbox[1] + caption.bbox[3]) / 2
    target_y = (target.bbox[1] + target.bbox[3]) / 2
    low, high = sorted((caption_y, target_y))
    count = 0
    for other in targets:
        if (
            other.object_id == target.object_id
            or other.object_type != target.object_type
            or other.page_number != target.page_number
            or other.bbox is None
        ):
            continue
        other_y = (other.bbox[1] + other.bbox[3]) / 2
        if low < other_y < high and _horizontal_overlap(caption.bbox, other.bbox) >= 0.2:
            count += 1
    return count


def _has_horizontal_intervening_target(
    caption: CaptionCandidate, target: CaptionTarget, targets: tuple[CaptionTarget, ...]
) -> bool:
    if caption.bbox is None or target.bbox is None or caption.page_number != target.page_number:
        return False
    caption_x = (caption.bbox[0] + caption.bbox[2]) / 2
    target_x = (target.bbox[0] + target.bbox[2]) / 2
    low, high = sorted((caption_x, target_x))
    for other in targets:
        if (
            other.object_id == target.object_id
            or other.object_type != target.object_type
            or other.page_number != target.page_number
            or other.bbox is None
        ):
            continue
        other_x = (other.bbox[0] + other.bbox[2]) / 2
        if low < other_x < high and _vertical_overlap(caption.bbox, other.bbox) >= 0.5:
            return True
    return False


def _score_edge(
    caption: CaptionCandidate,
    target: CaptionTarget,
    targets: tuple[CaptionTarget, ...],
    *,
    number_offset: int | None = 0,
) -> _ScoredEdge | None:
    """Score one caption-target edge.

    The printed number is compared with the target's id plus *number_offset*;
    with ``None`` it is not compared at all (geometry only).
    """
    if caption.object_type != target.object_type:
        return None
    if (
        caption.page_number is None
        or target.page_number is None
        or caption.bbox is None
        or target.bbox is None
    ):
        return None
    page_delta = target.page_number - caption.page_number
    if abs(page_delta) > 1:
        return None
    printed_label = _caption_printed_label(caption)
    overlap = _horizontal_overlap(caption.bbox, target.bbox)
    caption_width = caption.bbox[2] - caption.bbox[0]
    caption_height = caption.bbox[3] - caption.bbox[1]
    rotated_overlap = _vertical_overlap(caption.bbox, target.bbox)
    horizontal_gap = _horizontal_gap(caption.bbox, target.bbox)
    rotated_side_caption = bool(
        page_delta == 0
        and overlap < 0.2
        and caption_width <= 80
        and caption_height >= 40
        and rotated_overlap >= 0.5
        and horizontal_gap <= 80
    )
    edge_aligned = (
        abs(caption.bbox[1] - target.bbox[1]) <= 35 or abs(caption.bbox[3] - target.bbox[3]) <= 35
    )
    in_right_margin = (
        caption.bbox[0] >= 680 and target.bbox[2] <= caption.bbox[0] + 10 and horizontal_gap <= 320
    ) or (
        caption.bbox[0] >= 450 and target.bbox[2] <= caption.bbox[0] + 10 and horizontal_gap <= 120
    )
    in_left_margin = (
        caption.bbox[2] <= 480 and target.bbox[0] >= caption.bbox[2] - 10 and horizontal_gap <= 120
    )
    margin_side_caption = bool(
        not rotated_side_caption
        and page_delta == 0
        and overlap < 0.2
        and printed_label is not None
        and caption_width <= 420
        and caption_height >= 12
        and rotated_overlap >= 0.5
        and (in_right_margin or in_left_margin)
        and (horizontal_gap <= 80 or edge_aligned or rotated_overlap >= 0.8)
        and not _has_horizontal_intervening_target(caption, target, targets)
    )
    side_caption = rotated_side_caption or margin_side_caption
    if overlap < 0.2 and not side_caption:
        return None
    if page_delta:
        for other in targets:
            if (
                other.object_id == target.object_id
                or other.object_type != target.object_type
                or other.bbox is None
            ):
                continue
            overlaps_caption = _horizontal_overlap(caption.bbox, other.bbox) >= 0.2
            overlaps_target = _horizontal_overlap(target.bbox, other.bbox) >= 0.2
            blocks_caption_page = (
                other.page_number == caption.page_number
                and overlaps_caption
                and (
                    (page_delta == 1 and other.bbox[1] >= caption.bbox[3])
                    or (page_delta == -1 and other.bbox[3] <= caption.bbox[1])
                )
            )
            blocks_target_page = (
                other.page_number == target.page_number
                and overlaps_target
                and (
                    (page_delta == 1 and other.bbox[3] <= target.bbox[1])
                    or (page_delta == -1 and other.bbox[1] >= target.bbox[3])
                )
            )
            if blocks_caption_page or blocks_target_page:
                return None
    if side_caption:
        gap = horizontal_gap
        direction = "rotated_side_caption" if rotated_side_caption else "margin_side_caption"
        overlap = rotated_overlap
    else:
        gap, direction = _vertical_gap(caption.bbox, target.bbox, page_delta)
    if gap > 500:
        return None
    intervening = _intervening_count(caption, target, targets)
    # Symmetric near-contact bonus rewards captions directly abutting a float
    # (stacked multi-table pages and continuation tables shifting provisional
    # ids) without breaking equidistant ambiguity abstention.
    near_contact = 0.6 * max(0.0, 1.0 - gap / 60.0) if page_delta == 0 and not side_caption else 0.0
    side_edge_align = (
        0.2
        * max(
            0.0,
            1.0
            - min(
                abs(caption.bbox[1] - target.bbox[1]),
                abs(caption.bbox[3] - target.bbox[3]),
            )
            / 40.0,
        )
        if margin_side_caption
        else 0.0
    )
    score = (
        (3.0 if page_delta == 0 else 0.8)
        + 3.0 * overlap
        + max(0.0, 2.0 - gap / 250.0)
        + near_contact
        + side_edge_align
        + 0.3
        - 0.75 * intervening
    )
    reasons: tuple[str, ...] = (
        "same_page" if page_delta == 0 else "adjacent_page",
        "vertical_overlap" if side_caption else "horizontal_overlap",
        direction,
        f"intervening_object:{intervening}",
    )
    if printed_label is not None:
        # A numbered caption is stronger ownership evidence than a nearby
        # unnumbered internal heading. Physical object IDs can include
        # unrelated decorative media, so number mismatch remains a modest
        # penalty rather than cancelling that evidence entirely.
        score += 1.5
        reasons += ("explicit_number",)
        target_suffix = target.object_id.rsplit(":", 1)[-1]
        caption_number = _caption_numeric_id(caption)
        target_number = _roman_value(target_suffix)
        if number_offset is not None and caption_number is not None and target_number is not None:
            if caption_number != target_number + number_offset:
                score -= 1.0
                reasons += ("explicit_number_mismatch",)
            elif intervening and target.object_type == "table":
                # A table's caption is printed against it, so one that would
                # have to pass over another table to reach this one is not
                # this table's because the provisional id says so: ids follow
                # reading order and count every block of a table set in
                # several, while printed numbers follow neither on a page
                # whose columns are read before the table under them. Figures
                # keep the bonus: a caption under a stack of panels belongs
                # to the whole stack, whichever panel it lands on.
                reasons += ("explicit_number_match_past_table",)
            else:
                score += 2.5
                reasons += ("explicit_number_match",)
    return _ScoredEdge(round(score, 6), reasons)


def _maximum_weight_assignment(rows: list[dict[int, float]], column_count: int) -> list[int]:
    """Return the selected column for each row using deterministic Hungarian matching.

    *rows* holds each row's weights by column; every other cell weighs zero.
    This is the former pure-Python column loop run on whole numpy rows: the
    same float operations in the same order, a strict ``<`` per relaxation
    and the lowest column on a tie (``argmin`` returns the first minimum),
    so it selects exactly what the loop did, without its per-cell Python
    cost or a dense rows x columns matrix.

    The worst case is still cubic. A row without edges takes the lowest
    free column, often one a later row's edge needs, and every later row
    then steps through all matched columns to push it along. Solving each
    connected component of the edges on its own would avoid that walk but
    breaks ties differently: those rows' zero cells link every component.
    """

    row_count = len(rows)
    if row_count == 0:
        return []
    # Exact fast path: when every row is non-empty, has a strictly unique
    # positive maximum-weight column, and no two rows claim the same column,
    # the global optimum is strictly unique at every index. (When empty rows
    # exist, their zero-weight dummy permutation depends on Hungarian's
    # augmenting order, so we keep exact parity via the full solver below.)
    if all(rows):
        claimed_best: set[int] = set()
        fast_selected: list[int] = []
        uncontested = True
        for weights in rows:
            best_col = -1
            best_val = 0.0
            tied = False
            for col, val in weights.items():
                if val > best_val:
                    best_val = val
                    best_col = col
                    tied = False
                elif val == best_val and best_col >= 0:
                    tied = True
            if best_col < 0 or tied or best_col in claimed_best:
                uncontested = False
                break
            claimed_best.add(best_col)
            fast_selected.append(best_col)
        if uncontested:
            return fast_selected

    # The caller appends one zero-weight dummy column per row, so rows <= columns.
    # Column 0 is the algorithm's virtual start column.
    width = column_count + 1
    # Minimise the negative weight (-0.0 off the edges, as negating a zero
    # cell gave); stable row/column order makes equal-weight outcomes
    # deterministic.
    row_columns = [np.fromiter(row, dtype=np.intp, count=len(row)) + 1 for row in rows]
    row_costs = [-np.fromiter(row.values(), dtype=np.float64, count=len(row)) for row in rows]
    potentials_rows = np.zeros(row_count + 1)
    potentials_cols = np.zeros(width)
    matched_row = np.zeros(width, dtype=np.intp)
    predecessor = np.zeros(width, dtype=np.intp)
    cost = np.empty(width, dtype=np.float64)
    min_value = np.empty(width, dtype=np.float64)
    used = np.empty(width, dtype=bool)
    not_used = np.empty(width, dtype=bool)
    reduced = np.empty(width, dtype=np.float64)
    improved = np.empty(width, dtype=bool)
    candidates = np.empty(width, dtype=np.float64)
    for row in range(1, row_count + 1):
        matched_row[0] = row
        min_value.fill(np.inf)
        used.fill(False)
        column = 0
        while True:
            used[column] = True
            current_row = matched_row[column]
            cost.fill(-0.0)
            cols_r = row_columns[current_row - 1]
            if cols_r.size:
                cost[cols_r] = row_costs[current_row - 1]
            np.subtract(cost, potentials_rows[current_row], out=reduced)
            np.subtract(reduced, potentials_cols, out=reduced)
            np.logical_not(used, out=not_used)
            np.less(reduced, min_value, out=improved)
            np.logical_and(not_used, improved, out=improved)
            np.copyto(min_value, reduced, where=improved)
            np.copyto(predecessor, column, where=improved)
            np.copyto(candidates, min_value)
            candidates[used] = np.inf
            next_column = int(candidates.argmin())
            delta = candidates[next_column]
            potentials_rows[matched_row[used]] += delta
            np.subtract(potentials_cols, delta, out=potentials_cols, where=used)
            np.subtract(min_value, delta, out=min_value, where=not_used)
            column = next_column
            if matched_row[column] == 0:
                break
        while True:
            previous = int(predecessor[column])
            matched_row[column] = matched_row[previous]
            column = previous
            if column == 0:
                break
    selected = [-1] * row_count
    for matched_column in np.flatnonzero(matched_row[1:]) + 1:
        selected[int(matched_row[matched_column]) - 1] = int(matched_column) - 1
    return selected


def _targets_near_pages(
    captions: tuple[CaptionCandidate, ...],
    targets: tuple[CaptionTarget, ...],
    *,
    adjacent: bool,
) -> dict[int | None, tuple[tuple[int, ...], tuple[CaptionTarget, ...]]]:
    """Per caption page, the targets on it (and, if *adjacent*, the pages either side).

    ``_score_edge`` rejects a target more than one page away and only consults
    other targets on the caption's or the target's page, so scoring against
    this slice (indices and targets, in *targets* order) gives the same edges
    as scoring against every target, without a captions x targets scan.
    """
    by_page: dict[int, list[int]] = defaultdict(list)
    for index, target in enumerate(targets):
        if target.page_number is not None:
            by_page[target.page_number].append(index)
    near: dict[int | None, tuple[tuple[int, ...], tuple[CaptionTarget, ...]]] = {}
    for caption in captions:
        page = caption.page_number
        if page is None or page in near:
            continue
        pages = (page - 1, page, page + 1) if adjacent else (page,)
        indices = tuple(sorted(index for other in pages for index in by_page.get(other, ())))
        near[page] = (indices, tuple(targets[index] for index in indices))
    return near


def _number_offsets(
    captions: tuple[CaptionCandidate, ...], targets: tuple[CaptionTarget, ...]
) -> dict[tuple[int | None, str], int]:
    """Per page and kind, how far printed numbers run ahead of provisional ids.

    Provisional ids count every float, so a figure the parser keeps but the
    paper does not number shifts every later one. Each numbered caption whose
    geometrically best same-page target is clear (by 1.0) and its own (no other
    caption's best) votes with its number minus that target's id. A page's
    single most common vote is the offset the number bonus applies there; a
    tie, or no vote, leaves it at zero. A leftover offset of one would
    otherwise pull each caption onto its neighbour's figure.
    """
    votes: dict[tuple[int | None, str], list[tuple[int, str]]] = defaultdict(list)
    same_page = _targets_near_pages(captions, targets, adjacent=False)
    for caption in captions:
        caption_number = _caption_numeric_id(caption)
        if caption_number is None:
            continue
        _indices, page_targets = same_page.get(caption.page_number, ((), ()))
        scored = sorted(
            (
                (edge.score, target.object_id)
                for target in page_targets
                if (edge := _score_edge(caption, target, page_targets, number_offset=None))
                is not None
            ),
            key=lambda item: -item[0],
        )
        if not scored or (len(scored) > 1 and scored[0][0] - scored[1][0] < 1.0):
            continue
        target_number = _roman_value(scored[0][1].rsplit(":", 1)[-1])
        if target_number is not None:
            votes[(caption.page_number, caption.object_type)].append(
                (caption_number - target_number, scored[0][1])
            )
    offsets: dict[tuple[int | None, str], int] = {}
    for key, page_votes in votes.items():
        best_of = Counter(target_id for _offset, target_id in page_votes)
        ranked = Counter(
            offset for offset, target_id in page_votes if best_of[target_id] == 1
        ).most_common(2)
        if ranked and (len(ranked) == 1 or ranked[0][1] > ranked[1][1]):
            offsets[key] = ranked[0][0]
    return offsets


def _resolve_stacked_tables(
    captions: tuple[CaptionCandidate, ...],
    targets: tuple[CaptionTarget, ...],
    edges: list[dict[int, _ScoredEdge]],
    ambiguous: set[int],
) -> None:
    """Resolve close scores in a complete, aligned run of numbered tables.

    On a dense page a caption can be only slightly closer to its table
    than to the preceding table. Require a clear endpoint and independent
    agreement of reading order, printed numbers and every best edge.
    """
    pages = {captions[i].page_number for i in ambiguous if captions[i].object_type == "table"}
    if not pages:
        return
    labels: dict[int, list[int]] = defaultdict(list)
    tables: dict[int, list[int]] = defaultdict(list)
    for i, caption in enumerate(captions):
        if (
            caption.object_type == "table"
            and caption.page_number in pages
            and caption.page_number is not None
        ):
            labels[caption.page_number].append(i)
    for j, target in enumerate(targets):
        if (
            target.object_type == "table"
            and target.page_number in pages
            and target.page_number is not None
        ):
            tables[target.page_number].append(j)
    for page, indices in labels.items():
        if len(indices) < 3 or len(indices) != len(tables[page]):
            continue
        if indices[0] in ambiguous and indices[-1] in ambiguous:
            continue
        previous = None
        for i, j in zip(indices, tables[page], strict=True):
            cap, table = captions[i], targets[j]
            a, b = cap.bbox, table.bbox
            edge = edges[i].get(j)
            label = re.fullmatch(r"([A-Za-z]?)([0-9]+)", caption_label(cap.text, "table") or "")
            if not (a and b and edge and label):
                break
            if any(other.score >= edge.score for k, other in edges[i].items() if k != j):
                break
            side = table.source_index - cap.source_index
            gap = b[1] - a[3] if side == 1 else a[1] - b[3]
            if abs(side) != 1 or not 0 <= gap <= 40 or _horizontal_overlap(a, b) < 0.8:
                break
            prefix, number = label[1].casefold(), int(label[2])
            if previous is not None:
                prev_box, prev_side, prev_prefix, prev_number = previous
                if (
                    (side, prefix, number) != (prev_side, prev_prefix, prev_number + 1)
                    or prev_box[3] > b[1]
                    or _horizontal_overlap(prev_box, b) < 0.8
                ):
                    break
            previous = b, side, prefix, number
        else:
            for i, j in zip(indices, tables[page], strict=True):
                if i in ambiguous:
                    ambiguous.remove(i)
                    edge = edges[i][j]
                    edges[i] = {
                        j: _ScoredEdge(edge.score, (*edge.reasons, "stacked_table_sequence"))
                    }


_CAPTION_SIDES = ("caption_before", "caption_after")
# Pure-geometry margin required for one opposite-side caption to beat another
# on a contended target when the document has no established usual side.
_OPPOSITE_SIDE_GEOM_MARGIN = 0.85


def _geometry_score(edge: _ScoredEdge) -> float:
    """Edge score without provisional-id explicit_number_match/mismatch adjustments."""
    if "explicit_number_match" in edge.reasons:
        return round(edge.score - 2.5, 6)
    if "explicit_number_mismatch" in edge.reasons:
        return round(edge.score + 1.0, 6)
    return edge.score


def _edge_side(
    caption: CaptionCandidate, target: CaptionTarget | None, edge: _ScoredEdge
) -> str | None:
    """Return 'caption_before' or 'caption_after' for a vertically stacked edge.

    Layout boxes of captions abutting a table frequently graze the float by a
    pixel or two, recording ``vertical_overlap`` instead of ``caption_before`` /
    ``caption_after``. Resolve those by vertical midpoint when horizontally
    aligned (never for side-margin or rotated captions).
    """
    for side in _CAPTION_SIDES:
        if side in edge.reasons:
            return side
    if (
        target is not None
        and "vertical_overlap" in edge.reasons
        and "horizontal_overlap" in edge.reasons
        and caption.bbox is not None
        and target.bbox is not None
    ):
        cap_mid = (caption.bbox[1] + caption.bbox[3]) / 2.0
        if caption.bbox[1] < target.bbox[1] and cap_mid <= target.bbox[1]:
            return "caption_before"
        if caption.bbox[3] > target.bbox[3] and cap_mid >= target.bbox[3]:
            return "caption_after"
    return None


def _uncontested_usual_sides(
    captions: tuple[CaptionCandidate, ...],
    edges: list[dict[int, _ScoredEdge]],
    ambiguous: set[int],
    margin: float,
    targets: tuple[CaptionTarget, ...] | None = None,
) -> dict[str, str]:
    """The document's usual caption side per object kind from clear, uncontested captions.

    A paper prints its figure captions all above or all below their figures, and
    likewise its table captions. Only unambiguous numbered captions whose best
    target is not contended by another caption (either as that caption's best
    target or among an ambiguous caption's top tied targets) vote. Require at
    least two votes and unanimity.
    """
    claimants: dict[int, set[int]] = defaultdict(set)
    best_for: dict[int, tuple[int, _ScoredEdge]] = {}
    for i, row in enumerate(edges):
        if not row:
            continue
        if i in ambiguous:
            top = max(edge.score for edge in row.values())
            for j, edge in row.items():
                if top - edge.score <= margin:
                    claimants[j].add(i)
        else:
            best_j, best_edge = max(row.items(), key=lambda item: item[1].score)
            claimants[best_j].add(i)
            best_for[i] = (best_j, best_edge)
    sides: dict[str, Counter[str]] = defaultdict(Counter)
    geom_margin = max(_OPPOSITE_SIDE_GEOM_MARGIN, margin)
    for i, (best_j, best_edge) in best_for.items():
        if _caption_printed_label(captions[i]) is None or len(claimants[best_j]) != 1:
            continue
        best_target = targets[best_j] if targets is not None else None
        best_side = _edge_side(captions[i], best_target, best_edge)
        if best_side is None:
            continue
        other_side = "caption_after" if best_side == "caption_before" else "caption_before"
        best_geom = _geometry_score(best_edge)
        # A caption geometrically wedged between two opposite-side floats on its page
        # (even if provisional numbering broke the tie) does not independently establish
        # the document's usual caption position.
        if any(
            _edge_side(captions[i], targets[j] if targets is not None else None, edge) == other_side
            and "same_page" in edge.reasons
            and "intervening_object:0" in edge.reasons
            and abs(best_geom - _geometry_score(edge)) <= geom_margin
            for j, edge in edges[i].items()
            if j != best_j
        ):
            continue
        sides[captions[i].object_type][best_side] += 1
    return {
        kind: next(iter(votes))
        for kind, votes in sides.items()
        if len(votes) == 1 and votes.total() >= 2
    }


def _resolve_by_usual_side(
    captions: tuple[CaptionCandidate, ...],
    edges: list[dict[int, _ScoredEdge]],
    ambiguous: set[int],
    margin: float,
    usual_sides: dict[str, str] | None = None,
    targets: tuple[CaptionTarget, ...] | None = None,
) -> None:
    """Let a numbered caption between two floats have the one on the paper's usual side.

    Also corrects a numbered caption whose opposite-side edge only outscored an
    adjacent usual-side edge via an unverified provisional-id bonus (for example,
    a caption sitting right under an uncaptioned continuation table and above its
    own table).
    """
    resolved_sides = (
        _uncontested_usual_sides(captions, edges, ambiguous, margin, targets=targets)
        if usual_sides is None
        else usual_sides
    )
    for i in sorted(ambiguous):
        usual_side = resolved_sides.get(captions[i].object_type)
        if usual_side is None or _caption_printed_label(captions[i]) is None:
            continue
        usual = {
            j: edge
            for j, edge in edges[i].items()
            if _edge_side(captions[i], targets[j] if targets is not None else None, edge)
            == usual_side
        }
        ranked = sorted((edge.score for edge in usual.values()), reverse=True)
        if ranked and (len(ranked) == 1 or ranked[0] - ranked[1] > margin):
            ambiguous.remove(i)
            edges[i] = usual
    geom_margin = max(_OPPOSITE_SIDE_GEOM_MARGIN, margin)
    for i, caption in enumerate(captions):
        if i in ambiguous or len(edges[i]) < 2 or _caption_printed_label(caption) is None:
            continue
        usual_side = resolved_sides.get(caption.object_type)
        if usual_side is None:
            continue
        other_side = "caption_after" if usual_side == "caption_before" else "caption_before"
        best_j, best_edge = max(edges[i].items(), key=lambda item: item[1].score)
        best_target = targets[best_j] if targets is not None else None
        if _edge_side(caption, best_target, best_edge) != other_side:
            continue
        usual = {
            j: edge
            for j, edge in edges[i].items()
            if _edge_side(caption, targets[j] if targets is not None else None, edge) == usual_side
            and "same_page" in edge.reasons
            and "intervening_object:0" in edge.reasons
        }
        if not usual:
            continue
        best_usual_geom = max(_geometry_score(edge) for edge in usual.values())
        if _geometry_score(best_edge) - best_usual_geom <= geom_margin:
            ranked = sorted((edge.score for edge in usual.values()), reverse=True)
            if len(ranked) == 1 or ranked[0] - ranked[1] > margin:
                edges[i] = usual
            else:
                ambiguous.add(i)


def _resolve_target_contention(
    captions: tuple[CaptionCandidate, ...],
    targets: tuple[CaptionTarget, ...],
    edges: list[dict[int, _ScoredEdge]],
    usual_sides: dict[str, str],
    ambiguity_margin: float,
) -> set[int]:
    """Resolve or abstain when distinct numbered captions contend for one target.

    When a float body disappears on a page, provisional numbering shifts at the
    gap and cannot tell which contending caption owns the surviving body.
    1. If the document has an established usual caption side for the kind, drop
       contending opposite-side edges into the target.
    2. On the same side of a target, drop a farther caption that would have to
       jump over an intervening differently-numbered caption in the same column.
    3. If opposite-side captions still contend without an established usual side,
       compare pure geometry (without provisional-id bonuses) and abstain on all
       contending captions unless one side is decisively closer.

    Returns caption indices whose edge sets became empty due to contention.
    """
    contention_losers: set[int] = set()
    geom_margin = max(_OPPOSITE_SIDE_GEOM_MARGIN, ambiguity_margin)

    def _drop(caption_idx: int, target_idx: int) -> None:
        edges[caption_idx].pop(target_idx, None)
        if not edges[caption_idx]:
            contention_losers.add(caption_idx)

    while True:
        claimants: dict[int, list[int]] = defaultdict(list)
        for i, row in enumerate(edges):
            if row:
                best_j = max(row, key=lambda col: row[col].score)
                claimants[best_j].append(i)

        changed = False
        for j, caption_indices in claimants.items():
            if len(caption_indices) < 2:
                continue
            target = targets[j]
            if target.page_number is None or target.bbox is None:
                continue
            numbered: list[tuple[int, str]] = []
            for i in caption_indices:
                cap = captions[i]
                if cap.page_number != target.page_number or cap.bbox is None:
                    continue
                label = _caption_printed_label(cap)
                if label is not None:
                    numbered.append((i, normalize_label(label)))
            if len({lbl for _i, lbl in numbered}) < 2:
                continue

            before = [
                i
                for i, _lbl in numbered
                if _edge_side(captions[i], target, edges[i][j]) == "caption_before"
            ]
            after = [
                i
                for i, _lbl in numbered
                if _edge_side(captions[i], target, edges[i][j]) == "caption_after"
            ]

            usual_side = usual_sides.get(target.object_type)
            if usual_side is not None and before and after:
                losers = after if usual_side == "caption_before" else before
                for i in losers:
                    _drop(i, j)
                changed = True
                continue

            target_y = (target.bbox[1] + target.bbox[3]) / 2.0
            label_of = dict(numbered)
            blocked_far: set[int] = set()
            for group in (before, after):
                if len({label_of[i] for i in group}) < 2:
                    continue
                for far_i in group:
                    far_box = captions[far_i].bbox
                    assert far_box is not None
                    far_y = (far_box[1] + far_box[3]) / 2.0
                    low, high = (far_y, target_y) if far_y < target_y else (target_y, far_y)
                    for near_i in group:
                        if near_i == far_i or label_of[near_i] == label_of[far_i]:
                            continue
                        near_box = captions[near_i].bbox
                        assert near_box is not None
                        near_y = (near_box[1] + near_box[3]) / 2.0
                        if low < near_y < high and _horizontal_overlap(far_box, near_box) >= 0.2:
                            blocked_far.add(far_i)
                            break
            if blocked_far:
                for i in blocked_far:
                    _drop(i, j)
                changed = True
                continue

            if before and after:
                best_before = max(_geometry_score(edges[i][j]) for i in before)
                best_after = max(_geometry_score(edges[i][j]) for i in after)
                if abs(best_before - best_after) <= geom_margin:
                    for i in caption_indices:
                        _drop(i, j)
                elif best_before > best_after:
                    for i in after:
                        _drop(i, j)
                else:
                    for i in before:
                        _drop(i, j)
                changed = True

        if not changed:
            break

    return contention_losers


def _printed_sides(
    captions: tuple[CaptionCandidate, ...], targets: tuple[CaptionTarget, ...]
) -> dict[int, str]:
    """The side of its figure each numbered figure caption stands on, where its page shows it."""
    figures: dict[int | None, list[Box]] = defaultdict(list)
    for target in targets:
        if target.object_type == "figure" and target.bbox is not None:
            figures[target.page_number].append(target.bbox)
    numbered: dict[int | None, dict[int, Box]] = defaultdict(dict)
    for i, caption in enumerate(captions):
        if (
            caption.object_type == "figure"
            and caption.bbox is not None
            and _caption_printed_label(caption) is not None
        ):
            numbered[caption.page_number][i] = caption.bbox
    return {
        i: side
        for page, boxes in numbered.items()
        for i, box in boxes.items()
        if (side := printed_side(box, list(boxes.values()), figures[page])) is not None
    }


def _on_printed_side(edge: _ScoredEdge, side: str | None) -> bool:
    """Is this the next figure on the side the page prints its captions on?"""
    if side is None:
        return True
    return "intervening_object:0" in edge.reasons and not any(
        other in edge.reasons for other in _CAPTION_SIDES if other != side
    )


def assign_captions(
    captions: list[CaptionCandidate] | tuple[CaptionCandidate, ...],
    targets: list[CaptionTarget] | tuple[CaptionTarget, ...],
    *,
    ambiguity_margin: float = 0.25,
    same_page_only: bool = False,
) -> tuple[CaptionAssignment, ...]:
    """Assign captions globally with strict type compatibility and geometry abstention.

    With *same_page_only*, adjacent-page edges are never built. A caller that
    refuses every cross-page assignment afterwards must pass it: an edge it
    would veto still wins targets in the solve and narrows the abstention
    margin, so the same-page caption it beat is lost too.
    """

    ordered_captions = tuple(
        sorted(captions, key=lambda item: (item.source_index, item.caption_id))
    )
    ordered_targets = tuple(sorted(targets, key=lambda item: (item.source_index, item.object_id)))
    offsets = _number_offsets(ordered_captions, ordered_targets)
    sides = _printed_sides(ordered_captions, ordered_targets)
    near = _targets_near_pages(ordered_captions, ordered_targets, adjacent=not same_page_only)
    types_missing_geometry = {
        target.object_type
        for target in ordered_targets
        if target.page_number is None or target.bbox is None
    }
    edges: list[dict[int, _ScoredEdge]] = []
    forced_ambiguous: set[int] = set()
    unmatched_reasons: dict[int, tuple[str, ...]] = {}
    for caption_index, caption in enumerate(ordered_captions):
        near_indices, near_targets = near.get(caption.page_number, ((), ()))
        row = {
            target_index: edge
            for target_index, target in zip(near_indices, near_targets, strict=True)
            if (
                edge := _score_edge(
                    caption,
                    target,
                    near_targets,
                    number_offset=offsets.get((target.page_number, target.object_type), 0),
                )
            )
            is not None
            and _on_printed_side(edge, sides.get(caption_index))
        }
        missing_geometry = (
            caption.page_number is None
            or caption.bbox is None
            or caption.object_type in types_missing_geometry
        )
        if not row and missing_geometry:
            unmatched_reasons[caption_index] = ("missing_geometry", "unmatched")
        elif not row:
            unmatched_reasons[caption_index] = ("unmatched",)
        ranked = sorted((edge.score for edge in row.values()), reverse=True)
        if len(ranked) >= 2 and ranked[0] - ranked[1] <= ambiguity_margin:
            forced_ambiguous.add(caption_index)
        edges.append(row)

    if forced_ambiguous:
        _resolve_stacked_tables(ordered_captions, ordered_targets, edges, forced_ambiguous)
    usual_sides = _uncontested_usual_sides(
        ordered_captions, edges, forced_ambiguous, ambiguity_margin, targets=ordered_targets
    )
    if usual_sides:
        _resolve_by_usual_side(
            ordered_captions,
            edges,
            forced_ambiguous,
            ambiguity_margin,
            usual_sides,
            targets=ordered_targets,
        )
    for index in forced_ambiguous:
        edges[index] = {}
    contention_losers = _resolve_target_contention(
        ordered_captions, ordered_targets, edges, usual_sides, ambiguity_margin
    )

    # Exact fast path for assign_captions: empty rows never receive a target
    # regardless of which dummy column Hungarian assigns them, so if every
    # non-empty row has a strictly unique positive best target and no two
    # claim the same target, the optimal caption assignment is unique.
    selected = [-1] * len(edges)
    claimed_targets: set[int] = set()
    for row_idx, row in enumerate(edges):
        if not row:
            continue
        best_col = -1
        best_val = 0.0
        tied = False
        for col, edge in row.items():
            val = edge.score
            if val > best_val:
                best_val = val
                best_col = col
                tied = False
            elif val == best_val and best_col >= 0:
                tied = True
        if best_col < 0 or tied or best_col in claimed_targets:
            selected = _maximum_weight_assignment(
                [{column: edge.score for column, edge in row.items()} for row in edges],
                len(ordered_targets) + len(ordered_captions),
            )
            break
        claimed_targets.add(best_col)
        selected[row_idx] = best_col

    assignments: list[CaptionAssignment] = []
    for caption_index, caption in enumerate(ordered_captions):
        column = selected[caption_index]
        edge = edges[caption_index].get(column)
        if caption_index in forced_ambiguous:
            assignments.append(
                CaptionAssignment(caption.caption_id, None, 0.0, ("ambiguous",), ambiguous=True)
            )
        elif edge is None or edge.score <= 0:
            if edges[caption_index] or caption_index in contention_losers:
                assignments.append(
                    CaptionAssignment(
                        caption.caption_id,
                        None,
                        0.0,
                        ("target_contention", "ambiguous"),
                        ambiguous=True,
                    )
                )
                continue
            assignments.append(
                CaptionAssignment(
                    caption.caption_id,
                    None,
                    0.0,
                    unmatched_reasons.get(caption_index, ("unmatched",)),
                )
            )
        else:
            assignments.append(
                CaptionAssignment(
                    caption.caption_id,
                    ordered_targets[column].object_id,
                    edge.score,
                    edge.reasons,
                )
            )
    return tuple(sorted(assignments, key=lambda item: item.caption_id))
