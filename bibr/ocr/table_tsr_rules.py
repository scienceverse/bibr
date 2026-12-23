"""Conservative PDF ruling-line checks for TATR's upright, normalized grid."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Sequence

from bibr.ocr.table_headers import _is_concise_header_row, _is_numeric_cell, _is_numeric_data_row
from bibr.ocr.text_layer_tables import RulingLine, _median

_Word = tuple[str, float, float, float, float]
_Band = tuple[float, float, float]
_Span = tuple[int, int, int, int, float]

_COLUMN_NUMBER_RE = re.compile(r"\(\s*(?:\d{1,2}|[ivx]{1,4})\s*\)", re.IGNORECASE)  # "(1)", "(iv)"


def _in_gap(rule: RulingLine, above: Sequence[_Word], below: Sequence[_Word]) -> bool:
    return bool(above and below and max(w[4] for w in above) < rule.y0 < min(w[2] for w in below))


def _is_single_centered_phrase(
    label: Sequence[_Word],
    rule: RulingLine,
    cols: Sequence[_Band],
    covered: Sequence[int],
) -> bool:
    """True when multi-column words form one tight centered phrase, not separate headers."""
    from bibr.ocr.table_tsr import _word_lines

    char_widths = [(w[3] - w[1]) / max(1, len(w[0])) for w in label if w[3] > w[1]]
    if not char_widths:
        return False
    med_char_w = _median(char_widths)
    min_col_w = min(cols[c][1] - cols[c][0] for c in covered)
    max_gap = min(2.0 * med_char_w, 0.20 * min_col_w)
    rule_mid = (rule.x0 + rule.x1) / 2.0
    for line in _word_lines(label):
        ordered = sorted(line, key=lambda w: w[1])
        for prev, nxt in zip(ordered, ordered[1:], strict=False):
            if nxt[1] - prev[3] > max_gap:
                return False
        line_mid = (ordered[0][1] + ordered[-1][3]) / 2.0
        if abs(line_mid - rule_mid) > 0.15 * rule.length:
            return False
    return True


def _spanner(
    rule: RulingLine,
    row: int,
    cols: Sequence[_Band],
    cells: Sequence[Sequence[str]],
    words: Sequence[_Word],
) -> _Span | None:
    """A single centered label over distinct children, with both ends on column edges."""
    covered = [i for i, (start, end, _) in enumerate(cols) if rule.x0 < (start + end) / 2 < rule.x1]
    if not 2 <= len(covered) < len(cols):
        return None
    left, right = covered[0], covered[-1]
    x0, x1, _ = cols[left]
    x2, x3, _ = cols[right]
    if abs(rule.x0 - x0) > 0.2 * (x1 - x0) or abs(rule.x1 - x3) > 0.2 * (x3 - x2):
        return None
    children = [cells[row + 1][c].strip() for c in covered]
    if not all(children) or len(set(children)) < 2:
        return None
    occupied = sum(bool(cells[row][c]) for c in covered)
    if occupied == 0:
        return None
    label = [w for w in words if w[3] > x0 and w[1] < x3]
    if not label:
        return None
    start, end = min(w[1] for w in label), max(w[3] for w in label)
    if start < rule.x0 or end > rule.x1:
        return None
    if abs((start + end - rule.x0 - rule.x1) / 2) > 0.1 * rule.length:
        return None
    # Multiple occupied cells may be a centered multi-word phrase ("Treatment Group")
    # spanning a column boundary, or independent column labels ("Mean" | "SD").
    if occupied > 1 and not _is_single_centered_phrase(label, rule, cols, covered):
        return None
    return row, row, left, right, 0.0


def include_names_below_numbers(
    n_hdr: int, cells: Sequence[Sequence[str]], spans: Sequence[_Span]
) -> int:
    """The header's row count, with the row of names below a row that only numbers the columns.

    Statistics programs print "(1) (2) (3)" over "VARIABLES N mean sd". The model often ends
    the header at the first of the two. Every numbered column must have a name below, and
    numbers must follow the names.
    """
    if not 0 < n_hdr < len(cells) - 1 or any(r0 <= n_hdr < r1 for r0, r1, *_ in spans):
        return n_hdr
    above, names, data = cells[n_hdr - 1 : n_hdr + 2]
    numbered = [c for c, text in enumerate(above) if c and text.strip()]
    if (
        len(numbered) >= 2
        and all(_COLUMN_NUMBER_RE.fullmatch(above[c].strip()) for c in numbered)
        and all(names[c].strip() and not _is_numeric_cell(names[c]) for c in numbered)
        and _is_concise_header_row(names)
        and _is_numeric_data_row(data)
    ):
        return n_hdr + 1
    return n_hdr


def refine_header(
    n_hdr: int,
    cols: Sequence[_Band],
    cells: Sequence[Sequence[str]],
    row_words: Sequence[Sequence[_Word]],
    spans: Sequence[_Span],
    h_rules: Sequence[RulingLine],
    v_rules: Sequence[RulingLine],
) -> tuple[int, list[_Span]]:
    """Trust one booktabs divider between concise labels and repeated measurements."""
    if v_rules or not h_rules or len(cols) < 3 or len(cells) < 3:
        return n_hdr, []
    left, right = cols[0][0], cols[-1][1]
    tol = 0.05 * (right - left)
    full = [line for line in h_rules if line.x0 <= left + tol and line.x1 >= right - tol]
    # Ignore top and bottom borders. Extra dividers may mark body groups
    # or an all-ruled table, neither of which identifies a unique header.
    if not row_words[0] or not row_words[-1]:
        return n_hdr, []
    top = max(w[4] for w in row_words[0])
    bottom = min(w[2] for w in row_words[-1])
    interior = [line for line in full if top < line.y0 < bottom]
    if len(interior) != 1:
        return n_hdr, []
    boundary = next(
        (
            i
            for i in range(1, min(5, len(cells) - 1))
            if _in_gap(interior[0], row_words[i - 1], row_words[i])
        ),
        None,
    )
    if boundary is None or abs(boundary - n_hdr) > 1:
        return n_hdr, []
    if any(r0 < boundary <= r1 for r0, r1, *_ in spans):
        return n_hdr, []
    for tier in cells[:boundary]:
        if not any(tier) or not _is_concise_header_row(tier) or any(map(_is_numeric_cell, tier)):
            return n_hdr, []
    if sum(map(bool, cells[boundary - 1])) < 2:
        return n_hdr, []
    first, second = cells[boundary : boundary + 2]
    # An integer-only tier can be years or column labels. Require a
    # measurement in the same column on both of the next two rows.
    measurements = [
        a
        for a, b in zip(first[1:], second[1:], strict=True)
        if _is_numeric_cell(a) and _is_numeric_cell(b)
    ]
    if not _is_numeric_data_row(second) or not any(
        "." in a or "%" in a or "±" in a for a in measurements
    ):
        return n_hdr, []
    if not _is_numeric_data_row(first) and boundary >= n_hdr:
        return n_hdr, []

    recovered: list[_Span] = []
    for row in range(boundary - 1):
        for line in h_rules:
            if line in full or not _in_gap(line, row_words[row], row_words[row + 1]):
                continue
            span = _spanner(line, row, cols, cells, row_words[row])
            if span is None:
                continue
            _, _, left_col, right_col, _ = span
            if any(
                r0 <= row <= r1 and c0 <= right_col and left_col <= c1
                for r0, r1, c0, c1, _ in (*spans, *recovered)
            ):
                continue
            recovered.append(span)
    return boundary, recovered


def confirms_grid(
    grid: Sequence[Sequence[str]],
    words: Sequence[_Word],
    h_rules: Sequence[RulingLine],
    v_rules: Sequence[RulingLine],
) -> bool:
    """Require a complete rectangular lattice and match every PDF word to its cell."""
    if not words or len(grid) < 3 or len(h_rules) != len(grid) + 1:
        return False
    if len(grid[0]) < 2 or len(v_rules) != len(grid[0]) + 1:
        return False
    xs = sorted(line.x0 for line in v_rules)
    ys = sorted(line.y0 for line in h_rules)
    if any(abs(h.x0 - xs[0]) > 0.01 or abs(h.x1 - xs[-1]) > 0.01 for h in h_rules):
        return False
    if any(abs(v.y0 - ys[0]) > 0.01 or abs(v.y1 - ys[-1]) > 0.01 for v in v_rules):
        return False
    assigned: dict[tuple[int, int], list[_Word]] = {}
    for word in words:
        _, x0, y0, x1, y1 = word
        c, r = bisect_right(xs, x0) - 1, bisect_right(ys, y0) - 1
        if not (0 <= c < len(xs) - 1 and 0 <= r < len(ys) - 1):
            return False
        if x1 > xs[c + 1] or y1 > ys[r + 1]:
            return False
        assigned.setdefault((r, c), []).append(word)
    from bibr.ocr.table_tsr import join_cell_words

    for r, row in enumerate(grid):
        if len(row) != len(xs) - 1 or not any(row):
            return False
        for c, cell in enumerate(row):
            if join_cell_words(assigned.get((r, c), ())) != cell:
                return False
    return True
