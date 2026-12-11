"""Rebuild a table region from text-layer glyph positions, with no OCR model.

The text-layer backend (:mod:`bibr.ocr.text_layer`) reads a table region by
geometry alone:

- a table printed turned a quarter (its text running up or down the page) is
  turned upright first;
- glyphs join into words in the text layer's own order, split at its
  whitespace and wherever a glyph leaves the line or the gap to it is wider
  than a word space;
- words are grouped into lines by clustering their vertical centres; a small
  mark (a comma, a full stop) joins the line whose band it sits in;
- a line's words form phrases: runs of words with no gap of separator width
  between them;
- columns are the x-ranges between separators, where a separator is a run of
  empty horizontal space that almost every line leaves empty. Only lines of
  two or more phrases vote: a title, a note or a group header printed as one
  phrase ("Note. Values are means ...") spans columns and says nothing about
  where they are. A voting line may still cross a separator (a long label, a
  group header over two columns);
- lines join into rows: a line that sits closer under the text above it in
  its column than the table's rows sit to each other continues that cell
  (wrapped text). A line of numbers always starts a row, and a number never
  continues a cell that holds one;
- each word goes to the column holding its centre, except in a line of one
  phrase that a separator cuts through a word of: that line spans columns,
  and its text goes whole into the column it starts in, as a merged cell
  would. In a line of several phrases a crossing phrase is split word by
  word, since it is more often two cells set close than one wide cell.

The result is plain ``<table><tr><td>`` HTML, which the table parser
(:mod:`bibr.structure.parse_media`) reads like an OCR model's table. There
are no merged cells: a label printed once beside several rows sits in the
first of them.

Coordinates are the 0..1000 layout space of the rendered page (y down), as
:func:`bibr.ocr.text_layer.read_text_layer` passes them. Gaps along a line are
measured in x units, so the page's shape (*aspect*) converts glyph heights to
them.
"""

from __future__ import annotations

import ctypes
import html
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

logger = logging.getLogger(__name__)

#: One char: its text and box ``(x0, y0, x1, y1)`` in layout space, y down.
Glyph = tuple[str, float, float, float, float]


@dataclass(frozen=True)
class RulingLine:
    """One horizontal or vertical vector ruling line in 0..1000 layout space (y down)."""

    orientation: Literal["h", "v"]
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def length(self) -> float:
        return (self.x1 - self.x0) if self.orientation == "h" else (self.y1 - self.y0)


# Ruling-line extraction thresholds in 0..1000 layout space.
_RULE_MAX_THICKNESS = 8.0
_RULE_MIN_LENGTH = 15.0
_RULE_MIN_ASPECT = 4.0
_RULE_MAX_SEGMENTS = 256
_RULE_MERGE_ORTHO_TOL = 2.5
_RULE_MERGE_GAP = 3.5

# A word whose vertical centre is within this share of the median glyph
# height of the current row's centre joins the row (superscripts sit about a
# third of a height up).
_ROW_CENTRE_TOLERANCE = 0.5
# A gap between two glyphs wider than this share of the median glyph height
# ends a word even where the text layer has no space. Tight glyph boxes leave
# a third of a height between digits ("1" is narrow), so this is wider.
_WORD_GAP = 0.8
# A column separator is at least this share of the median glyph height wide.
_MIN_COLUMN_GAP = 0.8
# Height over width of an A4 page, the shape the gaps above were set on.
_A4_ASPECT = 2**0.5
# A separator may be crossed by words in at most this share of the voting
# rows (a long label, a group header over two columns) ...
_MAX_CROSSING_ROW_SHARE = 0.15
# ... and by one of them in any table of at least this many voting rows, so
# a small table keeps its columns under one such row.
_MIN_ROWS_FOR_ONE_CROSSING = 3


@dataclass
class _Word:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def x_centre(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def y_centre(self) -> float:
        return (self.y0 + self.y1) / 2.0


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[len(ordered) // 2]


def _words(chars: Sequence[Glyph], height: float, width: float) -> list[_Word]:
    """Words in text-layer order: split at whitespace, line changes and wide gaps."""
    words: list[_Word] = []
    current: _Word | None = None
    for ch, x0, y0, x1, y1 in chars:
        if not ch or ch.isspace() or x1 <= x0 or y1 <= y0:
            current = None
            continue
        if current is not None:
            same_line = abs((y0 + y1) / 2.0 - current.y_centre) <= _ROW_CENTRE_TOLERANCE * height
            gap = x0 - current.x1
            if not same_line or gap > _WORD_GAP * width or gap < -_WORD_GAP * width:
                current = None
        if current is None:
            current = _Word(ch, x0, y0, x1, y1)
            words.append(current)
        else:
            current.text += ch
            current.x1 = max(current.x1, x1)
            current.y0 = min(current.y0, y0)
            current.y1 = max(current.y1, y1)
    return words


def _lines(words: list[_Word], height: float) -> list[list[_Word]]:
    """Words grouped into printed lines, top to bottom, each sorted left to right.

    Lines are built from the words of full height; a word shorter than half
    the median glyph height (a full stop, a comma, a dash) then joins the line
    whose band it sits in, since its own centre sits low or high.
    """
    tall = [w for w in words if w.y1 - w.y0 >= 0.5 * height]
    small = [w for w in words if w.y1 - w.y0 < 0.5 * height]
    rows: list[list[_Word]] = []
    centre = 0.0
    for word in sorted(tall, key=lambda w: w.y_centre):
        if rows and abs(word.y_centre - centre) <= _ROW_CENTRE_TOLERANCE * height:
            rows[-1].append(word)
            centre = sum(w.y_centre for w in rows[-1]) / len(rows[-1])
        else:
            rows.append([word])
            centre = word.y_centre
    bands = [(min(w.y0 for w in row), max(w.y1 for w in row)) for row in rows]
    for word in small:
        best, best_d = None, None
        for i, (top, bottom) in enumerate(bands):
            if top - 0.25 * height <= word.y_centre <= bottom + 0.25 * height:
                d = abs(word.y_centre - (top + bottom) / 2.0)
                if best_d is None or d < best_d:
                    best, best_d = i, d
        if best is None:
            rows.append([word])
            bands.append((word.y0, word.y1))
        else:
            rows[best].append(word)
    order = sorted(range(len(rows)), key=lambda i: sum(w.y_centre for w in rows[i]) / len(rows[i]))
    return [sorted(rows[i], key=lambda w: w.x0) for i in order]


def _phrases(row: list[_Word], width: float) -> list[list[_Word]]:
    """The row's words in runs split at gaps as wide as a column separator.

    Measured on the same integer grid as :func:`_column_bounds`, so a row of
    two or more phrases could show a separator on its own.
    """
    phrases: list[list[_Word]] = []
    reach = 0.0
    for word in row:
        if phrases and int(word.x0) - int(reach) - 1 < _MIN_COLUMN_GAP * width:
            phrases[-1].append(word)
            reach = max(reach, word.x1)
        else:
            phrases.append([word])
            reach = word.x1
    return phrases


def _column_bounds(rows: list[list[_Word]], unit: float) -> list[float]:
    """The x positions that separate columns, left to right."""
    words = [word for row in rows for word in row]
    left = int(min(word.x0 for word in words))
    right = int(max(word.x1 for word in words)) + 1
    width = right - left
    if width <= 0:
        return []
    voters = [row for row in rows if len(_phrases(row, unit)) > 1]
    if len(voters) < 2:
        # Too few rows show a column gap to place columns by vote alone.
        voters = rows
    # Per x unit, how many voting rows have a word over it.
    crossing = [0] * width
    for row in voters:
        covered = [False] * width
        for word in row:
            start = max(0, int(word.x0) - left)
            stop = min(width, int(word.x1) - left + 1)
            for x in range(start, stop):
                covered[x] = True
        for x, hit in enumerate(covered):
            if hit:
                crossing[x] += 1
    allowed = int(_MAX_CROSSING_ROW_SHARE * len(voters))
    if len(voters) >= _MIN_ROWS_FOR_ONE_CROSSING:
        allowed = max(1, allowed)
    bounds: list[float] = []
    run_start: int | None = None
    for x, count in enumerate(crossing):
        if count <= allowed:
            if run_start is None:
                run_start = x
        elif run_start is not None:
            # Only a gap with words on both sides separates columns.
            if run_start > 0 and x - run_start >= _MIN_COLUMN_GAP * unit:
                bounds.append(left + (run_start + x) / 2.0)
            run_start = None
    return bounds


def _column(x: float, bounds: list[float]) -> int:
    return sum(1 for bound in bounds if x > bound)


def _spans_columns(phrases: list[list[_Word]], bounds: list[float]) -> bool:
    """Whether the row is one phrase that a separator cuts through a word of."""
    if len(phrases) != 1:
        return False
    return any(word.x0 < bound < word.x1 for word in phrases[0] for bound in bounds)


def _rotation(visible: Sequence[Glyph]) -> int:
    """+1 when the table is printed turned a quarter anticlockwise (its text runs up the page),
    -1 when turned clockwise (text runs down), 0 when upright."""
    up = down = across = 0
    for a, b in zip(visible, visible[1:], strict=False):
        dx = (b[1] + b[3]) / 2.0 - (a[1] + a[3]) / 2.0
        dy = (b[2] + b[4]) / 2.0 - (a[2] + a[4]) / 2.0
        size = max(a[3] - a[1], a[4] - a[2], b[3] - b[1], b[4] - b[2])
        if abs(dx) > 2 * size or abs(dy) > 2 * size or (dx == 0 and dy == 0):
            continue
        if abs(dy) > abs(dx):
            up += dy < 0
            down += dy > 0
        else:
            across += 1
    pairs = up + down + across
    if pairs < 8 or across > 0.4 * pairs:
        return 0
    return 1 if up >= down else -1


def _turn(g: Glyph, turn: int) -> Glyph:
    """The glyph in the table's own upright frame (x along its text, y down its rows)."""
    ch, x0, y0, x1, y1 = g
    if turn > 0:
        return (ch, 1000.0 - y1, x0, 1000.0 - y0, x1)
    return (ch, y0, 1000.0 - x1, y1, 1000.0 - x0)


def _turn_rule(rule: RulingLine, turn: int) -> RulingLine:
    """Rotate *rule* by the same quarter turn :func:`_turn` applies to glyphs."""
    orient: Literal["h", "v"] = "v" if rule.orientation == "h" else "h"
    if turn > 0:
        nx0, ny0, nx1, ny1 = 1000.0 - rule.y1, rule.x0, 1000.0 - rule.y0, rule.x1
    else:
        nx0, ny0, nx1, ny1 = rule.y0, 1000.0 - rule.x1, rule.y1, 1000.0 - rule.x0
    return RulingLine(orient, min(nx0, nx1), min(ny0, ny1), max(nx0, nx1), max(ny0, ny1))


def _clamp_0_1000(val: float) -> float:
    return max(0.0, min(1000.0, val))


def _rule_from_norm_box(x0: float, y0: float, x1: float, y1: float) -> RulingLine | None:
    """Turn a thin normalized box into a horizontal or vertical :class:`RulingLine`."""
    x0, x1 = _clamp_0_1000(min(x0, x1)), _clamp_0_1000(max(x0, x1))
    y0, y1 = _clamp_0_1000(min(y0, y1)), _clamp_0_1000(max(y0, y1))
    w = x1 - x0
    h = y1 - y0
    if h <= _RULE_MAX_THICKNESS and w >= _RULE_MIN_LENGTH and w >= _RULE_MIN_ASPECT * max(h, 0.1):
        ymid = (y0 + y1) / 2.0
        return RulingLine("h", x0, ymid, x1, ymid)
    if w <= _RULE_MAX_THICKNESS and h >= _RULE_MIN_LENGTH and h >= _RULE_MIN_ASPECT * max(w, 0.1):
        xmid = (x0 + x1) / 2.0
        return RulingLine("v", xmid, y0, xmid, y1)
    return None


def merge_ruling_lines(rules: Sequence[RulingLine]) -> tuple[RulingLine, ...]:
    """Coalesce collinear overlapping or touching vector ruling segments.

    Touching cell-border segments (gap <= 3.5 layout units) are stitched into a
    continuous line, while intentional booktabs ``\\cmidrule(lr)`` trims between
    adjacent column groups remain distinct.
    """
    if not rules:
        return ()

    merged: list[RulingLine] = []
    for orient in ("h", "v"):
        group = [r for r in rules if r.orientation == orient]
        if not group:
            continue
        if orient == "h":
            group.sort(key=lambda r: (r.y0, r.x0))
            buckets: list[list[RulingLine]] = []
            for r in group:
                if buckets and abs(r.y0 - buckets[-1][0].y0) <= _RULE_MERGE_ORTHO_TOL:
                    buckets[-1].append(r)
                else:
                    buckets.append([r])
            for bucket in buckets:
                bucket.sort(key=lambda r: r.x0)
                cur_x0, cur_x1 = bucket[0].x0, bucket[0].x1
                ys = [bucket[0].y0]
                for r in bucket[1:]:
                    if r.x0 <= cur_x1 + _RULE_MERGE_GAP:
                        cur_x1 = max(cur_x1, r.x1)
                        ys.append(r.y0)
                    else:
                        ymid = sum(ys) / len(ys)
                        merged.append(RulingLine("h", cur_x0, ymid, cur_x1, ymid))
                        cur_x0, cur_x1 = r.x0, r.x1
                        ys = [r.y0]
                ymid = sum(ys) / len(ys)
                merged.append(RulingLine("h", cur_x0, ymid, cur_x1, ymid))
        else:
            group.sort(key=lambda r: (r.x0, r.y0))
            buckets = []
            for r in group:
                if buckets and abs(r.x0 - buckets[-1][0].x0) <= _RULE_MERGE_ORTHO_TOL:
                    buckets[-1].append(r)
                else:
                    buckets.append([r])
            for bucket in buckets:
                bucket.sort(key=lambda r: r.y0)
                cur_y0, cur_y1 = bucket[0].y0, bucket[0].y1
                xs = [bucket[0].x0]
                for r in bucket[1:]:
                    if r.y0 <= cur_y1 + _RULE_MERGE_GAP:
                        cur_y1 = max(cur_y1, r.y1)
                        xs.append(r.x0)
                    else:
                        xmid = sum(xs) / len(xs)
                        merged.append(RulingLine("v", xmid, cur_y0, xmid, cur_y1))
                        cur_y0, cur_y1 = r.y0, r.y1
                        xs = [r.x0]
                xmid = sum(xs) / len(xs)
                merged.append(RulingLine("v", xmid, cur_y0, xmid, cur_y1))
    return tuple(merged)


def _emit_path_subpaths(
    obj_raw: Any,
    *,
    is_filled: bool,
    is_stroked: bool,
    n_segs: int,
    crop_box: tuple[float, float, float, float],
    rotation: int,
    out: list[RulingLine],
) -> None:
    """Walk segments of one PDFium path object and append axis-aligned ruling lines."""
    import pypdfium2.raw as pdfium_c

    from bibr.ocr.native_text import _pdf_points_to_normalized_bbox

    mat = pdfium_c.FS_MATRIX()
    if not pdfium_c.FPDFPageObj_GetMatrix(obj_raw, ctypes.byref(mat)):
        mat.a, mat.b, mat.c, mat.d, mat.e, mat.f = 1.0, 0.0, 0.0, 1.0, 0.0, 0.0

    px = ctypes.c_float(0.0)
    py = ctypes.c_float(0.0)
    sub_pts: list[tuple[float, float]] = []
    sub_has_curve = False

    def _emit_pts_box(left: float, bottom: float, right: float, top: float) -> None:
        nx0, ny0, nx1, ny1 = _pdf_points_to_normalized_bbox(
            (left, bottom, right, top), crop_box, rotation
        )
        if rule := _rule_from_norm_box(nx0, ny0, nx1, ny1):
            out.append(rule)

    def _flush_filled() -> None:
        if not is_filled or sub_has_curve or len(sub_pts) < 3:
            return
        xs = [pt[0] for pt in sub_pts]
        ys = [pt[1] for pt in sub_pts]
        _emit_pts_box(min(xs), min(ys), max(xs), max(ys))

    def _emit_stroked_seg(p0: tuple[float, float], p1: tuple[float, float]) -> None:
        if not is_stroked:
            return
        dx = abs(p1[0] - p0[0])
        dy = abs(p1[1] - p0[1])
        if dx > 1.5 and dy > 1.5:
            return
        _emit_pts_box(min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1]))

    prev_pt: tuple[float, float] | None = None
    start_pt: tuple[float, float] | None = None
    for idx in range(n_segs):
        seg = pdfium_c.FPDFPath_GetPathSegment(obj_raw, idx)
        if not seg:
            continue
        if not pdfium_c.FPDFPathSegment_GetPoint(seg, ctypes.byref(px), ctypes.byref(py)):
            continue
        tx = mat.a * px.value + mat.c * py.value + mat.e
        ty = mat.b * px.value + mat.d * py.value + mat.f
        cur = (tx, ty)
        seg_type = pdfium_c.FPDFPathSegment_GetType(seg)
        closed = bool(pdfium_c.FPDFPathSegment_GetClose(seg))

        if seg_type == pdfium_c.FPDF_SEGMENT_MOVETO:
            _flush_filled()
            sub_pts = [cur]
            sub_has_curve = False
            start_pt = cur
            prev_pt = cur
        elif seg_type == pdfium_c.FPDF_SEGMENT_LINETO:
            if prev_pt is not None:
                _emit_stroked_seg(prev_pt, cur)
            sub_pts.append(cur)
            prev_pt = cur
            if closed and start_pt is not None:
                _emit_stroked_seg(cur, start_pt)
                _flush_filled()
                sub_pts = []
                prev_pt = None
                start_pt = None
        elif seg_type == pdfium_c.FPDF_SEGMENT_BEZIERTO:
            sub_has_curve = True
            prev_pt = cur
        else:
            prev_pt = cur
    _flush_filled()


def extract_page_ruling_lines(
    page: Any,
    crop_box: tuple[float, float, float, float],
    rotation: int = 0,
) -> tuple[RulingLine, ...]:
    """Extract horizontal and vertical vector ruling lines from one open PDFium page.

    Must be called under ``pdfium_lock`` while *page* is open. Handles:

    * thin filled rectangles (LaTeX ``booktabs`` ``\\toprule``/``\\midrule``/
      ``\\cmidrule``/``\\bottomrule``, Word/InDesign rules);
    * stroked lines and stroked grid rectangles (``m l S``, ``re S``); and
    * batched filled multi-rule paths (multiple thin closed subpaths in one path).

    Returns coalesced :class:`RulingLine` instances in 0..1000 layout space (y down).
    """
    import pypdfium2.raw as pdfium_c

    from bibr.ocr.native_text import _pdf_points_to_normalized_bbox

    raw_rules: list[RulingLine] = []
    try:
        objs = page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_PATH], max_depth=1)
    except Exception:  # noqa: BLE001 — ruling lines are best-effort
        return ()

    fill_mode = ctypes.c_int(0)
    stroke_flag = ctypes.c_int(0)

    for obj in objs:
        try:
            pdfium_c.FPDFPath_GetDrawMode(
                obj.raw, ctypes.byref(fill_mode), ctypes.byref(stroke_flag)
            )
        except Exception:  # noqa: BLE001, S112
            continue
        is_filled = fill_mode.value != 0
        is_stroked = stroke_flag.value != 0
        if not is_filled and not is_stroked:
            continue

        try:
            left, bottom, right, top = obj.get_bounds()
        except Exception:  # noqa: BLE001, S112
            continue
        if right <= left and top <= bottom:
            continue

        n_segs = pdfium_c.FPDFPath_CountSegments(obj.raw)
        # Fast path only for single-subpath paths (a single line <= 2 segs or a
        # single rectangle <= 5 segs). Multi-subpath paths (e.g. two collinear
        # \cmidrule rectangles batched into one PDF path) must walk subpaths so
        # the intentional gap between them is preserved.
        if n_segs <= 5:
            nx0, ny0, nx1, ny1 = _pdf_points_to_normalized_bbox(
                (left, bottom, right, top), crop_box, rotation
            )
            if fast_rule := _rule_from_norm_box(nx0, ny0, nx1, ny1):
                raw_rules.append(fast_rule)
                continue

        if n_segs < 2 or n_segs > _RULE_MAX_SEGMENTS:
            continue
        _emit_path_subpaths(
            obj.raw,
            is_filled=is_filled,
            is_stroked=is_stroked,
            n_segs=n_segs,
            crop_box=crop_box,
            rotation=rotation,
            out=raw_rules,
        )

    return merge_ruling_lines(raw_rules)


def ruling_lines_in_box(
    rules: Sequence[RulingLine],
    bbox: Sequence[float],
    *,
    pad: float = 6.0,
) -> list[RulingLine]:
    """Select and clip page *rules* that fall inside *bbox* (0..1000 layout space)."""
    if not rules or len(bbox) < 4:
        return []
    bx0, by0, bx1, by1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    kept: list[RulingLine] = []
    for r in rules:
        if r.orientation == "h":
            if (by0 - pad) <= r.y0 <= (by1 + pad):
                cx0 = max(bx0 - pad, r.x0)
                cx1 = min(bx1 + pad, r.x1)
                if cx1 - cx0 >= _RULE_MIN_LENGTH:
                    kept.append(RulingLine("h", cx0, r.y0, cx1, r.y1))
        else:
            if (bx0 - pad) <= r.x0 <= (bx1 + pad):
                cy0 = max(by0 - pad, r.y0)
                cy1 = min(by1 + pad, r.y1)
                if cy1 - cy0 >= _RULE_MIN_LENGTH:
                    kept.append(RulingLine("v", r.x0, cy0, r.x1, cy1))
    return kept


# A line closer than this many glyph heights under the text above it, in the
# same column, continues that cell: wrapped text, not a new row ...
_CELL_LEADING = 1.0
# ... and closer than this share of the gap the table's rows leave between
# them, where at least _MIN_ROW_GAPS rows show it: a table set solid wraps no
# cell, however close its lines sit. The rows that show it are the data rows
# in a table of numbers, and the lines that fill every column in a table of
# text, where only those lines are held to it.
_ROW_GAP_SHARE = 0.75
_MIN_ROW_GAPS = 2
# A cell that starts as a number: a sign, a bracket or a comparison may come first.
_NUMERIC = re.compile(r"^[-\u2212\u2013+<>\u2264\u2265\u00b1(\[]*\.?\d")

_Line = list[_Word]
_LineCells = dict[int, list[_Word]]


def _line_cells(line: _Line, bounds: list[float]) -> _LineCells:
    """The line's words by column."""
    cells: _LineCells = {}
    for word in line:
        cells.setdefault(_column(word.x_centre, bounds), []).append(word)
    return cells


def _is_data_line(cells: _LineCells) -> bool:
    """Whether at least half the line's cells after the stub column start as a number."""
    after_stub = [words for column, words in cells.items() if column != 0]
    numbers = sum(1 for words in after_stub if _NUMERIC.match(words[0].text))
    return numbers > 0 and 2 * numbers >= len(after_stub)


def _has_number(words: list[_Word]) -> bool:
    return any(_NUMERIC.match(word.text) for word in words)


def _merge_vertical_rule_bounds(
    lines: list[_Line],
    ws_bounds: list[float],
    v_rules: Sequence[RulingLine],
    *,
    height: float,
    width: float,
) -> tuple[list[float], set[int]]:
    """Combine whitespace column bounds with interior vertical vector rules.

    Returns ``(final_bounds, v_rule_backed_indices)`` where
    ``v_rule_backed_indices`` names every bound index backed by an interior
    vertical rule (used later to detect grid-bordered ``colspan`` cells where a
    vertical divider is intentionally absent in one row).
    """
    if not v_rules or not lines:
        return ws_bounds, set()

    all_words = [w for line in lines for w in line]
    if not all_words:
        return ws_bounds, set()
    table_x0 = min(w.x0 for w in all_words)
    table_x1 = max(w.x1 for w in all_words)
    table_y0 = min(w.y0 for w in all_words)
    table_y1 = max(w.y1 for w in all_words)
    table_h = max(1.0, table_y1 - table_y0)

    # Group collinear vertical rules by x-coordinate (within 3 layout units) so
    # vertical dividers interrupted by a spanning header still sum their height.
    sorted_v = sorted(v_rules, key=lambda r: r.x0)
    x_groups: list[list[RulingLine]] = []
    for r in sorted_v:
        if x_groups and abs(r.x0 - x_groups[-1][0].x0) <= 3.0:
            x_groups[-1].append(r)
        else:
            x_groups.append([r])

    valid_xs: list[float] = []
    min_span = max(2.0 * height, 0.35 * table_h)
    for grp in x_groups:
        x_pos = sum(r.x0 for r in grp) / len(grp)
        # Skip outer left/right border rules outside the text ink envelope.
        if x_pos <= table_x0 + 0.5 * width or x_pos >= table_x1 - 0.5 * width:
            continue
        # Measure covered vertical span inside the table's vertical range.
        intervals = sorted(
            (max(table_y0, r.y0), min(table_y1, r.y1))
            for r in grp
            if min(table_y1, r.y1) > max(table_y0, r.y0)
        )
        covered = 0.0
        cur_lo = cur_hi = -1.0
        for lo, hi in intervals:
            if cur_hi < 0:
                cur_lo, cur_hi = lo, hi
            elif lo <= cur_hi:
                cur_hi = max(cur_hi, hi)
            else:
                covered += cur_hi - cur_lo
                cur_lo, cur_hi = lo, hi
        if cur_hi >= 0:
            covered += cur_hi - cur_lo
        if covered < min_span:
            continue
        # Reject decorative lines that slice through words on lines the vertical
        # rule actually passes through (ignoring spanning headers above a rule
        # that intentionally stops below them).
        covered_lines = 0
        cutting = 0
        for line in lines:
            line_ymid = sum(w.y_centre for w in line) / len(line)
            if not any((r.y0 - 2.0) <= line_ymid <= (r.y1 + 2.0) for r in grp):
                continue
            covered_lines += 1
            if any(w.x0 + 0.2 * width < x_pos < w.x1 - 0.2 * width for w in line):
                cutting += 1
        if covered_lines and cutting * 4 >= covered_lines:
            continue
        valid_xs.append(x_pos)

    if not valid_xs:
        return ws_bounds, set()

    # Snap any whitespace bound that shares the same empty gap (zero words
    # between them) — or lies within snap_tol — onto the vertical rule instead
    # of keeping both and creating an all-empty ghost column.
    merged = list(ws_bounds)
    snap_tol = max(4.0, 1.8 * width)
    snapped_xs: list[float] = []
    word_centres = sorted(w.x_centre for w in all_words)

    def _has_word_between(lo: float, hi: float) -> bool:
        if lo > hi:
            lo, hi = hi, lo
        return any(lo < cx < hi for cx in word_centres)

    for vx in valid_xs:
        nearest = None
        nearest_d = float("inf")
        for idx, b in enumerate(merged):
            d = abs(b - vx)
            if (d < snap_tol or not _has_word_between(b, vx)) and d < nearest_d:
                nearest_d = d
                nearest = idx
        if nearest is not None:
            merged[nearest] = vx
        else:
            merged.append(vx)
        snapped_xs.append(vx)

    # Deduplicate any two bounds with zero words between them (preferring vertical rules).
    merged.sort()
    deduped: list[float] = []
    for b in merged:
        if deduped and not _has_word_between(deduped[-1], b):
            prev_is_rule = any(abs(deduped[-1] - vx) <= 1.0 for vx in snapped_xs)
            cur_is_rule = any(abs(b - vx) <= 1.0 for vx in snapped_xs)
            if cur_is_rule and not prev_is_rule:
                deduped[-1] = b
            continue
        deduped.append(b)
    merged = deduped
    backed = {idx for idx, b in enumerate(merged) if any(abs(b - vx) <= 1.0 for vx in snapped_xs)}
    return merged, backed


def _rule_separates_lines(
    prev_line: _Line,
    line: _Line,
    h_rules: Sequence[RulingLine],
    table_w: float,
) -> bool:
    """Whether a horizontal vector rule sits strictly between *prev_line* and *line*."""
    if not h_rules:
        return False
    prev_y_mid = sum(w.y_centre for w in prev_line) / len(prev_line)
    cur_y_mid = sum(w.y_centre for w in line) / len(line)
    if cur_y_mid <= prev_y_mid:
        return False
    min_rule_len = max(25.0, 0.12 * table_w)
    prev_x0 = min(w.x0 for w in prev_line)
    prev_x1 = max(w.x1 for w in prev_line)
    cur_x0 = min(w.x0 for w in line)
    cur_x1 = max(w.x1 for w in line)
    for r in h_rules:
        if r.length < min_rule_len:
            continue
        if prev_y_mid < r.y0 < cur_y_mid:
            # Rule must horizontally overlap either line (ignore stray sidebar rules).
            ov_prev = min(r.x1, prev_x1) - max(r.x0, prev_x0)
            ov_cur = min(r.x1, cur_x1) - max(r.x0, cur_x0)
            if ov_prev > 0 or ov_cur > 0:
                return True
    return False


def _table_rows(
    lines: list[_Line],
    bounds: list[float],
    height: float,
    *,
    h_rules: Sequence[RulingLine] = (),
) -> list[list[_Line]]:
    """The lines grouped into table rows, top to bottom: a wrapped cell's lines share a row."""
    all_words = [w for line in lines for w in line]
    table_w = (
        max(1.0, max(w.x1 for w in all_words) - min(w.x0 for w in all_words)) if all_words else 1.0
    )
    cells_of = [_line_cells(line, bounds) for line in lines]
    gaps = [0.0] + [
        (min(w.y0 for w in line) - max(w.y1 for w in prev)) / height
        for prev, line in zip(lines, lines[1:], strict=False)
    ]
    data = [_is_data_line(cells) for cells in cells_of]
    full = [len(cells) == len(bounds) + 1 for cells in cells_of]
    data_gaps = [gap for gap, is_data in zip(gaps[1:], data[1:], strict=True) if is_data]
    full_gaps = [gap for gap, is_full in zip(gaps[1:], full[1:], strict=True) if is_full]
    # The leading each line is held to: (for a full line, for any other).
    if len(data_gaps) >= _MIN_ROW_GAPS:
        solid = min(_CELL_LEADING, _ROW_GAP_SHARE * _median(data_gaps))
        leading = (solid, solid)
    elif len(full_gaps) >= _MIN_ROW_GAPS:
        leading = (min(_CELL_LEADING, _ROW_GAP_SHARE * _median(full_gaps)), _CELL_LEADING)
    else:
        leading = (_CELL_LEADING, _CELL_LEADING)
    rows: list[list[_Line]] = []
    bottoms: dict[int, float] = {}
    numbers: dict[int, bool] = {}
    prev_line: _Line | None = None
    for line, cells, is_data, is_full in zip(lines, cells_of, data, full, strict=True):
        continues = False
        if rows and not is_data:
            rule_break = (
                prev_line is not None
                and bool(h_rules)
                and _rule_separates_lines(prev_line, line, h_rules, table_w)
            )
            if not rule_break:
                top = min(w.y0 for w in line)
                above = [top - bottoms[column] for column in cells if column in bottoms]
                gap = min(above) if above else top - max(bottoms.values())
                clash = any(
                    numbers.get(column) and _has_number(words) for column, words in cells.items()
                )
                continues = not clash and gap < leading[0 if is_full else 1] * height
        if not continues:
            rows.append([])
            bottoms, numbers = {}, {}
        rows[-1].append(line)
        prev_line = line
        for column, words in cells.items():
            bottoms[column] = max(bottoms.get(column, words[0].y1), *(w.y1 for w in words))
            numbers[column] = numbers.get(column, False) or _has_number(words)
    return rows


def _column_ink_ranges(
    rows: list[list[_Line]],
    bounds: list[float],
    table_x0: float,
    table_x1: float,
) -> list[tuple[float, float]]:
    """Observed horizontal ink envelope per column (fallback: full bound interval)."""
    ncols = len(bounds) + 1
    edges = [table_x0, *bounds, table_x1]
    mins: list[float | None] = [None] * ncols
    maxs: list[float | None] = [None] * ncols
    for row_lines in rows:
        for line in row_lines:
            # Skip single-phrase spanning rows so they don't pollute column ink boxes.
            for w in line:
                col = _column(w.x_centre, bounds)
                # Ignore words that cross a column boundary.
                if w.x0 < edges[col] - 2.0 or w.x1 > edges[col + 1] + 2.0:
                    continue
                mins[col] = w.x0 if mins[col] is None else min(mins[col], w.x0)
                maxs[col] = w.x1 if maxs[col] is None else max(maxs[col], w.x1)
    out: list[tuple[float, float]] = []
    for c in range(ncols):
        lo = mins[c] if mins[c] is not None else edges[c]
        hi = maxs[c] if maxs[c] is not None else edges[c + 1]
        out.append((lo, max(lo + 1.0, hi)))
    return out


def _detect_row_colspans(
    row_index: int,
    rows: list[list[_Line]],
    bounds: list[float],
    col_inks: list[tuple[float, float]],
    *,
    table_w: float,
    height: float,
    width: float,
    h_rules: Sequence[RulingLine],
    v_rules: Sequence[RulingLine],
    v_rule_backed: set[int],
) -> list[tuple[int, int]]:
    """Detect non-overlapping ``(c_start, c_end)`` colspan merges for one row.

    Two vector-rule signals:

    1. **Booktabs ``\\cmidrule``**: a partial horizontal rule directly below
       this row spanning columns ``[c_start .. c_end]`` groups the row's header
       text above that rule into one ``colspan`` cell.
    2. **Bordered-grid missing vertical divider**: in a table with interior
       vertical rules, a row where one or more vertical-rule-backed boundaries
       are absent merges the un-divided columns when the row's text spans or
       centers across them.
    """
    ncols = len(bounds) + 1
    if ncols < 2 or (not h_rules and not v_rule_backed):
        return []

    row_lines = rows[row_index]
    row_words = [w for line in row_lines for w in line]
    if not row_words:
        return []
    row_y0 = min(w.y0 for line in row_lines for w in line)
    row_y1 = max(w.y1 for line in row_lines for w in line)
    row_y_mid = (row_y0 + row_y1) / 2.0
    next_y0 = (
        min(w.y0 for line in rows[row_index + 1] for w in line)
        if row_index + 1 < len(rows)
        else row_y1 + 3.0 * height
    )

    candidates: list[tuple[int, int]] = []

    # --- Signal 1: partial horizontal rules (\cmidrule) directly below this row ---
    if h_rules:
        full_below = [
            r.y0
            for r in h_rules
            if r.length >= 0.85 * table_w and row_y_mid < r.y0 < next_y0 + 0.5 * height
        ]
        nearest_full_y = min(full_below) if full_below else float("inf")
        max_rule_y = min(next_y0 + 0.5 * height, row_y1 + 2.5 * height, nearest_full_y - 1.0)
        cmidrules = [
            r
            for r in h_rules
            if 0.10 * table_w <= r.length < 0.85 * table_w and row_y_mid < r.y0 <= max_rule_y
        ]
        for r in cmidrules:
            covered_cols: list[int] = []
            for c, (ix0, ix1) in enumerate(col_inks):
                ink_w = max(1.0, ix1 - ix0)
                ink_mid = (ix0 + ix1) / 2.0
                ov = min(r.x1, ix1) - max(r.x0, ix0)
                if (r.x0 - 2.0 <= ink_mid <= r.x1 + 2.0) or (ov >= 0.35 * ink_w):
                    covered_cols.append(c)
            if len(covered_cols) < 2:
                continue
            c_start, c_end = covered_cols[0], covered_cols[-1]
            # Confirm the row actually has text sitting above this rule.
            has_text = any(
                (r.x0 - width) <= w.x_centre <= (r.x1 + width)
                or c_start <= _column(w.x_centre, bounds) <= c_end
                for w in row_words
            )
            if has_text:
                candidates.append((c_start, c_end))

    # --- Signal 2: bordered-grid table where an interior vertical rule stops ---
    if v_rule_backed and v_rules:
        active_dividers: set[int] = set()
        for b_idx in v_rule_backed:
            bx = bounds[b_idx]
            if any(
                abs(vr.x0 - bx) <= 3.5 and (vr.y0 - 2.0) <= row_y_mid <= (vr.y1 + 2.0)
                for vr in v_rules
            ):
                active_dividers.add(b_idx)
        missing_dividers = v_rule_backed - active_dividers
        if missing_dividers:
            # Find contiguous runs of columns connected by missing vertical dividers.
            c = 0
            while c < ncols:
                run_end = c
                while run_end in missing_dividers:
                    run_end += 1
                if run_end > c:
                    # Only merge when the row doesn't already populate every
                    # individual column with separate uncrossed phrases.
                    span_cols = set(range(c, run_end + 1))
                    populated = {
                        col for w in row_words if (col := _column(w.x_centre, bounds)) in span_cols
                    }
                    crosses_bound = any(
                        w.x0 < bounds[b] < w.x1 for w in row_words for b in range(c, run_end)
                    )
                    if populated and (len(populated) < len(span_cols) or crosses_bound):
                        candidates.append((c, run_end))
                c = run_end + 1

    if not candidates:
        return []

    # Greedily keep non-overlapping spans, preferring wider spans left-to-right.
    candidates.sort(key=lambda sp: (sp[0], -(sp[1] - sp[0])))
    accepted: list[tuple[int, int]] = []
    occupied: set[int] = set()
    for c_start, c_end in candidates:
        cols = set(range(c_start, c_end + 1))
        if cols & occupied:
            continue
        accepted.append((c_start, c_end))
        occupied.update(cols)
    accepted.sort(key=lambda sp: sp[0])
    return accepted


def _cell_text(lines: list[str]) -> str:
    """One cell's text from its lines, with words broken at a line end joined again."""
    if len(lines) == 1:
        return lines[0]
    from bibr.input.consolidate_text import _dehyphenate_word_linewraps, _resolve_stx_marks

    return _dehyphenate_word_linewraps(_resolve_stx_marks("\n".join(lines))).replace("\n", " ")


def build_table_grid(
    chars: Sequence[Glyph],
    aspect: float | None = None,
    *,
    rules: Sequence[RulingLine] | None = None,
) -> tuple[str, list[list[str]]] | None:
    """Plain HTML and 2D cell grid for the table the chars form, or None when empty.

    Returning both the serialized HTML (kept verbatim for ``table[].html``) and
    the cell grid lets ``parse_media`` construct the ``DataFrame`` directly
    without round-tripping through an HTML parser.

    When *rules* (vector ruling lines in 0..1000 layout space from
    :func:`extract_page_ruling_lines`) are supplied, interior vertical rules
    refine column boundaries, horizontal rules enforce row breaks across
    ``\\midrule``/borders, and partial ``\\cmidrule`` / grid-border gaps recover
    ``<td colspan="N">`` merged header cells (repeating their text across each
    covered column in *grid* to match ``html_table`` / ``jats_native``).
    """
    visible = [g for g in chars if g[0] and not g[0].isspace() and g[3] > g[1] and g[4] > g[2]]
    if not visible:
        return None
    turn = _rotation(visible)
    if turn:
        chars = [_turn(g, turn) for g in chars]
        visible = [_turn(g, turn) for g in visible]
    active_rules: list[RulingLine] = []
    if rules:
        active_rules = [_turn_rule(r, turn) for r in rules] if turn else list(rules)
    h_rules = [r for r in active_rules if r.orientation == "h"]
    v_rules = [r for r in active_rules if r.orientation == "v"]

    height = _median([g[4] - g[2] for g in visible]) or 1.0
    # Layout space is 0..1000 on both axes, so on an upright page an x unit is
    # shorter than a y unit. Gaps along a line are measured against the glyph
    # height in x units; the gap constants were set on A4 pages.
    width = height * (aspect or _A4_ASPECT) / _A4_ASPECT
    if turn:
        width = height * _A4_ASPECT / (aspect or _A4_ASPECT)
    lines = _lines(_words(chars, height, width), height)
    if not lines:
        return None
    ws_bounds = _column_bounds(lines, width)
    bounds, v_rule_backed = _merge_vertical_rule_bounds(
        lines, ws_bounds, v_rules, height=height, width=width
    )
    rows = _table_rows(lines, bounds, height, h_rules=h_rules)
    ncols = len(bounds) + 1

    all_words = [w for line in lines for w in line]
    table_x0 = min(w.x0 for w in all_words)
    table_x1 = max(w.x1 for w in all_words)
    table_w = max(1.0, table_x1 - table_x0)
    col_inks = (
        _column_ink_ranges(rows, bounds, table_x0, table_x1) if (h_rules or v_rule_backed) else []
    )

    out = ["<table>"]
    grid: list[list[str]] = []
    for row_idx, row_lines in enumerate(rows):
        spans = (
            _detect_row_colspans(
                row_idx,
                rows,
                bounds,
                col_inks,
                table_w=table_w,
                height=height,
                width=width,
                h_rules=h_rules,
                v_rules=v_rules,
                v_rule_backed=v_rule_backed,
            )
            if (h_rules or v_rule_backed)
            else []
        )
        if spans:
            # Map every column c to its owning (c_start, c_end) slot.
            col_to_span: dict[int, tuple[int, int]] = {}
            for sp in spans:
                for c in range(sp[0], sp[1] + 1):
                    col_to_span[c] = sp
            slot_order: list[tuple[int, int]] = []
            c = 0
            while c < ncols:
                sp = col_to_span.get(c, (c, c))
                slot_order.append(sp)
                c = sp[1] + 1

            slot_lines: dict[tuple[int, int], list[str]] = {sp: [] for sp in slot_order}
            for line in row_lines:
                per_slot: dict[tuple[int, int], list[str]] = {}
                for word in line:
                    col = _column(word.x_centre, bounds)
                    sp = col_to_span.get(col, (col, col))
                    per_slot.setdefault(sp, []).append(word.text)
                for sp, words in per_slot.items():
                    slot_lines[sp].append(" ".join(words))

            row_grid = [""] * ncols
            out.append("<tr>")
            for sp in slot_order:
                text = _cell_text(slot_lines[sp]) if slot_lines[sp] else ""
                span_len = sp[1] - sp[0] + 1
                for col in range(sp[0], sp[1] + 1):
                    row_grid[col] = text
                if span_len > 1:
                    out.append(f'<td colspan="{span_len}">{html.escape(text)}</td>')
                else:
                    out.append(f"<td>{html.escape(text)}</td>")
            out.append("</tr>")
            grid.append(row_grid)
            continue

        cells: list[list[str]] = [[] for _ in range(ncols)]
        for line in row_lines:
            parts: dict[int, list[str]] = {}
            if _spans_columns(_phrases(line, width), bounds):
                # One cell, in the column the line starts in.
                parts[_column(line[0].x_centre, bounds)] = [w.text for w in line]
            else:
                for word in line:
                    parts.setdefault(_column(word.x_centre, bounds), []).append(word.text)
            for column, words in parts.items():
                cells[column].append(" ".join(words))
        row_texts = [_cell_text(cell) if cell else "" for cell in cells]
        grid.append(row_texts)
        out.append("<tr>")
        out.extend(f"<td>{html.escape(text)}</td>" for text in row_texts)
        out.append("</tr>")
    out.append("</table>")
    return "".join(out), grid


def build_table_html(
    chars: Sequence[Glyph],
    aspect: float | None = None,
    *,
    rules: Sequence[RulingLine] | None = None,
) -> str | None:
    """Plain HTML for the table the chars form, or None when they hold no text.

    *chars* are the region's chars in text-layer order, whitespace included,
    in layout space. *aspect* is the rendered page's height over its width
    (A4 when not given). *rules*, when given, supply vector ruling lines in the
    same layout frame. Every row becomes a ``<tr>`` of ``<td>`` cells (with
    ``colspan`` where vector rules show merged cells); no row is promoted to a
    header, so the table parser decides that as it does for OCR output.
    """
    rebuilt = build_table_grid(chars, aspect=aspect, rules=rules)
    return None if rebuilt is None else rebuilt[0]
