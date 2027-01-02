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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

from bibr.ocr.table_headers import complete_header, detect_header_rows
from bibr.utils.inline_markup import SUB, SUP
from bibr.utils.inline_markup import transfer as transfer_inline_markup

logger = logging.getLogger(__name__)


class RebuiltTable(NamedTuple):
    """Canonical rebuilt table: HTML, 2D expanded cell grid, and ``<thead>`` row count."""

    html: str
    grid: list[list[str]]
    header_rows: int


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
# Between two digits a word ends at this share of a digit's own height. The box of a
# "1" is narrow: the two of "11" stand up to 0.82 apart, two columns of numbers 1.5 or more.
_DIGIT_GAP = 1.0
# Two chars whose boxes agree within this many layout units are one glyph (a ligature).
_SAME_GLYPH_TOLERANCE = 0.05
# A glyph that shares at least this share of its height, or of the word's if that is
# lower, with the word before it is on the word's line, wherever its centre sits.
_SAME_LINE_OVERLAP = 0.5
# A raised digit belongs to the letter before it when at most this share of the median
# glyph width parts them. A space is wider, from about 0.35.
_RAISED_DIGIT_GAP = 0.25
_RAISED_DIGITS = frozenset("²³¹⁰⁴⁵⁶⁷⁸⁹")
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
    html_text: str | None = None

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


def _render_script_runs(runs: list[tuple[str, int]]) -> str | None:
    """Render glyph ``(text, style)`` runs with ``<sup>``/``<sub>`` tags, or None if unstyled."""
    if not any(st for _, st in runs):
        return None
    parts: list[str] = []
    cur_tag: str | None = None
    buf: list[str] = []

    def _flush() -> None:
        if not buf:
            return
        escaped = html.escape("".join(buf))
        parts.append(f"<{cur_tag}>{escaped}</{cur_tag}>" if cur_tag else escaped)
        buf.clear()

    for ch, st in runs:
        tag = "sup" if (st & SUP) else ("sub" if (st & SUB) else None)
        if tag != cur_tag:
            _flush()
            cur_tag = tag
        buf.append(ch)
    _flush()
    return "".join(parts)


def _cell_html(plain_text: str, word_lines: list[list[_Word]]) -> str:
    """HTML for a cell: preserves ``<sup>``/``<sub>`` while matching *plain_text* verbatim."""
    if not plain_text:
        return ""
    if not any(w.html_text is not None for line in word_lines for w in line):
        return html.escape(plain_text)
    source = "\n".join(
        " ".join(w.html_text if w.html_text is not None else html.escape(w.text) for w in line)
        for line in word_lines
    )
    transferred = transfer_inline_markup(plain_text, source)
    return transferred if transferred is not None else html.escape(plain_text)


def _is_raised_beside(
    box: tuple[float, float, float, float], word: _Word, height: float, width: float
) -> bool:
    """Whether a raised digit at *box* stands at the upper right corner of *word* ("χ²").

    Its foot reaches the top of a low letter only just, so the two share too little of
    their height for :data:`_SAME_LINE_OVERLAP`.
    """
    x0, y0, _, y1 = box
    return (
        word.text[-1].isalpha()
        and abs(x0 - word.x1) <= _RAISED_DIGIT_GAP * width
        and y0 < word.y0
        and word.y0 - 0.1 * height <= y1 < word.y1
    )


def _words(
    chars: Sequence[Glyph],
    height: float,
    width: float,
    *,
    script_by_box: Mapping[tuple[float, float, float, float], int] | None = None,
) -> list[_Word]:
    """Words in text-layer order: split at whitespace, line changes and wide gaps."""
    words: list[_Word] = []
    word_runs: list[list[tuple[str, int]]] | None = [] if script_by_box else None
    current: _Word | None = None
    current_runs: list[tuple[str, int]] | None = None
    # The word that a line break of the text layer has just ended.
    broken: _Word | None = None
    last_box: tuple[float, float, float, float] | None = None
    for ch, x0, y0, x1, y1 in chars:
        # PDFium marks line-end hyphens with U+FFFE, which breaks R text matching.
        # Collapsed rotated headers can carry U+FFFE inside a multi-char token.
        if "\ufffe" in ch:
            ch = ch.replace("\ufffe", "-")
        if not ch or ch.isspace() or x1 <= x0 or y1 <= y0:
            broken = (current or broken) if ch in {"\r", "\n"} else None
            current = None
            current_runs = None
            last_box = None
            continue
        box = (x0, y0, x1, y1)
        script = (
            script_by_box.get((round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)), 0)
            if script_by_box
            else 0
        )
        # PDFium breaks the line before a digit that is raised high enough.
        before = current or broken
        broken = None
        raised = (
            before is not None
            and (ch in _RAISED_DIGITS or (ch.isdigit() and bool(script & SUP)))
            and _is_raised_beside(box, before, height, width)
        )
        if raised and current is None:
            current = before
            current_runs = word_runs[-1] if word_runs else None
        # One glyph that stands for several chars (an "fi" or "ffl" ligature) comes
        # as those chars with the glyph's box each: the second starts where the
        # first did, which is no step back along the line.
        same_glyph = last_box is not None and all(
            abs(a - b) <= _SAME_GLYPH_TOLERANCE for a, b in zip(box, last_box, strict=True)
        )
        last_box = box
        if current is not None and not same_glyph and not raised:
            same_line = abs((y0 + y1) / 2.0 - current.y_centre) <= _ROW_CENTRE_TOLERANCE * height
            if not same_line:
                overlap = min(y1, current.y1) - max(y0, current.y0)
                if (
                    ch == ","
                    or (y1 - y0) < 0.5 * height
                    or (current.y1 - current.y0) < 0.5 * height
                ):
                    # Small punctuation (a decimal point, comma, dash) sits at the baseline
                    # or cap height rather than the line centre; keep it attached when its
                    # vertical span still overlaps the adjacent glyph. A comma can be higher
                    # than half of the low letters, and most of it hangs below the line.
                    same_line = overlap > 0
                else:
                    # Glyph boxes are tight: a "y" hangs under the letters before it and
                    # a "d" stands over them, so their centres part by more than the
                    # tolerance where most glyphs are as low as an "a". On one line the
                    # two still share most of the lower one's height; a line under this
                    # one shares none of it.
                    same_line = overlap >= _SAME_LINE_OVERLAP * min(
                        y1 - y0, current.y1 - current.y0
                    )
            gap = x0 - current.x1
            limit = _WORD_GAP * width
            if ch.isdigit() and current.text[-1].isdigit():
                limit = max(limit, _DIGIT_GAP * (y1 - y0) * width / height)
            if not same_line or gap > limit or gap < -_WORD_GAP * width:
                current = None
                current_runs = None
        if current is None:
            current = _Word(ch, x0, y0, x1, y1)
            words.append(current)
            if word_runs is not None:
                current_runs = [(ch, script)]
                word_runs.append(current_runs)
        else:
            current.text += ch
            current.x1 = max(current.x1, x1)
            current.y0 = min(current.y0, y0)
            current.y1 = max(current.y1, y1)
            if current_runs is not None:
                current_runs.append((ch, script))
    if word_runs is not None:
        for word, runs in zip(words, word_runs, strict=True):
            word.html_text = _render_script_runs(runs)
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
    min_gap = _MIN_COLUMN_GAP * unit
    bounds: list[float] = []
    run_start: int | None = None
    for x, count in enumerate(crossing):
        if count <= allowed:
            if run_start is None:
                run_start = x
        elif run_start is not None:
            # Only a gap with words on both sides separates columns.
            if run_start > 0 and x - run_start >= min_gap:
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
    # A mark (a decimal point, a comma) sits at the foot of its line: the step to it
    # and from it is as much across the line as along it, whichever way the line runs,
    # and a table of decimals turned a quarter would be voted upright by its points.
    typical = _median([max(g[3] - g[1], g[4] - g[2]) for g in visible])
    visible = [g for g in visible if max(g[3] - g[1], g[4] - g[2]) >= 0.5 * typical]
    up = down = across = 0
    h_word_ys: list[float] = []
    h_run_len = 1 if visible else 0
    h_run_y = (visible[0][2] + visible[0][4]) / 2.0 if visible else 0.0

    def _flush_h_run() -> None:
        if h_run_len >= 3:
            h_word_ys.append(h_run_y)

    for a, b in zip(visible, visible[1:], strict=False):
        same_glyph = all(
            abs(ca - cb) <= _SAME_GLYPH_TOLERANCE for ca, cb in zip(a[1:], b[1:], strict=True)
        )
        if same_glyph:
            continue
        dx = (b[1] + b[3]) / 2.0 - (a[1] + a[3]) / 2.0
        dy = (b[2] + b[4]) / 2.0 - (a[2] + a[4]) / 2.0
        size = max(a[3] - a[1], a[4] - a[2], b[3] - b[1], b[4] - b[2])
        if abs(dx) > 2 * size or abs(dy) > 2 * size or (dx == 0 and dy == 0):
            _flush_h_run()
            h_run_len = 1
            h_run_y = (b[2] + b[4]) / 2.0
            continue
        if abs(dy) > abs(dx):
            up += dy < 0
            down += dy > 0
            _flush_h_run()
            h_run_len = 1
            h_run_y = (b[2] + b[4]) / 2.0
        else:
            across += 1
            y_ov = min(a[4], b[4]) - max(a[2], b[2])
            min_h = min(a[4] - a[2], b[4] - b[2])
            if (
                dx > 0
                and b[1] - a[3] <= _WORD_GAP * size
                and min_h > 0
                and y_ov >= _SAME_LINE_OVERLAP * min_h
            ):
                h_run_len += 1
                h_run_y = (h_run_y * (h_run_len - 1) + (b[2] + b[4]) / 2.0) / h_run_len
            else:
                _flush_h_run()
                h_run_len = 1
                h_run_y = (b[2] + b[4]) / 2.0
    _flush_h_run()

    # An upright table with rotated/vertical column headers and sparse or
    # symbolic body cells still prints genuine >=3-glyph horizontal words across
    # multiple row bands; a genuinely turned table (even with 2-glyph
    # subscripts) prints its words vertically.
    h_ybands: list[float] = []
    for y in sorted(h_word_ys):
        if not h_ybands or y - h_ybands[-1] >= 0.5 * typical:
            h_ybands.append(y)
    if len(h_ybands) >= 2:
        return 0

    pairs = up + down + across
    if pairs < 8 or across > 0.4 * pairs:
        return 0
    return 1 if up >= down else -1


# The marks a dotted or dashed rule is set with, as text.
_LEADER_MARKS = frozenset(".\u00b7\u2026_-\u2010\u2013\u2014")
# A rule is at least this many of one mark in a row ...
_MIN_LEADER_RUN = 6
# ... each within this many heights of the table's text from the one before: more
# than dots set with a space between them step, less than one line is from the next.
_LEADER_STEP = 1.5


def _drop_leader_rules(chars: Sequence[Glyph], aspect: float | None = None) -> list[Glyph]:
    """The chars without the dotted and dashed rules that are set as text.

    Some tables are ruled with runs of full stops or dashes instead of drawn
    lines, one run under every row. They are no part of any cell, and there can
    be more of them than of everything else: the median glyph would then be a
    dot, and every measure taken from it (what is one line, what is one word)
    would tear the text apart. A rule is a run, in text-layer order, of at
    least :data:`_MIN_LEADER_RUN` of one mark, each a short step from the one
    before, with no text set against either end. Cells that hold one dash each,
    one under the other, are a row's height apart and stay, and so does a run
    inside a word ("ACGT------ACGT") or after one ("and so on......").
    """
    marks = [
        i for i, g in enumerate(chars) if g[0] in _LEADER_MARKS and g[3] > g[1] and g[4] > g[2]
    ]
    if len(marks) < _MIN_LEADER_RUN:
        return list(chars)
    # A y unit of layout space is longer than an x unit by the page's shape; sizes
    # and steps are compared in x units, whichever way the table is turned.
    tall = aspect or _A4_ASPECT
    text_size = _median(
        [
            max(g[3] - g[1], (g[4] - g[2]) * tall)
            for g in chars
            if g[0] and not g[0].isspace() and g[0] not in _LEADER_MARKS and g[3] > g[1]
        ]
    )
    if text_size <= 0:
        return list(chars)
    reach = _LEADER_STEP * text_size

    def _step(a: Glyph, b: Glyph) -> float:
        return max(
            abs((a[1] + a[3]) - (b[1] + b[3])) / 2.0,
            abs((a[2] + a[4]) - (b[2] + b[4])) / 2.0 * tall,
        )

    def _text_against(mark: int, neighbour: int) -> bool:
        if not 0 <= neighbour < len(chars):
            return False
        g = chars[neighbour]
        if not g[0] or g[0].isspace() or g[0] in _LEADER_MARKS or g[3] <= g[1] or g[4] <= g[2]:
            return False
        return _step(chars[mark], g) <= text_size

    drop: set[int] = set()
    run: list[int] = []

    def _close() -> None:
        if (
            len(run) >= _MIN_LEADER_RUN
            and not _text_against(run[0], run[0] - 1)
            and not _text_against(run[-1], run[-1] + 1)
        ):
            drop.update(run)
        run.clear()

    previous = -1
    for i in marks:
        g = chars[i]
        if run:
            last = chars[run[-1]]
            between = chars[previous + 1 : i]
            if (
                g[0] != last[0]
                or _step(g, last) > reach
                or any(not c[0].isspace() for c in between if c[0])
            ):
                _close()
        run.append(i)
        previous = i
    _close()
    if not drop:
        return list(chars)
    return [g for i, g in enumerate(chars) if i not in drop]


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


def _compose_affine(
    outer: tuple[float, float, float, float, float, float],
    inner: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float, float, float]:
    """Compose two PDFium affine matrices ``(a, b, c, d, e, f)``: ``outer(inner(p))``."""
    a2, b2, c2, d2, e2, f2 = outer
    a1, b1, c1, d1, e1, f1 = inner
    return (
        a2 * a1 + c2 * b1,
        b2 * a1 + d2 * b1,
        a2 * c1 + c2 * d1,
        b2 * c1 + d2 * d1,
        a2 * e1 + c2 * f1 + e2,
        b2 * e1 + d2 * f1 + f2,
    )


def _container_matrix(obj: Any) -> tuple[float, float, float, float, float, float] | None:
    """Return the composed Form XObject transform mapping *obj*'s space to page space, or None."""
    container = getattr(obj, "container", None)
    if container is None:
        return None
    import pypdfium2.raw as pdfium_c

    mats: list[tuple[float, float, float, float, float, float]] = []
    cur = container
    while cur is not None:
        m = pdfium_c.FS_MATRIX()
        if pdfium_c.FPDFPageObj_GetMatrix(cur.raw, ctypes.byref(m)):
            mats.append((m.a, m.b, m.c, m.d, m.e, m.f))
        cur = getattr(cur, "container", None)
    if not mats:
        return None
    # Innermost container first, outer container last.
    acc = mats[0]
    for outer in mats[1:]:
        acc = _compose_affine(outer, acc)
    return acc


def _transform_bounds(
    left: float,
    bottom: float,
    right: float,
    top: float,
    mat: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float]:
    """Transform an axis-aligned box by affine *mat* into its bounding box."""
    a, b, c, d, e, f = mat
    corners = (
        (a * left + c * bottom + e, b * left + d * bottom + f),
        (a * right + c * bottom + e, b * right + d * bottom + f),
        (a * left + c * top + e, b * left + d * top + f),
        (a * right + c * top + e, b * right + d * top + f),
    )
    xs = [pt[0] for pt in corners]
    ys = [pt[1] for pt in corners]
    return min(xs), min(ys), max(xs), max(ys)


def _emit_path_subpaths(
    obj_raw: Any,
    *,
    is_filled: bool,
    is_stroked: bool,
    n_segs: int,
    crop_box: tuple[float, float, float, float],
    rotation: int,
    out: list[RulingLine],
    container_mat: tuple[float, float, float, float, float, float] | None = None,
) -> None:
    """Walk segments of one PDFium path object and append axis-aligned ruling lines."""
    import pypdfium2.raw as pdfium_c

    from bibr.ocr.native_text import _pdf_points_to_normalized_bbox

    mat = pdfium_c.FS_MATRIX()
    if not pdfium_c.FPDFPageObj_GetMatrix(obj_raw, ctypes.byref(mat)):
        obj_affine = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    else:
        obj_affine = (mat.a, mat.b, mat.c, mat.d, mat.e, mat.f)
    if container_mat is not None:
        ma, mb, mc, md, me, mf = _compose_affine(container_mat, obj_affine)
    else:
        ma, mb, mc, md, me, mf = obj_affine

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
        tx = ma * px.value + mc * py.value + me
        ty = mb * px.value + md * py.value + mf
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
    * stroked lines and stroked grid rectangles (``m l S``, ``re S``);
    * batched filled multi-rule paths (multiple thin closed subpaths in one path); and
    * paths nested inside Form XObjects (with container affine transforms composed).

    Returns coalesced :class:`RulingLine` instances in 0..1000 layout space (y down).
    """
    import pypdfium2.raw as pdfium_c

    from bibr.ocr.native_text import _pdf_points_to_normalized_bbox

    raw_rules: list[RulingLine] = []
    try:
        # B8: max_depth=4 descends into nested Form XObjects (max_depth=1 never descended).
        objs = page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_PATH], max_depth=4)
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

        cmat = _container_matrix(obj)
        n_segs = pdfium_c.FPDFPath_CountSegments(obj.raw)
        # Fast path only for single-subpath paths (a single line <= 2 segs or a
        # single rectangle <= 5 segs). Multi-subpath paths (e.g. two collinear
        # \cmidrule rectangles batched into one PDF path) must walk subpaths so
        # the intentional gap between them is preserved.
        if n_segs <= 5:
            if cmat is not None:
                left, bottom, right, top = _transform_bounds(left, bottom, right, top, cmat)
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
            container_mat=cmat,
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


def _full_rule_reference_width(h_rules: Sequence[RulingLine], table_w: float) -> float:
    """Reference width for distinguishing full-width rules from partial ``\\cmidrule``s.

    B3: a wide note line inside the table bbox can inflate *table_w* past the
    actual rule span, misclassifying true ``\\toprule``/``\\midrule``/``\\bottomrule``
    lines as partial rules. When horizontal rules cover at least half of
    *table_w*, measure full-width rules against the longest horizontal rule.
    """
    max_h = max((r.length for r in h_rules), default=0.0)
    if max_h >= 0.50 * table_w:
        return max_h
    return table_w


def _enclosing_rule_band(
    y_a: float,
    y_b: float,
    full_h_ys: Sequence[float],
) -> tuple[float, float] | None:
    """Return ``(y_lo, y_hi)`` if *y_a* and *y_b* sit strictly between the same
    pair of adjacent full horizontal rules, else None."""
    if len(full_h_ys) < 2:
        return None
    for y_lo, y_hi in zip(full_h_ys, full_h_ys[1:], strict=False):
        if y_lo < y_a < y_hi and y_lo < y_b < y_hi:
            return (y_lo, y_hi)
    return None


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
    full_ref_w = _full_rule_reference_width(h_rules, table_w)
    full_h_ys = sorted(r.y0 for r in h_rules if r.length >= 0.85 * full_ref_w)
    # Count full rules sitting strictly between consecutive lines (B5: row-ruled grid check).
    line_mids = [sum(w.y_centre for w in ln) / len(ln) for ln in lines]
    interior_full_rules = (
        sum(
            1
            for ry in full_h_ys
            if any(a < ry < b for a, b in zip(line_mids, line_mids[1:], strict=False))
        )
        if len(line_mids) >= 2
        else 0
    )
    is_row_ruled = interior_full_rules >= 3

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
    prev_mid = 0.0
    for line, cur_mid, cells, is_data, is_full in zip(
        lines, line_mids, cells_of, data, full, strict=True
    ):
        continues = False
        if rows and not is_data:
            rule_break = (
                prev_line is not None
                and bool(h_rules)
                and _rule_separates_lines(prev_line, line, h_rules, full_ref_w)
            )
            if not rule_break:
                top = min(w.y0 for w in line)
                above = [top - bottoms[column] for column in cells if column in bottoms]
                gap = min(above) if above else top - max(bottoms.values())
                clash = any(
                    numbers.get(column) and _has_number(words) for column, words in cells.items()
                )
                continues = not clash and gap < leading[0 if is_full else 1] * height
                # B5: inside a row-ruled bordered table, two lines enclosed between
                # the same pair of adjacent full horizontal rules belong to one cell
                # even when compressed row leading would otherwise split them.
                if not continues and not clash and is_row_ruled and gap < 2.0 * height:
                    band = _enclosing_rule_band(prev_mid, cur_mid, full_h_ys)
                    if band is not None and (band[1] - band[0]) <= 6.5 * height:
                        continues = True
        if not continues:
            rows.append([])
            bottoms, numbers = {}, {}
        rows[-1].append(line)
        prev_line = line
        prev_mid = cur_mid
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
                cur_min = mins[col]
                cur_max = maxs[col]
                mins[col] = w.x0 if cur_min is None else min(cur_min, w.x0)
                maxs[col] = w.x1 if cur_max is None else max(cur_max, w.x1)
    out: list[tuple[float, float]] = []
    for c in range(ncols):
        c_min = mins[c]
        c_max = maxs[c]
        lo = c_min if c_min is not None else edges[c]
        hi = c_max if c_max is not None else edges[c + 1]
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
        full_ref_w = _full_rule_reference_width(h_rules, table_w)
        full_below = [
            r.y0
            for r in h_rules
            if r.length >= 0.85 * full_ref_w and row_y_mid < r.y0 < next_y0 + 0.5 * height
        ]
        nearest_full_y = min(full_below) if full_below else float("inf")
        max_rule_y = min(next_y0 + 0.5 * height, row_y1 + 2.5 * height, nearest_full_y - 1.0)
        cmidrules = [
            r
            for r in h_rules
            if 0.10 * full_ref_w <= r.length < 0.85 * full_ref_w and row_y_mid < r.y0 <= max_rule_y
        ]
        # B2: never merge a numeric data row above a partial subtotal/cline rule.
        row_cells = _line_cells(row_words, bounds)
        row_is_data = _is_data_line(row_cells)
        row_phrases = [p for line in row_lines for p in _phrases(line, width)]
        if cmidrules and not row_is_data:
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
                # B2 guard: mirror Signal 2 — only merge when the row does not
                # already populate every column in the span with separate
                # uncrossed phrases (e.g., body cells above \cline{2-n}).
                span_cols = set(range(c_start, c_end + 1))
                populated = {
                    col for w in row_words if (col := _column(w.x_centre, bounds)) in span_cols
                }
                phrase_crosses_bound = any(
                    phrase[0].x0 < bounds[b] < phrase[-1].x1
                    for phrase in row_phrases
                    for b in range(c_start, c_end)
                )
                if populated and (len(populated) < len(span_cols) or phrase_crosses_bound):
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


_DETACHED_DECIMAL_AFTER_OP_RE = re.compile(r"(?P<prefix>[=<>≤≥±−–—\-(\[]\s*)\. (?=\d)")
_DETACHED_DECIMAL_LEADING_RE = re.compile(r"^\. (?=\d)")
_PROSE_WORD_RE = re.compile(r"[A-Za-z]{2,}")


def _repair_detached_decimals(line: str) -> str:
    """Rejoin a decimal point split from its digits by a literal space in a numeric cell."""
    if ". " not in line:
        return line
    out = _DETACHED_DECIMAL_AFTER_OP_RE.sub(r"\g<prefix>.", line)
    if out.startswith(". ") and not _PROSE_WORD_RE.search(out):
        out = _DETACHED_DECIMAL_LEADING_RE.sub(".", out)
    return out


def _cell_text(lines: list[str]) -> str:
    """One cell's text from its lines, with words broken at a line end joined again."""
    repaired = [_repair_detached_decimals(line) for line in lines]
    if len(repaired) == 1:
        return repaired[0]
    from bibr.input.consolidate_text import _dehyphenate_word_linewraps, _resolve_stx_marks

    return _dehyphenate_word_linewraps(_resolve_stx_marks("\n".join(repaired))).replace("\n", " ")


def _collapse_vertical_header_runs(
    chars: Sequence[Glyph],
    height: float,
    width: float,
) -> list[Glyph]:
    """B6: collapse upward-running 90°-rotated column-header glyph runs into upright words.

    In dense upright tables whose column headers are printed vertically (text
    running up the page in text-layer order), leaving the glyphs as-is turns
    each header word into a stack of single-letter rows. When >=2 distinct
    upward vertical runs of >=3 letters sit in header band(s) alongside upright
    body/stub text, each run is replaced by a single upright glyph token on its
    x-column within its horizontal band.

    The centres of the letters "par" or of ", 50" rise, too, though they stand side
    by side. So each step of a run has to be longer up the page than across it.
    """
    visible_indices = [
        i
        for i, g in enumerate(chars)
        if g[0] and not g[0].isspace() and g[3] > g[1] and g[4] > g[2]
    ]
    if len(visible_indices) < 6:
        return list(chars)

    step_limit = max(width, height)
    # The length of one unit up the page, in units across it.
    up_unit = width * _A4_ASPECT / height
    # Identify upward vertical runs in text-layer order: same x column, dy > 0 upward.
    runs: list[list[int]] = []
    cur_run: list[int] = []
    last_tall_idx: int | None = None
    for ci in visible_indices:
        g = chars[ci]
        is_small = max(g[3] - g[1], g[4] - g[2]) < 0.5 * height
        if cur_run:
            ref_idx = last_tall_idx if last_tall_idx is not None else cur_run[-1]
            prev = chars[ref_idx]
            dx = abs((g[1] + g[3]) / 2.0 - (prev[1] + prev[3]) / 2.0)
            dy = (prev[2] + prev[4]) / 2.0 - (g[2] + g[4]) / 2.0  # > 0 when running upward
            x_ov = min(g[3], prev[3]) - max(g[1], prev[1]) > 0
            if is_small and x_ov:
                x_ok = dx <= 1.2 * step_limit
            else:
                x_ok = dx <= 0.65 * step_limit and dx < dy * up_unit
            y_ok = (
                0.0
                < dy
                <= (
                    2.5 * step_limit if last_tall_idx is not None and is_small else 1.8 * step_limit
                )
            )
            # Also allow small word spaces (a single space glyph between two upward glyphs)
            # within ~2.6 * step_limit when there is a space in chars[cur_run[-1]+1 : ci].
            if not y_ok and not is_small and 0.0 < dy <= 2.6 * step_limit:
                between = chars[cur_run[-1] + 1 : ci]
                if any(c[0] and c[0].isspace() for c in between):
                    y_ok = True
            if x_ok and y_ok:
                cur_run.append(ci)
                if not is_small:
                    last_tall_idx = ci
                continue
            if len(cur_run) >= 3:
                runs.append(cur_run)
        cur_run = [ci]
        last_tall_idx = None if is_small else ci
    if len(cur_run) >= 3:
        runs.append(cur_run)

    if len(runs) < 2:
        return list(chars)

    run_idx_set = {ci for run in runs for ci in run}
    body_glyphs = [chars[ci] for ci in visible_indices if ci not in run_idx_set]
    if not body_glyphs:
        return list(chars)

    # Require >=2 distinct x-columns among the vertical runs.
    run_xs = [sum((chars[ci][1] + chars[ci][3]) / 2.0 for ci in run) / len(run) for run in runs]
    if max(run_xs) - min(run_xs) < 1.5 * width:
        return list(chars)

    # Require either that most body glyphs sit below the vertical header band OR
    # that body glyphs contain horizontal multi-glyph words (upright stub/body
    # alongside multi-row vertical headers).
    run_y_max = max(chars[ci][4] for ci in run_idx_set)
    below_count = sum(1 for g in body_glyphs if (g[2] + g[4]) / 2.0 >= run_y_max - 0.5 * height)
    if below_count < 0.7 * len(body_glyphs):
        h_pairs = 0
        for a, b in zip(body_glyphs, body_glyphs[1:], strict=False):
            dx = (b[1] + b[3]) / 2.0 - (a[1] + a[3]) / 2.0
            dy = (b[2] + b[4]) / 2.0 - (a[2] + a[4]) / 2.0
            sz = max(a[3] - a[1], a[4] - a[2], b[3] - b[1], b[4] - b[2])
            if 0 < dx <= 2 * sz and abs(dy) <= abs(dx) and min(a[4], b[4]) > max(a[2], b[2]):
                h_pairs += 1
        if h_pairs < 3:
            return list(chars)

    # Group runs into horizontal row bands by y-interval overlap so multi-level
    # vertical rows stay in separate bands without collapsing across tiers.
    run_boxes = [
        (
            min(chars[ci][1] for ci in run),
            min(chars[ci][2] for ci in run),
            max(chars[ci][3] for ci in run),
            max(chars[ci][4] for ci in run),
        )
        for run in runs
    ]
    bands: list[tuple[float, float]] = []
    run_band = [0] * len(runs)
    for idx in sorted(range(len(runs)), key=lambda i: run_boxes[i][1]):
        _, y0, _, y1 = run_boxes[idx]
        matched = None
        for b_idx, (by0, by1) in enumerate(bands):
            if min(y1, by1) - max(y0, by0) > 0:
                matched = b_idx
                bands[b_idx] = (min(by0, y0), max(by1, y1))
                break
        if matched is None:
            matched = len(bands)
            bands.append((y0, y1))
        run_band[idx] = matched

    # Merge consecutive runs in the same band and x-column (e.g. a wrapped or
    # space-separated multi-word vertical header cell).
    merged_runs: list[tuple[list[int], int]] = []
    for r_idx, run in enumerate(runs):
        b_idx = run_band[r_idx]
        xc = sum((chars[ci][1] + chars[ci][3]) / 2.0 for ci in run) / len(run)
        if merged_runs and merged_runs[-1][1] == b_idx:
            prev_run, _ = merged_runs[-1]
            prev_xc = sum((chars[ci][1] + chars[ci][3]) / 2.0 for ci in prev_run) / len(prev_run)
            prev_top = min(chars[ci][2] for ci in prev_run)
            cur_bot = max(chars[ci][4] for ci in run)
            if (
                abs(xc - prev_xc) <= 0.65 * step_limit
                and 0.0 <= prev_top - cur_bot <= 3.5 * step_limit
            ):
                prev_run.extend(run)
                continue
        merged_runs.append((list(run), b_idx))

    run_idx_set = {ci for run, _ in merged_runs for ci in run}
    run_start_map = {run[0]: (run, b_idx) for run, b_idx in merged_runs}
    out: list[Glyph] = []
    for i, g in enumerate(chars):
        if i in run_start_map:
            run, b_idx = run_start_map[i]
            parts: list[str] = []
            for pos, ci in enumerate(run):
                if pos > 0:
                    prev_ci = run[pos - 1]
                    if any(c[0] and c[0].isspace() for c in chars[prev_ci + 1 : ci]) or (
                        chars[prev_ci][2] - chars[ci][4] > 0.6 * step_limit
                    ):
                        parts.append(" ")
                parts.append(chars[ci][0])
            text = "".join(parts)
            x0 = min(chars[ci][1] for ci in run)
            x1 = max(chars[ci][3] for ci in run)
            band_y1 = bands[b_idx][1]
            band_y0 = band_y1 - height
            out.append((text, x0, band_y0, x1, band_y1))
        elif i in run_idx_set:
            continue
        else:
            out.append(g)
    return out


def _full_h_rule_between_rows(
    row_a: list[_Line],
    row_b: list[_Line],
    h_rules: Sequence[RulingLine],
    full_ref_w: float,
) -> bool:
    """True when a full-width horizontal rule sits strictly between *row_a* and *row_b*."""
    if not h_rules or not row_a or not row_b:
        return False
    a_y_mid = max(w.y1 for line in row_a for w in line) - 0.3 * _median(
        [w.y1 - w.y0 for line in row_a for w in line]
    )
    b_y_mid = min(w.y0 for line in row_b for w in line) + 0.3 * _median(
        [w.y1 - w.y0 for line in row_b for w in line]
    )
    if b_y_mid <= a_y_mid:
        return False
    return any(r.length >= 0.85 * full_ref_w and a_y_mid < r.y0 < b_y_mid for r in h_rules)


@dataclass(frozen=True)
class PreparedTableWords:
    """Provisional table words and frame geometry extracted before grid reconstruction."""

    words: list[_Word]
    words_turned: list[tuple[str, float, float, float, float]]
    words_html: list[str | None] | None
    turn: int
    height: float
    width: float
    failure_reason: str | None = None


def prepare_table_words(
    chars: Sequence[Glyph],
    aspect: float | None = None,
    *,
    script_styles: Mapping[tuple[float, float], int] | None = None,
) -> PreparedTableWords:
    """Extract normalized words, script markup, and rotation before structural grid building."""
    cleaned = _drop_leader_rules(chars, aspect)
    visible = [g for g in cleaned if g[0] and not g[0].isspace() and g[3] > g[1] and g[4] > g[2]]
    if not visible:
        return PreparedTableWords(
            words=[],
            words_turned=[],
            words_html=None,
            turn=0,
            height=1.0,
            width=1.0,
            failure_reason="no_visible_glyphs",
        )
    turn = _rotation(visible)
    script_by_box: dict[tuple[float, float, float, float], int] | None = None
    if script_styles:
        mapped: dict[tuple[float, float, float, float], int] = {}
        for g in cleaned:
            if not g[0] or g[0].isspace() or g[3] <= g[1] or g[4] <= g[2]:
                continue
            st = script_styles.get((round((g[1] + g[3]) * 0.5, 2), round((g[2] + g[4]) * 0.5, 2)))
            if st and (st & (SUP | SUB)):
                tg = _turn(g, turn) if turn else g
                mapped[(round(tg[1], 2), round(tg[2], 2), round(tg[3], 2), round(tg[4], 2))] = (
                    st & (SUP | SUB)
                )
        if mapped:
            script_by_box = mapped
    turned_chars = [_turn(g, turn) for g in cleaned] if turn else list(cleaned)
    turned_visible = [_turn(g, turn) for g in visible] if turn else visible

    height = _median([g[4] - g[2] for g in turned_visible]) or 1.0
    # Layout space is 0..1000 on both axes, so on an upright page an x unit is
    # shorter than a y unit. Gaps along a line are measured against the glyph
    # height in x units; the gap constants were set on A4 pages.
    # B1: after _turn(), height is in page x-units (W/1000) and line gaps are in
    # page y-units (H/1000), so physical-point invariance requires dividing by
    # (aspect * _A4_ASPECT), not multiplying by (_A4_ASPECT / aspect).
    eff_aspect = aspect or _A4_ASPECT
    width = height * eff_aspect / _A4_ASPECT
    if turn:
        width = height / (eff_aspect * _A4_ASPECT)
    else:
        turned_chars = _collapse_vertical_header_runs(turned_chars, height, width)

    words = _words(turned_chars, height, width, script_by_box=script_by_box)
    if not words:
        return PreparedTableWords(
            words=[],
            words_turned=[],
            words_html=None,
            turn=turn,
            height=height,
            width=width,
            failure_reason="no_words_or_lines",
        )
    words_turned = [(w.text, w.x0, w.y0, w.x1, w.y1) for w in words]
    words_html = (
        [w.html_text for w in words] if any(w.html_text is not None for w in words) else None
    )
    return PreparedTableWords(
        words=words,
        words_turned=words_turned,
        words_html=words_html,
        turn=turn,
        height=height,
        width=width,
        failure_reason=None,
    )


def _framed_header_top(
    lines: list[_Line], phrases: list[list[_Word]], bounds: list[float], rules: Sequence[RulingLine]
) -> float | None:
    """A frame can separate a close title from a header spanning several lines."""
    from bibr.structure.float_labels import is_bare_label

    # A typesetter can space the label apart from its title. Both must
    # start in the stub column, or they could be two different cells.
    if len(phrases) != 1 and not (
        len(phrases) == 2
        and is_bare_label(" ".join(w.text for w in phrases[0]), "table")
        and _column(phrases[1][0].x_centre, bounds) == 0
    ):
        return None

    left = min(w.x0 for row in lines[1:] for w in row)
    right = max(w.x1 for row in lines[1:] for w in row)
    across = [r for r in rules if r.orientation == "h" and r.x0 <= left and r.x1 >= right]
    bottom = max(w.y1 for w in lines[0])
    start = min(w.y0 for w in lines[1])
    edge = next((r for r in across if bottom < r.y0 < start), None)
    end = min((r.y0 for r in across if r.y0 > start), default=None)
    if edge is None or end is None:
        return None
    # Both sides must begin at this rule. A divider inside an existing
    # frame does not put its preceding row outside the table.
    for x in (edge.x0, edge.x1):
        if not any(
            r.orientation == "v"
            and abs(r.x0 - x) <= _RULE_MERGE_GAP
            and bottom < r.y0 < start
            and abs(r.y0 - edge.y0) <= _RULE_MERGE_GAP
            and r.y1 >= end - _RULE_MERGE_GAP
            for r in rules
        ):
            return None

    # A group name can precede the first data row. Require repeated
    # numeric rows aligned with at least two named columns beyond the stub.
    named: set[int] = set()
    matches = 0
    for row in lines[1:]:
        cells = _line_cells(row, bounds)
        if max(w.y1 for w in row) < end:
            if _is_data_line(cells):
                return None
            named.update(cells.keys() - {0})
        elif (
            min(w.y0 for w in row) > end and _is_data_line(cells) and len(named & cells.keys()) >= 2
        ):
            matches += 1
            if matches == 2:
                return edge.y0
    return None


def header_below_title(
    chars: Sequence[Glyph], aspect: float | None, rules: Sequence[RulingLine] = ()
) -> float | None:
    """Top of a named header under one isolated line, in upright layout coordinates.

    PDF text lines can join several cells into what looks like a sentence. Check
    the gaps in the print, then require columns shared by the header and data.
    """
    prepared = prepare_table_words(chars, aspect)
    if prepared.turn or not prepared.words:
        return None
    lines = _lines(prepared.words, prepared.height)
    if len(lines) < 3:
        return None
    phrases = _phrases(lines[0], prepared.width)
    top = min(w.y0 for w in lines[1])
    bounds = _column_bounds(lines[1:], prepared.width)
    if len(phrases) == 1 and top - max(w.y1 for w in lines[0]) >= prepared.height:
        header = _line_cells(lines[1], bounds)
        data = _line_cells(lines[2], bounds)
        if (
            len(header.keys() & data.keys()) >= 2
            and not _is_data_line(header)
            and _is_data_line(data)
        ):
            return top
    return _framed_header_top(lines, phrases, bounds, rules) if rules else None


def build_table_structure(
    chars: Sequence[Glyph],
    aspect: float | None = None,
    *,
    rules: Sequence[RulingLine] | None = None,
    tsr_meta: dict[str, Any] | None = None,
    script_styles: Mapping[tuple[float, float], int] | None = None,
) -> RebuiltTable | None:
    """Rebuild HTML (with explicit ``<thead>``/``<tbody>``), 2D cell grid, and header count."""
    prepared = prepare_table_words(chars, aspect=aspect, script_styles=script_styles)
    if prepared.failure_reason is not None:
        if tsr_meta is not None:
            tsr_meta["failure_reason"] = prepared.failure_reason
        return None
    turn = prepared.turn
    height = prepared.height
    width = prepared.width
    if tsr_meta is not None:
        # Populate provisional words/rotation BEFORE structural reconstruction so
        # downstream AE3-TL rescue still has usable geometry if building fails.
        tsr_meta["words_turned"] = prepared.words_turned
        if prepared.words_html is not None:
            tsr_meta["words_html"] = prepared.words_html
        tsr_meta["turn"] = turn
    active_rules: list[RulingLine] = []
    if rules:
        active_rules = [_turn_rule(r, turn) for r in rules] if turn else list(rules)
    h_rules = [r for r in active_rules if r.orientation == "h"]
    v_rules = [r for r in active_rules if r.orientation == "v"]

    lines = _lines(prepared.words, height)
    if not lines:
        if tsr_meta is not None:
            tsr_meta["failure_reason"] = "no_words_or_lines"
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
    full_ref_w = _full_rule_reference_width(h_rules, table_w)
    col_inks = (
        _column_ink_ranges(rows, bounds, table_x0, table_x1) if (h_rules or v_rule_backed) else []
    )

    # First pass: resolve cell spans and cell text for every row.
    row_specs: list[list[tuple[int, str]]] = []  # per row: list of (colspan, text)
    grid: list[list[str]] = []
    merged: list[tuple[int, int, int, int, float]] = []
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
            slot_word_lines: dict[tuple[int, int], list[list[_Word]]] = {
                sp: [] for sp in slot_order
            }
            for line in row_lines:
                per_slot: dict[tuple[int, int], list[_Word]] = {}
                for word in line:
                    col = _column(word.x_centre, bounds)
                    sp = col_to_span.get(col, (col, col))
                    per_slot.setdefault(sp, []).append(word)
                for sp, words in per_slot.items():
                    slot_lines[sp].append(" ".join(w.text for w in words))
                    slot_word_lines[sp].append(words)

            row_grid = [""] * ncols
            spec: list[tuple[int, str]] = []
            for sp in slot_order:
                text = _cell_text(slot_lines[sp]) if slot_lines[sp] else ""
                cell_markup = _cell_html(text, slot_word_lines[sp]) if text else ""
                span_len = sp[1] - sp[0] + 1
                for col in range(sp[0], sp[1] + 1):
                    row_grid[col] = text
                spec.append((span_len, cell_markup))
            row_specs.append(spec)
            grid.append(row_grid)
            merged.extend((row_idx, row_idx, left, right, 1.0) for left, right in spans)
            continue

        cells: list[list[str]] = [[] for _ in range(ncols)]
        cell_word_lines: list[list[list[_Word]]] = [[] for _ in range(ncols)]
        for line in row_lines:
            parts: dict[int, list[_Word]] = {}
            if _spans_columns(_phrases(line, width), bounds):
                # One cell, in the column the line starts in.
                parts[_column(line[0].x_centre, bounds)] = list(line)
            else:
                for word in line:
                    parts.setdefault(_column(word.x_centre, bounds), []).append(word)
            for column, words in parts.items():
                cells[column].append(" ".join(w.text for w in words))
                cell_word_lines[column].append(words)
        row_texts = [_cell_text(cell) if cell else "" for cell in cells]
        grid.append(row_texts)
        row_specs.append(
            [
                (1, _cell_html(text, cell_word_lines[col]) if text else "")
                for col, text in enumerate(row_texts)
            ]
        )

    # Second pass: shared header-row detection (booktabs midrule -> colspan -> numeric jump).
    h_rule_after_row = [
        _full_h_rule_between_rows(rows[i], rows[i + 1], h_rules, full_ref_w)
        if i + 1 < len(rows)
        else False
        for i in range(len(rows))
    ]
    header_rows = detect_header_rows(
        grid, merged, h_rule_after_row=h_rule_after_row if h_rules else None
    )
    header_rows = complete_header(header_rows, grid, merged)

    def _render_row(spec: list[tuple[int, str]], tag: str) -> str:
        parts = ["<tr>"]
        for span_len, cell_markup in spec:
            if span_len > 1:
                parts.append(f'<{tag} colspan="{span_len}">{cell_markup}</{tag}>')
            else:
                parts.append(f"<{tag}>{cell_markup}</{tag}>")
        parts.append("</tr>")
        return "".join(parts)

    out = ["<table>"]
    if header_rows > 0:
        out.append("<thead>")
        out.extend(_render_row(row_specs[i], "th") for i in range(header_rows))
        out.append("</thead><tbody>")
        out.extend(_render_row(row_specs[i], "td") for i in range(header_rows, len(row_specs)))
        out.append("</tbody>")
    else:
        out.extend(_render_row(spec, "td") for spec in row_specs)
    out.append("</table>")
    if tsr_meta is not None:
        tsr_meta["words_turned"] = [(w.text, w.x0, w.y0, w.x1, w.y1) for w in all_words]
        if any(w.html_text is not None for w in all_words):
            tsr_meta["words_html"] = [w.html_text for w in all_words]
        tsr_meta["turn"] = turn
    return RebuiltTable("".join(out), grid, header_rows)


def build_table_grid(
    chars: Sequence[Glyph],
    aspect: float | None = None,
    *,
    rules: Sequence[RulingLine] | None = None,
) -> tuple[str, list[list[str]]] | None:
    """HTML and 2D cell grid for the table the chars form, or None when empty.

    Returning both the serialized HTML (kept verbatim for ``table[].html``) and
    the cell grid lets ``parse_media`` construct the ``DataFrame`` directly
    without round-tripping through an HTML parser.
    """
    rebuilt = build_table_structure(chars, aspect=aspect, rules=rules)
    return None if rebuilt is None else (rebuilt.html, rebuilt.grid)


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
