"""Rows, columns and merged cells of a table, from the page image (pure ONNX Runtime).

In standard mode the words of a table come from the PDF's text layer. AE3-TL
(``APEXE3HQ/ae3-tl``, Apache 2.0, 124 MB), a D-FINE detector trained on PubTables-1M
and PubTables-v2, says where the rows and columns are: it looks at the page that
``LayoutStage`` rendered and gives boxes for rows, columns, column headers, headings
of row groups and merged cells. The words are then put into the cells that these
boxes form. The model never reads text, so it cannot change a number.

It needs only ``onnxruntime``, ``numpy`` and ``PIL``, all core ``bibr`` dependencies.
"""

from __future__ import annotations

import gc
import html as html_lib
import logging
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from bibr.ocr.table_headers import _is_numeric_cell, _is_numeric_data_row, complete_header
from bibr.ocr.text_layer_tables import RebuiltTable, _cell_text, _median

if TYPE_CHECKING:
    from PIL import Image

    from bibr.ocr.text_layer_tables import RulingLine

logger = logging.getLogger(__name__)

TSR_DEFAULT_MODEL_ID = "APEXE3HQ/ae3-tl"
TSR_DEFAULT_REVISION = "d48bccd05164f70bdb6442476c6d4da93569ab08"
TSR_MODEL_FILE = "weights/ae3tl_pages_v3_ep1_fp32_opset17.onnx"
# Part of the OCR cache key: raise it when the same boxes give another table.
TSR_NORMALIZER_VERSION = "ae3-tl-v1"

# The model takes a page as a square, whatever the page's shape.
_INPUT_SIDE = 768

# Its classes for upright tables. The others are 0 (the whole table), 6 and 7 (caption
# and footer) and 8 to 15 (the same eight for turned tables; bibr turns the page instead).
_CLS_COLUMN = 1
_CLS_ROW = 2
_CLS_COLUMN_HEADER = 3
_CLS_PROJECTED_ROW_HEADER = 4
_CLS_SPANNING_CELL = 5
_N_CLASSES = 16

_SCORE_THRESHOLD = 0.50
_SPAN_SCORE_THRESHOLD = 0.55
_NMS_1D_IOU = 0.45
_PAREN_CONT_CELL_RE = re.compile(r"^\s*(?:(?:\([^)]+\)|\[[^\]]+\])(?:\s*[*∗†‡a-z])*\s*)+$")
# A cell whose text ends like this goes on in the next line: "868.82 ±" / "85.76".
_UNFINISHED_CELL_RE = re.compile(r"(?:[±+(\[,;:/=<>~–−-]|\bto|\band)$")
_LETTER_RE = re.compile(r"[^\W\d_]")
# When more rows than this hold two lines of values, the table puts two values into a cell.
_MAX_JOINED_ROW_SHARE = 1 / 3
_Word = tuple[str, float, float, float, float]
_Band = tuple[float, float, float]


class TableObject(NamedTuple):
    """One detection of the model: its class, its score and its box as shares of a page or a table."""

    cls: int
    score: float
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass(frozen=True)
class TablePrediction:
    """The table that the detected boxes and the words of the text layer give."""

    rebuilt: RebuiltTable | None
    n_rows: int = 0
    n_cols: int = 0
    header_rows: int = 0
    has_spans: bool = False
    bottom: float = 1.0
    """Where the last row ends, as a share of the table's box."""


def resolve_table_model_file(
    model_id: str = TSR_DEFAULT_MODEL_ID,
    revision: str | None = TSR_DEFAULT_REVISION,
) -> Path | None:
    """Resolve the ONNX model file, downloading it from the Hub if needed.

    Accepts a Hugging Face Hub repo id (``org/repo``), a local directory
    containing the pinned file or ``model.onnx``, or a direct ``.onnx``
    file path. Returns ``None`` (logging a warning) when unavailable so callers
    degrade cleanly to the text-layer table rebuilder.
    """
    if not model_id:
        return None
    from bibr.utils.ml_runtime import is_hub_repo_id

    if not is_hub_repo_id(model_id, warn=False):
        path = Path(model_id).expanduser()
        if path.is_file():
            return path
        for candidate in (path / TSR_MODEL_FILE, path / "model.onnx"):
            if candidate.is_file():
                return candidate
        logger.warning(
            "Local table specialist path %s does not contain %s or model.onnx; "
            "falling back to text-layer table rebuilder",
            path,
            TSR_MODEL_FILE,
        )
        return None

    from bibr.utils.hf_cache import hf_download_or_cached, hub_offline

    try:
        return Path(hf_download_or_cached(model_id, TSR_MODEL_FILE, revision))
    except Exception as exc:  # noqa: BLE001 — degrade gracefully to text-layer tables
        reason = str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__
        if hub_offline():
            logger.warning(
                "Table structure specialist (%s@%s) is not in the Hub cache and "
                "HF_HUB_OFFLINE is set (%s); falling back to text-layer tables",
                model_id,
                (revision or "main")[:8],
                reason,
            )
        else:
            logger.warning(
                "Could not download table structure specialist (%s@%s): %s; "
                "falling back to text-layer tables",
                model_id,
                (revision or "main")[:8],
                reason,
            )
        return None


def _nearest_band(lo: float, hi: float, bands: Sequence[_Band]) -> int:
    """The row or column that shares the most of *lo* to *hi*, else the one with the nearest middle."""
    shared = [min(hi, end) - max(lo, start) for start, end, _ in bands]
    if max(shared) > 0:
        return max(range(len(bands)), key=shared.__getitem__)
    return min(range(len(bands)), key=lambda i: abs(bands[i][0] + bands[i][1] - lo - hi))


def _nms_1d(
    intervals: Sequence[tuple[float, float, float]], iou_thr: float = _NMS_1D_IOU
) -> list[tuple[float, float, float]]:
    """Non-maximum suppression on 1D ``(lo, hi, score)`` intervals, sorted by midpoint."""
    ordered = sorted(intervals, key=lambda x: -x[2])
    kept: list[tuple[float, float, float]] = []
    for lo, hi, score in ordered:
        duplicate = False
        for klo, khi, _ in kept:
            inter = max(0.0, min(hi, khi) - max(lo, klo))
            union = max(hi, khi) - min(lo, klo)
            if union > 0.0 and inter / union > iou_thr:
                duplicate = True
                break
        if not duplicate:
            kept.append((lo, hi, score))
    kept.sort(key=lambda x: (x[0] + x[1]) / 2.0)
    return kept


def padded_table_box(
    bbox: Sequence[float], page_size: tuple[int, int], *, pad_px: int = 4
) -> tuple[float, float, float, float]:
    """The table's box in 0..1000 layout space, wider by *pad_px* pixels of the page image on each side."""
    pad_x, pad_y = (pad_px * 1000.0 / max(1, side) for side in page_size)
    x0, y0, x1, y1 = (float(v) for v in bbox[:4])
    return (
        max(0.0, x0 - pad_x),
        max(0.0, y0 - pad_y),
        min(1000.0, x1 + pad_x),
        min(1000.0, y1 + pad_y),
    )


def objects_in_table(
    objects: Sequence[TableObject], table_box: tuple[float, float, float, float], turn: int = 0
) -> list[TableObject]:
    """The objects of a page that lie at least half in *table_box*, as shares of that box.

    *table_box* is in the layout space of the page as it is printed. The objects are
    shares of the page as the model saw it, turned until the table stands upright.
    """
    from bibr.ocr.text_layer_tables import _turn

    left, top, right, bottom = table_box
    if turn:
        _, left, top, right, bottom = _turn(("", *table_box), turn)
    width, height = max(1e-6, right - left), max(1e-6, bottom - top)
    inside: list[TableObject] = []
    for obj in objects:
        x0, x1 = ((x * 1000.0 - left) / width for x in (obj.x0, obj.x1))
        y0, y1 = ((y * 1000.0 - top) / height for y in (obj.y0, obj.y1))
        area = (x1 - x0) * (y1 - y0)
        shared = max(0.0, min(x1, 1.0) - max(x0, 0.0)) * max(0.0, min(y1, 1.0) - max(y0, 0.0))
        if area > 0.0 and shared >= 0.5 * area:
            inside.append(TableObject(obj.cls, obj.score, x0, y0, x1, y1))
    return inside


def normalize_words_to_crop(
    words_turned: Sequence[tuple[str, float, float, float, float]],
    crop_norm_bbox: tuple[float, float, float, float],
    turn: int = 0,
) -> list[tuple[str, float, float, float, float]]:
    """Map table words (already rotated by *turn*) into ``[0, 1]`` coordinates of *crop_norm_bbox*."""
    from bibr.ocr.text_layer_tables import _turn

    bx0, by0, bx1, by1 = crop_norm_bbox
    if turn:
        turned_box = _turn(("x", bx0, by0, bx1, by1), turn)
        bx0, by0, bx1, by1 = turned_box[1], turned_box[2], turned_box[3], turned_box[4]
    bw = max(1e-3, bx1 - bx0)
    bh = max(1e-3, by1 - by0)
    out: list[tuple[str, float, float, float, float]] = []
    for text, wx0, wy0, wx1, wy1 in words_turned:
        out.append(
            (
                text,
                max(0.0, min(1.0, (wx0 - bx0) / bw)),
                max(0.0, min(1.0, (wy0 - by0) / bh)),
                max(0.0, min(1.0, (wx1 - bx0) / bw)),
                max(0.0, min(1.0, (wy1 - by0) / bh)),
            )
        )
    return out


def normalize_rules_to_crop(
    rules_turned: Sequence[RulingLine],
    crop_norm_bbox: tuple[float, float, float, float],
    turn: int = 0,
) -> list[RulingLine]:
    """Apply the exact same crop transform as for words. The rules are already upright."""
    from bibr.ocr.text_layer_tables import RulingLine

    coords = [(r.orientation, r.x0, r.y0, r.x1, r.y1) for r in rules_turned]
    normalized = normalize_words_to_crop(coords, crop_norm_bbox, turn)
    return [
        RulingLine(rule.orientation, x0, y0, x1, y1)
        for rule, (_, x0, y0, x1, y1) in zip(rules_turned, normalized, strict=True)
        if x1 > x0 or y1 > y0
    ]


def assign_words_to_boxes(
    words: Sequence[tuple[str, float, float, float, float]],
    boxes: Sequence[tuple[float, float, float, float]],
) -> list[list[tuple[str, float, float, float, float]]]:
    """Assign each word to its best-overlapping cell box (IoA first, nearest fallback)."""
    assigned: list[list[tuple[str, float, float, float, float]]] = [[] for _ in boxes]
    if not boxes or not words:
        return assigned

    n_words = len(words)
    w_arr = np.fromiter(
        (v for w in words for v in (w[1], w[2], w[3], w[4])),
        dtype=np.float64,
        count=n_words * 4,
    ).reshape(n_words, 4)
    b_arr = np.asarray(boxes, dtype=np.float64)

    wx0 = w_arr[:, 0:1]
    wy0 = w_arr[:, 1:2]
    wx1 = w_arr[:, 2:3]
    wy1 = w_arr[:, 3:4]
    bx0 = b_arr[None, :, 0]
    by0 = b_arr[None, :, 1]
    bx1 = b_arr[None, :, 2]
    by1 = b_arr[None, :, 3]

    wa = np.maximum(1e-9, (wx1 - wx0) * (wy1 - wy0))
    ix = np.maximum(0.0, np.minimum(wx1, bx1) - np.maximum(wx0, bx0))
    iy = np.maximum(0.0, np.minimum(wy1, by1) - np.maximum(wy0, by0))
    ioa = (ix * iy) / wa

    best_idx = np.argmax(ioa, axis=1)
    best_ioa = ioa[np.arange(n_words), best_idx]
    no_ov = np.flatnonzero(best_ioa <= 0.0)
    if no_ov.size:
        wcx = (w_arr[no_ov, 0] + w_arr[no_ov, 2]) * 0.5
        wcy = (w_arr[no_ov, 1] + w_arr[no_ov, 3]) * 0.5
        dx = np.maximum(0.0, np.maximum(bx0 - wcx[:, None], wcx[:, None] - bx1))
        dy = np.maximum(0.0, np.maximum(by0 - wcy[:, None], wcy[:, None] - by1))
        dist = np.hypot(dx, dy)
        nearest = np.argmin(dist, axis=1)
        min_d = dist[np.arange(no_ov.size), nearest]
        best_idx[no_ov] = np.where(min_d <= 0.12, nearest, -1)

    for w, bidx in zip(words, best_idx.tolist(), strict=True):
        if bidx >= 0:
            assigned[bidx].append(w)
    return assigned


def _word_lines(words: Sequence[_Word]) -> list[list[_Word]]:
    """Cluster PDF words by the vertical centers of their glyph boxes."""
    med_h = _median([max(1e-4, w[4] - w[2]) for w in words]) or 0.01
    sorted_w = sorted(words, key=lambda w: ((w[2] + w[4]) / 2.0, w[1]))
    lines: list[list[_Word]] = []
    cur_yc = 0.0
    for w in sorted_w:
        yc = (w[2] + w[4]) / 2.0
        if lines and abs(yc - cur_yc) <= 0.55 * med_h:
            lines[-1].append(w)
            cur_yc = sum((x[2] + x[4]) / 2.0 for x in lines[-1]) / len(lines[-1])
        else:
            lines.append([w])
            cur_yc = yc
    return lines


def join_cell_words(words: Sequence[_Word]) -> str:
    """Group cell words into visual lines and join them with de-hyphenation."""
    if not words:
        return ""
    if len(words) == 1:
        return words[0][0]
    line_strs = [
        " ".join(w[0] for w in sorted(ln, key=lambda x: x[1])) for ln in _word_lines(words)
    ]
    return _cell_text(line_strs)


def compute_char_coverage(
    words_rel: Sequence[tuple[str, float, float, float, float]], grid: Sequence[Sequence[str]]
) -> float:
    """Fraction of PDF non-whitespace characters present in the cells of the table."""
    pdf_chars = Counter(ch for w in words_rel for ch in w[0].casefold() if not ch.isspace())
    if not pdf_chars:
        return 1.0
    out_chars = Counter(
        ch for row in grid for cell in row for ch in cell.casefold() if not ch.isspace()
    )
    matched = sum((pdf_chars & out_chars).values())
    return round(matched / sum(pdf_chars.values()), 4)


def join_cell_words_html(
    plain_text: str,
    words: Sequence[tuple[str, float, float, float, float]],
    word_htmls: Sequence[str | None],
) -> str:
    """Join cell words into HTML preserving ``<sup>``/``<sub>`` while matching *plain_text*."""
    if not plain_text:
        return ""
    if not words or not any(h is not None for h in word_htmls):
        return html_lib.escape(plain_text)
    from bibr.utils.inline_markup import transfer as transfer_inline_markup

    indexed = list(zip(words, word_htmls, strict=True))
    if len(indexed) == 1:
        source = indexed[0][1] if indexed[0][1] is not None else html_lib.escape(indexed[0][0][0])
    else:
        med_h = _median([max(1e-4, w[4] - w[2]) for w in words]) or 0.01
        sorted_items = sorted(
            indexed, key=lambda item: ((item[0][2] + item[0][4]) / 2.0, item[0][1])
        )
        lines: list[list[tuple[tuple[str, float, float, float, float], str | None]]] = []
        cur_yc = 0.0
        for item in sorted_items:
            w = item[0]
            yc = (w[2] + w[4]) / 2.0
            if lines and abs(yc - cur_yc) <= 0.55 * med_h:
                lines[-1].append(item)
                cur_yc = sum((x[0][2] + x[0][4]) / 2.0 for x in lines[-1]) / len(lines[-1])
            else:
                lines.append([item])
                cur_yc = yc
        source = "\n".join(
            " ".join(
                h if h is not None else html_lib.escape(w[0])
                for w, h in sorted(ln, key=lambda x: x[0][1])
            )
            for ln in lines
        )
    transferred = transfer_inline_markup(plain_text, source)
    return transferred if transferred is not None else html_lib.escape(plain_text)


def _line_cells(line: Sequence[_Word], cols: Sequence[_Band]) -> dict[int, str]:
    """The text that a printed line has in each column."""
    cells: dict[int, str] = {}
    for text, x0, _, x1, _ in sorted(line, key=lambda w: w[1]):
        col = _nearest_band(x0, x1, cols)
        cells[col] = f"{cells[col]} {text}" if col in cells else text
    return cells


def _add_missed_rows(
    rows: list[_Band],
    bands: Sequence[tuple[float, float]],
    cells: Sequence[dict[int, str]],
    ncols: int,
) -> list[_Band]:
    """The model's rows and those it has missed: lines outside all rows with numbers in the columns."""
    gaps: dict[int, list[int]] = {}
    for n, (y0, y1) in enumerate(bands):
        if not any(y0 < bottom and y1 > top for top, bottom, _ in rows):
            gaps.setdefault(sum(bottom <= y0 for _, bottom, _ in rows), []).append(n)
    found = list(rows)
    for above, lines in gaps.items():
        filled = []
        for n in lines:
            numbers = sum(col > 0 and _is_numeric_cell(text) for col, text in cells[n].items())
            if numbers and 2 * numbers >= ncols - 1:
                filled.append(n)
        if filled:
            # Between two rows the other lines belong to it. Before and after all rows stand notes.
            part = lines if 0 < above < len(rows) else filled
            found.append((min(bands[n][0] for n in part), max(bands[n][1] for n in part), 0.0))
    return sorted(found)


def _divide_joined_rows(
    rows: list[_Band],
    bands: Sequence[tuple[float, float]],
    cells: Sequence[dict[int, str]],
    header_bottom: float,
) -> list[_Band]:
    """The rows, divided where one box holds two printed rows, and without those that hold no line.

    A line starts a row of its own when it has a text, and a number in a column in which the
    lines above it already have one. A number in brackets belongs to the number above it, and
    so does the rest of a value that breaks after a sign. When many rows look like this, the
    table puts two values into a cell on purpose (a median under the mean, a p-value under its
    estimate) and stays as it is. So does the header.
    """
    # For each row its parts: the lines of a part and the columns in which they have a number.
    parts: list[list[tuple[list[int], set[int]]]] = [[] for _ in rows]
    texts_above: dict[int, str] = {}
    at = 0
    for n, (texts, (y0, y1)) in enumerate(zip(cells, bands, strict=True)):
        if y1 <= rows[0][0] or y0 >= rows[-1][1]:
            continue
        at = max(at, _nearest_band(y0, y1, rows))
        own = parts[at]
        if not own:
            texts_above = {}
        numbers = {
            col
            for col, text in texts.items()
            if col
            and text[:1] not in "([±"
            and _is_numeric_cell(text)
            and not _UNFINISHED_CELL_RE.search(texts_above.get(col, ""))
        }
        named = any(_LETTER_RE.search(t) and not _is_numeric_cell(t) for t in texts.values())
        in_body = (y0 + y1) / 2.0 >= header_bottom
        if not own or (in_body and named and numbers & own[-1][1]):
            own.append(([n], numbers))
            texts_above = dict(texts)
        else:
            own[-1][0].append(n)
            own[-1][1].update(numbers)
            texts_above.update(texts)

    with_numbers = [own for own in parts if any(numbers for _, numbers in own)]
    joined = sum(len(own) > 1 for own in with_numbers)
    on_purpose = joined > _MAX_JOINED_ROW_SHARE * len(with_numbers)
    divided: list[_Band] = []
    for row, own in zip(rows, parts, strict=True):
        if len(own) == 1 or (own and on_purpose):
            divided.append(row)
        elif own:
            top, bottom, score = row
            edges = [
                min(top, bands[own[0][0][0]][0]),
                *(
                    (max(bands[n][1] for n in upper) + min(bands[n][0] for n in lower)) / 2.0
                    for (upper, _), (lower, _) in pairwise(own)
                ),
                max(bottom, bands[own[-1][0][-1]][1]),
            ]
            divided.extend((y0, max(y1, y0 + 1e-4), score) for y0, y1 in pairwise(edges))
    return divided


def _rows_of_lines(
    rows: list[_Band], words: Sequence[_Word], cols: Sequence[_Band], header_bottom: float
) -> list[_Band]:
    """The model's rows, corrected with the lines that are printed."""
    if not words:
        return rows
    lines = _word_lines(words)
    bands = [(_median([w[2] for w in line]), _median([w[4] for w in line])) for line in lines]
    cells = [_line_cells(line, cols) for line in lines]
    rows = _add_missed_rows(rows, bands, cells, len(cols))
    return _divide_joined_rows(rows, bands, cells, header_bottom) or rows


def decode_table_objects(
    objects: Sequence[TableObject],
    words_rel: Sequence[_Word],
    *,
    words_html: Sequence[str | None] | None = None,
    h_rules_rel: Sequence[RulingLine] = (),
    v_rules_rel: Sequence[RulingLine] = (),
) -> TablePrediction:
    """Put the words of a table into the cells that its detected *objects* form."""
    from bibr.ocr.table_tsr_rules import refine_header

    cols_raw: list[_Band] = []
    rows_raw: list[_Band] = []
    col_hdrs: list[tuple[float, float, float, float, float]] = []
    proj_hdrs: list[tuple[float, float, float, float, float]] = []
    spans: list[tuple[float, float, float, float, float]] = []
    for cls, sc, x0, y0, x1, y1 in objects:
        if sc < _SCORE_THRESHOLD:
            continue
        if cls == _CLS_COLUMN:
            cols_raw.append((x0, x1, sc))
        elif cls == _CLS_ROW:
            rows_raw.append((y0, y1, sc))
        elif cls == _CLS_COLUMN_HEADER:
            col_hdrs.append((x0, y0, x1, y1, sc))
        elif cls == _CLS_PROJECTED_ROW_HEADER:
            proj_hdrs.append((x0, y0, x1, y1, sc))
        elif cls == _CLS_SPANNING_CELL and sc >= _SPAN_SCORE_THRESHOLD:
            spans.append((x0, y0, x1, y1, sc))

    cols = _nms_1d(cols_raw, _NMS_1D_IOU)
    rows = _nms_1d(rows_raw, _NMS_1D_IOU)
    if not rows or not cols:
        return TablePrediction(rebuilt=None)

    rows = _rows_of_lines(rows, words_rel, cols, max((h[3] for h in col_hdrs), default=0.0))
    nrows, ncols = len(rows), len(cols)
    raw_boxes = [
        (cols[c][0], rows[r][0], cols[c][1], rows[r][1]) for r in range(nrows) for c in range(ncols)
    ]
    raw_assigned = assign_words_to_boxes(words_rel, raw_boxes)
    row_words: list[list[tuple[str, float, float, float, float]]] = [[] for _ in range(nrows)]
    row_cell_texts: list[list[str]] = [[""] * ncols for _ in range(nrows)]
    for idx, ws in enumerate(raw_assigned):
        r, c = divmod(idx, ncols)
        row_words[r].extend(ws)
        row_cell_texts[r][c] = join_cell_words(ws)

    # A header row lies at least half in a header box of the model and holds no numeric data.
    hdr_rows: set[int] = set()
    for r_idx, (ry0, ry1, _) in enumerate(rows):
        rh = max(1e-6, ry1 - ry0)
        overlaps_hdr = any(
            max(0.0, min(ry1, hy1) - max(ry0, hy0)) / rh >= 0.50 for _, hy0, _, hy1, _ in col_hdrs
        )
        if not overlaps_hdr:
            continue
        if r_idx >= 1 and _is_numeric_data_row(row_cell_texts[r_idx]):
            break
        hdr_rows.add(r_idx)

    n_hdr = 0
    while n_hdr in hdr_rows and n_hdr < nrows - 1:
        n_hdr += 1
    if n_hdr == 0 and nrows >= 2:
        n_hdr = 1

    # Spanning cells (class 5), guarded against spurious body col-0 rowspans on top-aligned stubs.
    span_rects: list[tuple[int, int, int, int, float]] = []
    for sx0, sy0, sx1, sy1, sc_ in spans:
        rs = [
            ri
            for ri, (ry0, ry1, _) in enumerate(rows)
            if (max(0.0, min(ry1, sy1) - max(ry0, sy0)) / max(1e-6, ry1 - ry0)) >= 0.45
        ]
        cs = [
            ci
            for ci, (cx0, cx1, _) in enumerate(cols)
            if (max(0.0, min(cx1, sx1) - max(cx0, sx0)) / max(1e-6, cx1 - cx0)) >= 0.45
        ]
        if rs and cs and (len(rs) > 1 or len(cs) > 1):
            r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
            if r0 >= n_hdr and r1 > r0 and c0 == c1:
                ws_span = [w for r in range(r0, r1 + 1) for w in raw_assigned[r * ncols + c0]]
                if ws_span and max(w[4] for w in ws_span) <= rows[r0][1] + 0.005:
                    continue
            span_rects.append((r0, r1, c0, c1, sc_))

    n_hdr, recovered = refine_header(
        n_hdr, cols, row_cell_texts, row_words, span_rects, h_rules_rel, v_rules_rel
    )
    span_rects.extend(recovered)
    n_hdr = complete_header(n_hdr, row_cell_texts, span_rects)

    # Projected row headers (class 4): only emit full-row colspan when text crosses past col 0
    # and trailing columns contain no numeric data cells.
    col0_right = cols[0][1]
    for _, py0, _, py1, sc_ in proj_hdrs:
        for ri, (ry0, ry1, _) in enumerate(rows):
            if ri < n_hdr:
                continue
            ov = max(0.0, min(ry1, py1) - max(ry0, py0)) / max(1e-6, ry1 - ry0)
            if ov >= 0.55:
                rws = row_words[ri]
                if rws and max(w[3] for w in rws) > col0_right + 0.02:
                    after_stub = [t for t in row_cell_texts[ri][1:] if t.strip()]
                    if not any(_is_numeric_cell(t) for t in after_stub):
                        span_rects.append((ri, ri, 0, ncols - 1, sc_ - 0.05))

    span_rects.sort(key=lambda x: -x[4])
    owner: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    for r0, r1, c0, c1, _ in span_rects:
        # Never allow a span to cross the <thead> / <tbody> boundary.
        if r0 < n_hdr <= r1:
            continue
        cells_in = [(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
        if any(rc in owner for rc in cells_in):
            continue
        rect = (r0, r1, c0, c1)
        for rc in cells_in:
            owner[rc] = rect

    # Collapse degenerate rows where every column is covered by a rowspan
    # starting in an earlier row (which would otherwise emit an empty ``<tr></tr>``
    # and corrupt HTML rowspan offsets in downstream parsers). Preserve the
    # original vertical span bounds for word-to-box snapping so multi-line text
    # across the collapsed row is never lost.
    orig_y_bounds: dict[tuple[int, int, int, int], tuple[float, float]] = {}
    kept_rows = [
        r
        for r in range(nrows)
        if any(owner.get((r, c), (r, r, c, c))[0] == r for c in range(ncols))
    ]
    if len(kept_rows) < nrows and kept_rows:
        old_rows = rows
        row_remap = {old_r: new_r for new_r, old_r in enumerate(kept_rows)}
        new_n_hdr = sum(1 for r in kept_rows if r < n_hdr)
        new_owner: dict[tuple[int, int], tuple[int, int, int, int]] = {}
        for old_r in kept_rows:
            nr = row_remap[old_r]
            for c in range(ncols):
                r0, r1, c0, c1 = owner.get((old_r, c), (old_r, old_r, c, c))
                span_kept = [row_remap[rr] for rr in range(r0, r1 + 1) if rr in row_remap]
                if span_kept:
                    new_rect = (min(span_kept), max(span_kept), c0, c1)
                    new_owner[(nr, c)] = new_rect
                    orig_y_bounds[new_rect] = (old_rows[r0][0], old_rows[r1][1])
        rows = [old_rows[r] for r in kept_rows]
        nrows = len(rows)
        n_hdr = new_n_hdr
        owner = new_owner

    unique_cells: list[tuple[int, int, int, int]] = []
    seen_rects: set[tuple[int, int, int, int]] = set()
    for r in range(nrows):
        for c in range(ncols):
            rect = owner.get((r, c), (r, r, c, c))
            if rect not in seen_rects:
                seen_rects.add(rect)
                unique_cells.append(rect)

    cell_boxes = [
        (
            cols[c0][0],
            orig_y_bounds[(r0, r1, c0, c1)][0]
            if (r0, r1, c0, c1) in orig_y_bounds
            else rows[r0][0],
            cols[c1][1],
            orig_y_bounds[(r0, r1, c0, c1)][1]
            if (r0, r1, c0, c1) in orig_y_bounds
            else rows[r1][1],
        )
        for (r0, r1, c0, c1) in unique_cells
    ]
    assigned = assign_words_to_boxes(words_rel, cell_boxes)
    cell_text_map = {
        rect: join_cell_words(ws) for rect, ws in zip(unique_cells, assigned, strict=True)
    }
    cell_html_map: dict[tuple[int, int, int, int], str] = {}
    if words_html is not None and len(words_html) == len(words_rel) and any(words_html):
        html_by_word_id = {id(w): h for w, h in zip(words_rel, words_html, strict=True)}
        for rect, ws in zip(unique_cells, assigned, strict=True):
            cell_html_map[rect] = join_cell_words_html(
                cell_text_map[rect], ws, [html_by_word_id.get(id(w)) for w in ws]
            )

    # Collapse phantom empty body rows inside a rowspan (or overlapping an
    # adjacent row) and merge stacked parenthesized/bracketed continuation
    # lines (e.g. "(SD)", "(t-stat)") covered by a col-0 stub rowspan back into
    # the measurement row above them.
    if nrows > n_hdr + 1:
        drop_rows: set[int] = set()
        for r in range(n_hdr, nrows):
            has_own_text = any(
                owner.get((r, c), (r, r, c, c))[0] == r
                and bool(cell_text_map.get(owner.get((r, c), (r, r, c, c)), ""))
                for c in range(ncols)
            )
            if not has_own_text:
                covered_by_span = any(owner.get((r, c), (r, r, c, c))[0] < r for c in range(ncols))
                if covered_by_span:
                    drop_rows.add(r)

        merge_candidates: list[tuple[int, list[int]]] = []
        for r in range(n_hdr, nrows - 1):
            if r in drop_rows or (r + 1) in drop_rows:
                continue
            c0_rect = owner.get((r + 1, 0), (r + 1, r + 1, 0, 0))
            if not (
                c0_rect[0] <= r and c0_rect[1] >= r + 1 and c0_rect[2] == 0 and c0_rect[3] == 0
            ):
                continue
            if any(
                owner.get((r + 1, c), (r + 1, r + 1, c, c)) != (r + 1, r + 1, c, c)
                for c in range(1, ncols)
            ):
                continue
            cont_cols = [c for c in range(1, ncols) if cell_text_map.get((r + 1, r + 1, c, c), "")]
            if not cont_cols:
                continue
            if not all(
                _PAREN_CONT_CELL_RE.match(cell_text_map[(r + 1, r + 1, c, c)]) for c in cont_cols
            ):
                continue
            can_merge = True
            for c in cont_cols:
                p_rect = owner.get((r, c), (r, r, c, c))
                if p_rect != (r, r, c, c):
                    can_merge = False
                    break
                p_txt = cell_text_map.get(p_rect, "")
                if (
                    not p_txt
                    or "(" in p_txt
                    or "[" in p_txt
                    or not any(ch.isdigit() for ch in p_txt)
                ):
                    can_merge = False
                    break
            if can_merge:
                merge_candidates.append((r, cont_cols))

        if merge_candidates:
            candidate_cont_rows = {r + 1 for r, _ in merge_candidates}
            unspanned_paren_rows = 0
            for rr in range(n_hdr, nrows):
                if rr in drop_rows or rr in candidate_cont_rows:
                    continue
                row_vals = [
                    cell_text_map.get((rr, rr, c, c), "")
                    for c in range(1, ncols)
                    if owner.get((rr, c), (rr, rr, c, c)) == (rr, rr, c, c)
                    and cell_text_map.get((rr, rr, c, c), "")
                ]
                if row_vals and all(_PAREN_CONT_CELL_RE.match(v) for v in row_vals):
                    unspanned_paren_rows += 1
            if unspanned_paren_rows == 0 or len(merge_candidates) >= 2 * unspanned_paren_rows:
                for r, cont_cols in merge_candidates:
                    for c in cont_cols:
                        p_rect = (r, r, c, c)
                        c_rect = (r + 1, r + 1, c, c)
                        p_orig = cell_text_map[p_rect]
                        c_orig = cell_text_map[c_rect]
                        if cell_html_map and (p_rect in cell_html_map or c_rect in cell_html_map):
                            p_html = cell_html_map.get(p_rect, html_lib.escape(p_orig))
                            c_html = cell_html_map.get(c_rect, html_lib.escape(c_orig))
                            cell_html_map[p_rect] = f"{p_html} {c_html}"
                        cell_text_map[p_rect] = f"{p_orig} {c_orig}"
                    drop_rows.add(r + 1)

        if drop_rows:
            kept_after = [r for r in range(nrows) if r not in drop_rows]
            if kept_after:
                remap = {old_r: new_r for new_r, old_r in enumerate(kept_after)}
                new_owner = {}
                new_text_map: dict[tuple[int, int, int, int], str] = {}
                new_html_map: dict[tuple[int, int, int, int], str] = {}
                new_unique: list[tuple[int, int, int, int]] = []
                seen_new: set[tuple[int, int, int, int]] = set()
                for old_r in kept_after:
                    nr = remap[old_r]
                    for c in range(ncols):
                        old_rect = owner.get((old_r, c), (old_r, old_r, c, c))
                        r0, r1, c0, c1 = old_rect
                        span_kept = [remap[rr] for rr in range(r0, r1 + 1) if rr in remap]
                        if not span_kept:
                            continue
                        new_rect = (min(span_kept), max(span_kept), c0, c1)
                        new_owner[(nr, c)] = new_rect
                        if new_rect not in seen_new:
                            seen_new.add(new_rect)
                            new_unique.append(new_rect)
                            new_text_map[new_rect] = cell_text_map.get(old_rect, "")
                            if old_rect in cell_html_map:
                                new_html_map[new_rect] = cell_html_map[old_rect]
                rows = [rows[r] for r in kept_after]
                nrows = len(rows)
                owner = new_owner
                unique_cells = new_unique
                cell_text_map = new_text_map
                cell_html_map = new_html_map

    # Build expanded rectangular grid (matches parse_table's span expansion 1:1).
    grid: list[list[str]] = [
        [cell_text_map.get(owner.get((r, c), (r, r, c, c)), "") for c in range(ncols)]
        for r in range(nrows)
    ]
    has_spans = any(r0 != r1 or c0 != c1 for (r0, r1, c0, c1) in unique_cells)

    def _emit_rows(r_range: range, tag: str) -> str:
        parts: list[str] = []
        emitted: set[tuple[int, int, int, int]] = set()
        for r in r_range:
            parts.append("<tr>")
            for c in range(ncols):
                rect = owner.get((r, c), (r, r, c, c))
                if rect in emitted:
                    continue
                emitted.add(rect)
                r0, r1, c0, c1 = rect
                rspan = r1 - r0 + 1
                cspan = c1 - c0 + 1
                attrs = ""
                if rspan > 1:
                    attrs += f' rowspan="{rspan}"'
                if cspan > 1:
                    attrs += f' colspan="{cspan}"'
                txt = (
                    cell_html_map[rect]
                    if rect in cell_html_map
                    else html_lib.escape(cell_text_map.get(rect, ""))
                )
                parts.append(f"<{tag}{attrs}>{txt}</{tag}>")
            parts.append("</tr>")
        return "".join(parts)

    out = ["<table>"]
    if n_hdr > 0:
        out.append("<thead>" + _emit_rows(range(0, n_hdr), "th") + "</thead>")
    if n_hdr < nrows:
        out.append("<tbody>" + _emit_rows(range(n_hdr, nrows), "td") + "</tbody>")
    out.append("</table>")
    html_str = "".join(out)

    return TablePrediction(
        rebuilt=RebuiltTable(html_str, grid, n_hdr),
        n_rows=nrows,
        n_cols=ncols,
        header_rows=n_hdr,
        has_spans=has_spans,
        bottom=max(row[1] for row in rows),
    )


def reason_to_keep_text_layer(
    prediction: TablePrediction, text_layer: RebuiltTable, words_rel: Sequence[_Word]
) -> str | None:
    """Why the table that the text layer gives on its own is the safer one, or ``None``.

    The predicted table is the better one in general. It is refused only without a grid and
    when it loses words that the text layer's own table has.
    """
    if prediction.rebuilt is None or prediction.n_rows < 2:
        return "no_grid"
    # A note below the last row can stand in the box of the table. It is no loss.
    words = [w for w in words_rel if (w[2] + w[4]) / 2.0 < prediction.bottom]
    kept = compute_char_coverage(words, prediction.rebuilt.grid)
    if kept < 0.90 and compute_char_coverage(words, text_layer.grid) - kept >= 0.05:
        return "words_lost"
    return None


def _page_objects(logits: np.ndarray, boxes: np.ndarray) -> list[TableObject]:
    """What the model found on a page. One box can stand for two things, a row and a group's heading."""
    scores = 1.0 / (1.0 + np.exp(-logits[0, :, : _CLS_SPANNING_CELL + 1].astype(np.float64)))
    found: list[TableObject] = []
    for query, cls in np.argwhere(scores >= _SCORE_THRESHOLD).tolist():
        cx, cy, w, h = boxes[0, query].tolist()
        box = (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)
        found.append(TableObject(cls, float(scores[query, cls]), *box))
    return found


class TableRecognizer:
    """ONNX Runtime session of the model that finds the rows and columns of a page's tables."""

    def __init__(
        self,
        *,
        model_id: str = TSR_DEFAULT_MODEL_ID,
        revision: str | None = TSR_DEFAULT_REVISION,
        device: str | None = None,
    ) -> None:
        self._model_id = model_id
        self._revision = revision
        self._session: Any = None
        self._input_name = "images"
        self._device = "cpu"
        self._loaded = False
        self._load(device)

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def device(self) -> str:
        return self._device

    def _load(self, device: str | None) -> None:
        model_path = resolve_table_model_file(self._model_id, self._revision)
        if model_path is None:
            return

        from bibr.utils.onnx_providers import create_session

        # Without the CPU memory arena, the memory of a page is free again after it, also
        # when several pages run side by side.
        session, sel_dev = create_session(
            model_path,
            device=device,
            model_name="table_tsr",
            disable_cpu_arena=True,
            allow_coreml=False,
            allow_openvino=False,
            allow_mlx=False,
        )
        outputs = {output.name: output.shape for output in session.get_outputs()}
        if "boxes" not in outputs or outputs.get("logits", [None])[-1] != _N_CLASSES:
            raise ValueError(
                f"{model_path.name} of {self._model_id} is not an AE3-TL page model: it needs "
                f"the outputs 'boxes' and 'logits' with {_N_CLASSES} classes"
            )
        self._session = session
        self._input_name = session.get_inputs()[0].name
        self._device = sel_dev
        self._loaded = True
        logger.info(
            "TableRecognizer ready (%s@%s, device=%s)",
            self._model_id,
            (self._revision or "main")[:8],
            self._device,
        )

    def unload(self) -> None:
        """Release ONNX Runtime session and reclaim arena memory."""
        if not self._loaded:
            return
        self._session = None
        self._loaded = False
        gc.collect()
        logger.info("TableRecognizer unloaded (device=%s)", self._device)

    @staticmethod
    def preprocess(page: Image.Image, turn: int = 0) -> np.ndarray:
        """The page as the model takes it: turned upright, squeezed to a square, RGB from 0 to 1."""
        from PIL import Image as PilImage

        im = page if page.mode == "RGB" else page.convert("RGB")
        im = im.resize((_INPUT_SIDE, _INPUT_SIDE), PilImage.Resampling.BILINEAR)
        if turn:
            im = im.rotate(-90 if turn > 0 else 90)
        pixels = np.ascontiguousarray(np.asarray(im).transpose(2, 0, 1)[None])
        return pixels.astype(np.float32) / np.float32(255.0)

    def _recognize_one(
        self, page: Image.Image, turn: int, *, defer_shrink: bool = False
    ) -> list[TableObject]:
        from contextlib import nullcontext

        from bibr.utils.onnx_providers import defer_arena_shrink

        inp = self.preprocess(page, turn)
        ctx = defer_arena_shrink(self._session) if defer_shrink else nullcontext()
        with ctx:
            logits, boxes = self._session.run(["logits", "boxes"], {self._input_name: inp})
        return _page_objects(logits, boxes)

    def recognize(self, page: Image.Image, turn: int = 0) -> list[TableObject]:
        """Find the rows, columns, headers and merged cells of all tables on *page*.

        *turn* says how the page has to be turned for its tables to stand upright (see
        ``build_table_structure``). The boxes are shares of the page after that turn.
        """
        if not self._loaded or self._session is None:
            raise RuntimeError("TableRecognizer is not loaded")
        return self._recognize_one(page, turn)

    def recognize_batch(self, pages: Sequence[tuple[Image.Image, int]]) -> list[list[TableObject]]:
        """:meth:`recognize` for several ``(page, turn)`` pairs.

        On CPU the pages are spread over the shared pool for parallel inference, in bounded
        waves. The answers are the same as one after the other.
        """
        if not self._loaded or self._session is None:
            raise RuntimeError("TableRecognizer is not loaded")
        n = len(pages)
        for page, _ in pages:
            page.load()

        if self._device != "cuda" and n > 1:
            from bibr.utils.onnx_providers import cpu_data_parallel_workers, run_cpu_dp_bounded

            workers = min(n, cpu_data_parallel_workers(cap=4))
            if workers > 1:
                return run_cpu_dp_bounded(
                    pages, lambda item: self._recognize_one(*item), workers=workers
                )

        return [
            self._recognize_one(page, turn, defer_shrink=i < n - 1)
            for i, (page, turn) in enumerate(pages)
        ]
