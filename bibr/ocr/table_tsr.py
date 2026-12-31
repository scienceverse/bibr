"""Rows, columns and merged cells of a table, from the page image (pure ONNX Runtime).

In standard mode the words of a table come from the PDF's text layer. AE3-TL, a
D-FINE detector trained on PubTables-1M and PubTables-v2, says where the rows and
columns are: it looks at the page that ``LayoutStage`` rendered and gives boxes for
rows, columns, column headers, headings of row groups and merged cells. The words are
then put into the cells that these boxes form. The model never reads text, so it cannot
change a number.

bibr loads ``scienceverse/bibr-ae3-tl`` (124 MB), an unchanged copy of the page model in
``APEXE3HQ/ae3-tl`` (Team APEX:E3, Apache License 2.0).

It needs only ``onnxruntime``, ``numpy`` and ``PIL``, all core ``bibr`` dependencies.
"""

from __future__ import annotations

import gc
import html as html_lib
import logging
import os
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from bibr.ocr.table_headers import (
    _COLUMN_NUMBER_RE,
    _DEFAULT_MAX_HEADER_ROWS,
    Span,
    _is_numeric_cell,
    _is_numeric_data_row,
    is_whole_number_label_row,
    should_extend_header_lookahead,
    spanned_columns,
)
from bibr.ocr.text_layer_tables import RebuiltTable, _cell_text, _median

if TYPE_CHECKING:
    from PIL import Image

logger = logging.getLogger(__name__)

TSR_DEFAULT_MODEL_ID = "scienceverse/bibr-ae3-tl"
TSR_DEFAULT_REVISION = "14d6d8bbdc89b0d5ccf7eb832b8ccc2fbd323c4f"
TSR_MODEL_FILE = "weights/ae3tl_pages_v3_ep1_fp32_opset17.onnx"
# Part of the OCR cache key: raise it when the same boxes give another table.
TSR_NORMALIZER_VERSION = "ae3-tl-v6"

# The model takes a page as a square, whatever the page's shape.
_INPUT_SIDE = 768
_DEFAULT_CUDA_BATCH_SIZE = 4
# Bit-identical 256-entry float32 LUT for ``uint8.astype(np.float32) / np.float32(255.0)``.
_TSR_NORM_LUT = (np.arange(256, dtype=np.float32) / np.float32(255.0)).astype(np.float32)


def _table_cuda_batch_size() -> int:
    raw = os.environ.get("BIBR_TABLE_CUDA_BATCH", "").strip()
    if raw:
        try:
            return max(1, min(16, int(raw)))
        except ValueError:
            pass
    return _DEFAULT_CUDA_BATCH_SIZE


# Its classes for upright tables (0..7) and rotated tables (8..15, +8 offset,
# PubTables-v2 90° CCW orientation). Classes 0/8 are the whole table, 6/14 and 7/15
# are caption and footer; bibr consumes structure classes 1..5 (upright) and 9..13
# (rotated fallback when text-layer rotation fell back to turn=0).
_CLS_COLUMN = 1
_CLS_ROW = 2
_CLS_COLUMN_HEADER = 3
_CLS_PROJECTED_ROW_HEADER = 4
_CLS_SPANNING_CELL = 5
_ROTATED_CLASS_OFFSET = 8
_CLS_ROTATED_COLUMN = _CLS_COLUMN + _ROTATED_CLASS_OFFSET
_CLS_ROTATED_ROW = _CLS_ROW + _ROTATED_CLASS_OFFSET
_CLS_ROTATED_COLUMN_HEADER = _CLS_COLUMN_HEADER + _ROTATED_CLASS_OFFSET
_CLS_ROTATED_PROJECTED_ROW_HEADER = _CLS_PROJECTED_ROW_HEADER + _ROTATED_CLASS_OFFSET
_CLS_ROTATED_SPANNING_CELL = _CLS_SPANNING_CELL + _ROTATED_CLASS_OFFSET
_N_CLASSES = 16

_SCORE_THRESHOLD = 0.50
# From this score on, a column that the model is unsure about can fill a gap between two others.
_UNSURE_COLUMN_SCORE = 0.10
_SPAN_SCORE_THRESHOLD = 0.55
_NMS_1D_IOU = 0.45
# An empty row box reaching this share of its height into a supported neighbor row is laid over it.
_EMPTY_ROW_OVERLAP = 0.20
_LETTER_RE = re.compile(r"[^\W\d_]")
_BROKEN_WORD_RE = re.compile(r"[^\W\d_]-$")
_DECIMAL_RE = re.compile(r"\d+(\.\d+)?")
# "95% CI" is a name, although it has a number.
_INTERVAL_RE = re.compile(r"\b9\d(\.\d)?\s?%?\s?-?C\.?I\b")
# Standard missing-value / reference placeholders in numeric columns that must not
# falsely flag ``word_among_numbers`` in ``_is_doubtful``.
_NUMERIC_PLACEHOLDER_RE = re.compile(
    r"^(?:[-‐‑‒–—−~·•.…/]+|(?:n/?a|n\.a\.|n/?d|n\.d\.|n/?r|n\.r\.|n\.s\.|ns|ref\.?|reference))$",
    re.IGNORECASE,
)
# Numeric measurement tokens (excludes letter-prefixed identifiers like ``r0c1`` or ``T1``).
_NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z_\d])(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?![\d.])")
# Comparison and sign operators attached to a numeric token or standalone.
_COMPARISON_OP_RE = re.compile(r"<=|>=|[<>≤≥±=]")
_SIGNED_NUM_OP_RE = re.compile(r"(?P<op><=|>=|[<>≤≥±=]|(?<![A-Za-z0-9)\]])[-−])\s*(?=\d|\.\d)")
_STANDALONE_OP_RE = re.compile(r"^(?:<=|>=|[<>≤≥±=−-])$")
_SUP_TAG_RE = re.compile(r"<sup>(.*?)</sup>", re.IGNORECASE | re.DOTALL)
_NOTE_PREFIX_RE = re.compile(
    r"^\s*(?:notes?|sources?|abbreviations?|acronyms?|legend|table|fig(?:ure)?|[*∗†‡§¶]|"
    r"[a-z]\s+[A-Za-z]|[a-z][.)]\s|\d+[.)]\s)",
    re.IGNORECASE,
)
# Short superscript tokens that may sit in the upper vertical band of a printed line.
_SUPERSCRIPT_TOKEN_RE = re.compile(
    r"^(?:[*∗†‡§¶]+|[a-zA-Z](?:[,;\-–][a-zA-Z])*|[+\-−]?\d{1,2}(?:[,;\-–]\d{1,2})*|[a-zA-Z]\d|\d[a-zA-Z])$"
)
# When more rows than this hold two lines of values, the table can put two values into a cell.
_MAX_JOINED_ROW_SHARE = 1 / 3
# Texts in a gap between the columns in this share of the lines are a column of their own.
_MISSED_COLUMN_SHARE = 0.4
# A word lower than this, compared with the full height of its cell's words, can be raised or
# lowered. LaTeX sets such marks at 0.7 of the text's size.
_MARK_HEIGHT = 0.72
# A table that holds less of its words than this is refused, and one that has lost more of its
# numbers than this.
_MIN_KEPT_SHARE = 0.80
_MAX_LOST_NUMBER_SHARE = 0.10
# A table without a header is a list when this share of its lines are entries. In the lists that
# were tried it is 0.68 to 1, in the other tables at most 0.6.
_MIN_ENTRY_SHARE = 2 / 3
# Signs that a table was hard to read: a row or a column with a lower score than these, more
# cells below the header, more merged cells.
_SURE_ROW_SCORE = 0.70
_SURE_COLUMN_SCORE = 0.90
_MANY_CELLS = 150
_MANY_MERGED_CELLS = 3
_Word = tuple[str, float, float, float, float]
_Band = tuple[float, float, float]
# A printed row inside a row of the model: its lines, and its numbers by column.
_Part = tuple[list[int], dict[int, str]]


class TableObject(NamedTuple):
    """One detection of the model: its class, its score and its box as shares of a page or a table."""

    cls: int
    score: float
    x0: float
    y0: float
    x1: float
    y1: float


class _Losses(NamedTuple):
    """What the cells have lost of the printed table, as `TablePrediction` counts it."""

    numbers_lost: int = 0
    operators_lost: int = 0
    superscripts_lost: int = 0
    numbers_displaced: int = 0
    numbers_below: int = 0


@dataclass(frozen=True)
class TablePrediction:
    """The table that the detected boxes and the words of the text layer give."""

    rebuilt: RebuiltTable | None
    n_rows: int = 0
    """Its rows, without a note below them."""
    kept: float = 0.0
    """The share of the words, by their letters, that stands in a cell."""
    doubtful: bool = False
    """Whether some values may well stand in the wrong row or column."""
    n_cols: int = 0
    """Number of decoded columns."""
    non_empty_rows: int = 0
    """Number of decoded table rows containing at least one non-empty cell."""
    n_row_boxes: int = 0
    """Post-NMS row boxes before unsupported overlapping-row suppression."""
    n_lines_rejoined: int = 0
    """Overlapping row boxes whose partial-line words were rejoined into their line's row."""
    numbers: int = 0
    """Count of numeric tokens printed in the table, without a note below it."""
    numbers_lost: int = 0
    """Multiplicity count of table numeric tokens missing from emitted table cells."""
    operators_lost: int = 0
    """Count of comparison/sign operators lost or split away from their numeric value."""
    superscripts_lost: int = 0
    """Count of superscript-marked table words dropped or stripped of superscript markup."""
    numbers_displaced: int = 0
    """Count of numeric body words displaced into notes or split across disjoint rows."""
    numbers_below: int = 0
    """Those of ``numbers_displaced`` that stand in printed rows below the last row."""
    rotated_classes_used: bool = False
    """Whether rotated AE3-TL classes (9..13) were inverse-transformed to decode this table."""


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

    from bibr.utils.hf_cache import FETCH_MODELS_HINT, hf_download_or_cached, hub_offline

    # Which setting to correct, for a model that is not bibr's own.
    source = "" if model_id == TSR_DEFAULT_MODEL_ID else ", set by OCR_TABLE_SPECIALIST_MODEL_ID"
    try:
        return Path(hf_download_or_cached(model_id, TSR_MODEL_FILE, revision))
    except Exception as exc:  # noqa: BLE001 — degrade gracefully to text-layer tables
        reason = str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__
        if hub_offline():
            logger.warning(
                "Table structure specialist (%s@%s%s) is not in the Hub cache and "
                "HF_HUB_OFFLINE is set (%s); falling back to text-layer tables. %s",
                model_id,
                (revision or "main")[:8],
                source,
                reason,
                FETCH_MODELS_HINT,
            )
        else:
            logger.warning(
                "Could not download table structure specialist (%s@%s%s): %s; "
                "falling back to text-layer tables",
                model_id,
                (revision or "main")[:8],
                source,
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


def crop_pixel_size(
    crop_norm_bbox: tuple[float, float, float, float],
    page_size: tuple[int, int],
    turn: int = 0,
) -> tuple[float, float]:
    """Physical ``(width_px, height_px)`` of *crop_norm_bbox* in the *turn*-rotated frame."""
    bx0, by0, bx1, by1 = crop_norm_bbox
    page_w, page_h = page_size
    w_px = max(1e-3, (bx1 - bx0) * max(1, page_w) / 1000.0)
    h_px = max(1e-3, (by1 - by0) * max(1, page_h) / 1000.0)
    return (h_px, w_px) if turn else (w_px, h_px)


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


def _center_y(words: Sequence[_Word]) -> float:
    return sum((w[2] + w[4]) / 2.0 for w in words) / len(words)


def _exponent_above_index(a: _Word, b: _Word, line_y: float, full_h: float) -> bool:
    """Whether two marks are the exponent and the index behind one letter, as in "ηp²"."""
    upper, lower = sorted((_center_y([a]), _center_y([b])))
    return upper < line_y - 0.15 * full_h and lower > line_y + 0.15 * full_h


def _above_or_below(word: _Word, line: Sequence[_Word], line_y: float, full_h: float) -> bool:
    """Whether a word stands above or below a line's words, such as under the gap between two."""
    others = [w for w in line if not _exponent_above_index(word, w, line_y, full_h)]
    shared = [max(0.0, min(word[3], w[3]) - max(word[1], w[1])) for w in others]
    return sum(shared) > 0.5 * (word[3] - word[1]) or any(
        s > 0.5 * (w[3] - w[1]) for s, w in zip(shared, others, strict=True)
    )


def _left_to_right(line: Sequence[_Word], line_y: float, full_h: float) -> list[_Word]:
    """The words of a line in reading order: an index comes before the exponent above it."""
    ordered = sorted(line, key=lambda w: w[1])
    for n in range(len(ordered) - 1):
        a, b = ordered[n], ordered[n + 1]
        shared = min(a[3], b[3]) - b[1]
        if (
            a[2] < b[2]
            and shared > 0.5 * min(a[3] - a[1], b[3] - b[1])
            and _exponent_above_index(a, b, line_y, full_h)
        ):
            ordered[n], ordered[n + 1] = b, a
    return ordered


def _lines_by_center(words: Sequence[_Word]) -> list[list[_Word]]:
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


def _word_lines(words: Sequence[_Word]) -> list[list[_Word]]:
    """The printed lines of a cell, top to bottom, each sorted left to right.

    By its own center, a raised or lowered mark ("χ²", "in the past yearᵃ") would be a line
    above or below the words it belongs to. So the small words at one height join the nearest
    line that they touch or, like an underscore, just miss. In some fonts every word without
    long letters is that small, but it stands under a word of the line above. A mark only
    ever stands under another mark.
    """
    if not words:
        return []
    heights = [max(1e-4, w[4] - w[2]) for w in words]
    # A lone sign can be a bracket as high as several lines.
    full_h = max(
        (h for w, h in zip(words, heights, strict=True) if len(w[0]) > 1 or w[0].isalnum()),
        default=max(heights),
    )
    small_h = _MARK_HEIGHT * full_h
    lines = _lines_by_center([w for w, h in zip(words, heights, strict=True) if h >= small_h])
    small = _lines_by_center([w for w, h in zip(words, heights, strict=True) if h < small_h])
    places = [(_center_y(line), full_h) for line in lines]
    while small:
        # The closest first, so that a line has all its words when those below it are compared.
        group = min(small, key=lambda ws: min(abs(_center_y(ws) - y) for y, _ in places))
        small.remove(group)
        y, h = _center_y(group), max(w[4] - w[2] for w in group)
        for distance, i in sorted((abs(y - place), i) for i, (place, _) in enumerate(places)):
            line_y, line_h = places[i]
            if distance < (line_h + h) / 2.0 + 0.45 * full_h and not any(
                _above_or_below(word, lines[i], line_y, full_h) for word in group
            ):
                lines[i].extend(group)
                break
        else:
            lines.append(group)
            places.append((y, h))
    ordered = sorted(zip(places, lines, strict=True), key=lambda part: part[0][0])
    return [_left_to_right(line, line_y, full_h) for (line_y, _), line in ordered]


def join_cell_words(words: Sequence[_Word]) -> str:
    """Group cell words into visual lines and join them with de-hyphenation."""
    if not words:
        return ""
    if len(words) == 1:
        return words[0][0]
    return _cell_text([" ".join(w[0] for w in line) for line in _word_lines(words)])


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

    html_by_word_id = {id(w): h for w, h in zip(words, word_htmls, strict=True)}
    sources = [
        [html_by_word_id[id(w)] or html_lib.escape(w[0]) for w in line]
        for line in _word_lines(words)
    ]
    source = "\n".join(map(" ".join, sources))
    transferred = transfer_inline_markup(plain_text, source)
    return transferred if transferred is not None else html_lib.escape(plain_text)


def _line_cells(line: Sequence[_Word], cols: Sequence[_Band]) -> dict[int, str]:
    """The text that a printed line has in each column."""
    cells: dict[int, str] = {}
    for text, x0, _, x1, _ in sorted(line, key=lambda w: w[1]):
        if text.strip():
            col = _nearest_band(x0, x1, cols)
            cells[col] = f"{cells[col]} {text}" if col in cells else text
    return cells


def _dedupe_nested_columns(cols: list[_Band], words: Sequence[_Word]) -> list[_Band]:
    """Drop lower-scoring column boxes mostly nested inside a higher-scoring column box.

    ``_nms_1d`` uses 1D IoU (0.45), so a narrow duplicate column box fully inside a wider
    box (e.g. width 0.08 inside 0.19, IoU 0.43) survives and creates an empty phantom column.
    Keep both only when the uncovered strip of the outer box holds words of its own (>= 2).
    """
    kept: list[_Band] = []
    centers = [(w[1] + w[3]) / 2.0 for w in words if w[0].strip()]
    for x0, x1, score in sorted(cols, key=lambda col: -col[2]):
        width = max(1e-6, x1 - x0)
        nested = False
        for left, right, _ in kept:
            ov = max(0.0, min(x1, right) - max(x0, left))
            if ov < 0.80 * min(width, max(1e-6, right - left)):
                continue
            outer_lo, outer_hi = min(x0, left), max(x1, right)
            inner_lo, inner_hi = max(x0, left), min(x1, right)
            uncovered = sum(
                outer_lo <= cx <= outer_hi and not (inner_lo <= cx <= inner_hi) for cx in centers
            )
            if uncovered < 2:
                nested = True
                break
        if not nested:
            kept.append((x0, x1, score))
    return sorted(kept)


def _add_unsure_columns(
    cols: list[_Band], unsure: Sequence[_Band], words: Sequence[_Word], header_bottom: float
) -> list[_Band]:
    """The sure columns, and those of the others that lie beside them and hold texts of their own."""
    found = list(cols)
    for x0, x1, score in sorted(unsure, key=lambda col: -col[2]):
        if any(
            min(x1, right) - max(x0, left) > 0.2 * min(x1 - x0, right - left)
            for left, right, _ in found
        ):
            continue
        own = [_center_y([word]) for word in words if x0 <= (word[1] + word[3]) / 2.0 <= x1]
        # One or two words without a name above them reach over from the column beside. A column
        # that has a name can be empty.
        if len(own) > 2 or any(y < header_bottom for y in own):
            found.append((x0, x1, score))
    return sorted(found)


def _add_missed_columns(
    cols: list[_Band], words: Sequence[_Word], header_bottom: float
) -> list[_Band]:
    """The columns and those that the model has missed: texts below each other in a gap."""
    lines = [line for line in _lines_by_center(words) if _center_y(line) >= header_bottom]
    edges = [-1.0, *(edge for left, right, _ in cols for edge in (left, right)), 2.0]
    found = list(cols)
    for left, right in zip(edges[::2], edges[1::2], strict=True):
        between = [
            [
                word
                for word in line
                if word[1] >= left and word[3] <= right and any(map(str.isalnum, word[0]))
            ]
            for line in lines
        ]
        filled = [line for line in between if line]
        if len(filled) >= max(2, _MISSED_COLUMN_SHARE * len(lines)):
            x0 = min(word[1] for line in filled for word in line)
            x1 = max(word[3] for line in filled for word in line)
            found.append((x0, x1, 0.0))
    return sorted(found)


def _has_numbers(line: dict[int, str], ncols: int) -> bool:
    """Whether a printed line has a number in at least half of the columns after the first."""
    numbers = sum(col > 0 and _is_numeric_cell(text) for col, text in line.items())
    return numbers > 0 and 2 * numbers >= ncols - 1


def _is_in_brackets(line: dict[int, str]) -> bool:
    """Whether a line has no name and only texts in brackets, such as standard errors."""
    return 0 not in line and all(text.startswith(("(", "[")) for text in line.values())


def _goes_on(
    above: Sequence[dict[int, str]],
    below: Sequence[dict[int, str]],
    ncols: int,
    brackets_go_on: bool,
) -> bool:
    """Whether the lines *below* go on with the texts of the lines *above* them."""
    upper, lower = above[-1], below[0]
    shared = sorted(upper.keys() & lower.keys())
    for col in shared:
        if _BROKEN_WORD_RE.search(upper[col]) or upper[col].count("(") > upper[col].count(")"):
            return True
    if 0 not in lower:
        # Texts in columns that are empty above belong to the same row and stand a little lower.
        if not {col for line in above for col in line} & {col for line in below for col in line}:
            return True
        if _is_in_brackets(lower):
            return brackets_go_on
    if _has_numbers(lower, ncols):
        return False
    first = lower[shared[0]] if shared else ""
    if first.startswith(("(", ")")) or first[:1].islower():
        return True
    # A line that fills only some of the columns goes on without a name or with a bracket.
    return lower.keys() < upper.keys() and (
        0 not in lower
        or any(lower[col].startswith("(") and not upper[col].startswith("(") for col in shared)
    )


def _entries_of_a_list(
    bands: Sequence[tuple[float, float]], cells: Sequence[dict[int, str]], ncols: int
) -> list[_Band]:
    """A row for each entry of a list, such as one of abbreviations, or none for another table.

    The model takes many entries of a list for one row or misses them. But in a list most lines
    fill all columns, and with texts.
    """
    full = [n for n, line in enumerate(cells) if len(line) == ncols > 1 and line[0][0] != "("]
    entries = [
        n
        for n in full
        if not cells[n][0][0].islower()
        and not any(_is_numeric_cell(text) for col, text in cells[n].items() if col)
    ]
    if len(entries) < _MIN_ENTRY_SHARE * len(cells):
        return []
    starts = sorted({0, *full, len(cells)})
    return [(bands[a][0], bands[b - 1][1], 1.0) for a, b in pairwise(starts)]


def _add_missed_rows(
    rows: list[_Band],
    bands: Sequence[tuple[float, float]],
    cells: Sequence[dict[int, str]],
    ncols: int,
    header: tuple[float, float],
) -> list[_Band]:
    """The model's rows and those it has missed: lines that touch no row.

    Those in the model's *header* are its row of names. Before and after all rows stand notes, so
    a line is only a row there when most columns have a number. Between two rows it is one, unless
    it goes on from the row above or in the row below. The header does not go on in the first row.
    """
    header_top, header_bottom = header
    names = [
        (y0, y1)
        for y0, y1 in bands
        if y1 <= rows[0][0] and header_top <= (y0 + y1) / 2.0 <= header_bottom
    ]
    if names:
        rows = [(names[0][0], names[-1][1], 0.0), *rows]
    in_rows = [
        [n for n, (y0, y1) in enumerate(bands) if y0 < bottom and y1 > top]
        for top, bottom, _ in rows
    ]
    # Numbers in brackets go on from those above them where most rows of the model hold both.
    in_brackets = [_is_in_brackets(line) for line in cells]
    below_others = sum(any(in_brackets[n] for n in lines[1:]) for lines in in_rows)
    rows_of_their_own = sum(any(in_brackets[n] for n in lines[:1]) for lines in in_rows)

    def goes_on(above: Sequence[int], below: Sequence[int]) -> bool:
        if not above or not below:
            return False
        texts = [cells[n] for n in above], [cells[n] for n in below]
        return _goes_on(*texts, ncols, below_others > rows_of_their_own)

    gaps: dict[int, list[int]] = {}
    for n, (y0, y1) in enumerate(bands):
        if not any(y0 < bottom and y1 > top for top, bottom, _ in rows):
            gaps.setdefault(sum(bottom <= y0 for _, bottom, _ in rows), []).append(n)
    found = list(rows)
    for above, lines in gaps.items():
        parts: list[list[int]] = []
        if 0 < above < len(rows):
            for n in lines:
                if parts and goes_on(parts[-1], [n]):
                    parts[-1].append(n)
                else:
                    parts.append([n])
            top, bottom, score = found[above - 1]
            in_header = (top + bottom) / 2.0 < header_bottom
            if not in_header and goes_on(in_rows[above - 1], lines[:1]):
                found[above - 1] = (top, bands[parts.pop(0)[-1]][1], score)
            if parts and goes_on(parts[-1], in_rows[above]):
                _, bottom, score = found[above]
                found[above] = (bands[parts.pop()[0]][0], bottom, score)
        elif numbers := [n for n in lines if _has_numbers(cells[n], ncols)]:
            parts = [numbers]
        found.extend((bands[part[0]][0], bands[part[-1]][1], 0.0) for part in parts)
    return sorted(found)


def _are_printed_rows(joined: Sequence[Sequence[_Part]], cells: Sequence[dict[int, str]]) -> bool:
    """Whether most boxes hold several rows of their own, not lines with values of one row.

    Rows of their own have the same kind of numbers: "11 (55)" and "9 (45)", not "0.027" and
    "1.54 (1.06–2.29)". They have a name in the first column, which does not go on from the
    line above ("Age" and "(years)"). And the last line has a number too. A name below the last
    number shows that the numbers stand a line higher than their names, beside the heading of
    the cell.
    """
    same_kind = [
        _DECIMAL_RE.sub("0", upper[col]) == _DECIMAL_RE.sub("0", lower[col])
        for parts in joined
        for (_, upper), (_, lower) in pairwise(parts)
        for col in upper.keys() & lower.keys()
    ]
    names = [cells[lines[0]].get(0, "") for parts in joined for lines, _ in parts[1:]]
    own_name = [
        bool(_LETTER_RE.search(name)) and not (name[0].islower() or name[0] == "(")
        for name in names
    ]
    ends_with_number = [
        any(col and _is_numeric_cell(text) for col, text in cells[parts[-1][0][-1]].items())
        for parts in joined
    ]
    return all(2 * sum(votes) > len(votes) for votes in (same_kind, own_name, ends_with_number))


def _lines_of_rows(rows: Sequence[_Band], bands: Sequence[tuple[float, float]]) -> list[list[int]]:
    """The printed lines in each row, without those above the first row or below the last."""
    lines: list[list[int]] = [[] for _ in rows]
    for n, (y0, y1) in enumerate(bands):
        if y1 > rows[0][0] and y0 < rows[-1][1]:
            lines[_nearest_band(y0, y1, rows)].append(n)
    return lines


def _divide_joined_rows(
    rows: list[_Band],
    bands: Sequence[tuple[float, float]],
    cells: Sequence[dict[int, str]],
    header_bottom: float,
) -> list[_Band]:
    """The rows, divided where one box holds two printed rows, and without those that hold no line.

    A line starts a row of its own when it has a text, and a number in a column in which the
    lines above it already have one. Numbers in brackets and p-values belong to the number above
    them. When many rows look like this, the table can put two values into a cell on purpose (a
    median under the mean) and then stays as it is. So does the header.
    """
    parts: list[list[_Part]] = []
    for lines in _lines_of_rows(rows, bands):
        own: list[_Part] = []
        for n in lines:
            numbers = {
                col: text
                for col, text in cells[n].items()
                if col and text[:1] not in "([±Pp" and _is_numeric_cell(text)
            }
            named = any(_LETTER_RE.search(t) and not _is_numeric_cell(t) for t in cells[n].values())
            in_body = sum(bands[n]) / 2.0 >= header_bottom
            if not own or (in_body and named and numbers.keys() & own[-1][1].keys()):
                own.append(([n], numbers))
            else:
                own[-1] = ([*own[-1][0], n], numbers | own[-1][1])
        parts.append(own)

    with_numbers = [own for own in parts if any(numbers for _, numbers in own)]
    joined = [own for own in with_numbers if len(own) > 1]
    on_purpose = len(joined) > _MAX_JOINED_ROW_SHARE * len(with_numbers) and not _are_printed_rows(
        joined, cells
    )
    divided: list[_Band] = []
    for (top, bottom, score), own in zip(rows, parts, strict=True):
        if len(own) == 1 or (own and on_purpose):
            divided.append((top, bottom, score))
        elif own:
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


def _open_and_closed(lines: Sequence[dict[int, str]]) -> tuple[set[int], set[int]]:
    """The columns in which a bracket stays open, and those in which one closes that opened above."""
    still_open: set[int] = set()
    from_above: set[int] = set()
    for line in lines:
        # A text that reaches over several columns can open and close a bracket in two of them.
        opened: list[int] = []
        closed: set[int] = set()
        for col, text in line.items():
            for sign in text:
                if sign in "([":
                    opened.append(col)
                elif sign in ")]" and opened:
                    opened.pop()
                elif sign in ")]":
                    closed.add(col)
        from_above |= closed - still_open
        still_open = (still_open - closed) | set(opened)
    return still_open, from_above


def _join_broken_rows(
    rows: list[_Band],
    bands: Sequence[tuple[float, float]],
    cells: Sequence[dict[int, str]],
    header_bottom: float,
) -> list[_Band]:
    """The rows, joined where a bracket closes in the next one: "0.53 (0.42–" and "0.64)".

    When both rows have a number in another column, or the lower one begins a text there, they are
    two rows, and the broken text belongs to a merged cell beside them.
    """

    def goes_on(above: Sequence[int], below: Sequence[int]) -> bool:
        upper, lower = [cells[n] for n in above], [cells[n] for n in below]
        broken = _open_and_closed(upper)[0] & _open_and_closed(lower)[1]
        filled = {col for line in upper for col in line}
        begun = {col for line in lower for col, text in line.items() if text[0].isupper()}
        numbers, more_numbers = (
            {col for line in lines for col, text in line.items() if _is_numeric_cell(text)}
            for lines in (upper, lower)
        )
        return bool(broken) and not ((filled & begun) | (numbers & more_numbers)) - broken

    joined: list[tuple[_Band, list[int]]] = []
    for row, lines in zip(rows, _lines_of_rows(rows, bands), strict=True):
        if joined:
            (top, bottom, score), above = joined[-1]
            if (top + bottom) / 2.0 >= header_bottom and goes_on(above, lines):
                joined[-1] = (top, row[1], score), above + lines
                continue
        joined.append((row, lines))
    return [row for row, _ in joined]


def _table_printed_lines_with_bands(
    words: Sequence[_Word],
) -> tuple[list[list[_Word]], list[tuple[float, float]]]:
    """Cluster table words into printed lines and base-line ``(top, bottom)`` bands.

    Unlike :func:`_word_lines` (which uses a single global max height and would treat
    normal body words as "small" whenever a table has one tall header), this checks
    each candidate small-token line strictly against the **local median height** of
    its adjacent normal-height line and only attaches genuinely small superscript
    tokens sitting strictly within that line's upper vertical band and beside one of
    its words.

    Each returned vertical band is computed strictly from the line's **base
    (non-absorbed) words** so absorbed superscripts never skew row boundaries and
    ordinary x-height words (e.g. ``"as"``, ``"a"``) beside taller ascender/descender
    words (e.g. ``"strategy"``) are never discarded from their own line's median.
    """
    if not words:
        return [], []
    raw_lines = _lines_by_center(words)

    def _line_geom(line: Sequence[_Word]) -> tuple[float, float, float, float]:
        top = _median([w[2] for w in line])
        bot = _median([w[4] for w in line])
        h = max(1e-4, _median([max(1e-4, w[4] - w[2]) for w in line]))
        return top, bot, (top + bot) / 2.0, h

    geoms = [_line_geom(line) for line in raw_lines]
    if len(raw_lines) < 2:
        return (
            [sorted(line, key=lambda w: w[1]) for line in raw_lines],
            [(g[0], g[1]) for g in geoms],
        )

    def _is_superscript_token(text: str) -> bool:
        stripped = text.strip()
        if not stripped or len(stripped) > 6:
            return False
        if (
            "." in stripped
            or "(" in stripped
            or ")" in stripped
            or "[" in stripped
            or "]" in stripped
        ):
            return False
        return bool(_SUPERSCRIPT_TOKEN_RE.match(stripped))

    def _fits_upper_band(small_line: Sequence[_Word], target: Sequence[_Word]) -> float | None:
        t_top, t_bot, t_mid, t_h = _line_geom(target)
        # Target must have at least one token taller than the small tokens.
        dists: list[float] = []
        for w in small_line:
            w_h = max(1e-4, w[4] - w[2])
            if w_h > _MARK_HEIGHT * t_h or not _is_superscript_token(w[0]):
                return None
            w_yc = (w[2] + w[4]) / 2.0
            # Strictly within the upper vertical band of the target line (at or just above top).
            if not (t_top - 0.55 * t_h <= w_yc <= t_mid and w[4] >= t_top - 0.25 * t_h):
                return None
            if _above_or_below(w, target, t_mid, t_h):
                return None
            # Must sit horizontally next to a word on the target line, not floating far away.
            x_gap = min(max(0.0, w[1] - tw[3], tw[1] - w[3]) for tw in target)
            if x_gap > max(2.0 * t_h, 0.06):
                return None
            dists.append(abs(w_yc - t_top))
        return sum(dists) / len(dists)

    absorbed: dict[int, int] = {}
    for i, line in enumerate(raw_lines):
        if not all(_is_superscript_token(w[0]) for w in line):
            continue
        best_target: int | None = None
        best_dist: float | None = None
        # Check immediate vertical neighbors (or up to 2 lines away if two marks sat together).
        for j in range(len(raw_lines)):
            if j == i or j in absorbed:
                continue
            # Target line must be vertically at or below the superscript (not above it).
            if geoms[j][2] < geoms[i][2]:
                continue
            # Quick vertical pruning before detailed check.
            if geoms[j][0] - geoms[i][1] > 0.35 * geoms[j][3]:
                continue
            dist = _fits_upper_band(line, raw_lines[j])
            if dist is not None and (best_dist is None or dist < best_dist):
                best_dist = dist
                best_target = j
        if best_target is not None:
            # Ensure it is not strictly closer to a line above than to the target below.
            above_gap = min(
                (
                    abs(geoms[i][2] - geoms[k][1])
                    for k in range(len(raw_lines))
                    if k != i
                    and k != best_target
                    and k not in absorbed
                    and geoms[k][2] < geoms[i][2]
                ),
                default=float("inf"),
            )
            if best_dist is not None and best_dist <= above_gap:
                absorbed[i] = best_target

    if not absorbed:
        return (
            [sorted(line, key=lambda w: w[1]) for line in raw_lines],
            [(g[0], g[1]) for g in geoms],
        )

    merged: list[tuple[float, list[_Word], tuple[float, float]]] = []
    for i, line in enumerate(raw_lines):
        if i in absorbed:
            continue
        combined = list(line)
        for src, dst in absorbed.items():
            if dst == i:
                combined.extend(raw_lines[src])
        merged.append(
            (geoms[i][2], sorted(combined, key=lambda w: w[1]), (geoms[i][0], geoms[i][1]))
        )
    merged.sort(key=lambda item: item[0])
    return [line for _, line, _ in merged], [band for _, _, band in merged]


def _table_printed_lines(words: Sequence[_Word]) -> list[list[_Word]]:
    """Cluster table words into printed lines while safely attaching raised superscripts."""
    lines, _ = _table_printed_lines_with_bands(words)
    return lines


def _words_by_row(
    words: Sequence[_Word],
    rows: Sequence[_Band],
    cols: Sequence[_Band],
) -> list[list[_Word]]:
    """Assign table words overlapping the row span into per-row lists."""
    if not rows or not cols or not words:
        return [[] for _ in rows]
    span_top, span_bot = rows[0][0], rows[-1][1]
    in_span = [w for w in words if w[4] > span_top and w[2] < span_bot]
    if not in_span:
        return [[] for _ in rows]
    ncols = len(cols)
    boxes = [(col[0], row[0], col[1], row[1]) for row in rows for col in cols]
    assigned = assign_words_to_boxes(in_span, boxes)
    row_words: list[list[_Word]] = [[] for _ in rows]
    for idx, cell_words in enumerate(assigned):
        row_words[idx // ncols].extend(cell_words)
    return row_words


def _suppress_overlapping_rows(
    words: Sequence[_Word],
    rows: Sequence[_Band],
    cols: Sequence[_Band],
) -> tuple[list[_Band], int]:
    """Post-NMS suppression of unsupported row boxes laid over adjacent rows (commit 435d8dc0).

    A row box that holds the majority of words of no printed line is dropped when:
    - it is empty and reaches at least ``_EMPTY_ROW_OVERLAP`` (20%) of its height into
      a supported row above or below it (empty boxes standing clear of text stay); or
    - it holds partial-line words whose owner row holds no other printed line (that
      owner row expands vertically to absorb the words). When the owner row holds
      another line too, the boxes are offset from the lines rather than doubled, so
      the box stays to protect group labels.
    """
    if len(rows) < 2 or not words or not cols:
        return list(rows), 0
    row_words = _words_by_row(words, rows, cols)
    row_of = {id(word): r for r, in_row in enumerate(row_words) for word in in_row}
    if not row_of:
        return list(rows), 0

    line_row: dict[int, int] = {}
    lines_of: Counter[int] = Counter()
    for line in _table_printed_lines(words):
        counts = Counter(row_of[id(word)] for word in line if id(word) in row_of)
        if counts:
            # Majority owner row; break ties toward the upper row.
            owner = min(counts, key=lambda r: (-counts[r], r))
            lines_of[owner] += 1
            for word in line:
                line_row[id(word)] = owner

    if not lines_of:
        return list(rows), 0

    extent = {r: [rows[r][0], rows[r][1]] for r in lines_of}
    made: list[int] = []
    rejoined = 0
    for r, (top, bottom, _) in enumerate(rows):
        if r in lines_of:
            made.append(r)
        elif row_words[r]:
            owners = {line_row[id(word)] for word in row_words[r] if id(word) in line_row}
            if not owners or any(lines_of[owner] > 1 for owner in owners):
                made.append(r)
                continue
            rejoined += 1
            for word in row_words[r]:
                owner = line_row[id(word)]
                reach = extent[owner]
                reach[0] = min(reach[0], word[2])
                reach[1] = max(reach[1], word[4])
        else:
            overlap = _EMPTY_ROW_OVERLAP * max(0.0, bottom - top)
            above = max((rows[o][1] for o in lines_of if o < r), default=top)
            below = min((rows[o][0] for o in lines_of if o > r), default=bottom)
            if above - top < overlap and bottom - below < overlap:
                made.append(r)

    if not made or len(made) == len(rows):
        return list(rows), 0
    suppressed = [
        (extent[r][0], extent[r][1], rows[r][2]) if r in extent else rows[r] for r in made
    ]
    return suppressed, rejoined


def _rows_of_lines(
    rows: list[_Band], words: Sequence[_Word], cols: Sequence[_Band], header: tuple[float, float]
) -> tuple[list[_Band], list[_Word]]:
    """The model's rows, corrected with the lines that are printed, and the words of a note below them."""
    if not words:
        return rows, []
    lines, bands = _table_printed_lines_with_bands(words)
    cells = [_line_cells(line, cols) for line in lines]
    has_header = header[1] > 0.0
    if not has_header and (entries := _entries_of_a_list(bands, cells, len(cols))):
        return entries, []
    rows = _add_missed_rows(rows, bands, cells, len(cols), header)
    rows = _divide_joined_rows(rows, bands, cells, header[1]) or rows
    rows = _join_broken_rows(rows, bands, cells, header[1])
    note = [line for line, (top, _) in zip(lines, bands, strict=True) if top >= rows[-1][1]]
    return rows, [word for line in note for word in line]


def _count_header_rows(
    rows: Sequence[_Band],
    header_boxes: Sequence[tuple[float, float]],
    texts: Sequence[Sequence[str]],
    spanned_above: Callable[[int], list[bool]] | None = None,
    span_rects: Sequence[Span] = (),
) -> int:
    """The number of header rows: those in the model's header box, corrected with their text."""
    if len(rows) < 2:
        return 0
    # Drop spurious nearly-full-table header boxes when a shorter header box exists
    # (e.g. AE3-TL emits both the real 2-row header box and a second box spanning 7/8 rows,
    # while preserving legitimate 3-row headers in 5-row tables).
    valid_boxes = list(header_boxes)
    if len(rows) >= 4 and len(valid_boxes) >= 2:
        full_table_min = max(len(rows) - 1, int(0.75 * len(rows)))
        box_counts = [
            sum(min(y1, b1) - max(y0, b0) >= 0.5 * (y1 - y0) for y0, y1, _ in rows)
            for b0, b1 in valid_boxes
        ]
        if any(1 <= cnt < full_table_min for cnt in box_counts):
            valid_boxes = [
                box
                for box, cnt in zip(valid_boxes, box_counts, strict=True)
                if cnt < full_table_min
            ]
    in_box = 0
    for y0, y1, _ in rows[:-1]:
        if not any(min(y1, b1) - max(y0, b0) >= 0.5 * (y1 - y0) for b0, b1 in valid_boxes):
            break
        in_box += 1
    # The box can reach into the data. Below its last row of words it can hold numbers that belong
    # to the header, such as the years of a study, or whole-number column labels under a spanner.
    words = [
        n
        for n in range(1, in_box)
        if not _is_numeric_data_row(texts[n])
        or (spanned_above is not None and is_whole_number_label_row(texts[n], spanned_above(n - 1)))
    ]
    count = 1 + max(words, default=0)
    while count < in_box and not texts[count][0].strip():
        count += 1
    # Guard against a single spurious full-table header box on pure-text tables (no numeric rows
    # below to halt ``words``) turning almost the entire table into <thead>. Three rows of names
    # above two rows of text are a header.
    if len(rows) >= 4 and not any(_is_numeric_data_row(r) for r in texts[count:]):
        if count >= len(rows) - 1:
            count = 1
        else:
            count = min(count, _DEFAULT_MAX_HEADER_ROWS, max(3, len(rows) // 2))

    # Or it ends above a row that names every column: one without a name of its own, one below
    # column numbers ("(1) (2) (3)"), a full-row panel banner, or a header that leaves a column
    # without a name.
    while count < len(rows) - 1:
        first, *names = (text.strip() for text in texts[count])
        above = ["".join(column).strip() for column in zip(*texts[:count], strict=True)][1:]
        below = next((row[1:] for row in texts[count + 1 :] if "".join(row[1:]).strip()), [])
        banner_only = (
            count == 1
            and spanned_above is not None
            and all(spanned_above(0)[1:])
            and len({cell.strip() for cell in texts[0] if cell.strip()}) <= 1
        )
        if (
            not names
            or not all(names)
            or (
                first
                and all(above)
                and not banner_only
                and not all(map(_COLUMN_NUMBER_RE.fullmatch, above))
            )
            or any(ch.isdigit() for name in names for ch in _INTERVAL_RE.sub("", name))
            or not any(map(_is_numeric_cell, below))
        ):
            break
        count += 1

    # Strictly bounded 1-row lookahead at ``in_box`` for whole-number column label rows
    # (``1 | 2 | 3``, repeated years, supported dose levels) beneath a genuine geometric
    # spanner when the header box stopped right above them.
    if (
        in_box > 0
        and count == in_box
        and span_rects
        and should_extend_header_lookahead(texts, in_box, span_rects)
    ):
        count = in_box + 1
    return count


def _is_numeric_placeholder(text: str) -> bool:
    """Whether *text* is a standard missing-value or reference placeholder in a numeric column."""
    stripped = text.strip()
    return bool(stripped and _NUMERIC_PLACEHOLDER_RE.fullmatch(stripped))


def _is_doubtful(
    rows: Sequence[_Band], cols: Sequence[_Band], n_merged: int, body: Sequence[Sequence[str]]
) -> bool:
    """Whether the table shows at least two signs of a hard one.

    One sign alone is common in tables that were read right. The rows and columns that bibr
    added have a low score, so they count as unsure ones. Standard missing-value placeholders
    (``"-"``, ``"—"``, ``"NA"``, ``"N/A"``, ``"Ref"``) in numeric columns are ignored rather
    than flagged as words among numbers.
    """
    word_among_numbers = False
    for column in list(zip(*body, strict=True))[1:]:
        filled = [cell for cell in column if cell and not _is_numeric_placeholder(cell)]
        numbers = sum(_is_numeric_cell(cell) for cell in filled)
        word_among_numbers |= len(filled) / 2 <= numbers < len(filled)
    signs = (
        min(score for _, _, score in rows) < _SURE_ROW_SCORE,
        min(score for _, _, score in cols) < _SURE_COLUMN_SCORE,
        len(body) * len(cols) > _MANY_CELLS,
        n_merged > _MANY_MERGED_CELLS,
        word_among_numbers,
    )
    return sum(signs) >= 2


def _rotate_crop_box(
    x0: float, y0: float, x1: float, y1: float, turn: int
) -> tuple[float, float, float, float]:
    """Inverse-rotate a ``[0, 1]`` crop-space box into upright coordinates."""
    if turn > 0:
        return (1.0 - y1, x0, 1.0 - y0, x1)
    return (y0, 1.0 - x1, y1, 1.0 - x0)


def _select_upright_or_rotated(
    objects: Sequence[TableObject],
    words_rel: Sequence[_Word],
    *,
    crop_size: tuple[float, float] | None = None,
) -> tuple[list[TableObject], list[_Word], bool]:
    """Resolve upright (1..5) vs rotated (9..13) detections and inverse-transform if rotated.

    When upright detections form a grid they take precedence unless rotated row+column
    detections strictly dominate in confidence (e.g. when text-layer ``_rotation`` fell
    back to ``turn=0`` on a sideways table). Orientation is judged in physical crop pixel
    dimensions (*crop_size*) rather than independently normalized ``[0, 1]`` axes, and at
    least one vertically oriented qualifying word is required before promoting rotated
    classes.
    """
    upright: list[TableObject] = []
    rotated: list[TableObject] = []
    for obj in objects:
        if _CLS_COLUMN <= obj.cls <= _CLS_SPANNING_CELL:
            upright.append(obj)
        elif _CLS_ROTATED_COLUMN <= obj.cls <= _CLS_ROTATED_SPANNING_CELL:
            rotated.append(obj)

    if not rotated:
        return upright, list(words_rel), False

    up_cols = [o for o in upright if o.cls == _CLS_COLUMN and o.score >= _SCORE_THRESHOLD]
    up_rows = [o for o in upright if o.cls == _CLS_ROW and o.score >= _SCORE_THRESHOLD]
    rot_cols = [o for o in rotated if o.cls == _CLS_ROTATED_COLUMN and o.score >= _SCORE_THRESHOLD]
    rot_rows = [o for o in rotated if o.cls == _CLS_ROTATED_ROW and o.score >= _SCORE_THRESHOLD]
    if not (rot_cols and rot_rows):
        return upright, list(words_rel), False

    rot_score = sum(o.score for o in (*rot_cols, *rot_rows))
    up_score = sum(o.score for o in (*up_cols, *up_rows))
    if rot_score <= up_score:
        return upright, list(words_rel), False

    # Never rotate an upright table whose words are horizontally oriented in physical
    # pixel dimensions (e.g. a wide crop where normalized dy > dx on horizontal text,
    # or an upright matrix with narrow sideways headers) or when zero qualifying
    # vertical words are present.
    scale_x, scale_y = (
        (max(1e-3, float(crop_size[0])), max(1e-3, float(crop_size[1])))
        if crop_size is not None
        else (1.0, 1.0)
    )
    horiz_words = sum(
        1
        for text, x0, y0, x1, y1 in words_rel
        if len(text.strip()) >= 3 and (x1 - x0) * scale_x > (y1 - y0) * scale_y
    )
    vert_words = sum(
        1
        for text, x0, y0, x1, y1 in words_rel
        if len(text.strip()) >= 3 and (y1 - y0) * scale_y > (x1 - x0) * scale_x
    )
    if vert_words == 0 or vert_words <= horiz_words:
        return upright, list(words_rel), False

    # Infer 90° CCW (+1, header on left) vs 90° CW (-1, header on right) from rotated headers.
    rot_hdrs = [
        o for o in rotated if o.cls == _CLS_ROTATED_COLUMN_HEADER and o.score >= _SCORE_THRESHOLD
    ]
    rot_turn = 1
    if rot_hdrs:
        mean_cx = sum((o.x0 + o.x1) * 0.5 for o in rot_hdrs) / len(rot_hdrs)
        if mean_cx > 0.5:
            rot_turn = -1

    turned_objects = [
        TableObject(
            o.cls - _ROTATED_CLASS_OFFSET,
            o.score,
            *_rotate_crop_box(o.x0, o.y0, o.x1, o.y1, rot_turn),
        )
        for o in rotated
    ]
    turned_words = [
        (text, *_rotate_crop_box(x0, y0, x1, y1, rot_turn)) for text, x0, y0, x1, y1 in words_rel
    ]
    return turned_objects, turned_words, True


def _extract_numeric_tokens(text: str) -> list[str]:
    """Extract normalized numeric tokens from *text*, ignoring letter-prefixed IDs."""
    return [m.group(0).replace(",", "") for m in _NUMBER_TOKEN_RE.finditer(text)]


def _normalize_operator_token(op: str) -> str:
    """Canonicalize Unicode equivalents while keeping distinct comparators apart."""
    if op == "≤":
        return "<="
    if op == "≥":
        return ">="
    if op == "\u2212":
        return "-"
    return op


def _extract_operator_tokens(text: str) -> list[str]:
    """Extract distinct comparison and numeric sign operators from *text*."""
    ops: list[str] = []
    # 1. Explicit comparison and plus-minus operators anywhere in text.
    for m in _COMPARISON_OP_RE.finditer(text):
        ops.append(_normalize_operator_token(m.group(0)))
    # 2. Numeric minus signs directly attached to a number (excluding word hyphens).
    for m in _SIGNED_NUM_OP_RE.finditer(text):
        op = m.group("op")
        if op in ("-", "\u2212"):
            ops.append("-")
    return ops


def _extract_sup_texts(markup: str | None) -> list[str]:
    if not markup:
        return []
    return [
        html_lib.unescape(m.group(1)).strip()
        for m in _SUP_TAG_RE.finditer(markup)
        if m.group(1).strip()
    ]


def _compute_fidelity_diagnostics(
    *,
    rows: Sequence[_Band],
    cols: Sequence[_Band],
    n_hdr: int,
    table_words: Sequence[_Word],
    below_note: Sequence[_Word],
    unique_cells: Sequence[tuple[int, int, int, int]],
    assigned: Sequence[Sequence[_Word]],
    cell_text: dict[tuple[int, int, int, int], str],
    cell_html: dict[tuple[int, int, int, int], str],
    grid: Sequence[Sequence[str]],
    markup: dict[int, str | None],
) -> _Losses:
    """Compare the cells with the words that are printed in the table's rows."""
    if not rows or not table_words:
        return _Losses()

    band_tol = 0.015
    band_top = rows[0][0] - band_tol
    band_bot = rows[-1][1] + band_tol
    band_words = [w for w in table_words if band_top <= (w[2] + w[4]) * 0.5 <= band_bot]

    word_to_rect: dict[int, tuple[int, int, int, int]] = {}
    for rect, ws in zip(unique_cells, assigned, strict=True):
        for w in ws:
            word_to_rect[id(w)] = rect

    from bibr.ocr.text_layer_tables import _repair_detached_decimals

    def _expected_cell_str(ws: Sequence[_Word]) -> str:
        if not ws:
            return ""
        if len(ws) == 1:
            return ws[0][0]
        return " ".join(
            _repair_detached_decimals(" ".join(w[0] for w in line)) for line in _word_lines(ws)
        )

    # 1. Body/table exact normalized numeric token retention.
    # Unassigned numeric words in the table band are lost directly; for assigned cells,
    # compare exact normalized numeric token multisets against the cell's visual lines
    # (after detached-decimal rejoining so split "<." + "001" -> "<.001" still matches,
    # while digit swaps "0.12" -> "0.21" or decimal shifts "1.23" -> "12.3" are caught).
    numbers_lost = sum(
        len(_extract_numeric_tokens(w[0])) for w in band_words if id(w) not in word_to_rect
    )
    expected_cell_texts = {
        rect: _expected_cell_str(ws) for rect, ws in zip(unique_cells, assigned, strict=True)
    }
    for rect, ws in zip(unique_cells, assigned, strict=True):
        if not ws and not cell_text[rect]:
            continue
        exp_cell_nums = Counter(_extract_numeric_tokens(expected_cell_texts[rect]))
        got_cell_nums = Counter(_extract_numeric_tokens(cell_text[rect]))
        if exp_cell_nums != got_cell_nums:
            missing = sum((exp_cell_nums - got_cell_nums).values())
            extra = sum((got_cell_nums - exp_cell_nums).values())
            numbers_lost += max(missing, extra)

    # 2. Comparison and sign operator retention (distinct <, <=, >, >=, =, ±, numeric -).
    def _word_op_tokens(w: _Word) -> list[str]:
        stripped = w[0].strip()
        if _STANDALONE_OP_RE.fullmatch(stripped):
            return [] if stripped in ("-", "\u2212") else [_normalize_operator_token(stripped)]
        return _extract_operator_tokens(w[0])

    unassigned_ops_lost = sum(
        len(_word_op_tokens(w)) for w in band_words if id(w) not in word_to_rect
    )

    band_lines = _table_printed_lines(band_words)
    split_op_count = 0
    for line in band_lines:
        line_h = max(1e-4, _median([max(1e-4, w[4] - w[2]) for w in line]))
        for a, b in pairwise(line):
            op_text = a[0].strip()
            if not _STANDALONE_OP_RE.fullmatch(op_text):
                continue
            if not _NUMBER_TOKEN_RE.match(b[0].strip()):
                continue
            gap = b[1] - a[3]
            is_dash = op_text in ("-", "\u2212")
            # A standalone "-" in its own column next to a number in the next column is
            # a missing-value placeholder; only treat it as a minus sign when tightly
            # adjacent to the following numeric token.
            max_gap = 0.8 * line_h if is_dash else max(1.5 * line_h, 0.04)
            if gap > max_gap:
                continue
            rect_a = word_to_rect.get(id(a))
            rect_b = word_to_rect.get(id(b))
            if rect_a is None or rect_b is None or rect_a != rect_b:
                split_op_count += 1

    cell_ops_lost = 0
    for rect, ws in zip(unique_cells, assigned, strict=True):
        if not ws and not cell_text[rect]:
            continue
        exp_ops = Counter(_extract_operator_tokens(expected_cell_texts[rect]))
        got_ops = Counter(_extract_operator_tokens(cell_text[rect]))
        if exp_ops != got_ops:
            missing = sum((exp_ops - got_ops).values())
            extra = sum((got_ops - exp_ops).values())
            cell_ops_lost += max(missing, extra)

    operators_lost = max(unassigned_ops_lost + cell_ops_lost, split_op_count)

    # 3. Superscript markup preservation.
    superscripts_lost = 0
    if markup:
        expected_sups_by_rect: dict[tuple[int, int, int, int], Counter[str]] = {}
        for w in band_words:
            sups = _extract_sup_texts(markup.get(id(w)))
            if not sups:
                continue
            sup_rect = word_to_rect.get(id(w))
            if sup_rect is None:
                superscripts_lost += len(sups)
            else:
                expected_sups_by_rect.setdefault(sup_rect, Counter()).update(sups)
        for rect, exp_sups in expected_sups_by_rect.items():
            got_sups = Counter(_extract_sup_texts(cell_html[rect]))
            superscripts_lost += sum((exp_sups - got_sups).values())

    # 4. Unexplained displacement of body numbers into notes or wrong rows.
    numbers_displaced = 0
    # 4a. Numeric words inside the table band that went unassigned (appended to note).
    for w in band_words:
        if id(w) not in word_to_rect and _extract_numeric_tokens(w[0]):
            numbers_displaced += 1

    # 4b. Displaced body numeric rows sitting below rows[-1][1] inside below_note.
    numbers_below = 0
    if below_note and len(cols) >= 2:
        body_rows = grid[n_hdr : len(rows)]
        numeric_cols = {
            c
            for c in range(1, len(cols))
            if sum(_is_numeric_cell(row[c]) for row in body_rows if c < len(row) and row[c])
            >= max(1, len(body_rows) // 3)
        }
        for line in _table_printed_lines(below_note):
            line_text = " ".join(w[0] for w in line).strip()
            if not line_text or _NOTE_PREFIX_RE.match(line_text):
                continue
            line_cells = _line_cells(line, cols)
            non_num_words = sum(
                1 for w in line if not _extract_numeric_tokens(w[0]) and _LETTER_RE.search(w[0])
            )
            num_cols_hit = [c for c, txt in line_cells.items() if c > 0 and _is_numeric_cell(txt)]
            if len(num_cols_hit) >= 2 or (
                num_cols_hit
                and any(c in numeric_cols for c in num_cols_hit)
                and 0 in line_cells
                and non_num_words < 6
            ):
                numbers_below += len(num_cols_hit)

    # 4c. Same printed body line split across disjoint rows (without a shared rowspan).
    # Flag only when either (i) the body numeric cells on the line are themselves split
    # across disjoint rows, or (ii) a col-0 stub on the line landed in a disjoint row and
    # left the numeric row(s) orphaned without any col-0 text of their own (avoiding false
    # rejects on vertically-centered multi-row group labels straddling two intact data rows).
    body_top = rows[n_hdr][0] if n_hdr < len(rows) else rows[0][0]
    for line in band_lines:
        if _center_y(line) < body_top:
            continue
        assigned_line = [(w, word_to_rect[id(w)]) for w in line if id(w) in word_to_rect]
        if len(assigned_line) < 2:
            continue
        num_rects = [
            rect for w, rect in assigned_line if rect[2] > 0 and _extract_numeric_tokens(w[0])
        ]
        if not num_rects:
            continue
        num_lo = max(r[0] for r in num_rects)
        num_hi = min(r[1] for r in num_rects)
        if num_lo > num_hi:
            numbers_displaced += 1
            continue
        stub_rects = [rect for _, rect in assigned_line if rect[2] == 0]
        if stub_rects:
            all_rects = [*stub_rects, *num_rects]
            if max(r[0] for r in all_rects) > min(r[1] for r in all_rects) and all(
                not grid[r][0].strip() for r in range(num_lo, min(num_hi + 1, len(grid)))
            ):
                numbers_displaced += 1

    return _Losses(
        numbers_lost=numbers_lost,
        operators_lost=operators_lost,
        superscripts_lost=superscripts_lost,
        numbers_displaced=numbers_displaced + numbers_below,
        numbers_below=numbers_below,
    )


def decode_table_objects(
    objects: Sequence[TableObject],
    words_rel: Sequence[_Word],
    *,
    words_html: Sequence[str | None] | None = None,
    crop_size: tuple[float, float] | None = None,
) -> TablePrediction:
    """Put the words of a table into the cells that its detected *objects* form.

    Words below the last row or far from all cells are a note. They become a last row over the
    whole width, so that they do not run into the cells.
    """
    resolved_objects, active_words, rotated_classes_used = _select_upright_or_rotated(
        objects, words_rel, crop_size=crop_size
    )
    cols_raw: list[_Band] = []
    unsure_cols: list[_Band] = []
    rows_raw: list[_Band] = []
    col_hdrs: list[tuple[float, float, float, float, float]] = []
    proj_hdrs: list[tuple[float, float, float, float, float]] = []
    spans: list[tuple[float, float, float, float, float]] = []
    for cls, sc, x0, y0, x1, y1 in resolved_objects:
        if sc < _SCORE_THRESHOLD:
            if cls == _CLS_COLUMN:
                unsure_cols.append((x0, x1, sc))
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

    cols = _dedupe_nested_columns(_nms_1d(cols_raw, _NMS_1D_IOU), active_words)
    rows = _nms_1d(rows_raw, _NMS_1D_IOU)
    if not rows or not cols:
        return TablePrediction(rebuilt=None, rotated_classes_used=rotated_classes_used)

    header_top = min((h[1] for h in col_hdrs), default=0.0)
    header_bottom = max((h[3] for h in col_hdrs), default=0.0)
    cols = _add_unsure_columns(cols, unsure_cols, active_words, header_bottom)
    cols = _add_missed_columns(cols, active_words, header_bottom)
    n_row_boxes = len(rows)
    rows, n_lines_rejoined = _suppress_overlapping_rows(active_words, rows, cols)
    rows, below_note = _rows_of_lines(rows, active_words, cols, (header_top, header_bottom))
    note = list(below_note)
    in_note = {id(w) for w in note}
    table_words = [w for w in active_words if id(w) not in in_note]
    markup: dict[int, str | None] = {}
    if words_html is not None and len(words_html) == len(active_words):
        markup = {id(w): h for w, h in zip(active_words, words_html, strict=True)}

    nrows, ncols = len(rows), len(cols)
    raw_boxes = [
        (cols[c][0], rows[r][0], cols[c][1], rows[r][1]) for r in range(nrows) for c in range(ncols)
    ]
    raw_assigned = assign_words_to_boxes(table_words, raw_boxes)
    row_words: list[list[_Word]] = [[] for _ in range(nrows)]
    row_cell_texts: list[list[str]] = [[""] * ncols for _ in range(nrows)]
    for idx, ws in enumerate(raw_assigned):
        r, c = divmod(idx, ncols)
        row_words[r].extend(ws)
        row_cell_texts[r][c] = join_cell_words(ws)

    # Merged cells (class 5).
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
            span_rects.append((min(rs), max(rs), min(cs), max(cs), sc_))

    def _spanned_in_row(r_idx: int) -> list[bool]:
        """Columns of row *r_idx* under a spanning cell, or left without a word of their own."""
        spanned = spanned_columns(row_cell_texts[r_idx])
        for r0, r1, c0, c1, _score in span_rects:
            if r0 <= r_idx <= r1 and c0 < c1:
                for ci in range(c0, c1 + 1):
                    spanned[ci] = True
        return spanned

    n_hdr = _count_header_rows(
        rows,
        [(y0, y1) for _, y0, _, y1, _ in col_hdrs],
        row_cell_texts,
        _spanned_in_row,
        span_rects=span_rects,
    )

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
    assigned = assign_words_to_boxes(table_words, cell_boxes)
    in_cells = {id(w) for ws in (*assigned, note) for w in ws}
    kept = sum(len(w[0]) for w in active_words if id(w) in in_cells)
    note += [w for w in active_words if id(w) not in in_cells]

    def _with_markup(text: str, words: list[_Word]) -> str:
        return join_cell_words_html(text, words, [markup.get(id(w)) for w in words])

    cell_text = {rect: join_cell_words(ws) for rect, ws in zip(unique_cells, assigned, strict=True)}
    cell_html = {
        rect: _with_markup(cell_text[rect], ws)
        for rect, ws in zip(unique_cells, assigned, strict=True)
    }
    # Build expanded rectangular grid (matches parse_table's span expansion 1:1).
    grid: list[list[str]] = [
        [cell_text[owner.get((r, c), (r, r, c, c))] for c in range(ncols)] for r in range(nrows)
    ]

    losses = _compute_fidelity_diagnostics(
        rows=rows,
        cols=cols,
        n_hdr=n_hdr,
        table_words=table_words,
        below_note=below_note,
        unique_cells=unique_cells,
        assigned=assigned,
        cell_text=cell_text,
        cell_html=cell_html,
        grid=grid,
        markup=markup,
    )
    non_empty_rows = sum(any(cell.strip() for cell in row) for row in grid[:nrows])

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
                parts.append(f"<{tag}{attrs}>{cell_html[rect]}</{tag}>")
            parts.append("</tr>")
        return "".join(parts)

    # A row with one text over the whole width is a heading and holds no values.
    values = [row for row in grid[n_hdr:] if len(set(row)) > 1]
    doubtful = any(losses) or _is_doubtful(rows, cols, len(spans), values)
    head = _emit_rows(range(0, n_hdr), "th")
    body = _emit_rows(range(n_hdr, nrows), "td")
    if note:
        text = join_cell_words(note)
        grid.append([text] * ncols)
        width = f' colspan="{ncols}"' if ncols > 1 else ""
        body += f"<tr><td{width}>{_with_markup(text, note)}</td></tr>"
    html_str = "".join(
        (
            "<table>",
            f"<thead>{head}</thead>" if head else "",
            f"<tbody>{body}</tbody>" if body else "",
            "</table>",
        )
    )
    return TablePrediction(
        rebuilt=RebuiltTable(html_str, grid, n_hdr),
        n_rows=nrows,
        kept=round(kept / max(1, sum(len(w[0]) for w in active_words)), 4),
        doubtful=doubtful,
        n_cols=ncols,
        non_empty_rows=non_empty_rows,
        n_row_boxes=n_row_boxes,
        n_lines_rejoined=n_lines_rejoined,
        numbers=sum(len(_extract_numeric_tokens(w[0])) for w in table_words),
        numbers_lost=losses.numbers_lost,
        operators_lost=losses.operators_lost,
        superscripts_lost=losses.superscripts_lost,
        numbers_displaced=losses.numbers_displaced,
        numbers_below=losses.numbers_below,
        rotated_classes_used=rotated_classes_used,
    )


def reason_to_keep_text_layer(
    prediction: TablePrediction, *, require_multi_col: bool = False
) -> str | None:
    """Why the predicted table must be refused (keeping the text-layer baseline or unread), or ``None``.

    The table needs two rows and columns enough, and it must hold most of its words and
    numbers. Numbers that stand below its last row are lost, too.

    Smaller losses make a table doubtful, but they do not decide: a few numbers, a sign
    parted from its number, a raised mark or a line cut into two rows. The rows and
    columns that the word positions give are worse in nearly all of these tables.
    """
    if prediction.rebuilt is None or prediction.n_rows < 2:
        return "no_grid"
    n_cols = prediction.n_cols or (
        len(prediction.rebuilt.grid[0]) if prediction.rebuilt.grid else 0
    )
    min_cols = 2 if require_multi_col else 1
    if n_cols < min_cols:
        return "no_grid"
    non_empty_rows = prediction.non_empty_rows or sum(
        any(cell.strip() for cell in row) for row in prediction.rebuilt.grid[: prediction.n_rows]
    )
    if non_empty_rows < 2:
        return "no_grid"
    if prediction.kept < _MIN_KEPT_SHARE:
        return "words_lost"
    lost = prediction.numbers_lost + prediction.numbers_below
    if lost > _MAX_LOST_NUMBER_SHARE * (prediction.numbers + prediction.numbers_below):
        return "numbers_lost"
    return None


def _page_objects_at(
    logits: np.ndarray, boxes: np.ndarray, batch_idx: int = 0
) -> list[TableObject]:
    """What the model found on page *batch_idx* of a batch.

    Extracts upright structure classes (1..5) and rotated structure classes (9..13)
    so sideways tables remain decodable even if text-layer rotation fell back to ``turn=0``.
    One box can stand for two things, e.g. a row and a projected row header.
    """
    page_logits = logits[batch_idx]
    n_cls = page_logits.shape[1]
    scores = 1.0 / (1.0 + np.exp(-page_logits.astype(np.float64)))
    least = np.full(n_cls, 2.0)  # ignore non-structure classes (0, 6, 7, 8, 14, 15)
    for cls in range(_CLS_COLUMN, min(_CLS_SPANNING_CELL + 1, n_cls)):
        least[cls] = _UNSURE_COLUMN_SCORE if cls == _CLS_COLUMN else _SCORE_THRESHOLD
    for cls in range(_CLS_ROTATED_COLUMN, min(_CLS_ROTATED_SPANNING_CELL + 1, n_cls)):
        least[cls] = _UNSURE_COLUMN_SCORE if cls == _CLS_ROTATED_COLUMN else _SCORE_THRESHOLD
    found: list[TableObject] = []
    for query, cls in np.argwhere(scores >= least).tolist():
        cx, cy, w, h = boxes[batch_idx, query].tolist()
        box = (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)
        found.append(TableObject(cls, float(scores[query, cls]), *box))
    return found


def _page_objects(logits: np.ndarray, boxes: np.ndarray) -> list[TableObject]:
    """What the model found on a page. One box can stand for two things, a row and a group's heading."""
    return _page_objects_at(logits, boxes, 0)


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
        self._cuda_batch_cap: int | None = None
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
            allow_openvino=True,
            allow_mlx=True,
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
        self._cuda_batch_cap = None
        self._loaded = False
        gc.collect()
        logger.info("TableRecognizer unloaded (device=%s)", self._device)

    @staticmethod
    def _preprocess_into(page: Image.Image, turn: int, dst: np.ndarray) -> None:
        """Write one normalized ``(3, 768, 768)`` float32 page directly into *dst*."""
        from PIL import Image as PilImage

        im = page if page.mode == "RGB" else page.convert("RGB")
        im = im.resize((_INPUT_SIDE, _INPUT_SIDE), PilImage.Resampling.BILINEAR)
        if turn:
            im = im.rotate(-90 if turn > 0 else 90)
        u8 = np.asarray(im)
        dst[0] = _TSR_NORM_LUT[u8[:, :, 0]]
        dst[1] = _TSR_NORM_LUT[u8[:, :, 1]]
        dst[2] = _TSR_NORM_LUT[u8[:, :, 2]]

    @classmethod
    def preprocess(cls, page: Image.Image, turn: int = 0) -> np.ndarray:
        """The page as the model takes it: turned upright, squeezed to a square, RGB from 0 to 1."""
        out = np.empty((1, 3, _INPUT_SIDE, _INPUT_SIDE), dtype=np.float32)
        cls._preprocess_into(page, turn, out[0])
        return out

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

    def _recognize_cuda_chunk(
        self,
        chunk: Sequence[tuple[Image.Image, int]],
        *,
        pad_to: int = 0,
        defer_shrink: bool = False,
    ) -> list[list[TableObject]]:
        """Run one batched CUDA forward pass (with optional tail padding and OOM fallback)."""
        from contextlib import nullcontext

        from bibr.utils.gpu_oom import is_gpu_oom_error
        from bibr.utils.onnx_providers import defer_arena_shrink

        actual_b = len(chunk)
        feed_b = max(actual_b, pad_to)
        inp = np.empty((feed_b, 3, _INPUT_SIDE, _INPUT_SIDE), dtype=np.float32)
        for idx, (page, turn) in enumerate(chunk):
            self._preprocess_into(page, turn, inp[idx])
        for idx in range(actual_b, feed_b):
            inp[idx] = inp[actual_b - 1]

        ctx = defer_arena_shrink(self._session) if defer_shrink else nullcontext()
        oom_exc: BaseException | None = None
        try:
            with ctx:
                logits, boxes = self._session.run(["logits", "boxes"], {self._input_name: inp})
            return [_page_objects_at(logits, boxes, i) for i in range(actual_b)]
        except Exception as exc:
            if not is_gpu_oom_error(exc) or feed_b <= 1:
                raise
            oom_exc = exc

        # Retry outside the exception handler after releasing the failed batch
        # buffer, lowering the session batch cap and never deferring arena shrink.
        del inp
        self._cuda_batch_cap = 1
        logger.warning(
            "TableRecognizer CUDA batch of %d hit GPU OOM (%s); retrying page-by-page",
            feed_b,
            type(oom_exc).__name__,
        )
        return [self._recognize_one(page, turn, defer_shrink=False) for page, turn in chunk]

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

        On CPU the pages are spread over the shared pool for parallel inference, in a bounded
        sliding window (sequential on single-queue backends such as Apple Silicon MLX). On CUDA
        pages run in chunks up to ``BIBR_TABLE_CUDA_BATCH`` (default 4), padding partial tail
        chunks when multiple chunks run in one call so cuDNN Conv plans stay warm across chunks.
        The answers are the same as one after the other.
        """
        if not self._loaded or self._session is None:
            raise RuntimeError("TableRecognizer is not loaded")
        n = len(pages)
        if n == 0:
            return []
        for page, _ in pages:
            page.load()

        if self._device == "cuda" and n > 1:
            bs = _table_cuda_batch_size()
            if self._cuda_batch_cap is not None:
                bs = min(bs, self._cuda_batch_cap)
            if bs > 1:
                chunks = [pages[start : start + bs] for start in range(0, n, bs)]
                # Pad partial tail chunks when multiple chunks run so ORT's single-entry
                # cuDNN plan cache never re-plans across a bs -> tail batch transition.
                pad_tail = bs if len(chunks) > 1 else 0
                out: list[list[TableObject]] = []
                for idx, chunk in enumerate(chunks):
                    if self._cuda_batch_cap == 1:
                        out.extend(
                            self._recognize_one(page, turn, defer_shrink=False)
                            for page, turn in chunk
                        )
                        continue
                    out.extend(
                        self._recognize_cuda_chunk(
                            chunk,
                            pad_to=pad_tail if len(chunk) < bs else 0,
                            defer_shrink=idx < len(chunks) - 1,
                        )
                    )
                return out

        if self._device != "cuda" and n > 1:
            opt_req = getattr(self._session, "_optimal_requests", None)
            if opt_req != 1:
                from bibr.utils.onnx_providers import cpu_data_parallel_workers, run_cpu_dp_bounded

                workers = min(n, cpu_data_parallel_workers(cap=6))
                if isinstance(opt_req, int) and opt_req > 1:
                    workers = min(workers, opt_req)
                if workers > 1:
                    return run_cpu_dp_bounded(
                        pages, lambda item: self._recognize_one(*item), workers=workers
                    )

        return [
            self._recognize_one(page, turn, defer_shrink=i < n - 1)
            for i, (page, turn) in enumerate(pages)
        ]
