"""Lightweight ONNX table structure recognizer (TATR v1.1 FP32, pure ORT).

Runs Microsoft Table Transformer v1.1-all (``Xenova/table-transformer-structure-recognition-v1.1-all``,
MIT license upstream, ~116 MB FP32 ONNX) on CPU (or CUDA when ``onnxruntime-gpu``
is installed) with zero PyTorch or ``transformers`` dependencies — only
``onnxruntime``, ``numpy``, and ``PIL`` (all core ``bibr`` dependencies).

Intended for ``--ocr text-layer`` (default standard mode): table regions are cropped
directly from the 100 DPI page images ``LayoutStage`` already rendered, TATR
predicts row/column/header/span geometry, exact PDF words from the repaired text
layer are snapped into the resulting cell boxes, and a deterministic arbitration
gate decides whether to adopt TATR's structure, keep exact text-layer cells with
TATR's header count (agreement fast-path), or fall back to the text-layer table.
"""

from __future__ import annotations

import gc
import html as html_lib
import logging
import math
import re
from collections import Counter
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from bibr.ocr.table_headers import _is_numeric_cell, _is_numeric_data_row
from bibr.ocr.text_layer_tables import RebuiltTable, _cell_text, _median

if TYPE_CHECKING:
    from PIL import Image

    from bibr.ocr.text_layer_tables import RulingLine

logger = logging.getLogger(__name__)

TATR_DEFAULT_MODEL_ID = "Xenova/table-transformer-structure-recognition-v1.1-all"
TATR_DEFAULT_REVISION = "76c3afa174a0f36bafa9438934f57dcdb6e486a5"
TATR_MODEL_FILE = "onnx/model.onnx"
TATR_NORMALIZER_VERSION = "tatr-v11-v3"
TATR_CROP_DPI = 200

_MAX_SIDE = 800.0
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# Bit-identical per-channel 256-entry float32 LUT for ``(x / 255.0 - mean) / std``.
_TATR_NORM_LUT = (
    (np.arange(256, dtype=np.float32)[:, None] / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
).astype(np.float32)

# TATR v1.1 class ids (0..5; class 6 is no-object).
_CLS_COLUMN = 1
_CLS_ROW = 2
_CLS_COLUMN_HEADER = 3
_CLS_PROJECTED_ROW_HEADER = 4
_CLS_SPANNING_CELL = 5

_SCORE_THRESHOLD = 0.50
_SPAN_SCORE_THRESHOLD = 0.55
_NMS_1D_IOU = 0.45
_TR_RE = re.compile(r"<tr\b[^>]*>.*?</tr>", re.IGNORECASE | re.DOTALL)
_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_SIGNIFICANCE_MARKS = re.compile(r"[*∗†‡]+$")
_PAREN_CONT_CELL_RE = re.compile(r"^\s*(?:(?:\([^)]+\)|\[[^\]]+\])(?:\s*[*∗†‡a-z])*\s*)+$")
_Word = tuple[str, float, float, float, float]


@dataclass(frozen=True)
class TatrPrediction:
    """Structured table output and diagnostics from one TATR v1.1 recognition pass."""

    rebuilt: RebuiltTable | None
    n_rows: int = 0
    n_cols: int = 0
    header_rows: int = 0
    has_spans: bool = False
    n_raw_preds: int = 0
    n_queries: int = 125
    n_unassigned: int = 0
    n_sliced_words: int = 0
    char_coverage: float = 0.0
    failed: bool = False
    overlapping_empty_rows: bool = False


def resolve_tatr_model_file(
    model_id: str = TATR_DEFAULT_MODEL_ID,
    revision: str | None = TATR_DEFAULT_REVISION,
) -> Path | None:
    """Resolve the TATR ONNX model file, auto-downloading from Hub if needed.

    Accepts a Hugging Face Hub repo id (``org/repo``), a local directory
    containing ``onnx/model.onnx`` or ``model.onnx``, or a direct ``.onnx``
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
        for candidate in (path / TATR_MODEL_FILE, path / "model.onnx"):
            if candidate.is_file():
                return candidate
        logger.warning(
            "Local table specialist path %s does not contain %s or model.onnx; "
            "falling back to text-layer table rebuilder",
            path,
            TATR_MODEL_FILE,
        )
        return None

    from bibr.utils.hf_cache import hf_download_or_cached, hub_offline

    try:
        return Path(hf_download_or_cached(model_id, TATR_MODEL_FILE, revision))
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


def tatr_model_cached(
    model_id: str = TATR_DEFAULT_MODEL_ID,
    revision: str | None = TATR_DEFAULT_REVISION,
) -> bool:
    """True when the TATR ONNX model file is available locally without network access."""
    if not model_id:
        return False
    from bibr.utils.ml_runtime import is_hub_repo_id

    if not is_hub_repo_id(model_id, warn=False):
        path = Path(model_id).expanduser()
        return (
            path.is_file() or (path / TATR_MODEL_FILE).is_file() or (path / "model.onnx").is_file()
        )

    from bibr.utils.hf_cache import cached_at_pinned_revision

    try:
        return cached_at_pinned_revision(model_id, TATR_MODEL_FILE, revision) is not None
    except Exception:  # noqa: BLE001
        return False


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


def _crop_bounds(
    width: int, height: int, bbox: Sequence[float], pad_px: int
) -> tuple[tuple[int, int, int, int], tuple[float, float, float, float]]:
    px0 = max(0, int(round(float(bbox[0]) * width / 1000.0)) - pad_px)
    py0 = max(0, int(round(float(bbox[1]) * height / 1000.0)) - pad_px)
    px1 = min(width, int(round(float(bbox[2]) * width / 1000.0)) + pad_px)
    py1 = min(height, int(round(float(bbox[3]) * height / 1000.0)) + pad_px)
    px1 = max(px0 + 2, px1)
    py1 = max(py0 + 2, py1)
    exact_norm = (
        px0 * 1000.0 / max(1, width),
        py0 * 1000.0 / max(1, height),
        px1 * 1000.0 / max(1, width),
        py1 * 1000.0 / max(1, height),
    )
    return (px0, py0, px1, py1), exact_norm


def _render_table_crop(
    pdf_bytes: bytes | None,
    page_index: int,
    size: tuple[int, int],
    bbox: Sequence[float],
    pad_px: int,
    dpi: int,
    max_pixels: int,
    max_dimension: int,
    *,
    doc: Any = None,
) -> tuple[Image.Image, tuple[float, float, float, float]] | None:
    """Render only the crop. PDFium rounds both the page and each crop margin up.

    When *doc* is provided, the caller owns the open ``PdfDocument`` and already
    holds ``pdfium_lock`` (so a multi-table batch parses each PDF only once).
    """
    scale = dpi / 72

    def _render_page(open_doc: Any) -> tuple[Image.Image, tuple[float, float, float, float]] | None:
        with closing(open_doc[page_index]) as page:
            w, h = page.get_size()
            width, height = math.ceil(w * scale), math.ceil(h * scale)
            ratio = min(width / size[0], height / size[1])
            if ratio < 1.2 or max(width, height) > max_dimension:
                return None
            # Preserve roughly the same physical padding as on the layout image.
            (x0, y0, x1, y1), norm = _crop_bounds(width, height, bbox, round(pad_px * ratio))
            if x1 > width or y1 > height or (x1 - x0) * (y1 - y0) > min(max_pixels, 2_560_000):
                return None
            # The crop API takes margins in PDF points (left, bottom, right,
            # top). Aim inside each ceil interval to avoid a one-pixel drift.
            margins = tuple(max(0, px - 0.5) / scale for px in (x0, height - y1, width - x1, y0))
            with closing(page.render(scale=scale, crop=margins, rev_byteorder=True)) as bitmap:
                return bitmap.to_pil().copy(), norm

    if doc is not None:
        return _render_page(doc)
    if not pdf_bytes:
        return None

    import pypdfium2

    from bibr.ocr.utils import pdfium_lock

    with pdfium_lock, closing(pypdfium2.PdfDocument(pdf_bytes)) as opened:
        return _render_page(opened)


def crop_table_image_with_norm_box(
    page_img: Image.Image,
    bbox: Sequence[float],
    turn: int = 0,
    *,
    pad_px: int = 4,
    pdf_bytes: bytes | None = None,
    pdf_doc: Any = None,
    page_index: int = 0,
    dpi: int = TATR_CROP_DPI,
    max_pixels: int = 2_560_000,
    max_dimension: int = 10_000,
) -> tuple[Image.Image, tuple[float, float, float, float]]:
    """Crop *bbox* (0..1000 layout space) from *page_img*, rotating upright if *turn* != 0.

    Returns ``(crop_image, exact_crop_norm_bbox)`` where ``exact_crop_norm_bbox``
    is the exact pixel crop rectangle mapped back to 0..1000 layout space (in
    unrotated page coordinates) so PDF words normalize to the exact cropped image
    without sub-pixel padding drift.
    """
    rect, exact_norm = _crop_bounds(*page_img.size, bbox, pad_px)
    rendered = None
    if (pdf_doc is not None or pdf_bytes) and max(rect[2] - rect[0], rect[3] - rect[1]) < _MAX_SIDE:
        try:
            rendered = _render_table_crop(
                pdf_bytes,
                page_index,
                page_img.size,
                bbox,
                pad_px,
                min(dpi, TATR_CROP_DPI),
                max_pixels,
                max_dimension,
                doc=pdf_doc,
            )
        except Exception:  # noqa: BLE001 — the layout image is already available
            logger.debug("Could not rerender table on page %d", page_index + 1, exc_info=True)
    if rendered is None:
        crop = page_img.crop(rect)
    else:
        crop, exact_norm = rendered
    if turn > 0:
        crop = crop.rotate(-90, expand=True)
    elif turn < 0:
        crop = crop.rotate(90, expand=True)
    return crop, exact_norm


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
) -> tuple[list[list[tuple[str, float, float, float, float]]], int, int]:
    """Assign each word to its best-overlapping cell box (IoA first, nearest fallback)."""
    assigned: list[list[tuple[str, float, float, float, float]]] = [[] for _ in boxes]
    if not boxes or not words:
        return assigned, len(words), 0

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

    n_sliced = int(np.count_nonzero(np.count_nonzero(ioa >= 0.25, axis=1) >= 2))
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

    n_unassigned = 0
    for w, bidx in zip(words, best_idx.tolist(), strict=True):
        if bidx >= 0:
            assigned[bidx].append(w)
        else:
            n_unassigned += 1
    return assigned, n_unassigned, n_sliced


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
    words_rel: Sequence[tuple[str, float, float, float, float]],
    grid_or_html: Sequence[Sequence[str]] | str | None,
) -> float:
    """Fraction of PDF non-whitespace characters present in the reconstructed table."""
    if not words_rel:
        return 1.0
    if not grid_or_html:
        return 0.0
    pdf_chars = Counter(ch for w in words_rel for ch in w[0].casefold() if not ch.isspace())
    if not pdf_chars:
        return 1.0
    if isinstance(grid_or_html, str):
        stripped = html_lib.unescape(_TAG_STRIP_RE.sub(" ", grid_or_html))
        out_chars = Counter(ch for ch in stripped.casefold() if not ch.isspace())
    else:
        out_chars = Counter(
            ch for row in grid_or_html for cell in row for ch in cell.casefold() if not ch.isspace()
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


def _overlapping_empty_rows(
    rows: Sequence[tuple[float, float, float]], row_words: Sequence[Sequence[_Word]]
) -> bool:
    """Look for empty detector boxes straddling two occupied row positions.

    Check before span expansion, which can fill a phantom row with a copied
    label. A separate blank strip may be a deliberate spacer in a form.
    """
    straddles = False
    for i, words in enumerate(row_words):
        if words:
            continue
        if i == 0 or i == len(rows) - 1:
            return False
        top, bottom, _ = rows[i]
        threshold = 0.20 * (bottom - top)
        above = rows[i - 1][1] - top >= threshold
        below = bottom - rows[i + 1][0] >= threshold
        if not (above or below):
            return False
        straddles |= above and below
    return straddles


def decode_tatr_predictions(
    logits: np.ndarray,
    boxes: np.ndarray,
    words_rel: Sequence[tuple[str, float, float, float, float]],
    *,
    words_html: Sequence[str | None] | None = None,
    h_rules_rel: Sequence[RulingLine] = (),
    v_rules_rel: Sequence[RulingLine] = (),
) -> TatrPrediction:
    """Decode TATR v1.1 ``(logits, boxes)`` + PDF words into a canonical :class:`RebuiltTable`."""
    from bibr.ocr.table_tsr_rules import refine_header

    lg = logits[0] if logits.ndim == 3 else logits
    b = boxes[0] if boxes.ndim == 3 else boxes
    n_queries = int(lg.shape[0])

    shifted = lg - lg.max(axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=-1, keepdims=True)
    cls_ids = probs[:, :6].argmax(axis=-1)
    scores = probs[:, :6].max(axis=-1)

    cols_raw: list[tuple[float, float, float]] = []
    rows_raw: list[tuple[float, float, float]] = []
    col_hdrs: list[tuple[float, float, float, float, float]] = []
    proj_hdrs: list[tuple[float, float, float, float, float]] = []
    spans: list[tuple[float, float, float, float, float]] = []
    n_raw_preds = 0

    for cid, score, (cx, cy, bw_, bh_) in zip(cls_ids, scores, b, strict=True):
        sc = float(score)
        if sc < _SCORE_THRESHOLD:
            continue
        n_raw_preds += 1
        x0 = float(cx - bw_ / 2.0)
        y0 = float(cy - bh_ / 2.0)
        x1 = float(cx + bw_ / 2.0)
        y1 = float(cy + bh_ / 2.0)
        if cid == _CLS_COLUMN:
            cols_raw.append((x0, x1, sc))
        elif cid == _CLS_ROW:
            rows_raw.append((y0, y1, sc))
        elif cid == _CLS_COLUMN_HEADER:
            col_hdrs.append((x0, y0, x1, y1, sc))
        elif cid == _CLS_PROJECTED_ROW_HEADER:
            proj_hdrs.append((x0, y0, x1, y1, sc))
        elif cid == _CLS_SPANNING_CELL and sc >= _SPAN_SCORE_THRESHOLD:
            spans.append((x0, y0, x1, y1, sc))

    cols = _nms_1d(cols_raw, _NMS_1D_IOU)
    rows = _nms_1d(rows_raw, _NMS_1D_IOU)
    if not rows or not cols:
        return TatrPrediction(
            rebuilt=None,
            n_raw_preds=n_raw_preds,
            n_queries=n_queries,
            failed=True,
        )

    nrows, ncols = len(rows), len(cols)
    raw_boxes = [
        (cols[c][0], rows[r][0], cols[c][1], rows[r][1]) for r in range(nrows) for c in range(ncols)
    ]
    raw_assigned, _, _ = assign_words_to_boxes(words_rel, raw_boxes)
    row_words: list[list[tuple[str, float, float, float, float]]] = [[] for _ in range(nrows)]
    row_cell_texts: list[list[str]] = [[""] * ncols for _ in range(nrows)]
    for idx, ws in enumerate(raw_assigned):
        r, c = divmod(idx, ncols)
        row_words[r].extend(ws)
        row_cell_texts[r][c] = join_cell_words(ws)
    overlapping_empty_rows = _overlapping_empty_rows(rows, row_words)

    # PDF-guided header detection: TATR column_header overlap >= 0.50 AND not a numeric data row.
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
    assigned, n_unassigned, n_sliced = assign_words_to_boxes(words_rel, cell_boxes)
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

    return TatrPrediction(
        rebuilt=RebuiltTable(html_str, grid, n_hdr),
        n_rows=nrows,
        n_cols=ncols,
        header_rows=n_hdr,
        has_spans=has_spans,
        n_raw_preds=n_raw_preds,
        n_queries=n_queries,
        n_unassigned=n_unassigned,
        n_sliced_words=n_sliced,
        char_coverage=compute_char_coverage(words_rel, html_str),
        failed=False,
        overlapping_empty_rows=overlapping_empty_rows,
    )


def retag_table_header_rows(tl: RebuiltTable, target_header_rows: int) -> RebuiltTable:
    """Apply *target_header_rows* to *tl*'s exact HTML & grid without altering any cell text."""
    n_rows = len(tl.grid)
    if (
        target_header_rows == tl.header_rows
        or target_header_rows <= 0
        or target_header_rows >= n_rows
    ):
        return tl
    trs = _TR_RE.findall(tl.html)
    if len(trs) != n_rows:
        return tl
    # Never split a rowspan across the new <thead>/<tbody> boundary.
    if any("rowspan=" in tr for tr in trs[:target_header_rows]):
        return tl
    head_trs = [
        tr.replace("<td", "<th").replace("</td>", "</th>") for tr in trs[:target_header_rows]
    ]
    body_trs = [
        tr.replace("<th", "<td").replace("</th>", "</td>") for tr in trs[target_header_rows:]
    ]
    new_html = (
        "<table><thead>"
        + "".join(head_trs)
        + "</thead><tbody>"
        + "".join(body_trs)
        + "</tbody></table>"
    )
    return RebuiltTable(new_html, tl.grid, target_header_rows)


def _unmarked(cell: str) -> str:
    return _SIGNIFICANCE_MARKS.sub("", cell).strip()


def _trim_empty_rows(detected: RebuiltTable) -> RebuiltTable | None:
    """Remove only empty body rows, retaining the detector's exact cells and header."""
    grid = [row for row in detected.grid if any(row)]
    if len(grid) == len(detected.grid) or not all(
        any(row) for row in detected.grid[: detected.header_rows]
    ):
        return None
    head, sep, body = detected.html.partition("<tbody>")
    # A body rowspan would change its meaning if any covered rows disappeared.
    if not sep or "rowspan=" in body:
        return None
    trs = _TR_RE.findall(body)
    rows = detected.grid[detected.header_rows :]
    if len(trs) != len(rows):
        return None
    kept = "".join(tr for tr, row in zip(trs, rows, strict=True) if any(row))
    return RebuiltTable(head + sep + kept + "</tbody></table>", grid, detected.header_rows)


def _retain_spanning_header(tl: RebuiltTable, detected: RebuiltTable) -> RebuiltTable:
    """Keep the model's header spans when both headers contain exactly the same words."""
    head, sep, _ = detected.html.partition("</thead>")
    if not sep or "span=" not in head:
        return tl
    tl_head, _, body = tl.html.partition("</thead>")

    def words(markup: str) -> Counter[str]:
        return Counter(html_lib.unescape(_TAG_STRIP_RE.sub(" ", markup)).split())

    if not body or words(head) != words(tl_head):
        return tl
    grid = detected.grid[: detected.header_rows] + tl.grid[tl.header_rows :]
    return RebuiltTable(head + sep + body, grid, detected.header_rows)


def _measurement_counts(table: RebuiltTable) -> tuple[int, int]:
    """Count complete values and signs that a measurement was split across cells."""
    values = fragments = 0
    for row in table.grid[table.header_rows :]:
        for cell in row:
            if not cell:
                continue
            if cell.count("(") != cell.count(")") or (cell.startswith("(") and "%" in cell):
                fragments += 1
            elif not cell.startswith(("(", "[")) and _is_numeric_cell(cell):
                values += 1
    return values, fragments


def _repair_overlapping_rows(tl: RebuiltTable, detected: RebuiltTable) -> RebuiltTable:
    trimmed = _trim_empty_rows(detected)
    if trimmed is not None and len(trimmed.grid) == len(tl.grid):
        return trimmed
    # Some duplicate boxes split a single line of text in two, e.g. counts
    # above percentages. Use the PDF grid only when it preserves measurements
    # and any spanning header. Otherwise remove just the proven empty boxes.
    candidate = _retain_spanning_header(tl, detected)
    values, fragments = _measurement_counts(detected)
    new_values, new_fragments = _measurement_counts(candidate)
    if (
        new_values < values
        or new_fragments > fragments
        or (candidate is tl and "span=" in detected.html.partition("</thead>")[0])
    ):
        return trimmed or detected
    return candidate


def arbitrate_table_structure(
    tl: RebuiltTable,
    tatr: TatrPrediction,
    *,
    words_rel: Sequence[tuple[str, float, float, float, float]],
    n_h_rules: int = 0,
    tl_has_spans: bool = False,
    h_rules_rel: Sequence[RulingLine] = (),
    v_rules_rel: Sequence[RulingLine] = (),
) -> tuple[RebuiltTable, str, bool]:
    """Choose between Phase 1 text-layer table *tl* and TATR prediction *tatr*.

    Returns ``(chosen_table, gate_reason, used_tsr)``.
    """
    from bibr.ocr.table_tsr_rules import confirms_grid

    tl_n_rows = len(tl.grid)
    tl_n_cols = len(tl.grid[0]) if tl.grid else 0

    if tatr.failed or tatr.rebuilt is None or tatr.n_rows < 2 or tatr.n_cols < 1:
        return tl, "reject:failed", False

    # 1. DETR 125-query saturation guard (very tall tables can saturate object queries).
    if tatr.n_queries > 0 and tatr.n_raw_preds >= int(0.92 * tatr.n_queries):
        return tl, "reject:query_saturated", False

    # 2. Glyph coverage drop guard: never drop significant real PDF text vs text-layer.
    tl_cov = compute_char_coverage(words_rel, tl.grid)
    if tatr.char_coverage < 0.90 and (tl_cov - tatr.char_coverage) >= 0.05:
        return tl, "reject:char_coverage_drop", False

    if (
        (tatr.n_rows, tatr.n_cols) != (tl_n_rows, tl_n_cols)
        and not tl_has_spans
        and confirms_grid(tl.grid, words_rel, h_rules_rel, v_rules_rel)
    ):
        return tl, "reject:ruled_grid", False

    # 3. Wrapped-prose over-splitting guard on narrow unruled qualitative tables.
    if (
        tl_n_cols <= 3
        and tl_n_rows >= 3
        and tatr.n_rows > 1.6 * tl_n_rows
        and n_h_rules <= tl_n_rows + 2
    ):
        return tl, "reject:wrapped_prose_oversplit", False

    # 4. Agreement fast-path: exact shape match -> keep text-layer cells if TATR adds no spans,
    # adopting TATR's header_rows count; adopt TATR when it recovers missing colspans/rowspans.
    if (tatr.n_rows, tatr.n_cols) == (tl_n_rows, tl_n_cols):
        if tatr.has_spans and not tl_has_spans:
            return tatr.rebuilt, "accept:fast_path_spans", True
        adopted = retag_table_header_rows(tl, tatr.header_rows)
        return adopted, "accept:fast_path_agree", True

    # 5. On row-only disagreements, require positive evidence from the PDF.
    # Empty boxes alone are ambiguous. A quantitative table with more model
    # rows than printed lines *and* empty overlapping boxes is oversegmented.
    if (
        words_rel
        and tl_n_cols == tatr.n_cols
        and tl_cov + 0.01 >= tatr.char_coverage
        and all(any(row) for row in tl.grid)
        and tatr.overlapping_empty_rows
        and n_h_rules < tatr.n_rows
        and tatr.n_rows > tl_n_rows
        and tatr.n_rows > len(_word_lines(words_rel)) >= tl_n_rows
        and sum(_is_numeric_data_row([_unmarked(c) for c in r]) for r in tl.grid) * 2 >= tl_n_rows
    ):
        chosen = _repair_overlapping_rows(tl, tatr.rebuilt)
        if chosen is tl:
            return tl, "reject:duplicate_rows", False
        return chosen, "accept:overlapping_rows", True

    return tatr.rebuilt, "accept:tsr", True


class TatrTableRecognizer:
    """Pure ONNX Runtime inference wrapper for TATR v1.1 FP32 table structure recognition."""

    def __init__(
        self,
        *,
        model_id: str = TATR_DEFAULT_MODEL_ID,
        revision: str | None = TATR_DEFAULT_REVISION,
        device: str | None = None,
    ) -> None:
        self._model_id = model_id
        self._revision = revision
        self._session: Any = None
        self._input_name = "pixel_values"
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
        model_path = resolve_tatr_model_file(self._model_id, self._revision)
        if model_path is None:
            return

        from bibr.utils.onnx_providers import create_session

        # Disable the CPU memory arena: TATR runs a single variable-shape pass per
        # table, so disabling the arena avoids ~200 MB retained RSS and CPU arena
        # lock contention under data-parallel table inference (~1.20x faster even
        # on single tables).
        session, sel_dev = create_session(
            model_path,
            device=device,
            model_name="table_tsr",
            disable_cpu_arena=True,
            allow_coreml=False,
            allow_openvino=False,
            allow_mlx=False,
        )
        inputs = session.get_inputs()
        self._session = session
        self._input_name = inputs[0].name if inputs else "pixel_values"
        self._device = sel_dev
        self._loaded = True
        logger.info(
            "TatrTableRecognizer ready (%s@%s, device=%s)",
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
        logger.info("TatrTableRecognizer unloaded (device=%s)", self._device)

    @staticmethod
    def preprocess(crop: Image.Image) -> np.ndarray:
        """Resize longest side to 800 px and apply ImageNet normalization (NCHW float32)."""
        from PIL import Image as PilImage

        w, h = crop.size
        scale = _MAX_SIDE / max(1, w, h)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        im = crop if crop.mode == "RGB" else crop.convert("RGB")
        if nw != w or nh != h:
            resample = getattr(PilImage, "Resampling", PilImage).BILINEAR
            im = im.resize((nw, nh), resample)
        u8 = np.asarray(im)
        out = np.empty((1, 3, nh, nw), dtype=np.float32)
        out[0, 0] = _TATR_NORM_LUT[u8[:, :, 0], 0]
        out[0, 1] = _TATR_NORM_LUT[u8[:, :, 1], 1]
        out[0, 2] = _TATR_NORM_LUT[u8[:, :, 2], 2]
        return out

    def _recognize_one(
        self,
        crop: Image.Image,
        words_rel: Sequence[tuple[str, float, float, float, float]],
        *,
        defer_shrink: bool = False,
        words_html: Sequence[str | None] | None = None,
        h_rules_rel: Sequence[RulingLine] = (),
        v_rules_rel: Sequence[RulingLine] = (),
    ) -> TatrPrediction:
        from contextlib import nullcontext

        from bibr.utils.onnx_providers import defer_arena_shrink

        inp = self.preprocess(crop)
        ctx = defer_arena_shrink(self._session) if defer_shrink else nullcontext()
        with ctx:
            logits, boxes = self._session.run(None, {self._input_name: inp})
        return decode_tatr_predictions(
            logits,
            boxes,
            words_rel,
            words_html=words_html,
            h_rules_rel=h_rules_rel,
            v_rules_rel=v_rules_rel,
        )

    def recognize(
        self,
        crop: Image.Image,
        words_rel: Sequence[tuple[str, float, float, float, float]],
        *,
        words_html: Sequence[str | None] | None = None,
        h_rules_rel: Sequence[RulingLine] = (),
        v_rules_rel: Sequence[RulingLine] = (),
    ) -> TatrPrediction:
        """Predict table grid structure on *crop* and snap *words_rel* into cells."""
        if not self._loaded or self._session is None:
            raise RuntimeError("TatrTableRecognizer is not loaded")
        return self._recognize_one(
            crop,
            words_rel,
            words_html=words_html,
            h_rules_rel=h_rules_rel,
            v_rules_rel=v_rules_rel,
        )

    def recognize_batch(
        self,
        items: Sequence[tuple[Any, ...]],
    ) -> list[TatrPrediction]:
        """Predict table structures for multiple ``(crop, words_rel[, words_html, h_rules_rel, v_rules_rel])`` tuples.

        On CPU, dispatches independent table passes across the shared bounded
        data-parallel inference pool in bounded waves (~1.75x faster on
        multi-table papers, bit-identical to sequential :meth:`recognize`).
        """
        if not self._loaded or self._session is None:
            raise RuntimeError("TatrTableRecognizer is not loaded")
        n = len(items)
        if n == 0:
            return []

        def predict(item: tuple[Any, ...], *, defer_shrink: bool = False) -> TatrPrediction:
            return self._recognize_one(
                item[0],
                item[1],
                defer_shrink=defer_shrink,
                words_html=item[2] if len(item) >= 3 else None,
                h_rules_rel=item[3] if len(item) >= 4 else (),
                v_rules_rel=item[4] if len(item) >= 5 else (),
            )

        if n == 1:
            return [predict(items[0])]

        for item in items:
            crop = item[0]
            if hasattr(crop, "load"):
                crop.load()

        if self._device != "cuda":
            from bibr.utils.onnx_providers import (
                cpu_data_parallel_workers,
                run_cpu_dp_bounded,
            )

            workers = min(n, cpu_data_parallel_workers(cap=4))
            if workers > 1:
                return run_cpu_dp_bounded(items, predict, workers=workers)

        return [predict(item, defer_shrink=i < n - 1) for i, item in enumerate(items)]
