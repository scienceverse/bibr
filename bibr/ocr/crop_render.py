"""Lazy PDFium clip-rect crop rendering and adaptive DPI sizing for OCR regions.

When ``OCR_LAZY_CROP_RENDER`` is enabled on a native-text-enabled OCR run
(without figure image exports), ``LayoutStage`` renders every page at the low
``LAYOUT_TEXT_LAYER_DPI`` (default 100 DPI — 4x fewer pixels than 200 DPI)
because PP-DocLayoutV4 resizes pages to 800x800 anyway.

Pages that need no OCR regions (the majority of born-digital pages) never pay
for 200-DPI rasterization. For pages that DO have OCR regions (tables,
equations, broken-font blocks, or scanned pages), this module renders:

- **Sparse born-digital pages** (< ``_FULL_PAGE_CROP_COUNT`` crops and
  < ``_FULL_PAGE_AREA_FRACTION`` of page area): only each requested region's
  clip rectangle directly via ``pypdfium2`` ``page.render(scale=..., crop=...)``,
  avoiding allocating a full high-DPI page bitmap.
- **Dense / scanned pages**: renders the page once at the page's maximum
  requested DPI and slices each crop from it, avoiding redundant PDFium
  content-stream walks.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from bibr.ocr.image_utils import MIN_REDUCED_RENDER_DPI, fitting_render_dpi
from bibr.ocr.utils import pdfium_lock

if TYPE_CHECKING:
    from PIL import Image

    from bibr.pipeline.context import PipelineContext

logger = logging.getLogger(__name__)

# Crossover from per-region clip-rect rendering to single full-page rendering.
# On a scanned page with 10-15 text regions, walking the PDF content stream
# once for the whole page is faster than walking it per region.
_FULL_PAGE_CROP_COUNT = 6
_FULL_PAGE_AREA_FRACTION = 0.45

# Default small margin (in PDF points, ~3 px at 100 DPI / ~6 px at 200 DPI)
# added around clip-rect crops so tight detector boxes don't clip edge
# decimals, minus signs, or superscripts.
_DEFAULT_PAD_PT = 1.5

# OCR backends that benefit from low-DPI layout rendering + lazy high-DPI
# clip-rect cropping. Legacy GLM local backends (glm-llama, glm-mlx) stay on
# full-page rendering so their cache keys and expectations remain unchanged.
LAZY_CROP_BACKENDS = frozenset(
    {
        "paddle",
        "paddle-vllm",
        "paddle-sglang",
        "paddle-http",
        "paddle-rapid-mlx",
        "paddle-mlx-vlm",
        "glm-http",
        "serve-http",
        "gemini",
        "openai",
        "anthropic",
    }
)


@dataclass(frozen=True)
class CropRequest:
    """One region crop to render from a PDF page."""

    page_idx: int
    region_idx: int
    bbox_2d: tuple[float, float, float, float]
    dpi: int
    polygon: tuple[tuple[float, float], ...] | None = None
    pad_pt: float = _DEFAULT_PAD_PT


def should_use_lazy_crop_render(ctx: PipelineContext) -> bool:
    """Whether ``LayoutStage`` should render at low DPI and let ``OcrStage`` crop lazily.

    Enabled only when:
    - ``OCR_LAZY_CROP_RENDER`` is on;
    - ``OCR_NATIVE_TEXT_ENABLED`` is on (so clean prose pages actually skip OCR);
    - ``LAYOUT_TEXT_LAYER_DPI`` is strictly lower than ``LAYOUT_DPI``;
    - figure image exports are off (figures crop from ``page_images`` at full DPI);
    - consensus OCR is off (consensus re-reads crops from ``page_images``);
    - the backend is NOT ``text-layer`` (which already uses ``text_layer_dpi``) and
      is a continuous-batching or HTTP OCR backend (or automatic ``paddle``) rather
      than a legacy single-slot local backend pinned to full-page rendering.
    """
    settings = ctx.settings
    ocr = getattr(settings, "ocr", None)
    if ocr is None or getattr(ocr, "lazy_crop_render", False) is not True:
        return False
    if getattr(ocr, "native_text_enabled", True) is not True:
        return False
    base_dpi = int(settings.layout.dpi)
    tl_dpi = getattr(settings.layout, "text_layer_dpi", None)
    if not isinstance(tl_dpi, int) or isinstance(tl_dpi, bool) or tl_dpi <= 0 or tl_dpi >= base_dpi:
        return False

    from bibr.ocr.text_layer import is_text_layer_mode

    if is_text_layer_mode(ctx):
        return False

    cfg = ctx.config
    emit_figures = (
        cfg.include_figures if cfg.include_figures is not None else bool(settings.FIGURE_IMAGES)
    )
    if emit_figures:
        return False
    consensus = getattr(ocr, "consensus_backend", None)
    if isinstance(consensus, str) and consensus:
        return False
    scratch = getattr(ctx, "scratch", None)
    if isinstance(scratch, dict) and scratch.get("scan_recognizers"):
        return False

    requested = (cfg.ocr_backend or ocr.backend or "").lower()
    if cfg.ocr_url:
        return True
    return requested in LAZY_CROP_BACKENDS


def estimate_region_target_dpi(
    region: dict[str, Any],
    *,
    base_dpi: int,
    font_scaled: bool = False,
    page_height_pt: float | None = None,
    target_glyph_px: float = 15.0,
    min_table_dpi: int = 120,
) -> int:
    """Choose the render DPI for one OCR region.

    When ``font_scaled`` is True and *region* is a table carrying native
    font/word geometry, scales DPI so the median glyph height lands near
    ``target_glyph_px`` (clamped to ``[min_table_dpi, base_dpi]``). This
    halves vision-encoder FLOPs on ordinary 8–10 pt tables while keeping
    dense 6 pt tables sharp.
    """
    if not font_scaled or region.get("task_type") != "table":
        return base_dpi

    med_pt: float | None = None
    table_font_pt = region.get("_table_font_pt")
    font_size = region.get("font_size")
    if isinstance(table_font_pt, int | float) and 2.0 <= float(table_font_pt) <= 36.0:
        med_pt = float(table_font_pt)
    elif isinstance(font_size, int | float) and 2.0 <= float(font_size) <= 36.0:
        med_pt = float(font_size)
    elif page_height_pt and page_height_pt > 0:
        meta = region.get("_text_layer_table_tsr_meta")
        words = meta.get("words_turned") if isinstance(meta, dict) else None
        if words:
            heights = sorted(
                (abs(float(w[4]) - float(w[2])) / 1000.0) * page_height_pt
                for w in words
                if len(w) >= 5 and abs(float(w[4]) - float(w[2])) > 0.5
            )
            if heights:
                med_pt = heights[len(heights) // 2]

    if med_pt is None or med_pt <= 1.0:
        return base_dpi
    scaled = int(round(target_glyph_px * 72.0 / med_pt))
    return max(min(min_table_dpi, base_dpi), min(base_dpi, scaled))


def _clamp_dpi(
    width_pt: float,
    height_pt: float,
    dpi: int,
    max_render_pixels: int,
    max_render_dimension: int,
    min_dpi: int = MIN_REDUCED_RENDER_DPI,
) -> int:
    scale = dpi / 72.0
    w = math.ceil(width_pt * scale)
    h = math.ceil(height_pt * scale)
    if w <= max_render_dimension and h <= max_render_dimension and w * h <= max_render_pixels:
        return dpi
    reduced = fitting_render_dpi(width_pt, height_pt, dpi, max_render_pixels, max_render_dimension)
    return max(min_dpi, reduced) if reduced >= min_dpi else dpi


def _clip_crop_image(
    page: Any,
    req: CropRequest,
    *,
    max_render_pixels: int,
    max_render_dimension: int,
    min_dpi: int,
    map_bitmap: Callable | None = None,
) -> Any:
    """Render a single region directly via PDFium ``page.render(crop=...)``."""
    disp_w, disp_h = page.get_size()
    if disp_w <= 0 or disp_h <= 0:
        raise ValueError(f"Invalid PDF page size: {disp_w}x{disp_h}")

    x1_n, y1_n, x2_n, y2_n = req.bbox_2d
    x0 = max(0.0, (x1_n / 1000.0) * disp_w - req.pad_pt)
    y0 = max(0.0, (y1_n / 1000.0) * disp_h - req.pad_pt)
    x1 = min(disp_w, (x2_n / 1000.0) * disp_w + req.pad_pt)
    y1 = min(disp_h, (y2_n / 1000.0) * disp_h + req.pad_pt)

    crop_w_pt = x1 - x0
    crop_h_pt = y1 - y0
    if crop_w_pt < 2.0 or crop_h_pt < 2.0:
        x0, y0, x1, y1 = 0.0, 0.0, disp_w, disp_h
        crop_w_pt, crop_h_pt = disp_w, disp_h

    eff_dpi = _clamp_dpi(
        crop_w_pt, crop_h_pt, req.dpi, max_render_pixels, max_render_dimension, min_dpi
    )
    scale = eff_dpi / 72.0

    left_cut = x0
    right_cut = max(0.0, disp_w - x1)
    top_cut = y0
    bottom_cut = max(0.0, disp_h - y1)

    # Guard against rounding making crop >= src_dim on tiny slivers.
    src_w = math.ceil(disp_w * scale)
    src_h = math.ceil(disp_h * scale)
    if (
        src_w - math.ceil(left_cut * scale) - math.ceil(right_cut * scale) < 2
        or src_h - math.ceil(bottom_cut * scale) - math.ceil(top_cut * scale) < 2
    ):
        left_cut = bottom_cut = right_cut = top_cut = 0.0

    bitmap = page.render(
        scale=scale,
        crop=(left_cut, bottom_cut, right_cut, top_cut),
        rev_byteorder=True,
    )
    try:
        if map_bitmap is not None and not req.polygon:
            return map_bitmap(bitmap)
        img = bitmap.to_pil()
        if req.polygon and len(req.polygon) >= 3:
            img = _apply_polygon_mask_on_crop(img, req.polygon, disp_w, disp_h, x0, y0, x1, y1)
        return img if map_bitmap is None else _pack_pil_via_fallback(img)
    finally:
        try:
            bitmap.close()
        except Exception:  # noqa: S110
            pass


def _pack_pil_via_fallback(img: Image.Image) -> Any:
    """Wrap a PIL image into ``_PagePixels`` when polygon masking ran inside a pool worker."""
    from bibr.ocr.pdfium_pool import _pack_pil_image

    return _pack_pil_image(img)


def _apply_polygon_mask_on_crop(
    crop_img: Image.Image,
    polygon: Sequence[tuple[float, float]],
    disp_w: float,
    disp_h: float,
    x0_pt: float,
    y0_pt: float,
    x1_pt: float,
    y1_pt: float,
    fill_color: int = 255,
) -> Image.Image:
    import numpy as np
    from PIL import Image, ImageDraw

    crop_w, crop_h = crop_img.size
    box_w_pt = max(1e-6, x1_pt - x0_pt)
    box_h_pt = max(1e-6, y1_pt - y0_pt)
    max_x = max(0, crop_w - 1)
    max_y = max(0, crop_h - 1)

    pts = [
        (
            max(0, min(int(((px / 1000.0 * disp_w) - x0_pt) / box_w_pt * crop_w), max_x)),
            max(0, min(int(((py / 1000.0 * disp_h) - y0_pt) / box_h_pt * crop_h), max_y)),
        )
        for px, py in polygon
    ]
    mask_img = Image.new("L", (crop_w, crop_h), 0)
    ImageDraw.Draw(mask_img).polygon(pts, fill=1, outline=1)
    mask = np.asarray(mask_img, dtype=bool)
    arr = np.asarray(crop_img)
    if arr.ndim == 3:
        out = np.where(mask[..., None], arr, np.uint8(fill_color))
    else:
        out = np.where(mask, arr, np.uint8(fill_color))
    return Image.fromarray(out.astype(np.uint8, copy=False))


def render_page_crops_from_pdf(
    pdf_bytes: bytes,
    requests: Sequence[CropRequest],
    *,
    max_render_pixels: int = 25_000_000,
    max_render_dimension: int = 10_000,
    min_dpi: int = MIN_REDUCED_RENDER_DPI,
    _map_bitmap: Callable | None = None,
) -> dict[tuple[int, int], Any]:
    """Render high-DPI region crops for a single PDF under one ``pdfium_lock`` open.

    Groups *requests* by page. Sparse born-digital pages render only each
    requested clip rectangle via PDFium ``crop=``; dense/scanned pages render
    the full page once and slice each crop from it.
    """
    if not requests:
        return {}

    import pypdfium2

    from bibr.ocr.image_processing import crop_image_region

    by_page: dict[int, list[CropRequest]] = {}
    for req in requests:
        by_page.setdefault(req.page_idx, []).append(req)

    results: dict[tuple[int, int], Any] = {}
    with pdfium_lock:
        doc = pypdfium2.PdfDocument(pdf_bytes)
        try:
            doc_len = len(doc)
            for page_idx, page_reqs in by_page.items():
                if page_idx < 0 or page_idx >= doc_len:
                    continue
                page = doc[page_idx]
                try:
                    total_area_frac = sum(
                        max(0.0, r.bbox_2d[2] - r.bbox_2d[0])
                        * max(0.0, r.bbox_2d[3] - r.bbox_2d[1])
                        / 1_000_000.0
                        for r in page_reqs
                    )
                    use_full_page = (
                        len(page_reqs) >= _FULL_PAGE_CROP_COUNT
                        or total_area_frac >= _FULL_PAGE_AREA_FRACTION
                    )
                    if use_full_page:
                        disp_w, disp_h = page.get_size()
                        target_dpi = max(r.dpi for r in page_reqs)
                        eff_dpi = _clamp_dpi(
                            disp_w,
                            disp_h,
                            target_dpi,
                            max_render_pixels,
                            max_render_dimension,
                            min_dpi,
                        )
                        bitmap = page.render(scale=eff_dpi / 72.0, rev_byteorder=True)
                        try:
                            full_img = bitmap.to_pil()
                        finally:
                            try:
                                bitmap.close()
                            except Exception:  # noqa: S110
                                pass
                        for req in page_reqs:
                            poly = [list(pt) for pt in req.polygon] if req.polygon else None
                            cropped = crop_image_region(full_img, list(req.bbox_2d), polygon=poly)
                            results[(req.page_idx, req.region_idx)] = (
                                _pack_pil_via_fallback(cropped)
                                if _map_bitmap is not None
                                else cropped
                            )
                    else:
                        for req in page_reqs:
                            results[(req.page_idx, req.region_idx)] = _clip_crop_image(
                                page,
                                req,
                                max_render_pixels=max_render_pixels,
                                max_render_dimension=max_render_dimension,
                                min_dpi=min_dpi,
                                map_bitmap=_map_bitmap,
                            )
                finally:
                    page.close()
        finally:
            doc.close()
    return results
