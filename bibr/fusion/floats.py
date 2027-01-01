"""Figure grounding/cropping and image-only table recovery from a companion PDF.

Given a parsed JATS :class:`~bibr.paper_contents.PaperContents` and a detached
:class:`~bibr.fusion.pdf_index.PdfFusionIndex`:

* **Figures:** Grounds every :class:`~bibr.paper_contents.PaperFigure` via its
  caption (or printed label), locates the visual graphic cluster (images,
  vector plots, or bounded form XObjects) adjacent to the caption in 0..1000
  layout space, and—when ``include_figures=True``—renders only the pages with
  matched figures under :data:`bibr.ocr.utils.pdfium_lock` to populate
  ``figure.image_b64`` and ``figure.parts[0]``.
* **Tables:** Grounds every :class:`~bibr.paper_contents.PaperTable` onto its
  PDF page and bbox. Whenever a JATS ``<table-wrap>`` had no XML cell grid
  (e.g. ``<table-wrap><graphic .../></table-wrap>``), attempts zero-VLM table
  reconstruction from the companion PDF's embedded text layer via
  :func:`bibr.ocr.text_layer_tables.build_table_grid`.
"""

from __future__ import annotations

import base64
import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pandas as pd

from bibr.fusion.align import AlignmentMatch, PdfTokenIndex
from bibr.fusion.pdf_index import (
    NormBBox,
    PdfFusionIndex,
    PdfFusionLine,
    PdfFusionPage,
    PdfGraphicBox,
)
from bibr.ocr.image_utils import fitting_render_dpi, pil_to_bytes
from bibr.ocr.table_headers import flatten_header_levels, has_number_column
from bibr.ocr.text_layer_tables import build_table_structure, ruling_lines_in_box
from bibr.ocr.utils import pdfium_lock
from bibr.paper_contents import PaperFigurePart, PaperTablePart
from bibr.processing_warnings import ProcessingWarning, WarningCode
from bibr.utils.frame_html import frame_html

if TYPE_CHECKING:
    from bibr.paper_contents import PaperContents, PaperFigure, PaperTable

logger = logging.getLogger(__name__)

# Padding (in 0..1000 layout units) for clustering nearby graphic objects into
# one figure region (e.g. multi-panel matplotlib plots, legends, axis boxes).
_GRAPHIC_CLUSTER_PAD = 22.0
# Extra breathing room around a matched graphic cluster to avoid clipping plot
# axis labels / tick marks drawn as text just outside the vector frame.
_FIGURE_CROP_MARGIN = 14.0
# Minimum cluster size to qualify as a figure graphic (filters stray icons/rules).
_MIN_FIGURE_WIDTH = 45.0
_MIN_FIGURE_HEIGHT = 35.0
# Maximum vertical distance between a caption and its figure graphic.
_MAX_CAPTION_GRAPHIC_GAP = 420.0
# Default render DPI & safety budget for figure cropping.
_DEFAULT_FIGURE_DPI = 150
_DEFAULT_MAX_PIXELS = 25_000_000
_DEFAULT_MAX_DIMENSION = 10_000

_NEXT_FLOAT_CAPTION_RE = re.compile(
    r"^(?:table|tab\.?|figure|fig\.?|scheme|box|plate)\s+(?:[sae]?\d+|[ivxlcdm]+)(?:\b|[.:])",
    re.IGNORECASE,
)
_TABLE_NOTE_START_RE = re.compile(
    r"^(?:note[s]?[:.]|abbreviations?[:.]|source[:.]|\*|†|‡|§|a\s|b\s)",
    re.IGNORECASE,
)


@dataclass
class FloatFusionReport:
    """Counters and warnings produced while fusing JATS floats with a companion PDF."""

    figures_grounded: int = 0
    figures_cropped: int = 0
    tables_grounded: int = 0
    tables_recovered: int = 0
    warnings: list[ProcessingWarning] = field(default_factory=list)


def _boxes_near(a: NormBBox, b: NormBBox, pad: float) -> bool:
    return a[0] - pad <= b[2] and a[2] + pad >= b[0] and a[1] - pad <= b[3] and a[3] + pad >= b[1]


def _union_box(boxes: list[NormBBox]) -> NormBBox:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _horiz_overlap(a: NormBBox, b: NormBBox) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0]))


def _vert_overlap(a: NormBBox, b: NormBBox) -> float:
    return max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _cluster_graphics(graphics: list[PdfGraphicBox]) -> list[NormBBox]:
    """Merge nearby/overlapping graphic objects on one page into connected clusters."""
    if not graphics:
        return []
    boxes: list[NormBBox] = [g.bbox for g in graphics]
    n = len(boxes)
    visited = [False] * n
    clusters: list[NormBBox] = []

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        stack = [i]
        members: list[NormBBox] = []
        while stack:
            box = boxes[stack.pop()]
            members.append(box)
            for j in range(n):
                if not visited[j] and _boxes_near(box, boxes[j], _GRAPHIC_CLUSTER_PAD):
                    visited[j] = True
                    stack.append(j)
        merged = _union_box(members)
        if (merged[2] - merged[0]) >= _MIN_FIGURE_WIDTH and (
            merged[3] - merged[1]
        ) >= _MIN_FIGURE_HEIGHT:
            clusters.append(merged)

    # Second pass: merge clusters whose bounding envelopes now overlap.
    changed = True
    while changed and len(clusters) > 1:
        changed = False
        next_clusters: list[NormBBox] = []
        used = [False] * len(clusters)
        for i in range(len(clusters)):
            if used[i]:
                continue
            envelope = clusters[i]
            used[i] = True
            for j in range(i + 1, len(clusters)):
                if not used[j] and _boxes_near(envelope, clusters[j], _GRAPHIC_CLUSTER_PAD):
                    envelope = _union_box([envelope, clusters[j]])
                    used[j] = True
                    changed = True
            next_clusters.append(envelope)
        clusters = next_clusters
    return clusters


def _find_label_line(
    pdf_index: PdfFusionIndex,
    label: str,
    *,
    kind: str,
) -> AlignmentMatch | None:
    """Fallback caption locator: match a leading ``Figure N`` / ``Table N`` line."""
    clean = label.strip()
    if not clean:
        return None
    prefixes = r"(?:figure|fig\.?|abb\.?)" if kind == "figure" else r"(?:table|tab\.?)"
    pat = re.compile(rf"^{prefixes}\s+{re.escape(clean)}(?:\b|[.:])", re.IGNORECASE)
    for page in pdf_index.pages:
        for line in page.lines:
            if pat.match(line.text.strip()):
                return AlignmentMatch(
                    page=page.page,
                    bbox=[round(v, 1) for v in line.bbox],
                    token_start=0,
                    token_end=0,
                    coverage=1.0,
                    pdf_text=line.text,
                    font_size=line.font_size,
                )
    return None


def _find_caption_match(
    caption: str | None,
    label: str | None,
    *,
    kind: str,
    token_index: PdfTokenIndex,
    pdf_index: PdfFusionIndex,
) -> AlignmentMatch | None:
    """Locate a figure or table caption on the companion PDF."""
    if caption and caption.strip():
        match = token_index.align_text(
            caption,
            prefer_monotonic=False,
            min_coverage=0.50,
        )
        if match is not None:
            return match
        # Long captions sometimes diverge in trailing panel text — retry with
        # the opening clause (~18 words).
        words = caption.split()
        if len(words) > 18:
            head_match = token_index.align_text(
                " ".join(words[:18]),
                prefer_monotonic=False,
                min_coverage=0.55,
            )
            if head_match is not None:
                return head_match
    if label:
        return _find_label_line(pdf_index, label, kind=kind)
    return None


def _prose_lines_between(
    lines: list[PdfFusionLine],
    y_top: float,
    y_bot: float,
    x0: float,
    x1: float,
) -> int:
    """Count body-prose lines sitting strictly between *y_top* and *y_bot*."""
    count = 0
    band: NormBBox = (x0, y_top, x1, y_bot)
    for line in lines:
        cy = (line.bbox[1] + line.bbox[3]) / 2.0
        # Short 1-5 word strings inside plots are tick/axis labels, not prose.
        if (
            y_top + 4.0 < cy < y_bot - 4.0
            and len(line.text.split()) >= 6
            and _horiz_overlap(line.bbox, band)
            > 0.35 * min(line.bbox[2] - line.bbox[0], max(1.0, x1 - x0))
        ):
            count += 1
    return count


def _locate_figure_bbox(
    page: PdfFusionPage,
    caption_bbox: NormBBox,
) -> NormBBox | None:
    """Choose the best visual graphic bbox adjacent to *caption_bbox* on *page*."""
    clusters = _cluster_graphics(page.graphics)
    cap_x0, cap_y0, cap_x1, cap_y1 = caption_bbox
    cap_w = max(1.0, cap_x1 - cap_x0)
    cap_h = max(1.0, cap_y1 - cap_y0)

    best_box: NormBBox | None = None
    best_score = float("inf")

    for cl in clusters:
        # Exclude graphic frames that mainly overlap the caption itself.
        v_ov = _vert_overlap(cl, caption_bbox)
        if v_ov > 0.55 * min(cap_h, cl[3] - cl[1]):
            continue
        cl_w = max(1.0, cl[2] - cl[0])
        h_ov = _horiz_overlap(cl, caption_bbox)
        min_w = min(cap_w, cl_w)

        above = cl[3] <= cap_y0 + 25.0
        below = cl[1] >= cap_y1 - 25.0
        side = not above and not below and v_ov > 0.1 * cap_h

        if above:
            v_gap = max(0.0, cap_y0 - cl[3])
            if v_gap > _MAX_CAPTION_GRAPHIC_GAP or h_ov < 0.15 * min_w:
                continue
            prose = _prose_lines_between(
                page.lines, cl[3], cap_y0, min(cl[0], cap_x0), max(cl[2], cap_x1)
            )
            if prose >= 3:
                continue
            # Slight preference for graphic directly above caption (standard layout).
            score = v_gap + prose * 40.0
        elif below:
            v_gap = max(0.0, cl[1] - cap_y1)
            if v_gap > _MAX_CAPTION_GRAPHIC_GAP or h_ov < 0.15 * min_w:
                continue
            prose = _prose_lines_between(
                page.lines, cap_y1, cl[1], min(cl[0], cap_x0), max(cl[2], cap_x1)
            )
            if prose >= 3:
                continue
            score = v_gap + 25.0 + prose * 40.0
        elif side:
            h_gap = max(0.0, cl[0] - cap_x1, cap_x0 - cl[2])
            if h_gap > 140.0:
                continue
            score = h_gap + 60.0
        else:
            continue

        if score < best_score:
            best_score = score
            best_box = cl

    if best_box is not None:
        # Pad slightly for axis labels, clipped so we never eat into the caption.
        pad = _FIGURE_CROP_MARGIN
        x0 = max(0.0, best_box[0] - pad)
        x1 = min(1000.0, best_box[2] + pad)
        y0 = max(0.0, best_box[1] - pad)
        y1 = min(1000.0, best_box[3] + pad)
        if best_box[3] <= cap_y0 + 10.0:
            y1 = min(y1, max(best_box[3], cap_y0 - 2.0))
        elif best_box[1] >= cap_y1 - 10.0:
            y0 = max(y0, min(best_box[1], cap_y1 + 2.0))
        return (round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1))

    # Fallback when graphics sit inside a page-wide Form XObject: check for a
    # substantial non-prose band directly above the caption.
    above_prose_bottom = 45.0
    for line in page.lines:
        if (
            line.bbox[3] < cap_y0 - 10.0
            and len(line.text.split()) >= 6
            and _horiz_overlap(line.bbox, caption_bbox)
            > 0.25 * min(cap_w, max(1.0, line.bbox[2] - line.bbox[0]))
        ):
            above_prose_bottom = max(above_prose_bottom, line.bbox[3] + 4.0)
    band_h = cap_y0 - above_prose_bottom
    if band_h >= 120.0:
        return (
            round(max(30.0, cap_x0 - 10.0), 1),
            round(above_prose_bottom, 1),
            round(min(970.0, cap_x1 + 10.0), 1),
            round(max(above_prose_bottom + 1.0, cap_y0 - 4.0), 1),
        )
    return None


def _render_figure_crops(
    pdf_bytes: bytes,
    targets: list[tuple[PaperFigure, int, NormBBox]],
    *,
    dpi: int = _DEFAULT_FIGURE_DPI,
    max_pixels: int = _DEFAULT_MAX_PIXELS,
    max_dimension: int = _DEFAULT_MAX_DIMENSION,
) -> int:
    """Render only the pages carrying matched figures and attach base64 PNG crops."""
    if not targets:
        return 0
    import pypdfium2

    by_page: dict[int, list[tuple[PaperFigure, NormBBox]]] = {}
    for fig, page_num, bbox in targets:
        by_page.setdefault(page_num, []).append((fig, bbox))

    cropped = 0
    with pdfium_lock:
        doc = pypdfium2.PdfDocument(pdf_bytes)
        try:
            total = len(doc)
            for page_num, items in sorted(by_page.items()):
                idx = page_num - 1
                if not (0 <= idx < total):
                    continue
                page = doc[idx]
                try:
                    w_pts, h_pts = page.get_size()
                    use_dpi = fitting_render_dpi(w_pts, h_pts, dpi, max_pixels, max_dimension)
                    if use_dpi < 24:
                        continue
                    bitmap = page.render(scale=use_dpi / 72.0)
                    try:
                        img = bitmap.to_pil()
                    finally:
                        bitmap.close()
                    pw, ph = img.size
                    for fig, bbox in items:
                        # Preserve high-resolution native XML/bundle figure images
                        # instead of overwriting them with a rasterized PDF crop.
                        if fig.image_b64 is not None:
                            fig.parts = [
                                PaperFigurePart(
                                    page_number=page_num,
                                    bbox=bbox,
                                    image_b64=fig.image_b64,
                                )
                            ]
                            continue
                        px0 = max(0, min(pw - 1, int(round(bbox[0] / 1000.0 * pw))))
                        py0 = max(0, min(ph - 1, int(round(bbox[1] / 1000.0 * ph))))
                        px1 = max(px0 + 1, min(pw, int(round(bbox[2] / 1000.0 * pw))))
                        py1 = max(py0 + 1, min(ph, int(round(bbox[3] / 1000.0 * ph))))
                        if (px1 - px0) < 16 or (py1 - py0) < 16:
                            continue
                        crop = img.crop((px0, py0, px1, py1))
                        b64 = base64.b64encode(pil_to_bytes(crop, fmt="PNG")).decode("ascii")
                        fig.image_b64 = b64
                        fig.parts = [
                            PaperFigurePart(
                                page_number=page_num,
                                bbox=bbox,
                                image_b64=b64,
                            )
                        ]
                        cropped += 1
                finally:
                    page.close()
        finally:
            doc.close()
    return cropped


def _is_dense_prose_line(line: PdfFusionLine) -> bool:
    """Heuristic distinguishing running body prose from tabular/footnote rows."""
    words = line.text.split()
    if len(words) < 9:
        return False
    # Prose lines contain mostly alphabetic words and sentence punctuation.
    alpha_words = sum(1 for w in words if any(ch.isalpha() for ch in w))
    digit_words = sum(1 for w in words if any(ch.isdigit() for ch in w))
    if digit_words >= 3:
        return False
    return alpha_words / len(words) >= 0.8 and (line.bbox[2] - line.bbox[0]) >= 340.0


def _locate_table_region(
    page: PdfFusionPage,
    caption_bbox: NormBBox,
) -> tuple[NormBBox, list[PdfFusionLine]] | None:
    """Find the tabular lines immediately below (or above) *caption_bbox* on *page*."""
    cap_x0, cap_y0, cap_x1, cap_y1 = caption_bbox
    # Tables often span wider than a short caption ("Table 1. Summary.") — allow
    # full-page width if caption starts near left margin, otherwise same column.
    page_mid = 500.0
    in_left_col = cap_x1 < page_mid + 35.0 and cap_x0 < page_mid - 80.0
    in_right_col = cap_x0 > page_mid - 35.0
    col_x0 = 0.0 if not in_right_col else page_mid - 20.0
    col_x1 = 1000.0 if not in_left_col else page_mid + 20.0

    def _collect_lines(below: bool) -> list[PdfFusionLine]:
        candidates = [
            line
            for line in page.lines
            if (
                (line.bbox[1] >= cap_y1 - 2.0 and line.bbox[1] <= 935.0)
                if below
                else (line.bbox[3] <= cap_y0 + 2.0 and line.bbox[3] >= 45.0)
            )
        ]
        # Keep lines overlapping the table's horizontal column (or full-width table
        # lines if the caption was left-aligned in column 1).
        candidates = [
            line
            for line in candidates
            if _horiz_overlap(line.bbox, (col_x0, 0.0, col_x1, 1000.0)) > 20.0
            or (not in_right_col and (line.bbox[2] - line.bbox[0]) > 550.0)
        ]
        candidates.sort(key=lambda ln: ln.bbox[1], reverse=not below)
        if not candidates:
            return []

        heights = sorted(ln.bbox[3] - ln.bbox[1] for ln in candidates if ln.bbox[3] > ln.bbox[1])
        med_h = heights[len(heights) // 2] if heights else 14.0
        max_gap = max(36.0, med_h * 3.0)

        picked: list[PdfFusionLine] = []
        prev_edge = cap_y1 if below else cap_y0
        prose_streak = 0
        for line in candidates:
            txt = line.text.strip()
            if _NEXT_FLOAT_CAPTION_RE.match(txt):
                break
            gap = (line.bbox[1] - prev_edge) if below else (prev_edge - line.bbox[3])
            if picked and gap > max_gap:
                break
            if not picked and gap > max(90.0, med_h * 6.0):
                break
            if picked and _TABLE_NOTE_START_RE.match(txt):
                break
            if _is_dense_prose_line(line):
                prose_streak += 1
                # A real prose paragraph (2+ prose lines, or a prose line after a gap)
                # marks the end of the table.
                if prose_streak >= 2 or (picked and gap > med_h * 1.4):
                    if prose_streak == 2 and picked:
                        picked.pop()
                    break
            else:
                prose_streak = 0
            picked.append(line)
            prev_edge = line.bbox[3] if below else line.bbox[1]
        if not below:
            picked.reverse()
        return picked

    # Tables almost always sit below their caption in academic publishing; check
    # above only if nothing was found below.
    lines = _collect_lines(below=True)
    if len(lines) < 2:
        above = _collect_lines(below=False)
        if len(above) >= 2:
            lines = above
    if not lines:
        return None

    box = _union_box([ln.bbox for ln in lines])
    return (round(box[0], 1), round(box[1], 1), round(box[2], 1), round(box[3], 1)), lines


def _recover_empty_table(
    tbl: PaperTable,
    page: PdfFusionPage,
    region_bbox: NormBBox,
) -> bool:
    """Rebuild an empty JATS table from *page*'s embedded text-layer glyphs."""
    rx0, ry0, rx1, ry1 = region_bbox
    pad = 4.0
    region_glyphs = [
        g
        for g in page.glyphs
        if (rx0 - pad) <= (g[1] + g[3]) / 2.0 <= (rx1 + pad)
        and (ry0 - pad) <= (g[2] + g[4]) / 2.0 <= (ry1 + pad)
    ]
    if len(region_glyphs) < 6:
        return False

    region_rules = (
        ruling_lines_in_box(page.ruling_lines, region_bbox, pad=10.0) if page.ruling_lines else None
    )
    rebuilt = build_table_structure(region_glyphs, aspect=page.aspect, rules=region_rules or None)
    if rebuilt is None:
        return False
    _raw_html, grid, hdr_n = rebuilt
    # Require a genuine multi-row, multi-column grid so stray prose never fills df.
    if len(grid) < 2:
        return False
    max_cols = max((len(row) for row in grid), default=0)
    if max_cols < 2:
        return False
    non_empty_cells = sum(1 for row in grid for cell in row if cell.strip())
    if non_empty_cells < 4:
        return False

    # Normalize width across rows and construct DataFrame + HTML matching JatsParser.
    norm_grid = [row + [""] * (max_cols - len(row)) for row in grid]
    eff_hdr = hdr_n if 1 <= hdr_n < len(norm_grid) else 1
    header = flatten_header_levels(norm_grid[:eff_hdr])
    data = norm_grid[eff_hdr:]
    df = pd.DataFrame(data, columns=header)
    if "colspan=" in _raw_html or "<thead>" in _raw_html:
        tbl_html = _raw_html
    else:
        try:
            tbl_html = frame_html(df)
        except Exception:  # noqa: BLE001
            tbl_html = _raw_html

    tbl.df = df
    tbl.header_rows = eff_hdr
    tbl.tbl_html = tbl_html
    return True


def fuse_floats_with_pdf(
    contents: PaperContents,
    pdf_index: PdfFusionIndex,
    pdf_bytes: bytes,
    *,
    token_index: PdfTokenIndex | None = None,
    include_figures: bool = False,
    figure_dpi: int = _DEFAULT_FIGURE_DPI,
    max_pixels: int = _DEFAULT_MAX_PIXELS,
    max_dimension: int = _DEFAULT_MAX_DIMENSION,
) -> FloatFusionReport:
    """Ground JATS figures & tables onto *pdf_index*, crop figures, and recover empty tables."""
    report = FloatFusionReport()
    if not pdf_index.pages or not pdf_index.has_usable_text_layer:
        return report

    t_index = token_index or PdfTokenIndex(pdf_index)
    crop_targets: list[tuple[PaperFigure, int, NormBBox]] = []

    # --- Figures ---
    for fig in contents.figures:
        cap_match = _find_caption_match(
            fig.caption, fig.label, kind="figure", token_index=t_index, pdf_index=pdf_index
        )
        if cap_match is None:
            continue
        page = pdf_index.page_by_num(cap_match.page)
        if page is None:
            continue
        cap_box: NormBBox = (
            cap_match.bbox[0],
            cap_match.bbox[1],
            cap_match.bbox[2],
            cap_match.bbox[3],
        )
        fig_box = _locate_figure_bbox(page, cap_box)
        final_box = fig_box or cap_box
        fig.page_number = cap_match.page
        fig.parts = [
            PaperFigurePart(
                page_number=cap_match.page,
                bbox=final_box,
                image_b64=fig.image_b64,
            )
        ]
        report.figures_grounded += 1
        if include_figures and fig_box is not None:
            crop_targets.append((fig, cap_match.page, fig_box))

    if include_figures and crop_targets:
        try:
            report.figures_cropped = _render_figure_crops(
                pdf_bytes,
                crop_targets,
                dpi=figure_dpi,
                max_pixels=max_pixels,
                max_dimension=max_dimension,
            )
        except Exception as exc:  # noqa: BLE001 — figure cropping never fails parsing
            logger.warning("JATS+PDF figure cropping failed: %s", exc, exc_info=True)

    # --- Tables ---
    for tbl in contents.tables:
        cap_match = _find_caption_match(
            tbl.caption, tbl.label, kind="table", token_index=t_index, pdf_index=pdf_index
        )
        # If table has no caption (or caption didn't match) but has XML cells,
        # try grounding from its header + first data row.
        if cap_match is None and len(tbl.df.columns) > 0:
            preview_cells = [str(c) for c in tbl.df.columns.tolist()[:6]]
            if not tbl.df.empty:
                preview_cells.extend(str(v) for v in tbl.df.iloc[0].tolist()[:6])
            preview = " ".join(c for c in preview_cells if c.strip())
            if preview:
                cap_match = t_index.align_text(preview, prefer_monotonic=False, min_coverage=0.55)
        if cap_match is None:
            continue

        page = pdf_index.page_by_num(cap_match.page)
        if page is None:
            continue
        cap_box = (
            cap_match.bbox[0],
            cap_match.bbox[1],
            cap_match.bbox[2],
            cap_match.bbox[3],
        )
        located = _locate_table_region(page, cap_box)
        table_bbox = located[0] if located is not None else cap_box

        # Recover cells for empty/<graphic>-only JATS tables from PDF text layer.
        recovered = False
        if tbl.df.empty and len(tbl.df.columns) == 0:
            label_desc = f"Table {tbl.label}" if tbl.label else f"table #{tbl.table_id}"
            recovered = located is not None and _recover_empty_table(tbl, page, located[0])
            if recovered:
                report.tables_recovered += 1
                report.warnings.append(
                    ProcessingWarning(
                        WarningCode.JATS_PDF_TABLE_RECOVERED,
                        f"{label_desc} (page {cap_match.page}) had no XML cells and was rebuilt "
                        f"from the companion PDF text layer "
                        f"({len(tbl.df) + (tbl.header_rows or 1)}x{len(tbl.df.columns)}).",
                    )
                )
            else:
                report.warnings.append(
                    ProcessingWarning(
                        WarningCode.JATS_PDF_TABLE_IMAGE_ONLY,
                        f"{label_desc} was located on page {cap_match.page} of the companion PDF, "
                        f"but no tabular text-layer glyphs were found to rebuild its cells.",
                    )
                )

        tbl.page_number = cap_match.page
        tbl.parts = [
            PaperTablePart(
                page_number=cap_match.page,
                bbox=table_bbox,
                tbl_html=tbl.tbl_html,
                df=tbl.df,
                doubtful=recovered and has_number_column(tbl.contents),
            )
        ]
        report.tables_grounded += 1

    return report
