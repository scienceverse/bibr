"""Single-open PyPDFium2 text and graphic index for JATS+PDF fusion.

Opens the companion PDF once under :data:`bibr.ocr.utils.pdfium_lock` and
extracts plain, detached Python structures in the 0..1000 layout frame (y down)
shared with the rest of ``bibr``:

* displayed page sizes in PDF points (for ``contents.page_sizes`` and export
  ``extraction.pages``);
* per-page text lines and word boxes (for monotonic JATS sentence/caption
  alignment and ``extraction.text_regions``);
* per-page glyph tuples (for rebuilding image-only JATS tables via
  :func:`bibr.ocr.text_layer_tables.build_table_grid`);
* per-page non-text graphic object boxes (images, vector paths, bounded form
  XObjects) for locating figure crops without needing a GPU layout model; and
* front-page DOI/metadata evidence for wrong-PDF safety checks.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field

from bibr.ocr.native_text import (
    _page_crop_box,
    _page_rotation,
    _pdf_points_to_normalized_bbox,
    open_text_page,
)
from bibr.ocr.ref_geometry import _extract_page_chars
from bibr.ocr.text_layer_tables import RulingLine, extract_page_ruling_lines
from bibr.ocr.utils import pdfium_lock
from bibr.utils.text import normalize_doi

logger = logging.getLogger(__name__)

# Normalized (0..1000) bbox tuple: (x0, y0, x1, y1), y increasing downward.
NormBBox = tuple[float, float, float, float]
# Glyph tuple matching bibr.ocr.text_layer_tables.Glyph: (ch, x0, y0, x1, y1).
GlyphTuple = tuple[str, float, float, float, float]

_DOI_RE = re.compile(r"\b10\.\d{4,9}/[^\s\"'<>)\]},;]+", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_LIGATURE_MAP = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "st",
        "\ufb06": "st",
        "\u00ad": "",  # soft hyphen
        "\ufffe": "",  # PDFium line-break hyphen marker
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
    }
)


def normalize_for_alignment(text: str) -> str:
    """NFKC + ligature/dash normalization + casefold for JATS↔PDF matching."""
    if not text:
        return ""
    return unicodedata.normalize("NFKC", text.translate(_LIGATURE_MAP)).casefold()


def tokenize_for_alignment(text: str) -> list[str]:
    """Extract normalized alphanumeric tokens from *text*."""
    return _TOKEN_RE.findall(normalize_for_alignment(text))


@dataclass(frozen=True)
class PdfFusionWord:
    """One whitespace-delimited word on a PDF page in 0..1000 layout space."""

    raw: str
    page: int  # 1-based page number
    line_idx: int  # index into PdfFusionPage.lines
    bbox: NormBBox
    font_size: float


@dataclass(frozen=True)
class PdfFusionLine:
    """One text line on a PDF page in 0..1000 layout space."""

    page: int  # 1-based page number
    line_idx: int
    text: str
    bbox: NormBBox
    font_size: float
    word_start: int  # start index in PdfFusionPage.words
    word_end: int  # exclusive end index in PdfFusionPage.words


@dataclass(frozen=True)
class PdfGraphicBox:
    """One non-text graphic object (image, vector path, or bounded form) in 0..1000 space."""

    page: int
    bbox: NormBBox
    kind: str  # "image" | "path" | "form"


@dataclass
class PdfFusionPage:
    """Extracted text, glyph, and graphic geometry for one PDF page."""

    page: int  # 1-based
    width_pts: float
    height_pts: float
    rotation: int
    lines: list[PdfFusionLine] = field(default_factory=list)
    words: list[PdfFusionWord] = field(default_factory=list)
    glyphs: list[GlyphTuple] = field(default_factory=list)
    graphics: list[PdfGraphicBox] = field(default_factory=list)
    ruling_lines: tuple[RulingLine, ...] = ()

    @property
    def aspect(self) -> float:
        return self.height_pts / self.width_pts if self.width_pts > 0 else 2**0.5

    @property
    def char_count(self) -> int:
        return sum(len(line.text) for line in self.lines)


@dataclass
class PdfFusionIndex:
    """Detached, single-open index over all pages of a companion PDF."""

    pages: list[PdfFusionPage]
    page_sizes: dict[int, tuple[float, float]]
    front_dois: tuple[str, ...] = ()
    docinfo_title: str | None = None

    def page_by_num(self, page_num: int) -> PdfFusionPage | None:
        idx = page_num - 1
        if 0 <= idx < len(self.pages):
            return self.pages[idx]
        return None

    @property
    def total_chars(self) -> int:
        return sum(p.char_count for p in self.pages)

    @property
    def has_usable_text_layer(self) -> bool:
        return self.total_chars >= 80


def _clamp_box(box: NormBBox) -> NormBBox:
    x0 = max(0.0, min(1000.0, box[0]))
    y0 = max(0.0, min(1000.0, box[1]))
    x1 = max(0.0, min(1000.0, box[2]))
    y1 = max(0.0, min(1000.0, box[3]))
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def _lines_and_words_from_chars(
    chars: list[tuple[str, tuple[float, float, float, float]]],
    *,
    page_num: int,
    crop_box: tuple[float, float, float, float],
    rotation: int,
) -> tuple[list[PdfFusionLine], list[PdfFusionWord], list[GlyphTuple]]:
    """Build normalized lines, words, and glyphs from one page's pdfium char stream."""
    lines: list[PdfFusionLine] = []
    words: list[PdfFusionWord] = []
    glyphs: list[GlyphTuple] = []

    line_buf: list[tuple[str, NormBBox, float]] = []

    def flush_line() -> None:
        if not line_buf:
            return
        raw_line = "".join(ch for ch, _, _ in line_buf).strip()
        if not raw_line:
            line_buf.clear()
            return
        line_idx = len(lines)
        word_start = len(words)

        lx0 = float("inf")
        ly0 = float("inf")
        lx1 = float("-inf")
        ly1 = float("-inf")
        heights: list[float] = []

        # Split line_buf into whitespace-delimited words with exact boxes.
        w_chars: list[str] = []
        wx0 = float("inf")
        wy0 = float("inf")
        wx1 = float("-inf")
        wy1 = float("-inf")
        w_heights: list[float] = []

        def flush_word() -> None:
            nonlocal wx0, wy0, wx1, wy1
            if not w_chars:
                return
            wtext = "".join(w_chars)
            w_heights.sort()
            w_fs = w_heights[len(w_heights) // 2] if w_heights else 0.0
            words.append(
                PdfFusionWord(
                    raw=wtext,
                    page=page_num,
                    line_idx=line_idx,
                    bbox=_clamp_box((wx0, wy0, wx1, wy1)),
                    font_size=round(w_fs, 2),
                )
            )
            w_chars.clear()
            w_heights.clear()
            wx0 = float("inf")
            wy0 = float("inf")
            wx1 = float("-inf")
            wy1 = float("-inf")

        for ch, nbox, pt_h in line_buf:
            if ch.isspace():
                flush_word()
                continue
            x0, y0, x1, y1 = nbox
            if x1 > x0 and y1 > y0:
                if x0 < lx0:
                    lx0 = x0
                if y0 < ly0:
                    ly0 = y0
                if x1 > lx1:
                    lx1 = x1
                if y1 > ly1:
                    ly1 = y1
                if x0 < wx0:
                    wx0 = x0
                if y0 < wy0:
                    wy0 = y0
                if x1 > wx1:
                    wx1 = x1
                if y1 > wy1:
                    wy1 = y1
            if pt_h > 0:
                heights.append(pt_h)
                w_heights.append(pt_h)
            w_chars.append(ch)
        flush_word()

        if len(words) > word_start and lx1 > lx0 and ly1 > ly0:
            heights.sort()
            line_fs = heights[len(heights) // 2] if heights else 0.0
            lines.append(
                PdfFusionLine(
                    page=page_num,
                    line_idx=line_idx,
                    text=raw_line,
                    bbox=_clamp_box((lx0, ly0, lx1, ly1)),
                    font_size=round(line_fs, 2),
                    word_start=word_start,
                    word_end=len(words),
                )
            )
        line_buf.clear()

    for ch, box_pts in chars:
        if ch in ("\n", "\r"):
            flush_line()
            continue
        if not ch:
            continue
        nbox = _clamp_box(_pdf_points_to_normalized_bbox(box_pts, crop_box, rotation))
        pt_h = max(0.0, float(box_pts[3] - box_pts[1]))
        glyphs.append((ch, nbox[0], nbox[1], nbox[2], nbox[3]))
        line_buf.append((ch, nbox, pt_h))
    flush_line()
    return lines, words, glyphs


def _extract_page_graphics(
    page,
    *,
    page_num: int,
    crop_box: tuple[float, float, float, float],
    rotation: int,
) -> list[PdfGraphicBox]:
    """Collect top-level non-text graphic object bounds in 0..1000 layout space."""
    import pypdfium2.raw as pdfium_c

    kind_map = {
        pdfium_c.FPDF_PAGEOBJ_IMAGE: "image",
        pdfium_c.FPDF_PAGEOBJ_PATH: "path",
        pdfium_c.FPDF_PAGEOBJ_FORM: "form",
    }
    graphics: list[PdfGraphicBox] = []
    try:
        objs = page.get_objects(
            filter=[
                pdfium_c.FPDF_PAGEOBJ_IMAGE,
                pdfium_c.FPDF_PAGEOBJ_PATH,
                pdfium_c.FPDF_PAGEOBJ_FORM,
            ],
            max_depth=1,
        )
    except Exception:  # noqa: BLE001 - graphic discovery is best-effort
        return graphics

    for obj in objs:
        kind = kind_map.get(getattr(obj, "type", None))
        if kind is None:
            continue
        try:
            left, bottom, right, top = obj.get_bounds()
        except Exception:  # noqa: BLE001, S112
            continue
        if right <= left or top <= bottom:
            continue
        nbox = _clamp_box(
            _pdf_points_to_normalized_bbox((left, bottom, right, top), crop_box, rotation)
        )
        w = nbox[2] - nbox[0]
        h = nbox[3] - nbox[1]
        # Ignore hairlines / tiny bullets and full-page background/clip frames.
        if (w < 8.0 and h < 8.0) or (w > 940.0 and h > 940.0):
            continue
        # Ignore thin horizontal/vertical rules (e.g. header/footer dividers, table rules)
        # when looking for figure graphics.
        if kind == "path" and (w < 6.0 or h < 6.0):
            continue
        graphics.append(PdfGraphicBox(page=page_num, bbox=nbox, kind=kind))
    return graphics


def _extract_front_dois(pages: list[PdfFusionPage], docinfo: dict[str, str]) -> tuple[str, ...]:
    """Collect normalized DOIs visible on pages 1–2 and in PDF docinfo."""
    seen: dict[str, None] = {}
    for key in ("Subject", "Keywords", "Title", "doi", "DOI"):
        val = docinfo.get(key) or ""
        for m in _DOI_RE.findall(val):
            if norm := normalize_doi(m):
                seen[norm] = None
    for page in pages[:2]:
        page_text = " ".join(line.text for line in page.lines)
        for m in _DOI_RE.findall(page_text):
            if norm := normalize_doi(m):
                seen[norm] = None
    return tuple(seen)


def build_pdf_fusion_index(
    pdf_bytes: bytes,
    *,
    max_pages: int | None = None,
) -> PdfFusionIndex:
    """Open *pdf_bytes* once under ``pdfium_lock`` and build a detached fusion index."""
    import pypdfium2

    pages: list[PdfFusionPage] = []
    page_sizes: dict[int, tuple[float, float]] = {}
    docinfo: dict[str, str] = {}

    with pdfium_lock:
        doc = pypdfium2.PdfDocument(pdf_bytes)
        try:
            try:
                raw_info = doc.get_metadata_dict(skip_empty=True)
                docinfo = {str(k): str(v) for k, v in raw_info.items() if v}
            except Exception:  # noqa: BLE001
                docinfo = {}

            total = len(doc)
            limit = min(total, max_pages) if max_pages is not None else total
            for idx in range(limit):
                page_num = idx + 1
                page = doc[idx]
                try:
                    crop_box = _page_crop_box(page)
                    rotation = _page_rotation(page)
                    raw_w = max(1.0, crop_box[2] - crop_box[0])
                    raw_h = max(1.0, crop_box[3] - crop_box[1])
                    if rotation in (90, 270):
                        disp_w, disp_h = raw_h, raw_w
                    else:
                        disp_w, disp_h = raw_w, raw_h
                    page_sizes[page_num] = (round(disp_w, 2), round(disp_h, 2))

                    graphics = _extract_page_graphics(
                        page, page_num=page_num, crop_box=crop_box, rotation=rotation
                    )
                    ruling_lines = extract_page_ruling_lines(page, crop_box, rotation)
                    textpage = open_text_page(page)
                    try:
                        chars = _extract_page_chars(textpage)
                    finally:
                        textpage.close()
                    lines, words, glyphs = _lines_and_words_from_chars(
                        chars, page_num=page_num, crop_box=crop_box, rotation=rotation
                    )
                    pages.append(
                        PdfFusionPage(
                            page=page_num,
                            width_pts=disp_w,
                            height_pts=disp_h,
                            rotation=rotation,
                            lines=lines,
                            words=words,
                            glyphs=glyphs,
                            graphics=graphics,
                            ruling_lines=ruling_lines,
                        )
                    )
                finally:
                    page.close()
        finally:
            doc.close()

    front_dois = _extract_front_dois(pages, docinfo)
    docinfo_title = (docinfo.get("Title") or "").strip() or None
    return PdfFusionIndex(
        pages=pages,
        page_sizes=page_sizes,
        front_dois=front_dois,
        docinfo_title=docinfo_title,
    )
