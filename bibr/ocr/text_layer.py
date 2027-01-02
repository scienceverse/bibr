"""The text-layer OCR backend: read born-digital PDFs with no OCR model.

``--ocr text-layer`` (``OCR_BACKEND=text-layer``) reads every layout region
from the PDF's embedded text layer instead of sending page crops to an OCR
model, so a machine that cannot run one (CPU only, no llama.cpp) can still
process born-digital PDFs. ``OCR_FALLBACK_TO_TEXT_LAYER=auto`` switches to it
when no runtime of the automatic OCR backend can start on the machine.

What changes against the native-text pass that runs before OCR:

- every region that OCR would read is filled, not only running text:
  headers and footers, captions (snapped to the caption's own lines, so axis
  labels above "Figure 2" stay out), display formulas and their numbers as
  plain text (no LaTeX), and tables rebuilt from glyph positions
  (:mod:`bibr.ocr.text_layer_tables`);
- short regions need three characters, as headings do in the native pass;
- each page passes the gates in :mod:`bibr.ocr.text_layer_quality` or loses
  all its text, since there is no OCR to correct a wrong layer: a scan, a
  broken font encoding. Such a page is recorded as
  ``PdfPageInspection.text_layer_ok = False`` with a reason, and page triage
  (:mod:`bibr.scan.page_kind`) counts it as a scan or a broken text layer;
- regions left without text are marked ``_text_layer_unread``; the OCR stage
  emits them empty and fails a file whose text regions are mostly unread
  ("scanned PDF needs OCR").

The client registered here never starts a process and never recognizes an
image: the OCR stage does not call it.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import pairwise
from statistics import median
from typing import TYPE_CHECKING, Any, ClassVar

from bibr.ocr.formula_grid_tables import (
    FormulaGridProposal,
    is_valid_formula_grid_table,
    may_hold_formula_grid,
    recover_formula_grid_tables,
    rollback_formula_grid_proposals,
)
from bibr.ocr.registry import TEXT_LAYER_BACKEND, TEXT_LAYER_MODEL, register
from bibr.processing_warnings import ProcessingWarning, WarningCode

if TYPE_CHECKING:
    import numpy as np

    from bibr.config import GlobalSettings
    from bibr.ocr.text_layer_quality import Box, PageGateResult
    from bibr.ocr.text_layer_tables import RulingLine
    from bibr.ocr.types import PageTextCache

__all__ = [
    "TEXT_LAYER_BACKEND",
    "TEXT_LAYER_MODEL",
    "TextLayerOcrClient",
    "TextLayerPage",
    "TextLayerRead",
    "TextLayerStream",
    "apply_captions",
    "apply_hybrid_text_layer_read",
    "apply_text_layer_read",
    "caption_stream",
    "is_text_layer_mode",
    "note_text_layer_fallback",
    "read_file_text_layer",
    "read_text_layer",
    "text_layer_fallback_reason",
    "text_layer_requested",
    "text_layer_stream",
]

logger = logging.getLogger(__name__)

# A text-layer region may carry one unmapped glyph, or one per this many characters ...
_CHARS_PER_UNMAPPED_GLYPH = 100
# ... or, for isolated symbols or a short region (a byline or a heading)
# where no two of them stand side by side, one per this many.
_MAX_SPARSE_UNMAPPED_GLYPH_CHARS = 200
_CHARS_PER_SPARSE_UNMAPPED_GLYPH = 20
_UNMAPPED_GLYPH = "\ufffd"


class TextLayerOcrClient:
    """The registry entry for ``text-layer``: always ready, never asked to OCR."""

    name: ClassVar[str] = TEXT_LAYER_BACKEND

    def __init__(self, **_kw: object) -> None:
        pass

    @property
    def loaded(self) -> bool:
        return True

    async def recognize(self, image: Any, prompt: str) -> str:  # noqa: ARG002
        raise RuntimeError(
            "the text-layer OCR backend reads the PDF text layer and has no OCR model; "
            "no region should reach recognize()"
        )

    async def wait_for_server(self) -> None:
        return None

    async def shutdown(self) -> None:
        return None


register(TextLayerOcrClient)


# --- Mode --------------------------------------------------------------------


def text_layer_requested(config: Any, settings: GlobalSettings) -> bool:
    """Whether the run asked for the text-layer backend (``--ocr text-layer``).

    Mirrors the runtime identity's request rule: with an ``ocr_url`` a
    configured ``OCR_BACKEND=text-layer`` gives way to the named server, an
    explicit request does not.
    """
    from bibr.ocr.registry import url_request

    explicit = getattr(config, "ocr_backend", None)
    configured = getattr(getattr(settings, "ocr", None), "backend", None)
    if getattr(config, "ocr_url", None):
        return url_request(explicit, configured) == TEXT_LAYER_BACKEND
    return (explicit or configured) == TEXT_LAYER_BACKEND


def text_layer_fallback_reason(resources: Any) -> str | None:
    """Why the automatic OCR backend reads the text layer here, or None.

    ``OCR_FALLBACK_TO_TEXT_LAYER=auto`` on a machine where no OCR runtime can
    start (``ResourceManager.check_text_layer_fallback``).
    """
    reason = getattr(resources, "ocr_text_layer_fallback", None)
    if isinstance(reason, str):
        return reason
    # Looked up on the class: a stand-in for the resources (a test double)
    # answers only if it defines the check.
    check = getattr(type(resources), "check_text_layer_fallback", None)
    if not callable(check):
        return None
    reason = check(resources)
    return reason if isinstance(reason, str) else None


def is_text_layer_mode(ctx: Any) -> bool:
    """Whether this pipeline context reads PDFs from the text layer alone."""
    scratch = getattr(ctx, "scratch", None)
    identity = scratch.get("ocr_runtime_identity") if isinstance(scratch, dict) else None
    if getattr(identity, "backend", None) == TEXT_LAYER_BACKEND:
        return True
    if text_layer_fallback_reason(getattr(ctx, "resources", None)) is not None:
        return True
    return text_layer_requested(getattr(ctx, "config", None), ctx.settings)


# --- Reading -----------------------------------------------------------------

# Region task types OCR never reads (figures, page furniture).
_UNREAD_TASKS = frozenset({"skip", "abandon"})
_FORMULA_LABELS = frozenset({"formula", "display_formula", "inline_formula"})
_CAPTION_LABELS = frozenset({"figure_title", "table_title", "chart_title"})
# Formula numbers ("(3)") and one-symbol formulas are shorter than the
# three-character allowance every other region gets.
_FORMULA_MIN_CHARS = 1
# Captions lines above the caption's first line ("Figure 2") smaller than
# this share of its font size are figure text (axis labels, legends).
_CAPTION_SMALL_FONT_RATIO = 0.92
_CAPTION_START_RE = re.compile(
    r"^\s*(?:(?i:supplement(?:ary|al)|extended\s+data|supporting)\s+)?"
    r"(?i:fig(?:ure)?s?|tab(?:le)?s?|scheme|chart|plate|exhibit|abb(?:ildung)?|tabelle|"
    r"tableau|tabla|tabela|graph)\.?\s*[\dA-Z]"
)

# A paragraph of this many characters is part of the paper. The longest notes that a
# library or publisher stamps on a page have some 250.
_LONGER_THAN_A_STAMP = 300

#: Page verdict reasons. ``no_text_layer``, ``invisible_ocr_layer`` and
#: ``low_coverage`` describe a scanned page; the others a broken text layer.
SCAN_REASONS = frozenset({"no_text_layer", "invisible_ocr_layer", "low_coverage"})
_REASON_TEXT = {
    "no_text_layer": "no text layer (a scanned page)",
    "invisible_ocr_layer": "the text layer is invisible (an OCR layer over a scanned image)",
    "low_coverage": "the text layer covers too little of the page's text (a scanned page)",
    "corrupt_text": "most of its text is corrupt (a broken font encoding)",
    "implausible_text": "the text layer does not read as words (a broken font encoding)",
}


@dataclass(frozen=True)
class TextLayerPage:
    """One page's text-layer verdict. ``reason`` is None when the page was read."""

    index: int
    ok: bool
    reason: str | None = None
    metrics: dict[str, float] = field(default_factory=dict, compare=False)


@dataclass
class TextLayerRead:
    """What :func:`read_text_layer` returns: the filled layout and its verdicts."""

    layout_results: list[list[dict[str, Any]]]
    pages: list[TextLayerPage]
    warnings: list[ProcessingWarning]
    filled: Counter = field(default_factory=Counter)
    unread: Counter = field(default_factory=Counter)
    # 1-based numbers of the scanned pages read from the OCR layer the PDF
    # carries (``read_ocr_layer``).
    ocr_layer_pages: list[int] = field(default_factory=list)
    tables_rebuilt: int = 0
    formulas_read: int = 0
    private_use_dropped: int = 0
    private_use_inside: int = 0
    unmapped_glyphs: int = 0
    table_stats: Counter = field(default_factory=Counter)


@dataclass
class _PageText:
    """One page's text layer, detached from PDFium."""

    index: int
    crop_box: tuple[float, float, float, float]
    rotation: int
    char_count: int
    invisible: bool
    records: list[tuple[str, float, float, bool]]
    # (char, layout-space box) per char in text-layer order, whitespace included.
    chars: list[tuple[str, tuple[float, float, float, float]]]
    # (text, layout-space box, font size) per printed line.
    lines: list[tuple[str, tuple[float, float, float, float], float]]
    # The characters are a scan's embedded OCR layer (invisible text over a
    # page-sized image), read because the caller asked for it.
    ocr_layer: bool = False
    # Raw PDF-point chars deferred until after pdfium_lock is released.
    _raw_chars: list[tuple[str, tuple[float, float, float, float]]] | None = field(
        default=None, repr=False, compare=False
    )
    # Style bits of the page's styled glyphs by glyph centre
    # (bibr.ocr.char_styles.page_char_styles); empty when nothing is styled.
    char_styles: dict[tuple[float, float], int] = field(
        default_factory=dict, repr=False, compare=False
    )
    # Vector horizontal/vertical ruling lines in 0..1000 layout space (for table rebuilding).
    ruling_lines: tuple[RulingLine, ...] = ()
    links: Any = field(default=None, repr=False, compare=False)
    # The words of all pages read, set before the first region is.
    document_words: Mapping[str, int] | None = field(default=None, repr=False, compare=False)
    # Detached image extents in PDF points, from the existing page object walk. None where
    # the page was not walked.
    image_boxes: list[tuple[float, float, float, float]] | None = field(
        default=None, repr=False, compare=False
    )
    # The boxes of the text regions in PDF points, set before the first region is read.
    text_boxes: Sequence[tuple[float, float, float, float]] = field(
        default=(), repr=False, compare=False
    )
    _glyphs_cache: list[tuple[str, tuple[float, float, float, float]]] | None = field(
        default=None, repr=False, compare=False
    )
    _coverage_boxes: np.ndarray | None = field(default=None, repr=False, compare=False)

    def _materialize(
        self, broken_lines: list[Any] | None = None, *, need_chars: bool = True
    ) -> None:
        raw = self._raw_chars
        if raw is None:
            return
        self._raw_chars = None
        self._glyphs_cache = None
        if not need_chars and self.rotation == 0:
            # Tables need individual layout chars. Ordinary text uses PDF
            # records, and only the page gate needs projected glyph boxes.
            from bibr.ocr.text_layer_quality import _coverage_boxes

            self._coverage_boxes = _coverage_boxes(raw, self.crop_box)
        self.chars, self.lines = _build_layout_chars_and_lines(
            raw,
            self.index,
            self.crop_box,
            self.rotation,
            broken_lines=broken_lines,
            project_chars=self._coverage_boxes is None,
        )

    @property
    def glyphs(self) -> list[tuple[str, tuple[float, float, float, float]]]:
        """The visible glyphs: no whitespace, no empty boxes."""
        cached = self._glyphs_cache
        if cached is None:
            cached = [
                (ch, box)
                for ch, box in self.chars
                if ch and not ch.isspace() and box[2] > box[0] and box[3] > box[1]
            ]
            self._glyphs_cache = cached
        return cached


def _build_layout_chars_and_lines(
    chars: list[tuple[str, tuple[float, float, float, float]]],
    page_index: int,
    crop_box: tuple[float, float, float, float],
    rotation: int,
    *,
    broken_lines: list[Any] | None = None,
    project_chars: bool = True,
) -> tuple[
    list[tuple[str, tuple[float, float, float, float]]],
    list[tuple[str, tuple[float, float, float, float], float]],
]:
    """Convert raw PDF-point chars and lines to 0..1000 layout coordinates."""
    from bibr.ocr.native_text import _pdf_points_to_normalized_bbox
    from bibr.ocr.pdf_inspection import _break_wrapped_lines
    from bibr.ocr.ref_geometry import group_chars_into_lines

    cx0, cy0, cx1, cy1 = crop_box
    crop_w = (cx1 - cx0) or 1.0
    crop_h = (cy1 - cy0) or 1.0

    if rotation == 0:
        layout_chars: list[tuple[str, tuple[float, float, float, float]]] = []
        append_char = layout_chars.append
        for ch, box in chars if project_chars else ():
            if not ch:
                continue
            left, bottom, right, top = box
            u1 = (left - cx0) / crop_w * 1000.0
            u2 = (right - cx0) / crop_w * 1000.0
            v1 = (cy1 - top) / crop_h * 1000.0
            v2 = (cy1 - bottom) / crop_h * 1000.0
            append_char(
                (
                    ch,
                    (
                        u1 if u1 <= u2 else u2,
                        v1 if v1 <= v2 else v2,
                        u2 if u2 >= u1 else u1,
                        v2 if v2 >= v1 else v1,
                    ),
                )
            )
        src_lines = (
            broken_lines
            if broken_lines is not None
            else group_chars_into_lines(_break_wrapped_lines(chars), page_index)
        )
        lines: list[tuple[str, tuple[float, float, float, float], float]] = []
        append_line = lines.append
        for line in src_lines:
            u1 = (line.x0 - cx0) / crop_w * 1000.0
            u2 = (line.x1 - cx0) / crop_w * 1000.0
            v1 = (cy1 - line.y_top) / crop_h * 1000.0
            v2 = (cy1 - line.y_bottom) / crop_h * 1000.0
            append_line(
                (
                    line.text,
                    (
                        u1 if u1 <= u2 else u2,
                        v1 if v1 <= v2 else v2,
                        u2 if u2 >= u1 else u1,
                        v2 if v2 >= v1 else v1,
                    ),
                    line.font_size,
                )
            )
        return layout_chars, lines

    def to_layout(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        return _pdf_points_to_normalized_bbox(box, crop_box, rotation)

    layout_chars = [(ch, to_layout(box)) for ch, box in chars if ch]
    src_lines = (
        broken_lines
        if broken_lines is not None
        else group_chars_into_lines(_break_wrapped_lines(chars), page_index)
    )
    lines = [
        (line.text, to_layout((line.x0, line.y_bottom, line.x1, line.y_top)), line.font_size)
        for line in src_lines
    ]
    return layout_chars, lines


def _region_task(region: dict[str, Any]) -> str:
    task = region.get("task_type")
    if task:
        return str(task)
    from bibr.layout_utils import _LABEL_TO_TASK

    return _LABEL_TO_TASK.get(str(region.get("label") or ""), "text")


def _centre_in(box: tuple[float, float, float, float], bbox: Sequence[float]) -> bool:
    cx = (box[0] + box[2]) / 2.0
    cy = (box[1] + box[3]) / 2.0
    return bbox[0] <= cx <= bbox[2] and bbox[1] <= cy <= bbox[3]


def _load_page(
    doc: Any,
    page_index: int,
    *,
    read_ocr_layer: bool = False,
    defer_lines: bool = False,
    include_ruling_lines: bool = True,
) -> _PageText:
    """Read one page's text layer under the (caller-held) PDFium lock.

    With *read_ocr_layer*, a scanned page's embedded OCR layer is read like
    printed text: mostly invisible text over images that cover the page, the
    test the native pass uses to send a page to OCR. Invisible text on any
    other page stays unread: it was hidden on purpose, or the scan is cropped
    and the test cannot tell it from that.
    """
    from bibr.ocr.native_text import _page_crop_box, _page_rotation, open_text_page
    from bibr.ocr.pdf_links import page_uri_links
    from bibr.utils.link_targets import LinkTargets

    page = doc[page_index]
    try:
        crop_box = _page_crop_box(page)
        rotation = _page_rotation(page)
        page_links = None
        try:
            raw_links = page_uri_links(doc, page, page_index)
            if raw_links:
                page_links = LinkTargets(link.uri for link in raw_links)
        except Exception:  # noqa: BLE001 - link targets are best-effort
            page_links = None
        textpage = open_text_page(page)
        try:
            result = _page_text(
                page,
                textpage,
                page_index,
                crop_box,
                rotation,
                read_ocr_layer=read_ocr_layer,
                defer_lines=defer_lines,
                include_ruling_lines=include_ruling_lines,
                links=page_links,
            )
            if result.char_count and not result.invisible:
                # The standalone reader does not have the inspection cache.
                from bibr.ocr.native_text import _page_image_boxes

                result.image_boxes = _page_image_boxes(page)
            return result
        finally:
            textpage.close()
    finally:
        page.close()


def _page_text(
    page: Any,
    textpage: Any,
    page_index: int,
    crop_box: tuple[float, float, float, float],
    rotation: int,
    *,
    read_ocr_layer: bool,
    records: list[tuple[str, float, float, bool]] | None = None,
    chars: list[tuple[str, tuple[float, float, float, float]]] | None = None,
    page_cache: PageTextCache | None = None,
    defer_lines: bool = False,
    include_ruling_lines: bool = True,
    links: Any = None,
) -> _PageText:
    """One page's text layer from its open text page (see :func:`_load_page`).

    *records* and *chars*, when the caller already read them from *textpage*,
    are used as they are.
    """
    from bibr.ocr.char_styles import page_char_styles
    from bibr.ocr.native_text import (
        _build_page_char_records,
        _cached_image_coverage,
        _cached_invisible_share,
        _coverage_qualifies,
        _share_qualifies,
    )
    from bibr.ocr.ref_geometry import _extract_page_chars

    char_count = textpage.count_chars()
    if not char_count:
        return _PageText(page_index, crop_box, rotation, 0, False, [], [], [])
    cache: PageTextCache = {} if page_cache is None else page_cache
    try:
        # Mostly invisible text is a hidden OCR layer, not printed text.
        # The native pass also asks for a page-sized image; scans
        # cropped to their text block have smaller ones (dev scans:
        # 0.55 and 0.67 of the page), and no OCR reads them here.
        invisible = _share_qualifies(_cached_invisible_share(page, textpage, cache))
    except Exception:  # noqa: BLE001 - an unreadable check keeps the layer
        logger.debug("Invisible-layer check failed on page %d", page_index, exc_info=True)
        invisible = False
    ocr_layer = False
    if invisible and read_ocr_layer:
        try:
            ocr_layer = _coverage_qualifies(_cached_image_coverage(page, crop_box, cache))
        except Exception:  # noqa: BLE001 - an unreadable check leaves the page unread
            logger.debug("Image-coverage check failed on page %d", page_index, exc_info=True)
    if invisible and not ocr_layer:
        return _PageText(page_index, crop_box, rotation, char_count, True, [], [], [])
    raw_out: PageTextCache | None = None
    if records is None:
        if chars is None:
            raw_out = {}
        records = _build_page_char_records(
            textpage, raw_out=raw_out, has_legacy_math_font=cache.get("has_legacy_math_font")
        )
    raw = raw_out or cache
    if chars is None:
        chars = _extract_page_chars(
            textpage,
            codes=raw.get("codes"),
            char_boxes=raw.get("boxes"),
            has_legacy_math_font=cache.get("has_legacy_math_font"),
        )

    # Skip inline font-style extraction on hidden scanner OCR text layers
    # (their invisible overlay fonts carry arbitrary/unreliable bold/italic flags),
    # and reuse page_cache["char_styles"] when native_text already computed it.
    char_styles: dict[tuple[float, float], int] = {}
    ruling_lines: tuple[RulingLine, ...] = ()
    if not ocr_layer:
        if "char_styles" not in cache:
            cache["char_styles"] = page_char_styles(
                textpage,
                codes=raw.get("codes"),
                boxes=raw.get("boxes"),
                parent_scales=cache.get("text_parent_scales"),
            )
        char_styles = cache["char_styles"]
        if include_ruling_lines:
            if "ruling_lines" not in cache:
                from bibr.ocr.text_layer_tables import extract_page_ruling_lines

                cache["ruling_lines"] = extract_page_ruling_lines(page, crop_box, rotation)
            ruling_lines = cache["ruling_lines"]
    if defer_lines:
        return _PageText(
            page_index,
            crop_box,
            rotation,
            char_count,
            False,
            records,
            [],
            [],
            ocr_layer,
            _raw_chars=chars,
            char_styles=char_styles,
            ruling_lines=ruling_lines,
            links=links,
        )

    layout_chars, lines = _build_layout_chars_and_lines(chars, page_index, crop_box, rotation)
    return _PageText(
        page_index,
        crop_box,
        rotation,
        char_count,
        False,
        records,
        layout_chars,
        lines,
        ocr_layer,
        char_styles=char_styles,
        ruling_lines=ruling_lines,
        links=links,
    )


def _snapped_caption_box(
    page: _PageText, bbox: Sequence[float], page_regions: Sequence[dict[str, Any]] = ()
) -> list[float] | None:
    """The caption region's box fitted to its caption lines, or None to keep it.

    A caption box often reaches up into the figure. When the region's lines
    include a caption start ("Figure 2", "Table 1"), the smaller-font lines
    above it are figure text and are left out. A box can also cut the caption
    start off at its upper edge. It then grows by that line, unless another
    region reads it. It then starts under that line, whose low letters ("ae" of
    "Table 1") would otherwise open its text.
    """
    inside = sorted(
        (line for line in page.lines if _centre_in(line[1], bbox)), key=lambda line: line[1][1]
    )
    start = next((k for k, line in enumerate(inside) if _CAPTION_START_RE.match(line[0])), None)
    if not start:
        others = [
            r["bbox_2d"]
            for r in page_regions
            if r.get("bbox_2d") and r["bbox_2d"] != bbox and _region_task(r) not in _UNREAD_TASKS
        ]
        for text, line, _size in page.lines if start is None else inside[:1]:
            x0, y0, x1, y1 = line
            if (
                y0 < bbox[1] <= y1 + (y1 - y0)
                and bbox[0] <= (x0 + x1) / 2 <= bbox[2]
                and _CAPTION_START_RE.match(text)
            ):
                if not any(_centre_in(line, other) for other in others):
                    return [min(bbox[0], x0 - 1.0), y0 - 1.0, max(bbox[2], x1 + 1.0), bbox[3]]
                if inside and bbox[1] < y1:
                    return [bbox[0], y1, bbox[2], bbox[3]]
        return None
    _, label_box, caption_size = inside[start]
    if label_box[3] - label_box[1] > label_box[2] - label_box[0]:
        # Printed up the page, the title of a table stands above its label.
        return None
    # Text beside the label is on the caption's first line, however tall its letters are.
    kept = [
        line
        for line in inside
        if line[1][3] > (label_box[1] + label_box[3]) / 2
        or line[2] >= _CAPTION_SMALL_FONT_RATIO * caption_size
    ]
    if len(kept) == len(inside):
        return None
    return [
        min(line[1][0] for line in kept) - 1.0,
        min(line[1][1] for line in kept) - 1.0,
        max(line[1][2] for line in kept) + 1.0,
        max(line[1][3] for line in kept) + 1.0,
    ]


def _read_text(page: _PageText, bbox: Sequence[float]) -> str:
    from bibr.ocr.native_text import _normalized_bbox_to_pdf_points, _reconstruct_text_from_records

    left, bottom, right, top = _normalized_bbox_to_pdf_points(
        list(bbox), page.crop_box, page.rotation
    )
    return _reconstruct_text_from_records(
        page.records, left, bottom, right, top, complete_lines=True, others=page.text_boxes
    )


def _drop_private_use(text: str) -> tuple[str, int, int]:
    """Remove private-use code points: (text, dropped, dropped inside a word).

    Publisher fonts put icons (an ORCID badge, an e-mail or affiliation
    mark) and unmapped glyphs in the private-use area. They carry no text.
    One followed directly by a letter or digit may stand for a letter of that
    word (a ligature) or for a sign before a number (a minus), so it is counted
    separately as *inside a word*: the text may have changed there. Rejecting
    the region instead loses whole paragraphs and reference lists for a few glyphs.
    """
    from bibr.ocr.native_text import _PRIVATE_USE_RE

    if _PRIVATE_USE_RE.search(text) is None:
        return text, 0, 0
    kept: list[str] = []
    dropped = inside = 0
    for index, ch in enumerate(text):
        if unicodedata.category(ch) != "Co":
            kept.append(ch)
            continue
        dropped += 1
        if index + 1 < len(text) and text[index + 1].isalnum():
            inside += 1
    return "".join(kept), dropped, inside


def _drop_filled_private_use(region: dict[str, Any]) -> None:
    """Drop the private-use code points that the native pass left in a region it filled.

    It sets body text and references aside for them, but not a title, a heading,
    an abstract or a footnote.
    """
    text, dropped, inside = _drop_private_use(str(region.get("content") or ""))
    if dropped:
        region["content"] = text if text.strip() else ""
        region["_private_use_dropped"] = dropped
        region["_private_use_inside"] = inside


def _mark_unmapped_glyphs(text: str) -> tuple[str, int]:
    """Show rare unmapped glyphs as U+FFFD: (text, how many), or (text, 0) if none or too many.

    A font with no character map for a glyph hands out its raw code, which reads
    as a control character. That is the mark of a broken font when there are many,
    but one or two in a paragraph are single symbols: a ligature, a superscript
    minus, a degree sign. What they stood for depends on the font and cannot be
    recovered, and dropping them changes the text without a trace ("W m-1" reads
    as "W m1"), so the mark stays in their place. No OCR follows on this route, so
    rejecting the region would lose the whole paragraph for one symbol.

    A short line or stand-alone symbols allow a few more, see
    :func:`_sparse_unmapped_glyphs`.
    """
    from bibr.ocr.native_text import _is_disallowed_control_char

    unmapped = [_is_disallowed_control_char(ch) for ch in text]
    count = sum(unmapped)
    if not count:
        return text, 0
    if count > max(1, len(text) // _CHARS_PER_UNMAPPED_GLYPH) and not _sparse_unmapped_glyphs(
        text, unmapped
    ):
        return text, 0
    marked = (_UNMAPPED_GLYPH if bad else ch for ch, bad in zip(text, unmapped, strict=True))
    return "".join(marked), count


def _sparse_unmapped_glyphs(text: str, unmapped: Sequence[bool]) -> bool:
    """Whether the unmapped glyphs (*unmapped* flags each char) are isolated.

    A byline or a heading set in a font that maps every letter but its
    accented ones reads "Ana Mar\x03a Lo\x04pez" among its names: two marks in a
    line of fifty characters, more than one per hundred. They are single letters of
    otherwise whole words, never two side by side, and at most one per
    :data:`_CHARS_PER_SPARSE_UNMAPPED_GLYPH` characters. A broken font
    encoding turns runs of letters into control characters, which this
    leaves rejected. Only a short line (:data:`_MAX_SPARSE_UNMAPPED_GLYPH_CHARS`
    characters at most) takes them: a paragraph that shows a mark every few
    words ("e\x0ecient") is body text in a font with a broken ligature, which
    the one-per-hundred limit rejects. In a long byline, however, several
    authors can each carry an unmapped mark behind their name ("Ana Lopez\x04,"),
    set off by a space or not. No letter follows such a mark, so all words
    stay intact.
    """
    count = sum(unmapped)
    if count > len(unmapped) // _CHARS_PER_SPARSE_UNMAPPED_GLYPH:
        return False
    if any(a and b for a, b in zip(unmapped, unmapped[1:], strict=False)):
        return False
    return len(unmapped) <= _MAX_SPARSE_UNMAPPED_GLYPH_CHARS or not any(
        bad and text[i + 1 : i + 2].isalpha() for i, bad in enumerate(unmapped)
    )


def _unmapped_glyph_warning(count: int) -> ProcessingWarning | None:
    """The document's warning for *count* glyphs shown as U+FFFD, if any."""
    if not count:
        return None
    return ProcessingWarning(
        WarningCode.TEXT_LAYER_GLYPHS_UNMAPPED,
        f"{count} glyph(s) in the PDF text layer have no character mapping and are shown as "
        "U+FFFD; each may have stood for a letter or a symbol (a ligature, a minus sign, a "
        "degree sign)",
    )


def _accept(region: dict[str, Any]) -> None:
    """Mark *region* as read from the text layer, clearing the native pass's rejection."""
    region["_native_text_used"] = True
    # The native-text pass may have set the region aside (private-use glyphs)
    # for OCR to read; with no OCR the text layer's own reading stands, so
    # the export must not say OCR read it instead.
    for key in ("_native_gate", "_native_text_candidate", "_native_text_rejection_reason"):
        region.pop(key, None)


def _page_aspect(page: _PageText) -> float | None:
    """The rendered page's height over its width, or None for an empty box."""
    left, bottom, right, top = page.crop_box
    width, height = right - left, top - bottom
    if page.rotation % 180:
        width, height = height, width
    if width <= 0 or height <= 0:
        return None
    return height / width


_TableChar = tuple[str, float, float, float, float]


def _clean_table_chars(chars: list[_TableChar], region: dict[str, Any]) -> list[_TableChar]:
    """A table region's chars with private-use glyphs dropped and unmapped ones marked.

    As for text (:func:`_drop_private_use`), a private-use glyph is an icon or
    an unmapped glyph and is dropped, counted as *inside a word* when a letter
    or digit follows it. A control character is a glyph with no character map
    (a bracket or a sign in a math font) and shows as U+FFFD in its cell
    however many there are: a table is numbers and labels, and rejecting it for
    its symbols would lose every cell (but see :func:`_words_unmapped`).
    """
    from bibr.ocr.native_text import _is_disallowed_control_char

    region.pop("_private_use_dropped", None)
    region.pop("_private_use_inside", None)
    region.pop("_unmapped_glyphs", None)
    kept: list[_TableChar] = []
    dropped = inside = unmapped = 0
    for index, glyph in enumerate(chars):
        # A glyph is one code point, or a letter and the accent composed onto it
        # when Unicode has no single code point for the pair ("x" + U+0302).
        ch = glyph[0]
        if ch and all(unicodedata.category(c) == "Co" for c in ch):
            dropped += 1
            following = chars[index + 1][0] if index + 1 < len(chars) else ""
            inside += following[:1].isalnum()
            continue
        # The separator controls (U+001C..U+001F) count as whitespace and only end a word.
        if ch and not ch.isspace() and any(_is_disallowed_control_char(c) for c in ch):
            unmapped += 1
            glyph = (_UNMAPPED_GLYPH, *glyph[1:])
        kept.append(glyph)
    if dropped:
        region["_private_use_dropped"] = dropped
        region["_private_use_inside"] = inside
    if unmapped:
        region["_unmapped_glyphs"] = unmapped
    return kept


def _words_unmapped(grid: list[list[str]]) -> bool:
    """Whether most words in a table's cells hold an unmapped glyph.

    Such a font has no character map at all, and the letters it does hand out
    are wrong too ("WDVN\ufffdKWPO" for "task.html"). Brackets and signs stand
    beside short words ("SD") or none; a rating of four stars is no word.
    """
    words = [
        w for row in grid for cell in row for w in cell.split() if sum(map(str.isalpha, w)) > 2
    ]
    return 2 * sum(_UNMAPPED_GLYPH in word for word in words) > len(words)


# The stars, boxes, ticks, crosses and dots that mark a table's cells. The text
# gate counts symbols as the sign of a broken font; a table of ticks is none.
_TABLE_MARK_RE = re.compile("[\u2605\u2606\u2610-\u2612\u2713-\u2718\u25a0-\u25ff]")

# B9: small outward horizontal pad (in 0..1000 layout space) around detected
# table boxes so edge glyphs sitting 1-3 units outside a 100 DPI layout box are
# not clipped. Vertical edges are NOT blindly padded (which pulls in captions
# directly above the table); instead, clipped ascenders/descenders on the first
# or last existing table line are recovered via baseline matching in
# :func:`_collect_table_chars`, while ruling-line lookup snaps to enclosing
# horizontal rules within ``_TABLE_RULE_SNAP_TOL``.
_TABLE_BBOX_PAD = 3.5
_TABLE_RULE_SNAP_TOL = 6.0
_TABLE_VERTICAL_GLYPH_EDGE_TOL = 4.0
_TABLE_VERTICAL_BASELINE_TOL = 1.8


def _expanded_table_bbox(
    bbox: Sequence[float],
    page: _PageText,
    page_regions: Sequence[dict[str, Any]] = (),
    current_region: dict[str, Any] | None = None,
) -> list[float]:
    """Pad *bbox* horizontally and snap ruling-line bounds without crossing sibling regions.

    Returns ``[nx0, ny0, nx1, ny1]`` suitable for ruling-line clipping (with
    ``nx0``/``nx1`` also safe for glyph collection). Vertical glyph collection
    uses the original ``bbox[1]``/``bbox[3]`` plus baseline-matched edge
    recovery in :func:`_collect_table_chars` so nearby captions never bleed in.
    """
    bx0, by0, bx1, by1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    nx0 = max(0.0, bx0 - _TABLE_BBOX_PAD)
    ny0 = by0
    nx1 = min(1000.0, bx1 + _TABLE_BBOX_PAD)
    ny1 = by1

    # Snap top/bottom edges to enclosing horizontal rules just outside the box
    # (used for ruling-line clipping so booktabs top/bottom rules are captured).
    bw = max(1.0, bx1 - bx0)
    ruling_lines = getattr(page, "ruling_lines", None) or ()
    for r in ruling_lines:
        if r.orientation != "h":
            continue
        ov = min(r.x1, nx1) - max(r.x0, nx0)
        if ov < 0.5 * bw:
            continue
        if (by0 - _TABLE_RULE_SNAP_TOL) <= r.y0 < ny0:
            ny0 = max(0.0, r.y0 - 0.5)
        if ny1 < r.y1 <= (by1 + _TABLE_RULE_SNAP_TOL):
            ny1 = min(1000.0, r.y1 + 0.5)

    # Guard: never expand an edge into an adjacent sibling region (captions, prose, footnotes).
    for other in page_regions:
        if other is current_region:
            continue
        ob = other.get("bbox_2d")
        if not ob or len(ob) < 4:
            continue
        ox0, oy0, ox1, oy1 = float(ob[0]), float(ob[1]), float(ob[2]), float(ob[3])
        # Horizontal neighbor check (same vertical band)
        if min(by1, oy1) > max(by0, oy0):
            if ox1 <= bx0 and nx0 < ox1:
                nx0 = min(bx0, ox1)
            if ox0 >= bx1 and nx1 > ox0:
                nx1 = max(bx1, ox0)
        # Vertical neighbor check (same horizontal band)
        if min(bx1, ox1) > max(bx0, ox0):
            if oy1 <= by0 and ny0 < oy1:
                ny0 = min(by0, oy1)
            if oy0 >= by1 and ny1 > oy0:
                ny1 = max(by1, oy0)

    return [nx0, ny0, nx1, ny1]


def _chars_outside_captions(
    page: _PageText, table: dict[str, Any], page_regions: Sequence[dict[str, Any]]
) -> Sequence[tuple[str, tuple[float, float, float, float]]]:
    """The page's characters without those of a caption that reaches into the table's box.

    A caption can stand so close to its table that the box holds the lower parts of its letters, or
    all of it. They would become the table's first row and break the names of the columns.
    """
    x0, y0, x1, y1 = table["bbox_2d"][:4]
    captions = [
        box
        for other in page_regions
        if other is not table
        and str(other.get("label") or "") in _CAPTION_LABELS
        and (box := other.get("bbox_2d"))
        and box[0] < x1
        and box[2] > x0
        and box[1] < y1
        and box[3] > y0
        and _CAPTION_START_RE.match(_read_text(page, box))
    ]
    if not captions:
        return page.chars
    return [char for char in page.chars if not any(_centre_in(char[1], box) for box in captions)]


def _collect_table_chars(
    page_chars: Sequence[tuple[str, tuple[float, float, float, float]]],
    *,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> list[tuple[str, float, float, float, float]]:
    """Collect table glyphs inside ``[x0, y0, x1, y1]`` plus baseline-matched edge glyphs.

    When a layout box's top or bottom edge cuts through the first or last row of
    a table, short x-height characters (``e``, ``r``, ``a``) stay inside while
    taller ascenders (``V``, ``t``, ``l``) on the *same* baseline can have their
    centres 1-3 units outside ``[y0, y1]``. Recovering only glyphs whose
    baseline matches an existing edge line restores clipped table rows without
    ever pulling in a separate caption line printed above the table. The points
    and commas of the last row can lie wholly below such an edge. They come back
    because they start within the height of the row's characters.
    """
    core_box = (x0, y0, x1, y1)
    top_baselines: list[float] = []
    bot_tops: list[float] = []
    last_row: list[tuple[float, float]] = []
    for ch, box in page_chars:
        if ch.isspace():
            continue
        if _centre_in(box, core_box):
            if box[1] <= y0 + 12.0:
                top_baselines.append(box[3])
            if box[3] >= y1 - 12.0:
                bot_tops.append(box[1])
                last_row.append((box[1], box[3]))

    # A glyph with a broken box can be many lines high.
    row_height = median([bottom - top for top, bottom in last_row] or [0.0])
    last_row = [(top, bottom) for top, bottom in last_row if bottom - top < 2.0 * row_height]

    def _is_mark_of_last_row(box: tuple[float, float, float, float]) -> bool:
        """Whether a small glyph starts within the height of the last row."""
        return box[3] - box[1] < 0.5 * row_height and any(
            top < box[1] < bottom for top, bottom in last_row
        )

    out: list[tuple[str, float, float, float, float]] = []
    for ch, box in page_chars:
        if ch.isspace():
            out.append((ch, *box))
            continue
        cx = (box[0] + box[2]) / 2.0
        cy = (box[1] + box[3]) / 2.0
        if not (x0 <= cx <= x1):
            continue
        if (
            y0 <= cy <= y1
            or (
                (y0 - _TABLE_VERTICAL_GLYPH_EDGE_TOL) <= cy < y0
                and box[3] > y0
                and top_baselines
                and any(abs(box[3] - tb) <= _TABLE_VERTICAL_BASELINE_TOL for tb in top_baselines)
            )
            or (
                y1 < cy <= (y1 + _TABLE_VERTICAL_GLYPH_EDGE_TOL)
                and box[1] < y1
                and bot_tops
                and any(abs(box[1] - bt) <= _TABLE_VERTICAL_BASELINE_TOL for bt in bot_tops)
            )
            or (cy > y1 and _is_mark_of_last_row(box))
        ):
            out.append((ch, *box))
    return out


def _provisional_table_rescue_meta(
    tsr_meta: Mapping[str, Any],
    *,
    crop_bbox: list[float],
    page_index: int,
    region_index: int | None,
    failure_reason: str,
) -> dict[str, Any]:
    """Package valid extracted table words and geometry for AE3-TL rescue."""
    payload: dict[str, Any] = {
        "words_turned": list(tsr_meta["words_turned"]),
        "crop_bbox": list(crop_bbox),
        "turn": int(tsr_meta.get("turn") or 0),
        "page_index": page_index,
        "region_index": region_index,
        "rescue_candidate": True,
        "failure_reason": failure_reason,
    }
    if tsr_meta.get("words_html") is not None:
        payload["words_html"] = list(tsr_meta["words_html"])
    return payload


def _region_identity_index(
    region: dict[str, Any], page_regions: Sequence[dict[str, Any]]
) -> int | None:
    idx = region.get("index")
    if isinstance(idx, int):
        return idx
    for pos, other in enumerate(page_regions):
        if other is region:
            return pos
    return None


def _fill_region(
    page: _PageText,
    region: dict[str, Any],
    *,
    min_printable_ratio: float,
    page_regions: Sequence[dict[str, Any]] = (),
    table_stats: Counter | None = None,
) -> str:
    """Fill one region from the text layer: "filled", "rejected" or "empty"."""
    from bibr.ocr.char_styles import styled_text_in_box
    from bibr.ocr.native_text import (
        _SHORT_NATIVE_TEXT_MIN_CHARS,
        STYLED_LABELS,
        _is_native_text_usable,
        _normalized_bbox_to_pdf_points,
        _resolve_region_hyphens,
    )
    from bibr.ocr.table_headers import has_number_column
    from bibr.ocr.text_layer_tables import (
        build_table_structure,
        prepare_table_words,
        ruling_lines_in_box,
    )

    label = str(region.get("label") or "")
    bbox = region.get("bbox_2d")
    if not bbox or len(bbox) < 4:
        if _region_task(region) == "table" and table_stats is not None:
            table_stats["missing_bbox"] += 1
        return "empty"
    if _region_task(region) == "table":
        table_bbox = _expanded_table_bbox(bbox, page, page_regions, region)
        crop_bbox = [table_bbox[0], float(bbox[1]), table_bbox[2], float(bbox[3])]
        region_index = _region_identity_index(region, page_regions)
        # Whitespace stays in, wherever it sits: it only ever ends a word.
        chars = _clean_table_chars(
            _collect_table_chars(
                _chars_outside_captions(page, region, page_regions),
                x0=table_bbox[0],
                y0=float(bbox[1]),
                x1=table_bbox[2],
                y1=float(bbox[3]),
            ),
            region,
        )
        text = "".join(" " if g[0].isspace() else g[0] for g in chars)
        if region.get("_unmapped_glyphs"):
            # The other gates judge the text around the marks, which are not its own fault;
            # a U+FFFD the text layer itself carries still counts.
            text = text.replace(_UNMAPPED_GLYPH, "", region["_unmapped_glyphs"])
        if not _is_native_text_usable(_TABLE_MARK_RE.sub("", text), min_printable_ratio):
            region["_native_gate"] = "usability"
            region.pop("_text_layer_table_tsr_meta", None)
            if table_stats is not None:
                table_stats["usability_rejected"] += 1
            return "rejected"
        region_rules = (
            ruling_lines_in_box(page.ruling_lines, table_bbox) if page.ruling_lines else None
        )
        table_script_styles: dict[tuple[float, float], int] | None = None
        page_styles = getattr(page, "char_styles", None)
        if page_styles:
            from bibr.utils.inline_markup import SUB, SUP

            script_mask = SUP | SUB
            if any(st & script_mask for st in page_styles.values()):
                mapped_scripts: dict[tuple[float, float], int] = {}
                for g in chars:
                    if not g[0] or g[0].isspace() or g[3] <= g[1] or g[4] <= g[2]:
                        continue
                    pl, pb, pr, pt = _normalized_bbox_to_pdf_points(
                        [g[1], g[2], g[3], g[4]], page.crop_box, page.rotation
                    )
                    st = page_styles.get((round((pl + pr) * 0.5, 2), round((pb + pt) * 0.5, 2)), 0)
                    if st & script_mask:
                        mapped_scripts[
                            (round((g[1] + g[3]) * 0.5, 2), round((g[2] + g[4]) * 0.5, 2))
                        ] = st & script_mask
                if mapped_scripts:
                    table_script_styles = mapped_scripts
        aspect = _page_aspect(page)
        tsr_meta: dict[str, Any] = {
            "crop_bbox": crop_bbox,
            "page_index": page.index,
            "region_index": region_index,
        }
        try:
            rebuilt = build_table_structure(
                chars,
                aspect=aspect,
                rules=region_rules or None,
                tsr_meta=tsr_meta,
                script_styles=table_script_styles,
            )
        except Exception:
            if not tsr_meta.get("words_turned"):
                try:
                    prepared = prepare_table_words(
                        chars, aspect=aspect, script_styles=table_script_styles
                    )
                except Exception:  # noqa: BLE001 — never mask original builder failure
                    prepared = None
                if prepared is not None and prepared.words_turned:
                    tsr_meta["words_turned"] = prepared.words_turned
                    if prepared.words_html is not None:
                        tsr_meta["words_html"] = prepared.words_html
                    tsr_meta["turn"] = prepared.turn
            if tsr_meta.get("words_turned"):
                region["_text_layer_table_tsr_meta"] = _provisional_table_rescue_meta(
                    tsr_meta,
                    crop_bbox=crop_bbox,
                    page_index=page.index,
                    region_index=region_index,
                    failure_reason="builder_exception",
                )
            else:
                region.pop("_text_layer_table_tsr_meta", None)
            if table_stats is not None:
                table_stats["builder_exception"] += 1
            raise
        if rebuilt is None:
            failure_reason = tsr_meta.get("failure_reason")
            if failure_reason is None and not tsr_meta.get("words_turned"):
                prepared = prepare_table_words(
                    chars, aspect=aspect, script_styles=table_script_styles
                )
                if prepared.words_turned:
                    tsr_meta["words_turned"] = prepared.words_turned
                    if prepared.words_html is not None:
                        tsr_meta["words_html"] = prepared.words_html
                    tsr_meta["turn"] = prepared.turn
                    failure_reason = "builder_failed"
                else:
                    failure_reason = prepared.failure_reason or "no_words_or_lines"
            if table_stats is not None:
                if failure_reason == "no_visible_glyphs":
                    table_stats["no_visible_glyphs"] += 1
                elif failure_reason == "no_words_or_lines":
                    table_stats["no_words_or_lines"] += 1
                else:
                    table_stats["builder_failed"] += 1
            if tsr_meta.get("words_turned") and failure_reason not in {
                "no_visible_glyphs",
                "no_words_or_lines",
            }:
                region["_text_layer_table_tsr_meta"] = _provisional_table_rescue_meta(
                    tsr_meta,
                    crop_bbox=crop_bbox,
                    page_index=page.index,
                    region_index=region_index,
                    failure_reason=str(failure_reason or "builder_failed"),
                )
            else:
                region.pop("_text_layer_table_tsr_meta", None)
            return "empty"
        if region.get("_unmapped_glyphs") and _words_unmapped(rebuilt.grid):
            region["_native_gate"] = "usability"
            region.pop("_text_layer_table_tsr_meta", None)
            if table_stats is not None:
                table_stats["usability_rejected"] += 1
            return "rejected"
        tsr_meta["crop_bbox"] = crop_bbox
        tsr_meta["page_index"] = page.index
        tsr_meta["region_index"] = region_index
        tsr_meta.pop("rescue_candidate", None)
        tsr_meta.pop("failure_reason", None)
        region["content"] = rebuilt.html
        region["_text_layer_table_rows"] = rebuilt.grid
        region["_text_layer_table_header_rows"] = rebuilt.header_rows
        region["_text_layer_table_tsr_meta"] = tsr_meta
        # About half of these tables have a number in the wrong place. A box without numbers,
        # such as a list of abbreviations, has none to check.
        region["_text_layer_table_doubtful"] = has_number_column(rebuilt.grid)
        _accept(region)
        region["_text_layer_table"] = True
        region["_text_layer_kind"] = "table_rebuilt"
        if table_stats is not None:
            table_stats["rebuilt"] += 1
        return "filled"
    read_box = bbox
    if label in _CAPTION_LABELS:
        read_box = _snapped_caption_box(page, bbox, page_regions) or bbox
    text = _read_text(page, read_box)
    if "\x02" in text or "\u00ad" in text:
        text = _resolve_region_hyphens(text, label, page.records, page.links, page.document_words)
    if not text.strip():
        return "empty"
    is_formula = label in _FORMULA_LABELS or _region_task(region) == "formula"
    text, dropped, inside = _drop_private_use(text)
    region.pop("_private_use_dropped", None)
    region.pop("_private_use_inside", None)
    region.pop("_text_layer_formula_plain", None)
    if dropped:
        region["_private_use_dropped"] = dropped
        region["_private_use_inside"] = inside
    if not text.strip():
        return "empty"
    min_chars = (
        _FORMULA_MIN_CHARS
        if is_formula or label == "formula_number"
        else _SHORT_NATIVE_TEXT_MIN_CHARS
    )
    if len(text.strip()) < min_chars:
        return "empty"
    if is_formula:
        # B10: always stash the plain reading so downstream specialists/fallbacks can
        # verify against it even when the formula is downgraded to unread.
        region["_text_layer_formula_plain"] = text.strip()
        if dropped:
            # In math fonts, private-use code points are commonly operators/symbols;
            # silently dropping them corrupts the equation. Downgrade to unread.
            region["_native_gate"] = "pua_math_glyph"
            return "rejected"
    region.pop("_unmapped_glyphs", None)
    if not _is_native_text_usable(text, min_printable_ratio):
        # A formula stays unread: its control characters are usually math symbols.
        marked, unmapped = (text, 0) if is_formula else _mark_unmapped_glyphs(text)
        # The other gates judge the text around the marks, which are not its own fault.
        if not unmapped or not _is_native_text_usable(
            marked.replace(_UNMAPPED_GLYPH, "", unmapped), min_printable_ratio
        ):
            region["_native_gate"] = "usability"
            return "rejected"
        text = marked
        region["_unmapped_glyphs"] = unmapped
    _accept(region)
    region.pop("_styled", None)
    if is_formula:
        # Plain text: the parser keeps it as printed, without LaTeX.
        text = text.strip()
        region["_formula_source"] = "text_layer"
        region["_text_layer_kind"] = "formula_plain"
    elif label in STYLED_LABELS and getattr(page, "char_styles", None):
        styled = styled_text_in_box(
            page.records,
            page.char_styles,
            *_normalized_bbox_to_pdf_points(list(read_box), page.crop_box, page.rotation),
            others=page.text_boxes,
        )
        if styled is not None:
            region["_styled"] = styled
    region["content"] = text
    return "filled"


def _only_artwork_is_missing(
    page: _PageText, prose: list[dict[str, Any]], covered: list[bool]
) -> bool:
    """Are all the missing text boxes inside the artwork of a page with a caption or a paragraph?

    The layout detector can give each panel, axis or legend of a figure its own text
    box. The letters in a bitmap have no text layer, and neither have those that a
    drawing holds as outlines. A page without any image is no scan, whatever is missing
    there. A printed caption, or a paragraph longer than a stamp, anchors the page. The
    white margin of an image can reach below its caption. A stamp over a scan or one
    missing paragraph outside the artwork must still fail the coverage gate.
    """
    from bibr.ocr.native_text import (
        _coverage_qualifies,
        _image_coverage_from_boxes,
        _pdf_points_to_normalized_bbox,
    )

    if (
        page.ocr_layer
        or page.image_boxes is None
        or _coverage_qualifies(_image_coverage_from_boxes(page.image_boxes, page.crop_box))
    ):
        return False
    images = [
        _pdf_points_to_normalized_bbox(b, page.crop_box, page.rotation) for b in page.image_boxes
    ]
    anchored = False
    for region, hit in zip(prose, covered, strict=True):
        if hit:
            text = region.get("content") or ""
            anchored |= bool(_CAPTION_START_RE.match(text)) or len(text) >= _LONGER_THAN_A_STAMP
            continue
        x0, y0, x1, y1 = region["bbox_2d"][:4]
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        if images and not any(
            left <= x <= right and top <= y <= bottom for left, top, right, bottom in images
        ):
            return False
    return anchored


def _is_mostly_a_table(
    regions: list[dict[str, Any]],
    outcomes: dict[int, str],
    prose: list[dict[str, Any]],
    covered: list[bool],
) -> bool:
    """Do the tables that were read fill more of the page than the text boxes without a letter?

    A table that fills a page often leaves a single box of text beside it, and that one
    can be empty: a line number, or a box that the layout model put on the margin. A
    scanned page has no table that could be read.
    """
    from bibr.ocr.text_layer_quality import _area

    read = sum(
        _area(region["bbox_2d"][:4])
        for region in regions
        if _region_task(region) == "table" and outcomes.get(id(region)) == "filled"
    )
    return read > sum(
        _area(region["bbox_2d"][:4]) for region, hit in zip(prose, covered, strict=True) if not hit
    )


def _judge(
    page: _PageText,
    regions: list[dict[str, Any]],
    outcomes: dict[int, str],
) -> PageGateResult:
    """Gate one page whose readable regions *outcomes* records."""
    from bibr.ocr.text_layer_quality import (
        PageGateResult,
        _area,
        covered_regions,
        judge_page,
        lexical_profile,
    )
    from bibr.scan.page_kind import _TEXT_LABELS

    prose = [r for r in regions if r.get("label") in _TEXT_LABELS and r.get("bbox_2d")]
    if not page.char_count:
        # A page with nothing to read (a full-page figure) loses nothing.
        readable = any(_region_task(r) not in _UNREAD_TASKS for r in regions)
        return PageGateResult("no_text_layer" if readable else None)
    if page.invisible:
        return PageGateResult("invisible_ocr_layer")
    prose_boxes: list[Box] = []
    for region in prose:
        x0, y0, x1, y1 = region["bbox_2d"][:4]
        prose_boxes.append((float(x0), float(y0), float(x1), float(y1)))
    glyph_boxes: list[Box] | np.ndarray | None = page._coverage_boxes
    if glyph_boxes is None:
        glyph_boxes = [box for _, box in page.glyphs if 0 <= box[0] <= 1000 and 0 <= box[1] <= 1000]
    covered = covered_regions(prose_boxes, glyph_boxes)
    total_area = sum(_area(box) for box in prose_boxes)
    coverage = (
        sum(_area(box) for box, hit in zip(prose_boxes, covered, strict=True) if hit) / total_area
        if total_area > 0
        else None
    )
    region_coverage = sum(covered) / len(covered) if covered else None
    read = [id(r) for r in prose if outcomes.get(id(r)) in ("filled", "rejected")]
    rejected = sum(1 for key in read if outcomes.get(key) == "rejected")
    lexical = lexical_profile(
        str(r.get("content") or "") for r in prose if outcomes.get(id(r)) == "filled"
    )
    verdict = judge_page(
        coverage=coverage,
        rejected_regions=rejected,
        read_regions=len(read),
        lexical=lexical,
        region_coverage=region_coverage,
    )
    if verdict.reason == "low_coverage" and (
        _is_mostly_a_table(regions, outcomes, prose, covered)
        or _only_artwork_is_missing(page, prose, covered)
    ):
        # Keep the original coverage diagnostics. The lexical and corruption
        # checks still apply and each empty box is reported as unread.
        quality = judge_page(
            coverage=None, rejected_regions=rejected, read_regions=len(read), lexical=lexical
        )
        return PageGateResult(quality.reason, verdict.metrics)
    return verdict


def _page_ranges(numbers: Sequence[int]) -> str:
    """``pages 1-4, 7``: sorted page numbers with runs folded."""
    ordered = sorted(set(numbers))
    runs: list[tuple[int, int]] = []
    for number in ordered:
        if runs and number == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], number)
        else:
            runs.append((number, number))
    listed = ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)
    return f"page{'s' if len(ordered) != 1 else ''} {listed}"


def _blank(region: dict[str, Any], *, keep_table_rescue: bool = False) -> None:
    rescue_meta = region.get("_text_layer_table_tsr_meta") if keep_table_rescue else None
    keep_rescue = (
        isinstance(rescue_meta, dict)
        and bool(rescue_meta.get("rescue_candidate"))
        and bool(rescue_meta.get("words_turned"))
        and bool(rescue_meta.get("crop_bbox"))
        and region.get("_native_gate") != "usability"
    )
    region["content"] = ""
    region.pop("_styled", None)
    region.pop("_native_text_used", None)
    region.pop("_formula_source", None)
    region.pop("_text_layer_table", None)
    region.pop("_text_layer_table_rows", None)
    region.pop("_text_layer_table_header_rows", None)
    region.pop("_text_layer_table_doubtful", None)
    region.pop("_text_layer_table_tsr_meta", None)
    if keep_rescue:
        region["_text_layer_table_tsr_meta"] = rescue_meta
    region["_text_layer_kind"] = "unread"
    region["_text_layer_unread"] = True


def _document_words(doc: Any, page_indices: Sequence[int]) -> Mapping[str, int]:
    """The words the pages print, to settle the line-end hyphens of each page by.

    They are counted before the first page is read, in PDFium's own text of the pages:
    reading every page twice as the regions need it would double the time, and keeping
    all pages would take gigabytes in a long scan.
    """
    from bibr.input.consolidate_text import count_printed_words
    from bibr.ocr.native_text import open_text_page
    from bibr.ocr.utils import pdfium_lock

    texts: list[str] = []
    for page_index in page_indices:
        with pdfium_lock:
            page = doc[page_index]
            try:
                textpage = open_text_page(page)
                try:
                    texts.append(textpage.get_text_range())
                finally:
                    textpage.close()
            finally:
                page.close()
    return count_printed_words("\n".join(texts))


def read_text_layer(
    pdf_bytes: bytes,
    layout_results: list[list[dict[str, Any]]],
    *,
    page_indices: Sequence[int] | None = None,
    min_printable_ratio: float = 0.85,
    read_ocr_layer: bool = False,
) -> TextLayerRead:
    """Fill every region OCR would read from the PDF text layer, page-gated.

    *layout_results* is not modified: the filled copy is returned with each
    page's verdict and the file's warnings. Regions the native-text pass
    already filled keep their text. *read_ocr_layer* also reads the embedded
    OCR layer of a scanned page (see :func:`_load_page`); such a page passes
    the same gate as printed text and is named in a
    ``TEXT_LAYER_OCR_LAYER_READ`` warning.
    """
    import pypdfium2

    from bibr.ocr.utils import pdfium_lock

    layouts = deepcopy(layout_results)
    indices = list(page_indices) if page_indices is not None else list(range(len(layouts)))
    result = TextLayerRead(layout_results=layouts, pages=[], warnings=[])

    with pdfium_lock:
        doc = pypdfium2.PdfDocument(pdf_bytes)
    try:
        document_words = _document_words(doc, indices[: len(layouts)])
        for slot, page_index in enumerate(indices):
            if slot >= len(layouts):
                break
            has_tables = _reads_a_table(layouts[slot])
            with pdfium_lock:
                page = _load_page(
                    doc,
                    page_index,
                    read_ocr_layer=read_ocr_layer,
                    defer_lines=True,
                    include_ruling_lines=has_tables,
                )
            page.document_words = document_words
            page._materialize(need_chars=has_tables)
            regions = layouts[slot]
            verdict = _read_page(page, regions, result, min_printable_ratio=min_printable_ratio)
            result.pages.append(verdict)
            if page.ocr_layer and verdict.ok:
                result.ocr_layer_pages.append(page_index + 1)
    finally:
        with pdfium_lock:
            doc.close()
    return _finish_read(result)


class TextLayerStream:
    """:func:`read_text_layer` done page by page inside ``inspect_pdf``'s own walk.

    ``inspect_pdf`` hands over each page's open text page, with the char
    records and chars it read from it, once the native pass is done with the
    page's regions, so the PDF is not opened, stripped and read a second time.
    :meth:`finish` returns what :func:`read_text_layer` would return for the
    inspection's layout, or None when any page could not be read here; the
    caller then reads the text layer the usual way, which fails or succeeds
    as it always did. With *captions_only* it reads what a run with an OCR model
    takes from the text layer (:func:`_read_captions`).
    """

    def __init__(
        self,
        page_indices: Sequence[int] | None,
        *,
        min_printable_ratio: float = 0.85,
        read_ocr_layer: bool = False,
        captions_only: bool = False,
    ) -> None:
        self._indices = list(page_indices) if page_indices is not None else None
        self._min_printable_ratio = min_printable_ratio
        self._read_ocr_layer = read_ocr_layer
        self._captions_only = captions_only
        self._read: dict[int, list[dict[str, Any]]] = {}
        self._pending: list[tuple[int, int, _PageText, list[dict[str, Any]], bool]] = []
        self._result = TextLayerRead(layout_results=[], pages=[], warnings=[])
        self._failed = False

    def add_page(
        self,
        slot: int,
        page: Any,
        textpage: Any,
        page_index: int,
        crop_box: tuple[float, float, float, float],
        rotation: int,
        regions: list[dict[str, Any]],
        *,
        records: list[tuple[str, float, float, bool]] | None = None,
        chars: list[tuple[str, tuple[float, float, float, float]]] | None = None,
        page_cache: PageTextCache | None = None,
        copy_regions: bool = True,
        links: Any = None,
    ) -> None:
        """Capture detached PDFium data for one page under the caller's PDFium lock.

        Pure-Python layout coordinate projection, region filling, table
        rebuilding, and page gating are deferred to :meth:`process_pending`
        (called by ``inspect_pdf`` after releasing ``pdfium_lock``, or lazily
        by :meth:`finish`). *regions* are never modified.
        """
        if self._failed:
            return
        expected = len(self._read) + len(self._pending)
        if slot != expected or (self._indices is not None and self._indices[slot] != page_index):
            self._failed = True
            return
        try:
            has_tables = self._has_tables_to_read(regions)
            text = _page_text(
                page,
                textpage,
                page_index,
                crop_box,
                rotation,
                read_ocr_layer=self._read_ocr_layer,
                records=records,
                chars=chars,
                page_cache=page_cache,
                defer_lines=True,
                include_ruling_lines=has_tables,
                links=links,
            )
            if page_cache is not None and "image_boxes" in page_cache:
                text.image_boxes = page_cache["image_boxes"]
            stored_regions = deepcopy(regions) if copy_regions else regions
        except Exception:  # noqa: BLE001 - the caller reads the text layer again
            logger.debug("Streamed text-layer read failed on page %d", page_index, exc_info=True)
            self._failed = True
            return
        self._pending.append((slot, page_index, text, stored_regions, copy_regions))

    def _has_tables_to_read(self, regions: list[dict[str, Any]]) -> bool:
        return not self._captions_only and _reads_a_table(regions)

    def process_pending(
        self,
        broken_lines_by_slot: dict[int, list[Any]] | None = None,
        document_words: Mapping[str, int] | None = None,
    ) -> None:
        """Run the deferred pure-Python text-layer reading & gating outside ``pdfium_lock``.

        *document_words* are the words of all pages, to settle line-end hyphens by.
        """
        if self._failed or not self._pending:
            self._pending.clear()
            return
        pending = self._pending
        self._pending = []
        # Release each page's records before projecting the next page.
        pending.reverse()
        while pending:
            slot, page_index, text, regions, already_copied = pending.pop()
            text.document_words = document_words
            try:
                broken_lines = (
                    broken_lines_by_slot.get(slot) if broken_lines_by_slot is not None else None
                )
                text._materialize(
                    broken_lines=broken_lines, need_chars=self._has_tables_to_read(regions)
                )
                copied = regions if already_copied else deepcopy(regions)
                if self._captions_only:
                    verdict = _read_captions(
                        text, copied, min_printable_ratio=self._min_printable_ratio
                    )
                else:
                    verdict = _read_page(
                        text, copied, self._result, min_printable_ratio=self._min_printable_ratio
                    )
            except Exception:  # noqa: BLE001 - the caller reads the text layer again
                logger.debug(
                    "Streamed text-layer read failed on page %d", page_index, exc_info=True
                )
                self._failed = True
                return
            self._read[slot] = copied
            self._result.pages.append(verdict)
            if text.ocr_layer and verdict.ok:
                self._result.ocr_layer_pages.append(page_index + 1)

    def finish(self, layout_results: list[list[dict[str, Any]]]) -> TextLayerRead | None:
        """The read of *layout_results* (the inspection's), or None to read it again."""
        self.process_pending()
        indices = self._indices if self._indices is not None else range(len(layout_results))
        if self._failed or len(self._read) != min(len(indices), len(layout_results)):
            return None
        self._result.layout_results = [
            self._read[slot] if slot in self._read else deepcopy(regions)
            for slot, regions in enumerate(layout_results)
        ]
        self._failed = True  # a stream is finished once
        return _finish_read(self._result)


_LIGATURE_CANDIDATES: tuple[str, ...] = ("ff", "fi", "fl", "ffi", "ffl", "ft", "st")
_CLEAN_ALPHA_WORD_RE = re.compile(
    r"(?<![A-Za-zÀ-ÖØ-öø-ÿ\ufffd])([A-Za-zÀ-ÖØ-öø-ÿ]{4,})(?![A-Za-zÀ-ÖØ-öø-ÿ\ufffd])"
)
_UNMAPPED_WORD_RE = re.compile(
    r"[A-Za-zÀ-ÖØ-öø-ÿ]*\ufffd[A-Za-zÀ-ÖØ-öø-ÿ]*(?:\ufffd[A-Za-zÀ-ÖØ-öø-ÿ]*)*"
)


def _recover_unmapped_ligatures(result: TextLayerRead) -> int:
    """Recover unmapped Latin ligatures (U+FFFD) using the same document's clean vocabulary.

    Many PDF display fonts (especially title/heading fonts) omit ToUnicode CMap
    entries for Latin ligatures (``ff``, ``fi``, ``fl``, ``ffi``, ``ffl``, ``ft``,
    ``st``) while the body font prints the exact same words cleanly (e.g. title
    ``e\ufffdect`` / ``self-e\ufffdcacy`` while body prints ``effect`` / ``efficacy``).

    A token containing 1–2 U+FFFD marks and at least two real letters is repaired
    only when substituting standard ligatures yields **exactly one** candidate
    word (length >= 4) that appears cleanly elsewhere in the same document. This
    is 100% print-grounded, language-agnostic, and never guesses from an external
    dictionary.
    """
    if result.unmapped_glyphs <= 0 or not result.layout_results:
        return 0

    clean_vocab: set[str] = set()
    for page_regions in result.layout_results:
        for region in page_regions:
            if region.get("_text_layer_table"):
                continue
            content = region.get("content")
            if not content or not isinstance(content, str):
                continue
            for m in _CLEAN_ALPHA_WORD_RE.finditer(content):
                clean_vocab.add(m.group(1).casefold())
    if not clean_vocab:
        return 0

    def _resolve_token(tok: str, at_sentence_start: bool) -> str | None:
        marks = tok.count(_UNMAPPED_GLYPH)
        if marks == 0 or marks > 2:
            return None
        alphas = [ch for ch in tok if ch.isalpha()]
        if len(alphas) < 2:
            return None
        all_upper = all(ch.isupper() for ch in alphas)
        parts = tok.split(_UNMAPPED_GLYPH)
        low_parts = [p.casefold() for p in parts]

        matches: list[tuple[str, ...]] = []
        if marks == 1:
            p0, p1 = low_parts
            for lig in _LIGATURE_CANDIDATES:
                cand = p0 + lig + p1
                if len(cand) >= 4 and cand in clean_vocab:
                    matches.append((lig,))
        else:
            p0, p1, p2 = low_parts
            for lig1 in _LIGATURE_CANDIDATES:
                for lig2 in _LIGATURE_CANDIDATES:
                    cand = p0 + lig1 + p1 + lig2 + p2
                    if len(cand) >= 4 and cand in clean_vocab:
                        matches.append((lig1, lig2))
                        if len(matches) > 1:
                            return None
        if len(matches) != 1:
            return None

        chosen = matches[0]
        out: list[str] = []
        for idx, lig in enumerate(chosen):
            out.append(parts[idx])
            if all_upper:
                rep = lig.upper()
            elif idx == 0 and not parts[0] and at_sentence_start:
                rep = lig[0].upper() + lig[1:]
            else:
                rep = lig
            out.append(rep)
        out.append(parts[-1])
        return "".join(out)

    recovered_total = 0
    for page_regions in result.layout_results:
        for region in page_regions:
            if region.get("_text_layer_table"):
                continue
            content = region.get("content")
            if not content or not isinstance(content, str) or _UNMAPPED_GLYPH not in content:
                continue
            reg_recovered = 0

            def _sub(m: re.Match[str], _content: str = content) -> str:
                nonlocal reg_recovered
                tok = m.group(0)
                prefix = _content[: m.start()].rstrip()
                at_start = not prefix or prefix[-1] in ".!?\n"
                fixed = _resolve_token(tok, at_start)
                if fixed is None:
                    return tok
                reg_recovered += tok.count(_UNMAPPED_GLYPH)
                return fixed

            new_content = _UNMAPPED_WORD_RE.sub(_sub, content)
            if reg_recovered:
                region["content"] = new_content
                prev_unmapped = int(region.get("_unmapped_glyphs") or 0)
                if prev_unmapped:
                    region["_unmapped_glyphs"] = max(0, prev_unmapped - reg_recovered)
                recovered_total += reg_recovered

    if recovered_total:
        result.unmapped_glyphs = max(0, result.unmapped_glyphs - recovered_total)
    return recovered_total


def _finish_read(result: TextLayerRead) -> TextLayerRead:
    """Add the file's warnings to a read whose pages are all done."""
    _recover_unmapped_ligatures(result)
    if result.ocr_layer_pages:
        result.warnings.append(
            ProcessingWarning(
                WarningCode.TEXT_LAYER_OCR_LAYER_READ,
                f"{len(result.ocr_layer_pages)} scanned page(s) were read from the OCR text "
                f"layer the PDF carries ({_page_ranges(result.ocr_layer_pages)}), not by an "
                "OCR model",
            )
        )
    if result.tables_rebuilt:
        result.warnings.append(
            ProcessingWarning(
                WarningCode.TEXT_LAYER_TABLE_REBUILT,
                f"{result.tables_rebuilt} table(s) were rebuilt from the positions of the "
                "words on the page, not read by a table model",
            )
        )
    if result.formulas_read:
        result.warnings.append(
            ProcessingWarning(
                WarningCode.TEXT_LAYER_FORMULA_TEXT,
                f"{result.formulas_read} formula region(s) were read from the PDF text layer "
                "as plain text, not LaTeX",
            )
        )
    if result.private_use_dropped:
        result.warnings.append(
            ProcessingWarning(
                WarningCode.TEXT_LAYER_PRIVATE_USE_DROPPED,
                f"{result.private_use_dropped} private-use code point(s) (publisher icons or "
                "unmapped glyphs) were dropped from the PDF text layer"
                + (
                    f"; {result.private_use_inside} sat next to a letter or digit, where "
                    "the glyph may have stood for one (a ligature, a minus sign, a degree sign)"
                    if result.private_use_inside
                    else ""
                ),
            )
        )
    unmapped_warning = _unmapped_glyph_warning(result.unmapped_glyphs)
    if unmapped_warning is not None:
        result.warnings.append(unmapped_warning)
    return result


_COI_LINE = re.compile(r"(?im)^[ \t]*(?:competing interests?|conflicts? of interest):[ \t]*\S")
_GRANT_LINE = re.compile(
    r"(?im)^[ \t]*(?:grant information|funding(?: information)?|financial support):[ \t]*\S"
)
_GRANT_NUMBER = re.compile(r"(?i)\b(?:grant|award)\s+(?:no\.?|number|#)\s*[:#]?\s*[\w-]*\d")


def _recover_declarations(page: _PageText, regions: list[dict[str, Any]]) -> None:
    """Keep author declarations that layout boxed as asides or one uncaptioned image."""
    from bibr.scan.page_kind import _TEXT_LABELS

    prose = [r for r in regions if r.get("label") in _TEXT_LABELS]
    declaration = None
    for aside in reversed(regions):
        if aside.get("label") != "aside_text":
            continue
        box = aside.get("bbox_2d")
        if (
            not box
            or len(box) < 4
            or any(_centre_in(box, r["bbox_2d"]) for r in prose if r.get("bbox_2d"))
        ):
            continue
        text = _read_text(page, box).strip()
        # A grant statement carried from the previous page can start in
        # mid-sentence above the competing-interests statement.
        grant_tail = (
            declaration is not None
            and abs(box[0] - declaration[0]) <= 25
            and 0 <= declaration[1] - box[3] <= 25
            and _GRANT_NUMBER.search(text)
        )
        if _COI_LINE.match(text) or _GRANT_LINE.match(text) or grant_tail:
            aside.update(label="text", task_type="text")
            prose.append(aside)
            declaration = box

    if prose:
        return
    images = [r for r in regions if r.get("label") == "image"]
    if len(images) != 1:
        return
    image = images[0]
    bbox = image.get("bbox_2d")
    if not bbox or len(bbox) < 4 or _region_task(image) != "skip":
        return
    # Require a labelled author block and both declarations on separate
    # lines. A graphic about conflicts or grant funding is still a figure.
    text = _read_text(page, bbox).strip()
    if (
        re.match(
            r"(?i)(?:corresponding authors?|correspondence|author (?:roles|contributions)):[ \t]*\S",
            text,
        )
        and _COI_LINE.search(text)
        and _GRANT_LINE.search(text)
    ):
        image.update(label="text", task_type="text")


# What layout boxes as a table and is none: a list under the heading
# "Abbreviations", a list of the paper's additional files
# ("Supplementary Material 1"), and the first page's box with the address for
# correspondence.
_LIST_HEADING_RE = re.compile(
    r"(?i)(?:list of )?(?:abbreviations|acronyms)(?: and (?:abbreviations|acronyms))?(?: used)?:?"
)
_ADDITIONAL_FILES_RE = re.compile(
    r"(?i)(?:(?:supplementary (?:material|file|information|data)|additional file) S?\d{1,2}[.:]?\s*){2,}"
)
_ADDRESS_LINE_RE = re.compile(
    r"(?i)(?:address for )?(?:correspondence(?: to| address)?|corresponding authors?)\s*:\s*\S"
)
# Two lines start at one left edge if they start this close, in 0..1000 layout space.
_LEFT_EDGE_TOL = 10.0


def _read_boxed_text(page: _PageText, regions: list[dict[str, Any]]) -> None:
    """Read a list of abbreviations or additional files, or an address box, as text.

    Publishers mark these up as a glossary, links and an author note, not as
    tables. The text layer has them line by line, where a table reader has to
    find the rows again and often runs lines together. Each entry of a list
    becomes a region of its own.
    """
    for region in list(regions):
        box = region.get("bbox_2d")
        if _region_task(region) != "table" or not box or len(box) < 4:
            continue
        lines = sorted(
            (line for line in page.lines if box[0] <= (line[1][0] + line[1][2]) / 2 <= box[2]),
            key=lambda line: line[1][1],
        )
        printed = [text.strip() for text, line, _size in lines if _centre_in(line, box)]
        if page.index == 0 and any(map(_ADDRESS_LINE_RE.match, printed)):
            region.update(label="text", task_type="text")
        elif _ADDITIONAL_FILES_RE.fullmatch("\n".join(printed)):
            _part_into_entries(regions, region, lines)
        elif heading := _list_heading(lines, box):
            region["bbox_2d"] = [box[0], max(box[1], heading[3]), box[2], box[3]]
            _title_list(page, regions, region, heading)
            _part_into_entries(regions, region, lines)


def _part_into_entries(
    regions: list[dict[str, Any]],
    region: dict[str, Any],
    lines: Sequence[tuple[str, tuple[float, float, float, float], float]],
) -> None:
    """Replace a list's box by one text region per entry.

    An entry starts with a line at the list's left edge. A line that starts
    further right is its meaning, or the rest of it.
    """
    x0, y0, x1, y1 = region["bbox_2d"][:4]
    inside = [line for _text, line, _size in lines if _centre_in(line, region["bbox_2d"])]
    left = min((line[0] for line in inside), default=x0)
    starts = [line[1] for line in inside if line[0] <= left + _LEFT_EDGE_TOL]
    tops = [y0, *starts[1:], y1]
    k = next(k for k, other in enumerate(regions) if other is region)
    regions[k : k + 1] = [
        {
            **region,
            "label": "text",
            "task_type": "text",
            "bbox_2d": [x0, top, x1, bottom],
            "_list_entry": True,
        }
        for top, bottom in pairwise(tops)
    ]


def _title_list(
    page: _PageText,
    regions: list[dict[str, Any]],
    region: dict[str, Any],
    heading: tuple[float, float, float, float],
) -> None:
    """Make the heading over a list a title region, unless another text holds it."""
    title = {"label": "paragraph_title", "task_type": "text"}
    for other in regions:
        if (
            other is not region
            and _region_task(other) not in _UNREAD_TASKS
            and other.get("bbox_2d")
            and _centre_in(heading, other["bbox_2d"])
        ):
            if _LIST_HEADING_RE.fullmatch(_read_text(page, other["bbox_2d"]).strip()):
                other.update(title)
            return
    x0, y0, x1, y1 = heading
    k = next(k for k, other in enumerate(regions) if other is region)
    regions.insert(k, {**title, "bbox_2d": [x0 - 1.0, y0 - 1.0, x1 + 1.0, y1 + 1.0]})


def _list_heading(
    lines: list[tuple[str, tuple[float, float, float, float], float]], box: Sequence[float]
) -> tuple[float, float, float, float] | None:
    """The heading "Abbreviations" right over a table's box, or its first line.

    None for a numbered table: the words under "Table 1" or a caption of a few
    lines are its title or the name of a column, as are words with others beside
    them in the box.
    """
    for k, (text, line, _size) in enumerate(lines):
        height = line[3] - line[1]
        if not _LIST_HEADING_RE.fullmatch(text.strip()) or abs(line[3] - box[1]) > 2 * height:
            continue
        beside = _centre_in(line, box) and any(
            other is not line and other[1] < (line[1] + line[3]) / 2 < other[3]
            for _text, other, _other_size in lines
        )
        captioned = any(
            _CAPTION_START_RE.match(above) and line[1] - other[3] <= 6 * height
            for above, other, _other_size in lines[max(0, k - 4) : k]
        )
        return None if beside or captioned else line
    return None


# A caption stands this close to its table, in 0..1000 layout space.
_CAPTION_MAX_GAP = 30.0


def _separate_table_captions(
    page: _PageText, regions: list[dict[str, Any]], min_printable_ratio: float
) -> None:
    """Keep a labelled line boxed with its table out of both the grid and the table crop."""
    from bibr.ocr.native_text import _attach_bbox_pdf_pts
    from bibr.ocr.text_layer_tables import header_below_title, ruling_lines_in_box
    from bibr.structure.float_labels import is_bare_label, opening_label

    for table in list(regions):
        box = table.get("bbox_2d")
        if _region_task(table) != "table" or not box or len(box) < 4 or table.get("content"):
            continue
        first = min(
            (line for line in page.lines if _centre_in(line[1], box)),
            key=lambda line: line[1][1],
            default=None,
        )
        if not first or not opening_label(first[0], "table") or is_bare_label(first[0], "table"):
            continue
        text, line, _size = first
        if _continues_prose(page, line, regions):
            continue
        # Another box may already own the line, or a separately captioned
        # table may itself list other tables in its first column.
        if any(
            other is not table
            and (bounds := other.get("bbox_2d"))
            and (
                _centre_in(line, bounds)
                or (
                    other.get("label") in _CAPTION_LABELS
                    and bounds[0] < box[2]
                    and bounds[2] > box[0]
                    and max(box[1] - bounds[3], bounds[1] - box[3]) <= _CAPTION_MAX_GAP
                    and opening_label(_read_text(page, bounds), "table")
                )
            )
            for other in regions
        ):
            continue
        chars = _collect_table_chars(page.chars, x0=box[0], y0=box[1], x1=box[2], y1=box[3])
        header = header_below_title(
            chars, _page_aspect(page), ruling_lines_in_box(page.ruling_lines, box)
        )
        if header is None or not 0 < header - line[3] <= _CAPTION_MAX_GAP:
            continue
        cut = (line[3] + header) / 2
        title = [line[0] - 1, line[1] - 1, line[2] + 1, line[3] + 1]
        if any(
            ch.strip() and (y0 + y1) / 2 < cut and not _centre_in((x0, y0, x1, y1), title)
            for ch, x0, y0, x1, y1 in chars
        ):
            continue
        caption: dict[str, Any] = {"label": "figure_title", "task_type": "text", "bbox_2d": title}
        if (
            _fill_region(page, caption, min_printable_ratio=min_printable_ratio) != "filled"
            or caption["content"].split() != text.split()
        ):
            continue
        table["bbox_2d"] = [box[0], cut, box[2], box[3]]
        if "_bbox_pdf_pts" in table:
            _attach_bbox_pdf_pts(page.crop_box, [caption, table], page.rotation)
        regions.insert(next(i for i, region in enumerate(regions) if region is table), caption)


def _split_tables_at_captions(page: _PageText, regions: list[dict[str, Any]]) -> None:
    """Part a table's box where a caption beside it names the next table.

    A caption in the margin column starts beside the top of its table. Where a
    second one with another label stands beside the same box, layout took two
    tables as one. The cut goes through the blank band over the row beside it.
    A caption right over or under another table is that table's.
    """
    from bibr.structure.float_labels import opening_label

    tables = [r["bbox_2d"] for r in regions if _region_task(r) == "table" and r.get("bbox_2d")]
    for table in list(regions):
        box = table.get("bbox_2d")
        if _region_task(table) != "table" or not box or len(box) < 4:
            continue
        beside = sorted(
            (other[1], label)
            for region in regions
            if _region_task(region) not in _UNREAD_TASKS | {"table"}
            and (other := region.get("bbox_2d"))
            and (other[0] >= box[2] or other[2] <= box[0])
            and other[1] < box[3]
            and other[3] > box[1]
            and not any(
                own[0] < other[2]
                and own[2] > other[0]
                and max(own[1] - other[3], other[1] - own[3]) <= _CAPTION_MAX_GAP
                for own in tables
            )
            and (label := opening_label(_read_text(page, other), "table"))
        )
        rows = sorted(line[1::2] for _text, line, _size in page.lines if _centre_in(line, box))
        for (_top, before), (top, label) in pairwise(beside):
            above = max((y1 for y0, y1 in rows if (y0 + y1) / 2 < top), default=None)
            below = min((y0 for y0, y1 in rows if (y0 + y1) / 2 >= top), default=None)
            if label == before or above is None or below is None or below <= above:
                continue
            gaps = (b0 - a1 for (_a0, a1), (b0, _b1) in pairwise(rows) if b0 > a1)
            if below - above < 2 * median(gaps):
                continue
            cut = (above + below) / 2
            k = next(k for k, region in enumerate(regions) if region is table)
            rest = {**table, "bbox_2d": [box[0], cut, box[2], box[3]]}
            table["bbox_2d"] = [box[0], box[1], box[2], cut]
            regions.insert(k + 1, rest)
            table, box = rest, rest["bbox_2d"]


_SENTENCE_END_RE = re.compile(r"[.!?:;][)\]\"'\u201d\u2019]*\s*$")


def _continues_prose(
    page: _PageText, first: Sequence[float], regions: Sequence[dict[str, Any]]
) -> bool:
    """A line such as 'Table 2. The' may finish a sentence begun in a text box."""
    x0, y0, _, y1 = first
    return any(
        abs(line[0] - x0) <= _LEFT_EDGE_TOL
        and 0 <= y0 - line[3] <= 2 * (y1 - y0)
        and not _SENTENCE_END_RE.search(above)
        and any(
            r.get("label") == "text" and r.get("bbox_2d") and _centre_in(line, r["bbox_2d"])
            for r in regions
        )
        for above, line, _line_size in page.lines
    )


def _box_missed_captions(page: _PageText, regions: list[dict[str, Any]]) -> None:
    """Box a printed caption that layout left out, such as one alone in the margin.

    No region reads its lines, or a side note does, which is not kept. The text
    would be lost and the table or figure beside it would have no label. A line
    that goes on a sentence of running text ("as shown in / Table 2. The") is none.
    """
    from bibr.structure.float_labels import opening_label

    kept = [r for r in regions if r.get("bbox_2d") and r.get("label") != "aside_text"]
    floats = [r for r in kept if _region_task(r) == "table" or r.get("label") in {"image", "chart"}]
    if not floats:
        return
    boxes = [
        (r.get("label") in _CAPTION_LABELS and _snapped_caption_box(page, r["bbox_2d"], regions))
        or r["bbox_2d"]
        for r in kept
    ]
    free = sorted(
        (line for line in page.lines if not any(_centre_in(line[1], box) for box in boxes)),
        key=lambda line: line[1][1],
    )
    for k, (text, first, _size) in enumerate(free):
        if not (opening_label(text, "table") or opening_label(text, "figure")):
            continue
        if _continues_prose(page, first, kept):
            continue
        x0, y0, x1, y1 = first
        for _text, line, _line_size in free[k + 1 :]:
            if abs(line[0] - first[0]) <= _LEFT_EDGE_TOL and 0 <= line[1] - y1 <= 1.5 * (
                line[3] - line[1]
            ):
                x1, y1 = max(x1, line[2]), line[3]
        nearest = min(
            floats,
            key=lambda r: (
                max(r["bbox_2d"][0] - x1, x0 - r["bbox_2d"][2], 0)
                + max(r["bbox_2d"][1] - y1, y0 - r["bbox_2d"][3], 0)
            ),
        )
        box = [x0 - 1.0, y0 - 1.0, x1 + 1.0, y1 + 1.0]
        # A line that runs over a region is a sideways page's, whose lines are mixed up.
        if any(_centre_in(r["bbox_2d"], box) for r in kept):
            continue
        after = y0 >= nearest["bbox_2d"][1]
        regions.insert(
            next(i for i, region in enumerate(regions) if region is nearest) + after,
            {"label": "figure_title", "task_type": "text", "bbox_2d": box},
        )


def _reads_a_table(regions: list[dict[str, Any]]) -> bool:
    """Whether reading *regions* takes the page's glyph boxes and ruling lines.

    True for a table region, and for formula boxes that may turn out to be a
    table's cells (:func:`recover_formula_grid_tables`).
    """
    return any(_region_task(r) == "table" for r in regions) or may_hold_formula_grid(regions)


def _recover_formula_grids_on_page(
    page: _PageText,
    regions: list[dict[str, Any]],
    *,
    min_printable_ratio: float,
    committed: list[FormulaGridProposal],
) -> int:
    """Provisionally validate and commit candidate formula-grid tables on *page*."""
    from bibr.ocr.native_text import _attach_bbox_pdf_pts

    def _validate(candidate: dict[str, Any], provisional_regions: list[dict[str, Any]]) -> bool:
        had_pdf_pts = "_bbox_pdf_pts" in candidate
        outcome = _fill_region(
            page,
            candidate,
            min_printable_ratio=min_printable_ratio,
            page_regions=provisional_regions,
        )
        if outcome != "filled" or not candidate.get("_text_layer_table"):
            return False
        rows = candidate.get("_text_layer_table_rows")
        if not rows or not is_valid_formula_grid_table(rows):
            return False
        if had_pdf_pts:
            _attach_bbox_pdf_pts(page.crop_box, [candidate], page.rotation)
        return True

    return recover_formula_grid_tables(
        regions,
        lambda box: _read_text(page, box),
        page.chars,
        validate=_validate,
        committed=committed,
    )


def _repair_boxes(page: _PageText, regions: list[dict[str, Any]]) -> None:
    """Put right the layout boxes that the lines of the text layer show to be wrong."""
    if page.index < 3:
        _recover_declarations(page, regions)
    _read_boxed_text(page, regions)
    _split_tables_at_captions(page, regions)
    _box_missed_captions(page, regions)


# With an OCR model at hand, a box with less text than this in the text layer is no
# table there, and no caption unless it opens with a label (OCR_NATIVE_TEXT_MIN_CHARS).
_MIN_CHARS_BESIDE_OCR = 20


def _leave_out_drawn_tables(page: _PageText, regions: list[dict[str, Any]]) -> None:
    """Keep the picture of a figure that layout took for a table from the OCR model.

    A forest plot or a flow chart is often boxed as a table. As an image it has no
    text in the text layer, and the nearest caption is a figure's. The model would
    read a table there, and the figure would be missing. Left empty, the box goes to
    the figure of that caption, as on the route without OCR.
    """
    from bibr.structure.float_labels import opening_label

    captions = [
        (region["bbox_2d"], kind)
        for region in regions
        if region.get("_native_text_used") and region.get("bbox_2d")
        for kind in ("figure", "table")
        if opening_label(region.get("content"), kind)
    ]
    if not any(kind == "figure" for _box, kind in captions):
        return

    def distance(a: Sequence[float], b: Sequence[float]) -> float:
        return max(a[0] - b[2], b[0] - a[2], 0) + max(a[1] - b[3], b[1] - a[3], 0)

    for region in regions:
        box = region.get("bbox_2d")
        if _region_task(region) != "table" or not box:
            continue
        if len("".join(_read_text(page, box).split())) >= _MIN_CHARS_BESIDE_OCR:
            continue
        if min(captions, key=lambda caption: distance(caption[0], box))[1] == "figure":
            region["_text_layer_unread"] = True


def _read_captions(
    page: _PageText, regions: list[dict[str, Any]], *, min_printable_ratio: float
) -> TextLayerPage:
    """Read the captions of a page whose tables, figures and formulas an OCR model reads.

    The model sees only what is inside a layout box. The box of a caption often cuts
    off its label ("FIGURE 1" on a line of its own), some captions have no box, and
    a list of abbreviations is boxed as a table. The boxes are put right as on the
    route without OCR. Only the captions, their labels and the text boxes that this
    adds are read: what else the native-text pass left to the model stays with it, and
    so does a caption with a glyph that the text layer has no character for.
    """
    from bibr.ocr.native_text import text_boxes

    before = {id(region): (region, region.get("label")) for region in regions}
    outcomes: dict[int, str] = {}
    if page.char_count and not page.invisible:
        _repair_boxes(page, regions)
        page.text_boxes = text_boxes(regions, page.crop_box, page.rotation)
        for region in regions:
            if _region_task(region) in _UNREAD_TASKS | {"table", "formula"}:
                continue
            if region.get("_native_text_used") and region.get("content"):
                outcomes[id(region)] = "filled"
                continue
            read = dict(region)
            outcomes[id(region)] = _fill_region(
                page, read, min_printable_ratio=min_printable_ratio, page_regions=regions
            )
            label = region.get("label")
            if (
                outcomes[id(region)] == "filled"
                and not read.get("_private_use_dropped")
                and not read.get("_unmapped_glyphs")
                and (
                    before.get(id(region), (None, None))[1] != label
                    or _CAPTION_START_RE.match(read["content"])
                    or (
                        label in _CAPTION_LABELS
                        and len(read["content"].strip()) >= _MIN_CHARS_BESIDE_OCR
                    )
                )
            ):
                region.clear()
                region.update(read)
        _leave_out_drawn_tables(page, regions)
    verdict = _judge(page, regions, outcomes)
    return TextLayerPage(page.index, verdict.ok, verdict.reason, verdict.metrics)


def _read_page(
    page: _PageText,
    regions: list[dict[str, Any]],
    result: TextLayerRead,
    *,
    min_printable_ratio: float,
) -> TextLayerPage:
    if page.char_count and not page.invisible:
        _repair_boxes(page, regions)
        _separate_table_captions(page, regions, min_printable_ratio)
    committed_formula_grids: list[FormulaGridProposal] = []
    if page.char_count and not page.invisible and may_hold_formula_grid(regions):
        _recover_formula_grids_on_page(
            page,
            regions,
            min_printable_ratio=min_printable_ratio,
            committed=committed_formula_grids,
        )
    readable = [r for r in regions if _region_task(r) not in _UNREAD_TASKS]
    outcomes: dict[int, str] = {}
    failed: Counter = Counter()
    failed_ids: set[int] = set()
    if page.char_count and not page.invisible:
        from bibr.ocr.native_text import text_boxes

        page.text_boxes = text_boxes(regions, page.crop_box, page.rotation)
        for region in readable:
            _drop_filled_private_use(region)
            if region.get("_native_text_used") and region.get("content"):
                outcomes[id(region)] = "filled"
                continue
            try:
                outcomes[id(region)] = _fill_region(
                    page,
                    region,
                    min_printable_ratio=min_printable_ratio,
                    page_regions=regions,
                    table_stats=result.table_stats,
                )
            except Exception:  # noqa: BLE001 - a fault in one region must not cost the paper its text
                label = str(region.get("label") or "")
                logger.warning(
                    "Reading a %s region on page %d from the text layer failed",
                    label or "layout",
                    page.index + 1,
                    exc_info=True,
                )
                outcomes[id(region)] = "rejected"
                failed[label] += 1
                failed_ids.add(id(region))
    verdict = _judge(page, regions, outcomes)
    number = page.index + 1
    if failed:
        listed = ", ".join(f"{label} x{count}" for label, count in sorted(failed.items()))
        result.warnings.append(
            ProcessingWarning(
                WarningCode.TEXT_LAYER_READ_ERROR,
                f"page {number}: reading {sum(failed.values())} region(s) from the PDF text "
                f"layer failed inside bibr and they are empty ({listed})",
            )
        )
    if not verdict.ok:
        if committed_formula_grids:
            rollback_formula_grid_proposals(regions, committed_formula_grids)
            readable = [r for r in regions if _region_task(r) not in _UNREAD_TASKS]
        for region in readable:
            if _region_task(region) == "table":
                result.table_stats["page_unusable_dropped"] += 1
            _blank(region)
            result.unread[str(region.get("label") or "")] += 1
        if readable:
            result.warnings.append(
                ProcessingWarning(
                    WarningCode.TEXT_LAYER_PAGE_UNUSABLE,
                    f"page {number}: {_REASON_TEXT.get(verdict.reason or '', verdict.reason)}; "
                    f"its {len(readable)} text region(s) are empty without OCR",
                )
            )
        return TextLayerPage(page.index, False, verdict.reason, verdict.metrics)

    unread_labels: Counter = Counter()
    for region in readable:
        label = str(region.get("label") or "")
        if region.get("_native_text_used") and region.get("content"):
            result.filled[label] += 1
            region.setdefault("_text_layer_kind", "text")
            if region.get("_text_layer_table"):
                result.tables_rebuilt += 1
            if region.get("_formula_source") == "text_layer":
                result.formulas_read += 1
            result.private_use_dropped += int(region.get("_private_use_dropped") or 0)
            result.private_use_inside += int(region.get("_private_use_inside") or 0)
            result.unmapped_glyphs += int(region.get("_unmapped_glyphs") or 0)
        elif id(region) in failed_ids:  # reported above, as bibr's fault and not the PDF's
            region["_text_layer_read_error"] = True
            _blank(region, keep_table_rescue=True)
            if isinstance(region.get("_text_layer_table_tsr_meta"), dict) and region[
                "_text_layer_table_tsr_meta"
            ].get("rescue_candidate"):
                result.table_stats["rescue_candidate"] += 1
            result.unread[label] += 1
        else:
            _blank(region, keep_table_rescue=True)
            if isinstance(region.get("_text_layer_table_tsr_meta"), dict) and region[
                "_text_layer_table_tsr_meta"
            ].get("rescue_candidate"):
                result.table_stats["rescue_candidate"] += 1
            unread_labels[label] += 1
    result.unread.update(unread_labels)
    if unread_labels:
        listed = ", ".join(f"{label} x{count}" for label, count in sorted(unread_labels.items()))
        result.warnings.append(
            ProcessingWarning(
                WarningCode.TEXT_LAYER_REGION_UNREAD,
                f"page {number}: {sum(unread_labels.values())} region(s) have no usable text "
                f"in the PDF text layer and are empty without OCR ({listed})",
            )
        )
    return TextLayerPage(page.index, True, None, verdict.metrics)


# --- Pipeline glue -------------------------------------------------------------


def apply_hybrid_text_layer_read(fs: Any, read: TextLayerRead) -> None:
    """Apply born-digital text-layer regions for hybrid ``--ocr`` / ``--xl`` mode.

    On pages passing the text-layer quality gate (``page.ok``), keeps body text,
    headings, captions, and rebuilt tables from Standard's text-layer reader
    (preserving ``_text_layer_table_tsr_meta`` for AE3-TL), while leaving display
    formulas and unreadable/image regions unfilled so ``OcrStage`` sends them to
    the VLM OCR model. On pages failing the gate (scans, invisible OCR layers,
    broken font encodings), leaves every region unfilled for VLM OCR.
    """
    from dataclasses import replace

    merged_layout: list[list[dict[str, Any]]] = []
    for page_verdict, page_regions in zip(read.pages, read.layout_results, strict=False):
        out_regions: list[dict[str, Any]] = []
        for region in page_regions:
            r = dict(region)
            task = _region_task(r)
            if task in _UNREAD_TASKS:
                out_regions.append(r)
                continue
            raw_label = str(r.get("label") or "")
            label = str(r.get("native_label") or raw_label)
            is_formula = (
                task == "formula" or raw_label in _FORMULA_LABELS or label in _FORMULA_LABELS
            )
            if not page_verdict.ok or is_formula or r.get("_text_layer_unread"):
                for key in (
                    "_native_text_used",
                    "_text_layer_unread",
                    "_text_layer_kind",
                    "_text_layer_table",
                    "_text_layer_table_rows",
                    "_text_layer_table_header_rows",
                    "_text_layer_table_doubtful",
                    "_text_layer_table_tsr_meta",
                    "_tsr_gate",
                    "_formula_source",
                    "_styled",
                ):
                    r.pop(key, None)
                r["content"] = ""
            out_regions.append(r)
        merged_layout.append(out_regions)

    fs.layout_results = merged_layout
    verdicts = {page.index: page for page in read.pages}
    inspection = getattr(fs, "pdf_inspection", None)
    if inspection is not None:
        pages = tuple(
            replace(page, text_layer_ok=verdict.ok, text_layer_reason=verdict.reason)
            if (verdict := verdicts.get(page.index)) is not None
            else page
            for page in inspection.pages
        )
        fs.pdf_inspection = replace(inspection, pages=pages, layout_results=merged_layout)
    fs.page_kinds = None


def apply_text_layer_read(fs: Any, read: TextLayerRead) -> None:
    """Put a read's layout, page verdicts and warnings on a pipeline FileState."""
    from dataclasses import replace

    fs.layout_results = read.layout_results
    verdicts = {page.index: page for page in read.pages}
    inspection = getattr(fs, "pdf_inspection", None)
    if inspection is not None:
        pages = tuple(
            replace(page, text_layer_ok=verdict.ok, text_layer_reason=verdict.reason)
            if (verdict := verdicts.get(page.index)) is not None
            else page
            for page in inspection.pages
        )
        fs.pdf_inspection = replace(inspection, pages=pages, layout_results=read.layout_results)
    # Page classes follow the verdicts; recompute them on next use.
    fs.page_kinds = None
    fs.warnings.extend(read.warnings)
    fs.text_layer_read = True


def _mark_all_unread(fs: Any) -> int:
    count = 0
    for page in fs.layout_results or []:
        for region in page:
            if _region_task(region) in _UNREAD_TASKS:
                continue
            _blank(region)
            count += 1
    return count


def page_verdict_summary(fs: Any) -> str:
    """The page verdicts of a file read from its text layer, in a phrase, or "".

    ``7 of 8 pages: most of its text is corrupt (a broken font encoding)``: how many
    of the judged pages failed, for each reason, so a refusal says whether the file
    is a scan or has a broken font.
    """
    inspection = getattr(fs, "pdf_inspection", None)
    judged = [page for page in getattr(inspection, "pages", ()) if page.text_layer_ok is not None]
    failed = Counter(page.text_layer_reason for page in judged if not page.text_layer_ok)
    return "; ".join(
        f"{count} of {len(judged)} pages: {_REASON_TEXT.get(reason or '', reason)}"
        for reason, count in failed.most_common()
    )


def has_unread_ocr_layer(fs: Any) -> bool:
    """Whether ``OCR_TEXT_LAYER_READ_OCR_LAYER`` would read a page this read left out.

    A page the gate turned down for its invisible text that the native pass
    found to be a scan under a page-sized image. With the option on such a page
    is read, so this is true only when it is unset or off: unset, the layer was
    left unread or turned down in place of a refusal (see
    :func:`_read_ocr_layer_instead`).
    """
    inspection = getattr(fs, "pdf_inspection", None)
    return any(
        page.text_layer_reason == "invisible_ocr_layer" and page.invisible_text_layer
        for page in getattr(inspection, "pages", ())
    )


def note_text_layer_fallback(fs: Any, reason: str | None) -> None:
    """Record on *fs* that OCR could not read it here, once (``OCR_BACKEND_UNAVAILABLE``).

    *reason* is :func:`text_layer_fallback_reason`; None (an explicit
    ``--ocr text-layer`` run) records nothing. Called for every file the
    automatic backend's fallback reads, from the text layer or from the OCR
    cache, so the export says why no OCR model read it.
    """
    if reason is None:
        return
    if any(warning.code == WarningCode.OCR_BACKEND_UNAVAILABLE for warning in fs.warnings):
        return
    fs.warnings.append(
        ProcessingWarning(
            WarningCode.OCR_BACKEND_UNAVAILABLE,
            f"no OCR backend can start on this machine ({reason}); this PDF was read from "
            "its embedded text layer alone (OCR_FALLBACK_TO_TEXT_LAYER=auto)",
        )
    )


def text_layer_stream(fs: Any, settings: GlobalSettings) -> TextLayerStream | None:
    """A stream for ``inspect_pdf`` to read *fs*'s text layer in its own walk, or None.

    None when :func:`read_file_text_layer` would not read the file.
    """
    if getattr(fs, "text_layer_read", False) or not fs.pdf_bytes or fs.layout_results is None:
        return None
    return TextLayerStream(
        getattr(fs, "page_indices", None),
        min_printable_ratio=settings.ocr.native_text_min_printable_ratio,
        read_ocr_layer=settings.ocr.text_layer_read_ocr_layer is True,
    )


def caption_stream(fs: Any, settings: GlobalSettings) -> TextLayerStream | None:
    """A stream that reads *fs*'s captions for a run with an OCR model, or None.

    None when that run takes no text from the text layer (``OCR_NATIVE_TEXT_ENABLED=false``).
    """
    if not settings.ocr.native_text_enabled or not fs.pdf_bytes or fs.layout_results is None:
        return None
    return TextLayerStream(
        getattr(fs, "page_indices", None),
        min_printable_ratio=settings.ocr.native_text_min_printable_ratio,
        captions_only=True,
    )


def apply_captions(layout_results: list[list[dict[str, Any]]], read: TextLayerRead) -> None:
    """Take over the captions of *read*, on the pages whose text layer passed its gate."""
    for slot, page in enumerate(read.pages):
        if page.ok:
            layout_results[slot] = read.layout_results[slot]


# --- A scan's own OCR layer, read rather than refused --------------------------

# Page verdicts that make a page a scan, not a broken font. A file whose failed
# pages all carry one, at least one for an invisible OCR layer, is read from
# that layer instead of being refused (see _read_ocr_layer_instead).
_SCAN_REASONS = frozenset({"invisible_ocr_layer", "no_text_layer", "low_coverage"})


def _text_region_share(layout_results: list[list[dict[str, Any]]]) -> float | None:
    """Share of the regions that count as text and hold some, or None when there are none.

    The share ``OcrStage._check_text_layer_success`` refuses a file under, on
    the layout regions before they become OCR regions.
    """
    from bibr.scan.page_kind import counts_as_text

    needed = filled = 0
    for page in layout_results:
        for region in page:
            # The OCR stage emits no region for an abandoned one.
            if region.get("task_type") == "abandon":
                continue
            if not counts_as_text(str(region.get("label") or "text"), region.get("content")):
                continue
            needed += 1
            filled += bool(str(region.get("content") or "").strip())
    return filled / needed if needed else None


def _refused_for_its_ocr_layer(read: TextLayerRead, threshold: float) -> bool:
    """Whether *read* leaves the file to be refused as a scan, for its OCR layer only."""
    share = _text_region_share(read.layout_results)
    if share is None or share >= threshold:
        return False
    failed = {page.reason for page in read.pages if not page.ok}
    return "invisible_ocr_layer" in failed and failed <= _SCAN_REASONS


def _ocr_layer_texts(read: TextLayerRead) -> list[str]:
    """The region texts of the pages *read* took from the PDF's OCR layer."""
    layer_pages = set(read.ocr_layer_pages)
    return [
        str(region.get("content") or "")
        for page, regions in zip(read.pages, read.layout_results, strict=False)
        if page.index + 1 in layer_pages
        for region in regions
    ]


def _read_ocr_layer_instead(
    fs: Any, settings: GlobalSettings, read: TextLayerRead
) -> tuple[TextLayerRead, str | None]:
    """*read*, or the file read from its scans' OCR layer when *read* would refuse it.

    A scan with the scanner's OCR text under its image (invisible text over a
    page-sized image) has no text this route can read, and the OCR stage
    refuses it (``scan_needs_ocr``) unless ``OCR_TEXT_LAYER_READ_OCR_LAYER``
    is on. Refusing loses the whole paper for want of an OCR model, while the
    layer under the image usually reads well, so a file that would be refused
    for that reason alone, and never for a font with no usable text, is read
    again with the layer. The layer read is kept when it lifts the file over
    the refusal threshold and its words are words
    (:func:`~bibr.ocr.text_layer_quality.lexicon_word_share`); its
    ``TEXT_LAYER_OCR_LAYER_READ`` warning says the text is the PDF's own OCR.
    Called only with the option unset: off keeps the refusal.

    Returns the read to apply and, when the layer was tried and turned down,
    why, for the refusal to say.
    """
    from bibr.ocr.text_layer_quality import MIN_LEXICON_WORD_SHARE, lexicon_word_share

    threshold = settings.ocr.min_success_rate
    if threshold <= 0 or not _refused_for_its_ocr_layer(read, threshold):
        return read, None
    try:
        layer = read_text_layer(
            fs.pdf_bytes,
            fs.layout_results,
            page_indices=fs.page_indices,
            min_printable_ratio=settings.ocr.native_text_min_printable_ratio,
            read_ocr_layer=True,
        )
        words = lexicon_word_share(_ocr_layer_texts(layer), enough=MIN_LEXICON_WORD_SHARE)
    except Exception:  # noqa: BLE001 - the first read stands, and the file is refused
        logger.warning("Reading the OCR layer of a scan failed", exc_info=True)
        return read, None
    if not layer.ocr_layer_pages:
        return read, "no page of it could be read"
    share = _text_region_share(layer.layout_results)
    if share is None or share < threshold:
        return read, f"still leaves too many text regions unread ({share or 0.0:.0%} read)"
    if words is not None and words < MIN_LEXICON_WORD_SHARE:
        return read, f"does not read as words (only {words:.0%} of its words are known words)"
    layer.warnings = [
        ProcessingWarning(
            warning.code,
            f"{warning.message}, because the file would otherwise be refused as a scan "
            "(scan_needs_ocr)",
        )
        if warning.code == WarningCode.TEXT_LAYER_OCR_LAYER_READ
        else warning
        for warning in layer.warnings
    ]
    return layer, None


async def read_file_text_layer(
    fs: Any,
    settings: GlobalSettings,
    *,
    fallback_reason: str | None = None,
    read: TextLayerRead | None = None,
) -> None:
    """Read one file's layout regions from its text layer (no OCR), in place.

    Used by the native-text stage when the run reads the text layer from the
    start, and by the OCR stage for files the automatic backend's fallback
    reaches after their native-text pass. A file read once is not read again.
    *read*, when given, is the file's read already done (a
    :class:`TextLayerStream`'s) and is applied as it is. A file the read would
    leave to be refused for its scans' OCR layer is read from that layer
    instead (:func:`_read_ocr_layer_instead`).
    """
    import asyncio

    if getattr(fs, "text_layer_read", False) or not fs.pdf_bytes or fs.layout_results is None:
        return
    name = getattr(getattr(fs, "path", None), "name", "?")
    note_text_layer_fallback(fs, fallback_reason)
    try:
        if read is None:
            read = await asyncio.to_thread(
                read_text_layer,
                fs.pdf_bytes,
                fs.layout_results,
                page_indices=fs.page_indices,
                min_printable_ratio=settings.ocr.native_text_min_printable_ratio,
                read_ocr_layer=settings.ocr.text_layer_read_ocr_layer is True,
            )
    except Exception:  # noqa: BLE001 - an unreadable layer leaves the regions empty
        logger.warning("Could not read the text layer of %s", name, exc_info=True)
        unread = _mark_all_unread(fs)
        fs.text_layer_read = True
        if unread:
            fs.warnings.append(
                ProcessingWarning(
                    WarningCode.TEXT_LAYER_READ_ERROR,
                    f"reading the PDF text layer failed inside bibr; {unread} region(s) are "
                    "empty without OCR",
                )
            )
        return
    # Unset, not off: OCR_TEXT_LAYER_READ_OCR_LAYER=false keeps the refusal.
    if settings.ocr.text_layer_read_ocr_layer is None:
        selected, fs.text_layer_ocr_layer_refusal = await asyncio.to_thread(
            _read_ocr_layer_instead, fs, settings, read
        )
        read = selected
    apply_text_layer_read(fs, read)
    failed = [page for page in read.pages if not page.ok]
    logger.info(
        "%s: read from the text layer: %d region(s) filled, %d unread, %d of %d page(s) unusable%s",
        name,
        sum(read.filled.values()),
        sum(read.unread.values()),
        len(failed),
        len(read.pages),
        f" ({', '.join(sorted({page.reason or '' for page in failed}))})" if failed else "",
    )
