"""Types shared by PDF inspection, OCR and the PDF parser."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict

if TYPE_CHECKING:
    from bibr.ocr.text_layer_tables import RulingLine

TextLayerKind = Literal[
    "text", "table_rebuilt", "table_tsr", "formula_plain", "formula_latex", "unread"
]

# Layout-detector labels that should map to the merged "formula" label
# downstream — kept in sync with bibr.pipeline.stages.ocr._map_native_label.
_FORMULA_NATIVE_LABELS = frozenset({"display_formula", "inline_formula"})


def _map_native_label(native_label: str) -> str:
    if native_label in _FORMULA_NATIVE_LABELS:
        return "formula"
    return native_label


class InspectionOptions(TypedDict):
    """Serializable arguments shared by in-process and worker PDF inspection."""

    page_indices: list[int] | tuple[int, ...] | None
    first_page_text: str
    fill_native_text: bool
    include_outline: bool
    include_ref_geometry: bool
    min_chars: int
    min_printable_ratio: float
    eligible_labels: frozenset[str]
    reject_invisible_text_layer: bool
    include_ocr_grounding: NotRequired[bool]


class PageTextCache(TypedDict, total=False):
    """Data shared by the inspection, native text and text-layer passes on one page.

    Keys are populated on demand. A missing key means the measurement has not
    run, distinct from an empty result or an indeterminate invisible share.
    """

    codes: list[int]
    boxes: list[tuple[float, float, float, float] | None]
    has_legacy_math_font: bool
    has_invisible_text: bool
    invisible_share: float | None
    image_coverage: float
    image_boxes: list[tuple[float, float, float, float]]
    text_parent_scales: dict[int, float]
    char_styles: dict[tuple[float, float], int]
    ruling_lines: tuple[RulingLine, ...]


@dataclass
class OcrRegionResult:
    """A single OCR'd region in canonical reading order.

    Attributes mirror the legacy wire format. ``to_dict()`` omits missing
    optional values to match the original OCR producers.
    """

    index: int
    native_label: str
    label: str
    content: str
    bbox_2d: list[float] | None
    image_b64: str | None = None
    font_size: float | None = None
    font_weight: int | float | str | None = None
    font_bold: bool | None = None
    is_italic: bool | None = None
    # The type a heading is set in: size in points, weight 4-8, whether it is upright
    # and whether it is centred, None where it fills its lines (dominant_type and
    # is_centred in bibr.ocr.char_styles). It gives the heading's level.
    print_style: tuple[float, int, bool, bool | None] | None = None
    # The same of the first lines of a text that are bold or in italics, unlike the next one,
    # and last where they end in ``bbox_2d``. They can be its heading.
    first_lines: tuple[float, int, bool, bool | None, float] | None = None
    page_w: float | None = None
    page_h: float | None = None
    # Containment-correct region bbox in PDF points (bottom-left origin, y-up),
    # the native-text-space counterpart of the 0..1000 image-space ``bbox_2d``.
    # Set by native_text._attach_bbox_pdf_pts; None when no bbox / no native
    # pass ran. PDFParser exports it as the sentence's ``_bbox_2d``.
    bbox_pdf_pts: list[float] | None = None
    # Set by NativeTextStage's fill_regions_from_native_text; carried through
    # so the OCR success gate can exclude regions that bypassed OCR entirely.
    native_text_used: bool | None = None
    # Original model response, kept by both profiles. Diagnostics compare it with
    # the canonical ``content``; the publisher-box DOI check reads it because
    # region summaries keep only the first 200 characters of ``content``.
    raw_content: str | None = None
    # OpenAI-compatible completion stop reason retained for diagnostics.
    finish_reason: str | None = None
    # Rejected embedded-PDF text and its bounded machine-readable reason.  The
    # candidate is intentionally full-length so canonical OCR can be compared
    # against the exact alternate source after parsing or a cache round trip.
    native_text_candidate: str | None = None
    native_text_rejection_reason: str | None = None
    # Two-recognizer consensus on a scanned region (bibr.scan.consensus): the
    # disagreement score, and whether and how the region was escalated.
    ocr_consensus: dict[str, Any] | None = None
    # A text-layer header/footer whose box cuts a printed line, so its text
    # may end mid-token (native_text._box_cuts_a_line).
    native_text_edge_cut: bool | None = None
    # An envelope is drawn at the region's left edge (bibr.ocr.envelope_icons).
    envelope: bool | None = None
    # "text_layer" for a formula read from the PDF text layer by the
    # text-layer backend (bibr.ocr.text_layer): plain text, not LaTeX.
    formula_source: str | None = None
    # How the text-layer backend read the region, for the export's
    # ``regions[].read_as``: "text", "table_rebuilt", "table_tsr", "formula_plain", "formula_latex" or
    # "unread". None on every other route.
    text_layer_kind: TextLayerKind | None = None
    # The region's inline formatting as a styled source (bibr.utils.inline_markup),
    # read from the PDF text layer by bibr.ocr.char_styles or from the inline
    # LaTeX of PaddleOCR-VL by bibr.ocr.inline_math.
    styled: str | None = None
    # Pre-parsed 2D cell grid and header-row count from text_layer_tables so
    # parse_media can skip the HTML parse round-trip on rebuilt text-layer tables.
    text_layer_table_rows: list[list[str]] | None = None
    text_layer_table_header_rows: int | None = None
    # Whether some values of the table may well stand in the wrong row or column.
    text_layer_table_doubtful: bool | None = None
    # Original layout-space boxes when dehyphenation joins two regions.
    source_boxes: list[list[float]] | None = None
    # An entry of a list that layout boxed as a table (text_layer._part_into_entries):
    # a paragraph of its own, though it ends without a full stop.
    list_entry: bool | None = None

    @property
    def numeric_font_weight(self) -> float | None:
        """Map legacy font names to PDF weights for region summaries.

        Keep the original value for wire round trips. An unrecognised weight
        is missing metadata and should not prevent exporting the page.
        """
        weight = self.font_weight
        if isinstance(weight, str):
            name = weight.strip().lower()
            if name == "normal":
                return 400
            if name == "bold":
                return 700
        if isinstance(weight, bool) or not isinstance(weight, (int, float, str)):
            return None
        try:
            number = float(weight)
        except (ValueError, OverflowError):
            return None
        if not math.isfinite(number):
            return None
        return int(number) if number.is_integer() else number

    @classmethod
    def from_layout_region(
        cls,
        layout: dict,
        *,
        slot_idx: int,
        content: str,
        image_b64: str | None = None,
        raw_content: str | None = None,
        finish_reason: str | None = None,
        styled: str | None = None,
    ) -> OcrRegionResult:
        """Construct from a raw layout-detector region dict.

        Mirrors the existing producer pattern: pull ``label`` and
        ``bbox_2d`` from the source, derive merged ``label``, and copy
        font metadata keys. *styled* is the formatting OCR read; a region
        filled from the PDF text layer brings its own.
        """
        native_label = layout.get("label", "text")
        return cls(
            index=slot_idx,
            native_label=native_label,
            label=_map_native_label(native_label),
            content=content,
            bbox_2d=layout.get("bbox_2d"),
            image_b64=image_b64,
            font_size=layout.get("_font_size"),
            font_weight=layout.get("_font_weight"),
            font_bold=layout.get("_font_bold"),
            is_italic=layout.get("_is_italic"),
            print_style=layout.get("_print_style"),
            first_lines=layout.get("_first_lines"),
            page_w=layout.get("_page_w"),
            page_h=layout.get("_page_h"),
            bbox_pdf_pts=layout.get("_bbox_pdf_pts"),
            native_text_used=layout.get("_native_text_used"),
            raw_content=raw_content,
            finish_reason=finish_reason,
            native_text_candidate=layout.get("_native_text_candidate"),
            native_text_rejection_reason=layout.get("_native_text_rejection_reason"),
            native_text_edge_cut=layout.get("_native_text_edge_cut"),
            envelope=layout.get("_envelope"),
            formula_source=layout.get("_formula_source"),
            text_layer_kind=layout.get("_text_layer_kind"),
            styled=layout.get("_styled") if layout.get("_native_text_used") else styled,
            text_layer_table_rows=layout.get("_text_layer_table_rows"),
            text_layer_table_header_rows=layout.get("_text_layer_table_header_rows"),
            list_entry=layout.get("_list_entry"),
            text_layer_table_doubtful=layout.get("_text_layer_table_doubtful"),
        )

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> OcrRegionResult:
        """Load from the legacy wire-format dict (inverse of :meth:`to_dict`).

        Tolerant the way the old dict consumers' ``.get()`` reads were:
        missing keys take the consumer defaults (``""``/``0``/None), unknown
        keys are ignored, and an explicit ``content: None`` normalizes to
        ``""``.
        """
        return cls(
            index=d.get("index", 0),
            native_label=d.get("native_label", ""),
            label=d.get("label", ""),
            content=d.get("content") or "",
            bbox_2d=d.get("bbox_2d"),
            image_b64=d.get("image_b64"),
            font_size=d.get("_font_size"),
            font_weight=d.get("_font_weight"),
            font_bold=d.get("_font_bold"),
            is_italic=d.get("_is_italic"),
            print_style=tuple(d["_print_style"]) if d.get("_print_style") else None,
            first_lines=tuple(d["_first_lines"]) if d.get("_first_lines") else None,
            page_w=d.get("_page_w"),
            page_h=d.get("_page_h"),
            bbox_pdf_pts=d.get("_bbox_pdf_pts"),
            native_text_used=d.get("_native_text_used"),
            raw_content=d.get("_raw_ocr_content"),
            finish_reason=d.get("_ocr_finish_reason"),
            native_text_candidate=d.get("_native_text_candidate"),
            native_text_rejection_reason=d.get("_native_text_rejection_reason"),
            ocr_consensus=d.get("_ocr_consensus"),
            native_text_edge_cut=d.get("_native_text_edge_cut"),
            envelope=d.get("_envelope"),
            formula_source=d.get("_formula_source"),
            text_layer_kind=d.get("_text_layer_kind"),
            styled=d.get("_styled"),
            text_layer_table_rows=d.get("_text_layer_table_rows"),
            text_layer_table_header_rows=d.get("_text_layer_table_header_rows"),
            text_layer_table_doubtful=d.get("_text_layer_table_doubtful"),
            source_boxes=d.get("_source_boxes"),
            list_entry=d.get("_list_entry"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Emit the legacy wire-format dict consumed by PDFParser."""
        out: dict[str, Any] = {
            "index": self.index,
            "native_label": self.native_label,
            "label": self.label,
            "content": self.content,
            "bbox_2d": self.bbox_2d,
        }
        if self.image_b64 is not None:
            out["image_b64"] = self.image_b64
        if self.font_size is not None:
            out["_font_size"] = self.font_size
        if self.font_weight is not None:
            out["_font_weight"] = self.font_weight
        if self.font_bold is not None:
            out["_font_bold"] = self.font_bold
        if self.is_italic is not None:
            out["_is_italic"] = self.is_italic
        if self.print_style is not None:
            out["_print_style"] = list(self.print_style)
        if self.first_lines is not None:
            out["_first_lines"] = list(self.first_lines)
        if self.page_w is not None:
            out["_page_w"] = self.page_w
        if self.page_h is not None:
            out["_page_h"] = self.page_h
        if self.bbox_pdf_pts is not None:
            out["_bbox_pdf_pts"] = self.bbox_pdf_pts
        if self.native_text_used is not None:
            out["_native_text_used"] = self.native_text_used
        if self.raw_content is not None:
            out["_raw_ocr_content"] = self.raw_content
        if self.finish_reason is not None:
            out["_ocr_finish_reason"] = self.finish_reason
        if self.native_text_candidate is not None:
            out["_native_text_candidate"] = self.native_text_candidate
        if self.native_text_rejection_reason is not None:
            out["_native_text_rejection_reason"] = self.native_text_rejection_reason
        if self.ocr_consensus is not None:
            out["_ocr_consensus"] = self.ocr_consensus
        if self.native_text_edge_cut is not None:
            out["_native_text_edge_cut"] = self.native_text_edge_cut
        if self.envelope is not None:
            out["_envelope"] = self.envelope
        if self.formula_source is not None:
            out["_formula_source"] = self.formula_source
        if self.text_layer_kind is not None:
            out["_text_layer_kind"] = self.text_layer_kind
        if self.styled is not None:
            out["_styled"] = self.styled
        if self.text_layer_table_rows is not None:
            out["_text_layer_table_rows"] = self.text_layer_table_rows
        if self.text_layer_table_header_rows is not None:
            out["_text_layer_table_header_rows"] = self.text_layer_table_header_rows
        if self.text_layer_table_doubtful is not None:
            out["_text_layer_table_doubtful"] = self.text_layer_table_doubtful
        if self.source_boxes is not None:
            out["_source_boxes"] = self.source_boxes
        if self.list_entry is not None:
            out["_list_entry"] = self.list_entry
        return out
