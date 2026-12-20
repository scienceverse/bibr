"""State shared by the PDF region handlers during one document parse."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING

from bibr.ocr.types import OcrRegionResult
from bibr.structure.assembler import DocumentAssembler
from bibr.structure.carry_over_manager import CarryOverState
from bibr.structure.footnote_buffer import FootnoteBuffer
from bibr.structure.text_repair import bbox_to_tuple

if TYPE_CHECKING:
    from bibr.config import GlobalSettings


class PDFParserState(ABC):
    """Common inputs, reading position and buffers for text and media handlers.

    A provisional caption can return to the text stream, and an apparent
    formula may be ordinary prose. Both handlers send these regions back
    through the parser's content dispatcher.
    """

    def __init__(
        self,
        json_result: Sequence[Sequence[OcrRegionResult | dict]],
        settings: GlobalSettings | None,
        first_page_index: int,
    ) -> None:
        from bibr.config import snapshot_settings

        self._settings = settings if settings is not None else snapshot_settings()
        # OCR pads a page slice with empty pages. The first processed page
        # can therefore be later than the first list element.
        self._first_page_index = max(0, first_page_index)
        # Normalize to the typed Region IR at entry: the pipeline hands over
        # OcrRegionResult objects; dict pages (frozen eval JSONs, hand-built
        # fixtures) go through the wire-format adapter.
        self.json_result: list[list[OcrRegionResult]] = [
            [r if isinstance(r, OcrRegionResult) else OcrRegionResult.from_dict(r) for r in page]
            for page in json_result
        ]
        self._current_section_id = 0
        self.assembler = DocumentAssembler()
        self._carry_over = CarryOverState()
        self._footnotes = FootnoteBuffer()
        self._pending_bare_table_label: tuple[str, list | None, int, str] | None = None

    @abstractmethod
    def _handle_content(
        self,
        content: str,
        page_number: int,
        bbox: list | None = None,
        region_meta: dict | None = None,
        *,
        from_ocr: bool = True,
    ) -> None:
        """Route a region that may contain text, a heading or a caption."""

    def _expire_pending_table_label_fragment(self) -> None:
        """End the one-region composition window for a bare table label."""
        self._pending_bare_table_label = None

    @property
    def _first_page_number(self) -> int:
        """1-based page number of the first processed page."""
        return self._first_page_index + 1

    def _is_front_page(self, page_number: int) -> bool:
        """Is ``page_number`` the first page this parse actually saw?

        Front-matter heuristics (title capture, byline affiliation-marker
        stripping, the page-1 decoration filter) mean "the first page we are
        looking at", not "absolute PDF page 1". Under page slicing those
        differ; unsliced they are identical, so the default is unchanged.
        """
        return page_number == self._first_page_number

    @staticmethod
    def _is_bbox_nearby(
        bbox_a: list | tuple | None,
        page_a: int | None,
        bbox_b: list | tuple | None,
        page_b: int | None,
        max_gap: int = 200,
    ) -> bool:
        """Check if two regions are close enough for caption–element matching.

        Uses ``bbox_2d`` coordinates (normalised 0–1000) from glmocr regions.
        Returns ``True`` when spatial info is missing so the parser falls back
        to sequential order (preserving legacy behaviour). A malformed box
        (fewer than four coordinates, from bad OCR JSON or a corrupted cache)
        counts as missing, as it does for the region's provenance.
        """
        if page_a is None or page_b is None:
            return True  # missing page info → trust sequential order
        if page_a != page_b:
            return False  # different pages → not nearby
        box_a, box_b = bbox_to_tuple(bbox_a), bbox_to_tuple(bbox_b)
        if box_a is None or box_b is None:
            return True  # no bbox info → trust sequential order

        # Vertical gap between the two bboxes (bbox format: [x1, y1, x2, y2])
        a_top, a_bottom = box_a[1], box_a[3]
        b_top, b_bottom = box_b[1], box_b[3]

        if a_bottom <= b_top:
            vertical_gap = b_top - a_bottom
        elif b_bottom <= a_top:
            vertical_gap = a_top - b_bottom
        else:
            vertical_gap = 0  # overlapping vertically

        return bool(vertical_gap <= max_gap)

    @staticmethod
    def _merge_bboxes(a: list | tuple | None, b: list | tuple | None) -> list | None:
        """Return the bounding box that encloses both *a* and *b*.

        A malformed box counts as missing, as in ``_is_bbox_nearby``.
        """
        box_a, box_b = bbox_to_tuple(a), bbox_to_tuple(b)
        if box_a is None:
            return None if box_b is None else list(box_b)
        if box_b is None:
            return list(box_a)
        return [
            min(box_a[0], box_b[0]),
            min(box_a[1], box_b[1]),
            max(box_a[2], box_b[2]),
            max(box_a[3], box_b[3]),
        ]
