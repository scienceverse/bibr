"""The envelope drawn beside a corresponding author's name.

Springer sets it as a small vector drawing in front of the name in the address
list, so the text layer says nothing about it. Where the list holds every
author's address, the envelope is the only sign of who is corresponding.
"""

from __future__ import annotations

from typing import Any

# The frame and the four triangles between its folds, in one path.
_OUTLINES = 5
_MAX_SEGMENTS = 100
# No higher than a line of text, and wider than high (points).
_MAX_HEIGHT = 12.0
_ASPECT = (1.2, 1.5)


def _envelopes(page) -> list[tuple[float, float, float, float]]:
    """``(left, bottom, right, top)`` of the envelopes on *page*."""
    import pypdfium2.raw as pdfium_c

    from bibr.ocr.native_text import _object_bounds

    found = []
    for index in range(pdfium_c.FPDFPage_CountObjects(page.raw)):
        obj = pdfium_c.FPDFPage_GetObject(page.raw, index)
        if pdfium_c.FPDFPageObj_GetType(obj) != pdfium_c.FPDF_PAGEOBJ_PATH:
            continue
        bounds = _object_bounds(pdfium_c, obj)
        if bounds is None:
            continue
        left, bottom, right, top = bounds
        height = top - bottom
        if not (0 < height <= _MAX_HEIGHT and _ASPECT[0] <= (right - left) / height <= _ASPECT[1]):
            continue
        segments = pdfium_c.FPDFPath_CountSegments(obj)
        if segments > _MAX_SEGMENTS:
            continue
        kinds = [
            pdfium_c.FPDFPathSegment_GetType(pdfium_c.FPDFPath_GetPathSegment(obj, i))
            for i in range(segments)
        ]
        if kinds.count(pdfium_c.FPDF_SEGMENT_MOVETO) == _OUTLINES:
            found.append(bounds)
    return found


def mark_envelopes(
    page, regions: list[dict[str, Any]], crop_box: tuple[float, float, float, float], rotation: int
) -> None:
    """Set ``_envelope`` on every region with an envelope at its left edge.

    Must run under ``pdfium_lock``.
    """
    from bibr.ocr.native_text import _normalized_bbox_to_pdf_points

    for left, bottom, right, top in _envelopes(page):
        reach = 2 * (right - left)
        for region in regions:
            if not region.get("bbox_2d"):
                continue
            x0, y0, _, y1 = _normalized_bbox_to_pdf_points(region["bbox_2d"], crop_box, rotation)
            if abs(left - x0) <= reach and y0 <= (bottom + top) / 2 <= y1:
                region["_envelope"] = True
