"""OCR region labels and containment checks shared by the pipeline and specialists."""

from bibr.ocr.profiles import GLM_PROFILE, OcrTask

# ---------------------------------------------------------------------------
# Label classification
# ---------------------------------------------------------------------------

# Labels for regions that should be stripped from body text
STRUCTURAL_LABELS: frozenset[str] = frozenset(
    {
        "header",
        "footer",
        "number",
    }
)

# Labels that provide hints for section classification
SECTION_HINT_LABELS: frozenset[str] = frozenset(
    {
        "abstract",
        "reference",
        "reference_content",
        "footnote",
        "vision_footnote",
    }
)

# Labels that should use specialised GLM-OCR prompts
FORMULA_LABELS: frozenset[str] = frozenset({"formula", "formula_number"})
TABLE_LABELS: frozenset[str] = frozenset({"table"})

# Deprecated compatibility alias for the vendored glmocr SDK. New bibr runtime
# code must use the resolved OcrProfile instead. Keep this as the exact GLM
# profile mapping so legacy consumers cannot drift from the compatibility profile.
# See: https://huggingface.co/zai-org/GLM-OCR
TASK_PROMPTS: dict[OcrTask, str] = GLM_PROFILE.prompts

# Labels that map to markdown heading levels
HEADING_LABELS: dict[str, int] = {
    "doc_title": 1,
    "paragraph_title": 2,
}


def bbox_containment(inner: list, outer: list) -> float:
    """Fraction of *inner* bbox's area that overlaps with *outer*.

    Returns intersection_area / inner_area.  A value of 1.0 means the inner
    bbox is fully contained within the outer bbox.  Unlike IoU this correctly
    detects small regions inside large ones (e.g., an inline formula inside
    a text block).
    """
    x1 = max(inner[0], outer[0])
    y1 = max(inner[1], outer[1])
    x2 = min(inner[2], outer[2])
    y2 = min(inner[3], outer[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    inner_area = max(0, inner[2] - inner[0]) * max(0, inner[3] - inner[1])
    return inter / inner_area if inner_area > 0 else 0.0


_FORMULA_DEDUP_LABELS = frozenset({"formula", "display_formula", "inline_formula"})
_TEXT_DEDUP_LABELS = frozenset({"text", "content"})


def contained_formula_indices(
    page_regions: list[dict],
    containment_threshold: float,
    *,
    pre_ocr: bool = False,
) -> set[int]:
    """Return indices of formula regions contained inside a text region on the same page."""
    text_bboxes = []
    for r in page_regions:
        if not r:
            continue
        if pre_ocr and r.get("task_type", "text") == "abandon":
            continue
        text_label = r.get("label", "text") if pre_ocr else r.get("native_label")
        if text_label in _TEXT_DEDUP_LABELS:
            bbox = r.get("bbox_2d")
            if bbox:
                text_bboxes.append(bbox)
    if not text_bboxes:
        return set()

    to_remove: set[int] = set()
    for i, region in enumerate(page_regions):
        if not region:
            continue
        if pre_ocr and region.get("task_type", "text") == "abandon":
            continue
        if region.get("label") not in _FORMULA_DEDUP_LABELS:
            continue
        bbox = region.get("bbox_2d")
        if not bbox:
            continue
        for text_bbox in text_bboxes:
            if bbox_containment(bbox, text_bbox) > containment_threshold:
                to_remove.add(i)
                break
    return to_remove
