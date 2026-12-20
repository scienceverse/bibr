"""Tests for hyphenated text-block merging in OCR postprocessing."""

from __future__ import annotations

import pytest

from bibr.ocr.postprocess import merge_text_blocks
from bibr.ocr.types import OcrRegionResult


@pytest.mark.parametrize(
    "barrier", [{"label": "figure", "content": ""}, {"label": "text", "content": None}]
)
def test_dehyphenation_does_not_skip_an_intervening_region(barrier):
    page = [
        {"label": "text", "content": "the metho-"},
        barrier,
        {"label": "text", "content": "dology used"},
    ]
    out = merge_text_blocks(page)
    assert [b["content"] for b in out] == ["the metho-", barrier["content"], "dology used"]


@pytest.mark.parametrize("hyphen", ["-", "\x02", "\u00ad"])
def test_dehyphenation_merges_adjacent_text_blocks(hyphen):
    """Sanity: the normal adjacent-text merge still works."""
    page = [
        {"label": "text", "content": "the metho" + hyphen},
        {"label": "text", "content": "dology used"},
    ]
    out = merge_text_blocks(page)
    contents = " ".join(b.get("content", "") for b in out)
    assert "methodology" in contents, f"adjacent dehyphenation broke; got {contents}"


def test_styled_word_crosses_the_wrap_and_survives_the_region_wire_format():
    first = {
        "label": "text",
        "content": "A & B are ro-  ",
        "_native_text_used": True,
        "_styled": "A &amp; B are <i>ro-</i>\n",
        "bbox_2d": [100, 800, 450, 900],
        "_bbox_pdf_pts": [60, 80, 270, 160],
    }
    second = {
        "label": "text",
        "content": " bust across samples.",
        "_native_text_used": True,
        "_styled": "\n  <i>bust</i> across <b>samples</b>.",
        "bbox_2d": [500, 70, 900, 200],
        "_bbox_pdf_pts": [300, 640, 540, 744],
    }
    (merged,) = merge_text_blocks([first, second])
    region = OcrRegionResult.from_dict(merged)
    assert region.content == "A & B are robust across samples."
    assert region.styled == "A &amp; B are <i>robust</i> across <b>samples</b>."
    assert region.bbox_2d == [100, 70, 900, 900]
    assert region.bbox_pdf_pts == [60, 80, 540, 744]
    assert region.source_boxes == [first["bbox_2d"], second["bbox_2d"]]
    assert OcrRegionResult.from_dict(region.to_dict()) == region


def test_merge_keeps_the_only_known_box_and_both_raw_ocr_responses():
    first = {"label": "text", "content": "the metho-", "_raw_ocr_content": "the metho-"}
    second = {
        "label": "text",
        "content": "dology used",
        "_raw_ocr_content": "dology used",
        "bbox_2d": [100, 200, 300, 400],
    }
    (merged,) = merge_text_blocks([first, second])
    assert merged["bbox_2d"] == second["bbox_2d"]
    assert merged["_raw_ocr_content"] == "the metho-\ndology used"
    assert "_styled" not in merged
