"""Tests for ``bibr.evidence.crop`` and ``bibr crop``."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from bibr.evidence.crop import CROP_SCHEMA_VERSION, render_crop

_REPO = Path(__file__).resolve().parents[2]
_SAMPLE_PDF = _REPO / "bibr" / "data" / "sample_paper.pdf"
_CROPBOX_PDF = _REPO / "tests" / "fixtures" / "cropbox_offset_sample.pdf"


def _export_for_pdf(
    pdf_path: Path,
    *,
    input_format: str = "pdf",
    sha256_override: str | None = None,
) -> dict[str, Any]:
    sha = (
        sha256_override
        if sha256_override is not None
        else hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    )
    return {
        "paper_id": pdf_path.stem,
        "schema_version": "13.0",
        "source": {
            "file_name": pdf_path.name,
            "sha256": sha,
            "input_format": input_format,
        },
        "metadata": {"title": "Sample Paper"},
        "text": [
            {
                "text_id": 1,
                "paragraph_id": 1,
                "section_id": 1,
                "page_number": 1,
                "kind": "body",
                "text": "Sample sentence.",
                "formatted": None,
            },
            {
                "text_id": 2,
                "paragraph_id": 2,
                "section_id": 1,
                "page_number": 1,
                "kind": "body",
                "text": "Another sentence without region metadata.",
                "formatted": None,
            },
        ],
        "table": [
            {
                "table_id": 1,
                "label": "1",
                "section_id": 1,
                "text_id": None,
                "page_number": 1,
                "caption": "Table 1.",
                "html": None,
                "contents": [["A", "B"], ["1", "2"]],
                "header_rows": 1,
            },
            {
                "table_id": 2,
                "label": "2",
                "section_id": 1,
                "text_id": None,
                "page_number": 1,
                "caption": "Table 2 (multi-page).",
                "html": None,
                "contents": [["C", "D"], ["3", "4"]],
                "header_rows": 1,
            },
            {
                "table_id": 3,
                "label": "3",
                "section_id": 1,
                "text_id": None,
                "page_number": 1,
                "caption": "Table 3 (no bbox).",
                "html": None,
                "contents": [["E"], ["5"]],
                "header_rows": 1,
            },
        ],
        "figure": [
            {
                "figure_id": 1,
                "label": "1",
                "section_id": 1,
                "text_id": None,
                "page_number": 1,
                "caption": "Figure 1.",
                "image": None,
            }
        ],
        "extraction": {
            "producer": {"name": "bibr", "version": "0.10.0", "build_sha": None},
            "completed_at": "2027-01-01T00:00:00Z",
            "float_parts": [
                {
                    "object_type": "table",
                    "object_id": 1,
                    "part_index": 1,
                    "page_number": 1,
                    "bbox": [50.0, 120.0, 450.0, 320.0],
                },
                {
                    "object_type": "table",
                    "object_id": 2,
                    "part_index": 1,
                    "page_number": 1,
                    "bbox": [50.0, 100.0, 450.0, 260.0],
                },
                {
                    "object_type": "table",
                    "object_id": 2,
                    "part_index": 2,
                    "page_number": 2,
                    "bbox": [50.0, 80.0, 450.0, 240.0],
                },
                {
                    "object_type": "figure",
                    "object_id": 1,
                    "part_index": 1,
                    "page_number": 1,
                    "bbox": [70.0, 200.0, 400.0, 420.0],
                },
            ],
            "text_regions": [
                {
                    "text_id": 1,
                    "page_number": 1,
                    "bbox": [60.0, 90.0, 500.0, 160.0],
                    "region_type": "text",
                }
            ],
        },
    }


def test_render_table_crop_and_framed_overview(tmp_path: Path):
    export = _export_for_pdf(_SAMPLE_PDF)
    res = render_crop(_SAMPLE_PDF, export, table_id=1, dpi=144, margin_pt=10.0)
    assert res.hash_status == "verified"
    assert res.target_type == "table"
    assert res.target_id == 1
    assert len(res.crops) == 1
    crop = res.crops[0]
    assert crop.page == 1
    assert crop.geometry_source == "float_part"
    assert crop.dpi == 144
    # 400 pt + 2*10 pt = 420 pt -> ~840 px at 144 DPI.
    w, h = crop.image.size
    assert 820 <= w <= 860
    assert 420 <= h <= 460

    assert len(res.page_overviews) == 1
    ov = res.page_overviews[0]
    assert ov.page == 1
    assert ov.boxes_pt == ((50.0, 120.0, 450.0, 320.0),)

    # Save to directory writes crop, overview, and crop.json.
    out_dir = tmp_path / "table1"
    written = res.save(out_dir)
    assert len(written) == 3
    meta = json.loads((out_dir / "crop.json").read_text(encoding="utf-8"))
    assert meta["schema_version"] == CROP_SCHEMA_VERSION
    assert meta["hash_status"] == "verified"
    assert len(meta["crops"]) == 1
    assert len(meta["page_overviews"]) == 1

    # Save to image file writes image + sibling overview image.
    img_path = tmp_path / "t1.png"
    written_imgs = res.save(img_path)
    assert img_path in written_imgs
    assert (tmp_path / "t1.page1.png") in written_imgs


def test_render_multi_part_table_across_pages():
    export = _export_for_pdf(_SAMPLE_PDF)
    res = render_crop(_SAMPLE_PDF, export, table_id=2, dpi=100)
    assert [c.page for c in res.crops] == [1, 2]
    assert [c.part_index for c in res.crops] == [1, 2]
    assert [o.page for o in res.page_overviews] == [1, 2]


def test_render_text_region_approximate_and_page_fallback():
    export = _export_for_pdf(_SAMPLE_PDF)

    approx = render_crop(_SAMPLE_PDF, export, text_id=1, dpi=100)
    assert approx.crops[0].geometry_source == "text_region_approximate"
    assert len(approx.page_overviews) == 1

    fallback_text = render_crop(
        _SAMPLE_PDF, export, text_id=2, dpi=100, include_page_overview=False
    )
    assert fallback_text.crops[0].geometry_source == "page_fallback"
    assert fallback_text.page_overviews == ()

    fallback_table = render_crop(_SAMPLE_PDF, export, table_id=3, dpi=100)
    assert fallback_table.crops[0].geometry_source == "page_fallback"


def test_render_page_directly_and_cropbox_offset_pdf():
    export = _export_for_pdf(_CROPBOX_PDF)
    res = render_crop(_CROPBOX_PDF, export, page=1, dpi=100)
    assert res.target_type == "page"
    assert res.crops[0].geometry_source == "page"
    assert res.page_overviews == ()
    assert res.crops[0].image.size[0] > 100


def test_unverified_pdf_never_used_for_crops(tmp_path: Path):
    bad = _export_for_pdf(_SAMPLE_PDF, sha256_override="0" * 64)
    with pytest.raises(ValueError, match="does not match"):
        render_crop(_SAMPLE_PDF, bad, page=1)

    jats = _export_for_pdf(_SAMPLE_PDF, input_format="jats")
    with pytest.raises(ValueError, match="source PDF"):
        render_crop(_SAMPLE_PDF, jats, page=1)
    unknown = _export_for_pdf(_SAMPLE_PDF)
    unknown["source"]["sha256"] = None
    with pytest.raises(ValueError, match="no source.sha256"):
        render_crop(_SAMPLE_PDF, unknown, page=1)
    with pytest.raises(FileNotFoundError, match="PDF file not found"):
        render_crop(tmp_path / "missing.pdf", bad, page=1)
    broken = b"%PDF-1.6"
    bad["source"]["sha256"] = hashlib.sha256(broken).hexdigest()
    with pytest.raises(ValueError, match="Cannot open"):
        render_crop(broken, bad, page=1)


def test_invalid_regions_budgets_and_partial_geometry():
    export = _export_for_pdf(_SAMPLE_PDF)
    parts = export["extraction"]["float_parts"]
    parts[2]["bbox"] = None
    crops = render_crop(_SAMPLE_PDF, export, table_id=2, dpi=72).crops
    assert [(c.page, c.geometry_source) for c in crops] == [(1, "float_part"), (2, "page_fallback")]
    parts[2]["part_index"] = 1
    with pytest.raises(ValueError, match="duplicate part_index"):
        render_crop(_SAMPLE_PDF, export, table_id=2)
    for box in ([2000, 0, 3000, 50], [1, 2, 1, 3], [0, 1, float("nan"), 3]):
        parts[0]["bbox"] = box
        with pytest.raises(ValueError, match="(?i)bounding box"):
            render_crop(_SAMPLE_PDF, export, table_id=1)
    with pytest.raises(ValueError, match="render budget"):
        render_crop(_SAMPLE_PDF, export, page=1, max_render_pixels=1)
    with pytest.raises(ValueError, match="margin_pt"):
        render_crop(_SAMPLE_PDF, export, page=1, margin_pt=float("nan"))


def test_crop_pixels_equal_the_region_on_the_displayed_page(tmp_path: Path):
    export = _export_for_pdf(_CROPBOX_PDF)
    export["extraction"]["producer"]["build_sha"] = "d" * 40
    export["extraction"]["float_parts"][0]["bbox"] = [20, 50, 180, 160]
    full = render_crop(_CROPBOX_PDF, export, page=1, dpi=144).crops[0].image
    result = render_crop(_CROPBOX_PDF, export, table_id=1, dpi=144, margin_pt=0)
    crop = result.crops[0]
    assert crop.image.tobytes() == full.crop((40, 100, 360, 320)).tobytes()
    result.save(tmp_path / "table.png")
    meta = json.loads((tmp_path / "table.crop.json").read_text(encoding="utf-8"))
    assert meta["build_sha"] == "d" * 40
    assert meta["source_sha256"] == meta["pdf_sha256"]
    assert meta["crops"][0]["crop_box_pt"] == [20, 50, 180, 160]


def test_selector_and_bounds_validation():
    export = _export_for_pdf(_SAMPLE_PDF)
    with pytest.raises(ValueError, match="exactly one"):
        render_crop(_SAMPLE_PDF, export)
    with pytest.raises(ValueError, match="exactly one"):
        render_crop(_SAMPLE_PDF, export, table_id=1, figure_id=1)
    with pytest.raises(KeyError):
        render_crop(_SAMPLE_PDF, export, table_id=99)
    with pytest.raises(ValueError, match="out of range"):
        render_crop(_SAMPLE_PDF, export, page=99)


def test_cli_crop_end_to_end(tmp_path: Path):
    from bibr.local.cli.evidence import run_crop
    from bibr.local.cli.parser import _build_parser

    export = _export_for_pdf(_SAMPLE_PDF)
    export_path = tmp_path / "sample.json"
    export_path.write_text(json.dumps(export), encoding="utf-8")
    out_dir = tmp_path / "crops"

    parser = _build_parser()
    args = parser.parse_args(
        ["crop", str(export_path), str(_SAMPLE_PDF), "--figure", "1", "-o", str(out_dir)]
    )
    assert run_crop(args) == 0
    assert (out_dir / "crop.json").is_file()
    assert (out_dir / "figure-1-part-1-p1.png").is_file()
    assert (out_dir / "figure-1-page-1-overview.png").is_file()
