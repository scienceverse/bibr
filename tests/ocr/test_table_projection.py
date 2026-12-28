"""Tests for anti-hallucination OTSL-to-PDF-word table projection."""

from __future__ import annotations

from bibr.ocr.table_projection import project_otsl_with_pdf_words


def test_projection_repairs_hallucinated_digits_from_pdf_text_layer():
    """VLM supplies grid structure, PDF text layer overrides hallucinated numbers."""
    raw_otsl = (
        "<fcel>Model<fcel>F1<fcel>p-value<nl>"
        "<fcel>Baseline<fcel>0.812<fcel>0.048<nl>"  # VLM misread 0.043 as 0.048
        "<fcel>Ours<fcel>0.917<fcel>0.001<nl>"  # VLM misread 0.914 as 0.917
    )
    pdf_words = [
        ("Model", 50, 100, 180, 130),
        ("F1", 400, 100, 460, 130),
        ("p-value", 700, 100, 840, 130),
        ("Baseline", 50, 200, 210, 230),
        ("0.812", 400, 200, 490, 230),
        ("0.043", 700, 200, 790, 230),
        ("Ours", 50, 300, 150, 330),
        ("0.914", 400, 300, 490, 330),
        ("0.001", 700, 300, 790, 330),
    ]

    res = project_otsl_with_pdf_words(raw_otsl, pdf_words)
    assert res.accepted is True
    assert res.kept_word_share == 1.0
    assert res.numeric_fixes == 2
    assert res.x_order_violations == 0
    assert "0.043" in res.html and "0.048" not in res.html
    assert "0.914" in res.html and "0.917" not in res.html


def test_projection_preserves_colspan_headers_and_empty_cells():
    """Body-only soft anchors prevent spanning headers from shifting body columns."""
    raw_otsl = (
        "<fcel>Group<fcel>Treatment<lcel><nl>"
        "<ucel><fcel>Mean<fcel>SD<nl>"
        "<fcel>Control<fcel>12.4<ecel><nl>"
        "<fcel>Active<fcel>18.9<fcel>2.1<nl>"
    )
    pdf_words = [
        ("Group", 40, 80, 150, 110),
        ("Treatment", 460, 80, 680, 110),
        ("Mean", 380, 140, 470, 170),
        ("SD", 720, 140, 770, 170),
        ("Control", 40, 220, 170, 250),
        ("12.4", 380, 220, 460, 250),
        ("Active", 40, 300, 160, 330),
        ("18.9", 380, 300, 460, 330),
        ("2.1", 720, 300, 780, 330),
    ]

    res = project_otsl_with_pdf_words(raw_otsl, pdf_words)
    assert res.accepted is True
    assert 'colspan="2"' in res.html
    assert 'rowspan="2"' in res.html
    assert res.projected_anchors is not None
    # Empty <ecel> on Control row stays empty rather than shifting 12.4 right.
    assert res.projected_anchors[(2, 1)] == "12.4"
    assert res.projected_anchors[(2, 2)] == ""
    assert res.projected_anchors[(3, 2)] == "2.1"


def test_projection_handles_wrapped_multiline_cells_without_inversion():
    raw_otsl = "<fcel>Variable<fcel>Effect<nl><fcel>Blood pressure systolic<fcel>4.2<nl>"
    pdf_words = [
        ("Variable", 40, 80, 200, 110),
        ("Effect", 650, 80, 760, 110),
        # Wrapped across two visual PDF lines in col 0 while col 1 sits on line 1.
        ("Blood", 40, 180, 140, 210),
        ("pressure", 150, 180, 290, 210),
        ("4.2", 650, 180, 720, 210),
        ("systolic", 40, 225, 170, 255),
    ]

    res = project_otsl_with_pdf_words(raw_otsl, pdf_words)
    assert res.accepted is True
    assert res.projected_anchors is not None
    assert "Blood pressure" in res.projected_anchors[(1, 0)]
    assert "systolic" in res.projected_anchors[(1, 0)]
    assert res.projected_anchors[(1, 1)] == "4.2"


def test_projection_keeps_vlm_vector_math_operator_when_digits_match():
    raw_otsl = "<fcel>Metric<fcel>Score<nl><fcel>Height<fcel>172.5 ± 6.1<nl>"
    # Vector-drawn ± missing from PDF text layer, but both digits match exactly.
    pdf_words = [
        ("Metric", 40, 80, 160, 110),
        ("Score", 500, 80, 600, 110),
        ("Height", 40, 180, 160, 210),
        ("172.5", 500, 180, 590, 210),
        ("6.1", 620, 180, 670, 210),
    ]

    res = project_otsl_with_pdf_words(raw_otsl, pdf_words)
    assert res.accepted is True
    assert res.vlm_symbol_fallbacks == 1
    assert "172.5 ± 6.1" in res.html


def test_projection_refuses_garbled_pdf_layer_or_mismatched_table():
    raw_otsl = "<fcel>A<fcel>B<nl><fcel>1.0<fcel>2.0<nl>"

    # Broken PUA font layer -> refused cleanly (never overwrites clean VLM text).
    garbled = [("\ue001\ue002", 50, 100, 150, 130), ("\ufffd", 400, 100, 500, 130)]
    res_garbled = project_otsl_with_pdf_words(raw_otsl, garbled)
    assert res_garbled.accepted is False
    assert res_garbled.reason == "broken_pdf_font_layer"

    # Totally unrelated PDF words -> refused cleanly by agreement gate.
    unrelated = [
        ("Introduction", 50, 100, 200, 130),
        ("Methods", 400, 100, 550, 130),
        ("Discussion", 50, 200, 200, 230),
        ("Conclusion", 400, 200, 550, 230),
    ]
    res_bad = project_otsl_with_pdf_words(raw_otsl, unrelated)
    assert res_bad.accepted is False
    assert res_bad.reason.startswith("low_text_agreement")


async def test_ocr_stage_projects_pdf_words_onto_paddle_table_when_enabled():
    from PIL import Image

    from bibr.config import GlobalSettings
    from bibr.ocr.profiles import PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    settings = GlobalSettings()
    settings.ocr.project_pdf_text_on_tables = True

    region = {
        "task_type": "table",
        "label": "table",
        "native_label": "table",
        "bbox_2d": [50, 50, 950, 500],
        "_table_pdf_words": [
            ("Arm", 60.0, 60.0, 140.0, 90.0),
            ("Effect", 600.0, 60.0, 720.0, 90.0),
            ("Drug", 60.0, 160.0, 150.0, 190.0),
            ("0.043", 600.0, 160.0, 700.0, 190.0),
        ],
    }

    async def fake_paddle(_img, _prompt):
        # Paddle gets structure right but hallucinates 0.048 instead of 0.043.
        return "<fcel>Arm<fcel>Effect<nl><fcel>Drug<fcel>0.048<nl>"

    out = await ocr_page_regions(
        Image.new("RGB", (200, 200), color=(255, 255, 255)),
        [region],
        0,
        "paper.pdf",
        fake_paddle,
        settings=settings,
        profile=PADDLE_PROFILE,
    )

    assert len(out) == 1
    assert "0.043" in out[0]["content"]
    assert "0.048" not in out[0]["content"]
    assert out[0]["_raw_ocr_content"] == "<fcel>Arm<fcel>Effect<nl><fcel>Drug<fcel>0.048<nl>"
    # Temporary PDF word buffer must be popped after OCR so it never leaks downstream.
    assert "_table_pdf_words" not in region
