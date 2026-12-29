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


def test_projection_preserves_vector_minus_sign_when_pdf_drops_it():
    """PDFs that draw minus signs as vector paths leave positive digits in the text layer."""
    raw_otsl = "<fcel>Predictor<fcel>Beta<nl><fcel>Age<fcel>-1.012<nl>"
    pdf_words = [
        ("Predictor", 40.0, 60.0, 180.0, 90.0),
        ("Beta", 500.0, 60.0, 580.0, 90.0),
        ("Age", 40.0, 160.0, 110.0, 190.0),
        ("1.012", 500.0, 160.0, 590.0, 190.0),
    ]
    res = project_otsl_with_pdf_words(raw_otsl, pdf_words)
    assert res.accepted is True
    assert res.vlm_symbol_fallbacks == 1
    assert "-1.012" in res.html


def test_projection_wrapped_multiline_header_does_not_bleed_into_left_column():
    """Regression test for wrapped header sub-lines (C#1 on line 1a in col 1)."""
    raw_otsl = (
        "<fcel>Baseline predictor<fcel>C#1 (moderate)<fcel>C#2 (severe)<nl>"
        "<fcel>Age<fcel>0.41<fcel>0.52<nl>"
    )
    pdf_words = [
        # Line 1a: only col 1 and col 2 have top text; col 0 sits on line 1b!
        ("C#1", 400.0, 60.0, 460.0, 85.0),
        ("C#2", 720.0, 60.0, 780.0, 85.0),
        # Line 1b: col 0 + wrapped continuation of col 1 and col 2
        ("Baseline", 40.0, 95.0, 150.0, 120.0),
        ("predictor", 160.0, 95.0, 280.0, 120.0),
        ("(moderate)", 400.0, 95.0, 540.0, 120.0),
        ("(severe)", 720.0, 95.0, 840.0, 120.0),
        # Body row
        ("Age", 40.0, 180.0, 100.0, 205.0),
        ("0.41", 400.0, 180.0, 470.0, 205.0),
        ("0.52", 720.0, 180.0, 790.0, 205.0),
    ]
    res = project_otsl_with_pdf_words(raw_otsl, pdf_words)
    assert res.accepted is True
    assert res.projected_anchors is not None
    assert res.projected_anchors[(0, 0)] == "Baseline predictor"
    assert res.projected_anchors[(0, 1)] == "C#1 (moderate)"
    assert res.projected_anchors[(0, 2)] == "C#2 (severe)"


def test_projection_surgical_numeric_repair_never_bleeds_wrapped_prose():
    """v4 surgical grounding fixes digit/decimal slips without bleeding wrapped labels."""
    raw_otsl = (
        "<fcel>Characteristic<fcel>Group A<fcel>p-value<nl>"
        "<fcel>Education, n (%)<fcel>10.96 ± 3.74 a<fcel>002<nl>"
        "<fcel>No qualification<fcel>-0.048<fcel>0.05<nl>"
    )
    pdf_words = [
        ("Characteristic", 40.0, 50.0, 200.0, 75.0),
        ("Group", 420.0, 50.0, 490.0, 75.0),
        ("A", 500.0, 50.0, 520.0, 75.0),
        ("p-value", 720.0, 50.0, 810.0, 75.0),
        # Row 1: col 0 wraps "(%)" onto line 1b; col 1 has 3.79 (VLM misread 3.74);
        # col 2 has ".002" (VLM dropped leading dot -> "002").
        ("Education,", 40.0, 120.0, 160.0, 145.0),
        ("n", 170.0, 120.0, 185.0, 145.0),
        ("10.96", 420.0, 120.0, 480.0, 145.0),
        ("±", 488.0, 120.0, 500.0, 145.0),
        ("3.79a", 508.0, 120.0, 565.0, 145.0),
        (".002", 720.0, 120.0, 770.0, 145.0),
        ("(%)", 40.0, 152.0, 85.0, 177.0),
        # Row 2: PDF drops vector minus sign on 0.043 while VLM misread -0.048 -> repair to -0.043!
        ("No", 40.0, 210.0, 75.0, 235.0),
        ("qualification", 85.0, 210.0, 220.0, 235.0),
        ("0.043", 420.0, 210.0, 480.0, 235.0),
        ("0.05", 720.0, 210.0, 770.0, 235.0),
    ]
    res = project_otsl_with_pdf_words(raw_otsl, pdf_words)
    assert res.accepted is True
    assert res.projected_anchors is not None
    # Wrapped prose never bleeds across columns:
    assert res.projected_anchors[(1, 0)] == "Education, n (%)"
    assert res.projected_anchors[(2, 0)] == "No qualification"
    # Surgical numeric repairs preserve surrounding spacing/footnotes and vector minus sign:
    assert res.projected_anchors[(1, 1)] == "10.96 ± 3.79 a"
    assert res.projected_anchors[(1, 2)] == ".002"
    assert res.projected_anchors[(2, 1)] == "-0.043"
    assert res.numeric_fixes == 3


def test_projection_does_not_double_dot_inline_latex_decimal():
    """Paddle sometimes emits 'p = .$018^{*}$' where '.' precedes '$'; never emit '.$.018'."""
    raw_otsl = "<fcel>Model<fcel>p-value<nl><fcel>A<fcel>p = .$018^{*}$<nl>"
    pdf_words = [
        ("Model", 40.0, 50.0, 120.0, 75.0),
        ("p-value", 400.0, 50.0, 500.0, 75.0),
        ("A", 40.0, 130.0, 70.0, 155.0),
        ("p", 400.0, 130.0, 415.0, 155.0),
        ("=", 420.0, 130.0, 435.0, 155.0),
        (".018*", 442.0, 130.0, 505.0, 155.0),
    ]
    res = project_otsl_with_pdf_words(raw_otsl, pdf_words)
    assert res.accepted is True
    assert res.numeric_fixes == 0
    assert res.projected_anchors is not None
    assert res.projected_anchors[(1, 1)] == "p = .$018^{*}$"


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


def test_inspect_pdf_attaches_ocr_grounding_only_when_opted_in():
    from bibr.ocr.pdf_inspection import inspect_pdf
    from tests.document._pdfs import PageSpec, build_pdf, text

    pdf = build_pdf(
        [
            PageSpec(
                text("Arm   Effect", 72, 700)
                + text("Drug  0.043", 72, 680)
                + text("E = mc^2", 72, 580)
            )
        ]
    )
    layout = [
        [
            {"label": "table", "task_type": "table", "bbox_2d": [50.0, 100.0, 600.0, 220.0]},
            {
                "label": "display_formula",
                "task_type": "formula",
                "bbox_2d": [50.0, 220.0, 600.0, 320.0],
            },
        ]
    ]

    without = inspect_pdf(
        pdf,
        layout,
        fill_native_text=True,
        include_outline=False,
        include_ref_geometry=False,
        min_chars=20,
        min_printable_ratio=0.85,
    )
    assert "_table_pdf_words" not in without.layout_results[0][0]
    assert "_formula_pdf_text" not in without.layout_results[0][1]

    with_grounding = inspect_pdf(
        pdf,
        layout,
        fill_native_text=True,
        include_outline=False,
        include_ref_geometry=False,
        min_chars=20,
        min_printable_ratio=0.85,
        include_ocr_grounding=True,
    )
    words = with_grounding.layout_results[0][0].get("_table_pdf_words")
    assert words and any("0.043" in w[0] for w in words)
    formula_txt = with_grounding.layout_results[0][1].get("_formula_pdf_text")
    assert formula_txt and "mc^2" in formula_txt
