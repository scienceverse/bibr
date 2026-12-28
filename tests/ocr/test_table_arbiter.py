"""Tests for zero-regression table arbiter and document-level font-trust voting."""

from __future__ import annotations

from bibr.ocr.table_arbiter import FontTrustTracker, arbitrate_table, score_grid_quality


def test_font_trust_tracker_requires_minimum_hits_and_share():
    tracker = FontTrustTracker(min_hits=5, min_broken_share=0.20)
    tracker.record_text("Normal clean paragraph with one stray \ufffd mark.")
    assert tracker.is_untrusted() is False

    tracker_bad = FontTrustTracker(min_hits=5, min_broken_share=0.20)
    tracker_bad.record_text("\ue001\ue002\ue003\ue004\ue005\ue006 abc")
    assert tracker_bad.is_untrusted() is True


def test_arbiter_picks_projected_paddle_when_ae3_is_doubtful():
    raw_otsl = (
        "<fcel>Arm<fcel>Mean<fcel>SD<nl>"
        "<fcel>A<fcel>12.4<fcel>1.8<nl>"  # VLM misread 1.3 as 1.8
    )
    pdf_words = [
        ("Arm", 40.0, 50.0, 120.0, 80.0),
        ("Mean", 400.0, 50.0, 490.0, 80.0),
        ("SD", 700.0, 50.0, 760.0, 80.0),
        ("A", 40.0, 140.0, 80.0, 170.0),
        ("12.4", 400.0, 140.0, 480.0, 170.0),
        ("1.3", 700.0, 140.0, 760.0, 170.0),
    ]
    ae3_grid = [["Arm", "Mean SD"], ["A", "12.4 1.3"]]
    ae3_html = (
        "<table><tr><td>Arm</td><td>Mean SD</td></tr><tr><td>A</td><td>12.4 1.3</td></tr></table>"
    )

    res = arbitrate_table(
        raw_otsl,
        pdf_words,
        ae3_html=ae3_html,
        ae3_grid=ae3_grid,
        ae3_doubtful=True,
        ae3_kept=1.0,
    )
    assert res.winner == "projected_paddle"
    assert "1.3" in res.html and "1.8" not in res.html


def test_arbiter_keeps_clean_ae3_when_paddle_otsl_is_malformed():
    malformed_otsl = "<fcel>Arm<fcel>Mean<lcel"  # truncated / incomplete
    pdf_words = [
        ("Arm", 40.0, 50.0, 120.0, 80.0),
        ("Mean", 400.0, 50.0, 490.0, 80.0),
        ("A", 40.0, 140.0, 80.0, 170.0),
        ("12.4", 400.0, 140.0, 480.0, 170.0),
    ]
    ae3_grid = [["Arm", "Mean"], ["A", "12.4"]]
    ae3_html = "<table><tr><td>Arm</td><td>Mean</td></tr><tr><td>A</td><td>12.4</td></tr></table>"

    res = arbitrate_table(
        malformed_otsl,
        pdf_words,
        ae3_html=ae3_html,
        ae3_grid=ae3_grid,
        ae3_doubtful=False,
        ae3_kept=1.0,
    )
    assert res.winner == "ae3_tl"
    assert res.html == ae3_html


def test_arbiter_falls_back_to_raw_paddle_on_untrusted_font_or_scan():
    raw_otsl = "<fcel>Arm<fcel>Mean<nl><fcel>A<fcel>12.4<nl>"
    pdf_words = [("Arm", 40.0, 50.0, 120.0, 80.0)]

    res_scan = arbitrate_table(raw_otsl, [])
    assert res_scan.winner == "raw_paddle"
    assert res_scan.reason == "no_pdf_words"
    assert "12.4" in res_scan.html

    res_font = arbitrate_table(raw_otsl, pdf_words, font_untrusted=True)
    assert res_font.winner == "raw_paddle"
    assert res_font.reason == "font_untrusted"


def test_score_grid_quality_detects_merged_numeric_cells_and_extra_numbers():
    pdf_words = [
        ("A", 10.0, 100.0, 40.0, 120.0),
        ("1.2", 200.0, 100.0, 250.0, 120.0),
        ("3.4", 400.0, 100.0, 450.0, 120.0),
        ("5.6", 600.0, 100.0, 650.0, 120.0),
    ]
    bad_grid = [["Col", "Vals"], ["A", "1.2 3.4 5.9"]]
    metrics = score_grid_quality(bad_grid, pdf_words)
    assert metrics.merged_number_cells == 1
    assert metrics.extra_number_count == 1
