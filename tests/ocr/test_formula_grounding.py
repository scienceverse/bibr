"""Tests for grounded equation anti-hallucination verification and safe repair."""

from __future__ import annotations

from bibr.ocr.formula_grounding import verify_and_ground_formula


def test_repairs_unambiguous_single_digit_hallucination_in_latex():
    # VLM misread 0.043 as 0.048 and 1.96 as 1.98; exponent ^2 must stay untouched.
    vlm = r"y_i = 0.048 x_i^2 + 1.98 \beta_1"
    pdf = "yi = 0.043 xi2 + 1.96 β1 (12)"

    res = verify_and_ground_formula(vlm, pdf)
    assert res.verified is True
    assert res.repairs == (("0.048", "0.043"), ("1.98", "1.96"))
    assert res.latex == r"y_i = 0.043 x_i^2 + 1.96 \beta_1"
    assert res.detected_tag == "12"
    assert res.numeric_drift_before == 2
    assert res.numeric_drift_after == 0


def test_does_not_corrupt_latex_when_constant_counts_differ_or_diff_gt_one_digit():
    vlm = r"\frac{12.34}{56.78} + \hspace{10pt} x"
    # Multi-digit structural difference (12.34 vs 99.99) is flagged, never blindly rewritten.
    pdf = "99.99 / 56.78 + x"
    res = verify_and_ground_formula(vlm, pdf)
    assert res.verified is False
    assert res.repairs == ()
    assert res.latex == vlm
    assert res.numeric_drift_after == 1


def test_the_same_numbers_in_another_order_are_no_misreading():
    fraction = r"p = \frac{0.05}{0.06}"

    res = verify_and_ground_formula(fraction, "p = 0.06 0.05")

    assert (res.latex, res.repairs, res.verified) == (fraction, (), True)


def test_detects_unbalanced_braces_envs_and_repetition_loops():
    bad_brace = r"\frac{a + b}{c"
    res_b = verify_and_ground_formula(bad_brace)
    assert res_b.verified is False
    assert res_b.unbalanced_braces is True

    bad_env = r"\begin{aligned} x &= 1 \end{matrix}"
    res_e = verify_and_ground_formula(bad_env)
    assert res_e.verified is False
    assert res_e.unbalanced_envs is True

    loop = r"x = " + " + a_1 b_1" * 8
    res_l = verify_and_ground_formula(loop)
    assert res_l.verified is False
    assert res_l.has_repetition_loop is True


def test_broken_pdf_font_skips_numeric_grounding_without_false_failure():
    vlm = r"\alpha = 0.05"
    broken_pdf = "\ue001 = 0.09"
    res = verify_and_ground_formula(vlm, broken_pdf)
    assert res.verified is True
    assert res.latex == vlm
    assert res.reason == "syntax_only_ok"
