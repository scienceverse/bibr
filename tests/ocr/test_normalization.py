"""Regression coverage for model-specific OCR output normalization."""

import json
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest

from bibr.ocr.normalization import normalize_ocr_output, strip_one_balanced_formula_wrapper
from bibr.ocr.profiles import GLM_PROFILE, PADDLE_PROFILE, OcrProfileName

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "paddle_vl_outputs.json"
PADDLE_OUTPUTS = json.loads(FIXTURE_PATH.read_text())


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (PADDLE_OUTPUTS["formula_simple"], "(a)_{n}=(a;q)_{n}=\\prod_{k=0}^{n-1}(1-aq^{k}),"),
        (
            PADDLE_OUTPUTS["formula_align"],
            "\\begin{align*}&\\sum_{k=0}^{n-1}(-q^2)_{2k}\\\\&\\quad=\\frac{(-q)_{n-1}}{(q^2)_{n-1}}.\\end{align*}",
        ),
        (r"\(\mathbf{\alpha}+\beta\)", r"\mathbf{\alpha}+\beta"),
        (
            "$$\\begin{aligned}a &= b\\\\\nc &= d\\end{aligned}$$",
            "\\begin{aligned}a &= b\\\\\nc &= d\\end{aligned}",
        ),
        ("```latex\n\\[x^2\\]\n```", "x^2"),
        ("  ```tex\n\\(\\boldsymbol{x}\\)\n```  ", r"\boldsymbol{x}"),
        (r"\frac{a}{b}", r"\frac{a}{b}"),
        (r"\[x + y", r"\[x + y"),
        (r"x + y\]", r"x + y\]"),
        (r"\[\[x\]", r"\[\[x\]"),
        (r"\[$$x\]", r"\[$$x\]"),
        (r"\[x$$\]", r"\[x$$\]"),
    ],
)
def test_paddle_formula_normalization_removes_one_balanced_outer_wrapper(raw, expected):
    normalized = normalize_ocr_output(PADDLE_PROFILE, "formula", raw)

    assert normalized.content == expected
    assert normalized.raw_content == raw


def test_glm_output_remains_unchanged_and_keeps_raw_content():
    raw = "  \\[x^2\\]  "

    normalized = normalize_ocr_output(GLM_PROFILE, "formula", raw)

    assert normalized.content == raw
    assert normalized.raw_content == raw


def test_paddle_table_output_is_decoded_and_retains_raw_content():
    raw = PADDLE_OUTPUTS["table_merged"]

    normalized = normalize_ocr_output(PADDLE_PROFILE, "table", raw)

    assert normalized.content == (
        '<table><thead><tr><th colspan="2">Access this article online</th></tr>'
        "<tr><th>Quick Response Code:</th><th>Website:www.ijem.in</th></tr></thead>"
        "<tbody><tr><td></td><td>DOI:<br>10.4103/2230-8210.152787</td></tr></tbody></table>"
    )
    assert normalized.raw_content == raw


def test_paddle_text_reads_inline_latex_as_printed():
    raw = r"Ada Smith\(^{1,2}\) found \(F(1, 23) = 5.02\), \(p < .05\)."

    normalized = normalize_ocr_output(PADDLE_PROFILE, "text", raw)

    assert normalized.content == "Ada Smith1,2 found F(1, 23) = 5.02, p < .05."
    assert normalized.styled == "Ada Smith<sup>1,2</sup> found F(1, 23) = 5.02, p &lt; .05."
    assert normalized.raw_content == raw


def test_glm_text_keeps_its_latex():
    raw = r"Ada Smith$^{1,2}$ found $p < .05$."

    normalized = normalize_ocr_output(GLM_PROFILE, "text", raw)

    assert (normalized.content, normalized.styled) == (raw, None)


def test_glm_table_output_remains_unchanged_and_keeps_raw_content():
    raw = "<table><tr><td>DOI:\\n10.1000/example</td></tr></table>"

    normalized = normalize_ocr_output(GLM_PROFILE, "table", raw)

    assert normalized.content == raw
    assert normalized.raw_content == raw


def test_non_paddle_profile_table_output_is_not_decoded():
    custom_profile = replace(
        PADDLE_PROFILE,
        name=cast(OcrProfileName, "custom"),
    )
    raw = "<table><tr><td>Already canonical</td></tr></table>"

    normalized = normalize_ocr_output(custom_profile, "table", raw)

    assert normalized.content == raw


def test_paddle_formula_rejects_fence_with_interior_closing_fence():
    raw = "```latex\nx\n```\ntrailer\n```"

    normalized = normalize_ocr_output(PADDLE_PROFILE, "formula", raw)

    assert normalized.content == raw
    assert normalized.raw_content == raw


def test_paddle_formula_preserves_crlf_inside_fence():
    raw = "```latex\r\n\\[x\r\n+y\\]\r\n```"

    normalized = normalize_ocr_output(PADDLE_PROFILE, "formula", raw)

    assert normalized.content == "x\r\n+y"
    assert normalized.raw_content == raw


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r"\[x^2\]", "x^2"),
        (r"\(a\) + \(b\)", r"\(a\) + \(b\)"),
        ("$$a$$ + $$b$$", "$$a$$ + $$b$$"),
        ("$E=mc^2$", "$E=mc^2$"),
    ],
)
def test_public_formula_wrapper_stripper_removes_only_a_matched_outer_pair(raw, expected):
    assert strip_one_balanced_formula_wrapper(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("$E=mc^2$", "E=mc^2"),
        ("$$E=mc^2$$", "E=mc^2"),
        ("$a$ + $b$", "$a$ + $b$"),
        (r"\(a\) + \(b\)", r"\(a\) + \(b\)"),
        ("$a + b", "$a + b"),
        # An escaped dollar is a dollar sign, not a delimiter.
        (r"$$\text{cost} = \$5 \times n$$", r"\text{cost} = \$5 \times n"),
        (r"\[ C = \$5 n \]", r"C = \$5 n"),
        (r"\(x = \$2\)", r"x = \$2"),
        (r"$p = \$5$", r"p = \$5"),
        # "\\" is a line break, so the dollar after it is a delimiter.
        (r"$x \\$", r"x \\"),
    ],
)
def test_single_dollar_option_also_removes_one_matched_inline_pair(raw, expected):
    assert strip_one_balanced_formula_wrapper(raw, single_dollar=True) == expected
