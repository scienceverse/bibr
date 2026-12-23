"""Inline LaTeX in OCR text, read as the page prints it."""

import time

import pytest

from bibr.ocr.inline_math import read_inline_math
from bibr.utils.inline_markup import plain_text


@pytest.mark.parametrize(
    ("ocr", "text", "styled"),
    [
        # A byline: raised numbers, letters and symbols
        (
            r"Ada Smith\(^{1,2}\), Bo Vega\(^{a,*}\) and Cy Lee\(^{\dagger}\)",
            "Ada Smith1,2, Bo Vegaa,* and Cy Lee†",
            "Ada Smith<sup>1,2</sup>, Bo Vega<sup>a,*</sup> and Cy Lee<sup>†</sup>",
        ),
        (r"was shown before.\(^{7,22-25}\)", "was shown before.7,22-25", None),
        # Test results are printed as ordinary text
        (r"\(F(1, 23) = 5.02\), \(p < .001\)", "F(1, 23) = 5.02, p < .001", ""),
        (r"\(\eta_{p}^{2} = 0.24\)", "ηp2 = 0.24", "η<sub>p</sub><sup>2</sup> = 0.24"),
        (r"\(\chi^2(1, N = 100) = 3.84\)", "χ2(1, N = 100) = 3.84", None),
        (r"\(\beta _{1} \ge .5\)", "β1 ≥ .5", None),
        # Units and signs
        (r"at 20\(^{\circ}\)C, \(2\ ^{\circ}\mathrm{C}\)", "at 20°C, 2 °C", ""),
        (r"\(k = 0.087 \text{ min}^{-1}\)", "k = 0.087 min-1", None),
        (r"\(\Delta T \leq 2\), \(5 \mu m\), \(\approx 99\%\)", "ΔT ≤ 2, 5 μm, ≈ 99%", ""),
        (r"$-24 \pm 21\%$", "-24 ± 21%", ""),
        (r"$3.91 \times 10^{3}^{*}$", "3.91 × 103*", "3.91 × 10<sup>3*</sup>"),
        # Accents, fractions, functions, brackets, spaces
        (r"\(\hat{y} = \bar{x}_{i}\), $\mathring{A}$", "ŷ = x̄i, Å", None),
        (r"\(\frac{1}{2}\), \(\frac{a+b}{c}\), \(\sqrt{n}\)", "1/2, (a+b)/c, √n", ""),
        (r"\(\left( \ln\alpha \right) \cdot \cos x\)", "(ln α) · cos x", ""),
        (r"\(10\,000\) of \(x\!y\)", "10 000 of xy", ""),
        (r"\(1\frac{1}{2}\) h, \(\sqrt[3]{8}\), \(\sqrt[n]{a}\)", "1 1/2 h, ∛8, n√a", None),
        (r"\(\binom{n}{k}\), \(p \leqq .05\), \(x \notin A\)", "(n k), p ≤ .05, x ∉ A", ""),
        # Nested scripts and styles
        (r"$P_{O_{2}}$", "PO2", "P<sub>O2</sub>"),
        (r"\(\mathbf{J}(r) = \textit{ab}\)", "J(r) = ab", "<b>J</b>(r) = <i>ab</i>"),
        # Two dollar signs without LaTeX between them
        (r"$P=0.004$, the $n$th of $X$", "P=0.004, the nth of X", ""),
        # Symbols without formula marks, as in some table cells
        (r"6.72 \pm 14.58, A \beta 42, 5\%", "6.72 ± 14.58, A β 42, 5%", ""),
        # Commands that only wrap text
        (r"\(\underline{\text{https://doi.org/10.1/x_y}}\)", "https://doi.org/10.1/xy", None),
        # Damaged LaTeX: nothing printed is lost
        (r"\(a}b_{c\)", "abc", None),
        (r"\(x^\)", "x", ""),
        (r"open \( and 5\) closed", "open and 5 closed", ""),
    ],
)
def test_inline_math_reads_as_printed(ocr, text, styled):
    plain, markup = read_inline_math(ocr)
    assert plain == text
    if styled is not None:
        assert (markup or "") == styled
    if markup is not None:
        assert plain_text(markup) == plain


@pytest.mark.parametrize(
    "text",
    [
        "No math at all, 5 * 3 and age_group.",
        "US$ 60 to US$ 1,419 per episode",
        "It costs $5 in item_a and $10 in item_b.",
        "Price ($) and cost ($)",
        "from $5 to $10 each",
        "between $1.5-$2.0 million, ($5-$10), $2/$3 or a $5+$2 bonus",
        "<$25,000; $25,000-$49,999; ≥$50,000",
        "in $/kg and €/$",
        "lm(df$y ~ df$x) and data$age, data$sex",
        r"saved in C:\data\in\x and C:\Program Files\P\to",
        "one \\( without its end",
        "10.86\\n Mode = 11.93, gro\\hirnrinden",
        "",
    ],
)
def test_text_without_inline_math_is_unchanged(text):
    assert read_inline_math(text) == (text, None)


def test_dollar_signs_pair_up_only_between_the_other_formulas():
    text = r"$V$ costs US$ 5, \(p < .05\), and US$ 7 for $x_{1}$"
    assert read_inline_math(text)[0] == "V costs US$ 5, p < .05, and US$ 7 for x1"


@pytest.mark.parametrize(
    "latex",
    [
        "{" * 50_000,
        "}" * 50_000,
        "^" * 50_000,
        r"\hat" * 30_000,
        r"\frac" * 20_000,
        r"\frac{" * 20_000,
        r"\left" * 30_000,
        r"\begin{" * 20_000,
        r"\quad " * 30_000,
        "x_{" * 5_000 + "a" + "}" * 5_000,
    ],
)
def test_damaged_latex_is_read_in_linear_time(latex):
    started = time.perf_counter()
    read_inline_math(rf"\({latex}\)")
    assert time.perf_counter() - started < 5


@pytest.mark.parametrize("text", ["\\(a " * 20_000, "$a " * 30_000, "$a_{" * 20_000, "$" * 60_000])
def test_formulas_that_never_end_are_read_in_linear_time(text):
    started = time.perf_counter()
    read_inline_math(text)
    assert time.perf_counter() - started < 5
