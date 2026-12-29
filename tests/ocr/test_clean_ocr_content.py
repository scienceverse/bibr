"""Direct coverage for ``clean_ocr_content``, the per-region OCR cleanup.

It repairs GLM-OCR prose artifacts (a literal ``\\t`` tab marker, dot-leader
runs, a list marker glued to its text, decode loops). Each repair must leave
alone what only looks like that artifact: LaTeX commands that start with
``\\t``, decimals, DOIs and abbreviations, and the text after a repeated run.
"""

from __future__ import annotations

import pytest

from bibr.ocr.postprocess import _find_consecutive_repeat, clean_ocr_content


@pytest.mark.parametrize(
    "latex",
    [
        r"\theta_{t+1} = \theta_t - \eta \nabla L",
        r"\tau = 2\pi",
        r"\text{RMSE} = \sqrt{x}",
        r"\tilde{x} = 1",
        r"\times",
    ],
)
def test_formula_keeps_latex_commands_that_start_with_t(latex):
    assert clean_ocr_content(latex, formula=True) == latex


def test_formula_still_drops_a_stray_tab_marker():
    assert clean_ocr_content(r"\t\theta = 1\t", formula=True) == r"\theta = 1"


def test_prose_still_drops_the_tab_marker():
    assert clean_ocr_content(r"\tThe results were robust.") == "The results were robust."


@pytest.mark.parametrize(
    "latex",
    [
        # The real Paddle fixture ``formula_simple`` after normalization.
        r"(a)_{n}=(a;q)_{n}=\prod_{k=0}^{n-1}(1-aq^{k}),",
        r"0.5\sum_i x_i",
        r"1.x + y",
        r"a....b",
    ],
)
def test_formula_skips_the_prose_repairs(latex):
    assert clean_ocr_content(latex, formula=True) == latex


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1.text", "1. text"),
        ("12)text", "12) text"),
        ("A)text", "A) text"),
        ("(a)text", "(a) text"),
        ("(1)text", "(1) text"),
        ("（1）text", "(1) text"),
        ("1）text", "1) text"),
        ("1.   text", "1. text"),
        # After a closing parenthesis a digit or quote cannot continue a
        # number or an abbreviation.
        ("(1)12 participants were excluded.", "(1) 12 participants were excluded."),
        ("（2）30 items were dropped.", "(2) 30 items were dropped."),
        ("(a)“Always” was coded as 5.", "(a) “Always” was coded as 5."),
        ("1)“Never” was coded as 1.", "1) “Never” was coded as 1."),
        ("1.“Never” was coded as 1.", "1. “Never” was coded as 1."),
    ],
)
def test_list_markers_are_still_normalised(raw, expected):
    assert clean_ocr_content(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "3.14 is the ratio of a circumference to its diameter.",
        "0.5 of the participants responded.",
        "10.1038/s41586-020-2649-2",
        r"0.5\sum_i x_i",
        "U.S. Adults and Social Media Use",
        "e.g. the effect was small.",
        "i.e., the effect was small.",
        "A.B. Smith and C. Jones",
        "(1)-(3) hold for every n.",
        "(a), (b) and (c) are shown.",
    ],
)
def test_numbers_dois_and_abbreviations_are_not_list_markers(text):
    assert clean_ocr_content(text) == text


def test_repeated_punctuation_is_still_collapsed():
    assert clean_ocr_content("Wait.......") == "Wait..."


def test_dot_leader_table_of_contents_keeps_every_entry():
    """A table of contents over 2,048 characters with spaced dot leaders was
    cut to its first entry ("1 Introduction . . . . .")."""
    entries = [f"{n} Section heading number {n}" for n in range(1, 19)]
    toc = "\r\n".join(f"{entry} {'. ' * 55}{n}" for n, entry in enumerate(entries, start=1))
    assert len(toc) >= 2048

    cleaned = clean_ocr_content(toc)

    for entry in entries:
        assert entry in cleaned
    assert cleaned.endswith("18")


def test_consecutive_repeat_keeps_the_text_after_the_run():
    unit = "ABCDEFGHIJKL"

    result = _find_consecutive_repeat("Opening words. " + unit * 12 + " closing words.")

    assert result == "Opening words. " + unit + " closing words."


def test_decode_loop_longer_than_the_search_window_is_collapsed():
    """The repeat search sees the first 50,000 characters. A decode loop that
    runs on past them (GLM allows 16,384 tokens) kept every copy beyond."""
    unit = "The results were robust. "
    loop = "Intro paragraph. " + unit * 2600

    assert len(loop) > 60_000
    assert clean_ocr_content(loop) == "Intro paragraph. The results were robust"
    assert clean_ocr_content(loop + "Closing words.") == (
        "Intro paragraph. The results were robust. Closing words."
    )


def test_shorter_catastrophic_decode_loop_below_2048_chars_is_collapsed():
    # PaddleOCR-VL 1024-token text loops often land between 300 and 1,800 chars.
    unit = "The treatment effect was significant. "
    loop = "Opening sentence. " + unit * 20
    assert 256 <= len(loop) < 2048
    assert clean_ocr_content(loop) == "Opening sentence. The treatment effect was significant"

    # Line-level decode loop below 2,048 chars.
    line_loop = "\n".join(["Observed difference was statistically significant."] * 14)
    assert 256 <= len(line_loop) < 2048
    assert clean_ocr_content(line_loop) == "Observed difference was statistically significant."

    # Formula decode loop below 2,048 chars.
    formula_loop = r"\alpha_i + \beta_i + " * 25
    assert 256 <= len(formula_loop) < 2048
    assert clean_ocr_content(formula_loop, formula=True) == r"\alpha_i + \beta_i +"


def test_short_repeat_filter_never_eats_legitimate_tables_or_citations():
    # Legitimate repetitive HTML table with identical numeric / empty cells (<2048 chars).
    html_table = (
        "<table><thead><tr><th>Var</th><th>M</th><th>SD</th></tr></thead><tbody>"
        + "<tr><td>Item</td><td>0.00</td><td>0.00</td></tr>" * 15
        + "</tbody></table>"
    )
    assert 256 <= len(html_table) < 2048
    assert clean_ocr_content(html_table) == html_table

    # Legitimate repetitive markdown/pipe table.
    md_table = "\n".join(
        ["| Var | Val | p |", "| --- | --- | --- |"] + ["| Item | 0.00 | 0.05 |"] * 12
    )
    assert 256 <= len(md_table) < 2048
    assert clean_ocr_content(md_table) == md_table

    # Legitimate repetitive bibliography citations from the same author/journal.
    citations = "\n".join(
        f"Smith, J. A. ({2010 + i}). Study {i} on clinical outcomes. Journal of Medicine, {10 + i}, 1-12."
        for i in range(12)
    )
    assert 256 <= len(citations) < 2048
    assert clean_ocr_content(citations) == citations


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("- b.moss@example.org", "* b.moss@example.org"),
        (
            "1 Harbour Institute, Oslo, Norway\n\n- b.moss@example.org (BM)",
            "1 Harbour Institute, Oslo, Norway\n\n* b.moss@example.org (BM)",
        ),
    ],
)
def test_the_star_of_a_contact_line_is_put_back(raw, expected):
    assert clean_ocr_content(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "- a.kell@example.org\n- b.moss@example.org",
        "- The panel wrote to b.moss@example.org.",
        "Contact: a-kell@example.org",
    ],
)
def test_the_marks_of_a_list_stay(text):
    assert clean_ocr_content(text) == text
