"""An OCR answer that looped until the generation limit is cut at the loop.

The looping answers are PaddleOCR-VL-1.8 output on simulated scans of JATS v1
papers (2026-12-07): the text before each loop and its repeated unit, as the
model returned them.
"""

from __future__ import annotations

import random
import time

import pytest

from bibr.ocr.runaway import (
    KEEP_FIRST_COPY_MIN_CHARS,
    MIN_LOOP_CHARS,
    MIN_SPLIT_HEIGHT,
    find_tail_loop,
    split_for_reread,
    trim_runaway_tail,
)


def _prose(words: int, seed: int = 20261207) -> str:
    rng = random.Random(seed)  # noqa: S311 - deterministic test fixture, not crypto
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    return " ".join(
        "".join(rng.choice(alphabet) for _ in range(rng.randint(2, 9))) for _ in range(words)
    )


def _looped(before: str, unit: str, copies: int, cut: str = "") -> str:
    """*before*, then *copies* of *unit*, then the copy the limit cut short."""
    return before + unit * copies + cut


@pytest.mark.parametrize(
    ("before", "unit", "cut", "kept"),
    [
        # A loop inside one token goes with the token it grew out of.
        ("2000: DOI:http://doi.org/10.1038/s00001", "0", "", "2000:"),
        # The label of the identifier goes with it.
        (
            "Journal of Physiology 239:331–360. DOI: https://doi.org/10.1111/j.11111.0010.2011",
            ".0010",
            ".00",
            "Journal of Physiology 239:331–360.",
        ),
        (
            "12:53–63. DOI: https://doi.org/10.1002/j.1400-2075.1795.t003001.xj, PMID: 1200",
            "1",
            "",
            "12:53–63. DOI: https://doi.org/10.1002/j.1400-2075.1795.t003001.xj",
        ),
        ("Cosine Similarity. http://cnl", ".org/cosine", "", "Cosine Similarity."),
        ("d01.org/701507/j.mse.com", "/12.2017", "/12.2", ""),
        (
            "prevent musculoskeletal disorders. N.J.Y.J.P.E",
            ".P",
            ".",
            "prevent musculoskeletal disorders.",
        ),
        ("A study of the effects of sexualན", "ཡཁ", "ཡ", "A study of the effects of"),
        ("of the effects of the ACVV", "-1018", "-101", "of the effects of the"),
        # A loop of short fragments is cut from its first copy on.
        (
            "25. Ohene S, Akoto L. Factors associated with",
            " the risk of",
            "",
            "25. Ohene S, Akoto L. Factors associated with",
        ),
        ("Jackendoll, R. S. (1996). Semantic ", "Object-Based ", "Object-Based", None),
        # Glued to the word before it, the first copy still goes.
        ("Jackendoll, R. S. (1996). Semantic", "Object-Based ", "Object-Based", None),
        (
            "38. Wickham H. Elegant Graphies for Data Analysis.",
            " -",
            "",
            "38. Wickham H. Elegant Graphies for Data Analysis.",
        ),
        ("44. Hyang TI, Bakkam K", ", Ria A", "", "44. Hyang TI, Bakkam K"),
        (
            "44. Hyung TI, Bakham K, Ria-S, Ria-S, Woo K",
            ", Ria-S",
            ", Ria",
            "44. Hyung TI, Bakham K, Ria-S, Ria-S, Woo K",
        ),
        (
            "CFI = 0.647, TLI = 0.570, RMSEA = 0.266, and SRMR = 0.059",
            ", \\(\\chi^{2}/df = 2175.515\\)",
            ", \\(\\chi^{2}/df = 2",
            "CFI = 0.647, TLI = 0.570, RMSEA = 0.266, and SRMR = 0.059",
        ),
        # A token the loop began in is finished.
        ("17. Badevi MM, Salah Elli, M", ". A", ".", "17. Badevi MM, Salah Elli, M."),
        (
            "7. Garcia MB, Leelio SW, Wray AA. Sexuality in th",
            "e female",
            "e",
            "7. Garcia MB, Leelio SW, Wray AA. Sexuality in the",
        ),
        (
            "49. Cibber, R.D. Weir, R.E. Fittic, D.P. Bate",
            "s, J.P. Phelp",
            "s, J.P. P",
            "49. Cibber, R.D. Weir, R.E. Fittic, D.P. Bates",
        ),
    ],
)
def test_real_loops_are_cut(before, unit, cut, kept):
    text = _looped(before, unit, 120, cut)

    trim = trim_runaway_tail(text)

    assert trim is not None
    assert trim.content == (before.rstrip() if kept is None else kept)
    assert trim.removed_chars == len(text) - len(trim.content)
    assert text[trim.loop_start :].startswith(trim.unit * 4)


def test_a_loop_that_starts_late_is_still_cut():
    # Four copies and MIN_LOOP_CHARS are enough: the budget can run out soon
    # after the loop begins.
    text = _prose(300) + " Factors associated with" + " the risk of" * 4

    trim = trim_runaway_tail(text)

    assert trim is not None
    assert trim.content.endswith("Factors associated with")


def test_a_counting_loop_is_cut_where_the_counting_starts():
    counted = " ".join(f"[{number}]" for number in range(2139, 2168))
    text = "49. Li F. A study of things. JMIR 2025;8(1):e24549. [Medline: 39836426] " + counted

    trim = trim_runaway_tail(text)

    assert trim is not None
    assert trim.content == "49. Li F. A study of things. JMIR 2025;8(1):e24549. [Medline: 39836426]"


def test_a_long_repeated_entry_keeps_its_first_copy():
    entry = "Doe, A. (2019). Title of the paper. Journal of Things, 1, 2-3."
    assert len(entry) >= KEEP_FIRST_COPY_MIN_CHARS
    text = "Earlier entry (2018). " + (entry + " ") * 30 + "Doe, A. (20"

    trim = trim_runaway_tail(text)

    assert trim is not None
    assert trim.content == "Earlier entry (2018). " + entry


def test_long_text_without_a_loop_is_left_alone():
    assert trim_runaway_tail(_prose(900)) is None


def test_a_loop_that_does_not_reach_the_end_is_left_alone():
    # The repeat pass of clean_ocr_content owns repeats inside an answer; a
    # loop the model left by itself did not eat the budget.
    text = "Table 1 continued. " * 40 + _prose(30)

    assert trim_runaway_tail(text) is None


@pytest.mark.parametrize(
    "tail",
    [
        # Twice is language, three times is a list.
        "had had",
        "0.001, 0.001, 0.001",
        # A run shorter than MIN_LOOP_CHARS: a row of dots, a long zero run.
        "." * (MIN_LOOP_CHARS - 1),
        "1" + "0" * (MIN_LOOP_CHARS - 2),
        # Numbers in one format are data unless they count upward by one.
        "0.12 0.15 0.18 0.22 0.31 0.45 0.51 0.62 0.71 0.75 0.80 0.91",
        "12, 15, 18, 22, 31, 45, 51, 62, 71, 75, 80, 91",
        # A short scale is not a counting loop.
        "1 2 3 4 5 6 7",
        # The ends of real answers the limit cut, without a loop.
        "the three-way interaction [\\(F(15.19, 2265.33) = 0.81\\), \\(p = .668\\), "
        "\\(\\eta p^{2} = 0",
        "Infant Behavior & Development 17, no. 2: 119–129. https://doi.org/10.1016",
        "Psychological Research, 73, 512–526. https://doi.org/10.1007/s00426-009-0234-2\n\nHommel,",
    ],
)
def test_ends_that_are_not_loops_are_left_alone(tail):
    assert trim_runaway_tail(_prose(200) + " " + tail) is None


def test_the_shortest_unit_that_explains_the_tail_is_reported():
    text = _prose(20) + " " + "abcabc" * 50

    found = find_tail_loop(text)

    assert found is not None
    start, unit_len = found
    assert unit_len == 3
    assert text[start:] == "abc" * 100


def test_a_text_that_is_one_long_run_is_handled_quickly():
    text = "x" * 20_000

    started = time.perf_counter()
    trim = trim_runaway_tail(text)

    assert time.perf_counter() - started < 1.0
    assert trim is not None
    assert trim.content == ""


def test_a_crop_is_split_in_the_gap_nearest_the_middle():
    from PIL import Image, ImageDraw

    img = Image.new("L", (200, 300), 255)
    draw = ImageDraw.Draw(img)
    for top in range(10, 300, 30):  # lines 20 px high, gaps of 10 px
        draw.rectangle((10, top, 190, top + 19), fill=0)

    halves = split_for_reread(img)

    assert halves is not None
    top, bottom = halves
    assert top.size[1] + bottom.size[1] == 300
    cut = top.size[1]
    assert 105 <= cut <= 195
    assert (cut - 10) % 30 >= 20  # the cut row is in a gap, not on a line


def test_a_low_crop_is_not_split():
    from PIL import Image

    assert split_for_reread(Image.new("RGB", (400, MIN_SPLIT_HEIGHT - 1), "white")) is None


@pytest.mark.parametrize(
    ("prefix", "unit", "copies", "expected"),
    [
        (
            "本研究旨在探讨城市老年人睡眠质量与抑郁症状之间的关系，结果显示睡眠质量差的老年人抑郁症状检出率显著高于睡眠质量好的老年人。",
            "睡眠质量的",
            60,
            "本研究旨在探讨城市老年人睡眠质量与抑郁症状之间的关系，结果显示睡眠质量差的老年人抑郁症状检出率显著高于睡眠质量好的老年人。",
        ),
        (
            "本研究旨在探讨城市老年人睡眠质量与抑郁症状之间的关系，多因素分析表明，",
            "的",
            200,
            "本研究旨在探讨城市老年人睡眠质量与抑郁症状之间的关系，多因素分析表明，",
        ),
        (
            "本研究の目的は、高齢者における睡眠の質と抑うつ症状との関連を明らかにすることである。その結果、",
            "睡眠の質が",
            40,
            "本研究の目的は、高齢者における睡眠の質と抑うつ症状との関連を明らかにすることである。その結果、",
        ),
        (
            "การศึกษานี้มีวัตถุประสงค์เพื่อศึกษาความสัมพันธ์ระหว่างคุณภาพการนอนหลับและภาวะซึมเศร้าในผู้สูงอายุ",
            "ผู้สูงอายุ",
            40,
            "การศึกษานี้มีวัตถุประสงค์เพื่อศึกษาความสัมพันธ์ระหว่างคุณภาพการนอนหลับและภาวะซึมเศร้าใน",
        ),
    ],
)
def test_unspaced_script_paragraphs_are_preserved_when_loop_is_trimmed(
    prefix, unit, copies, expected
):
    trim = trim_runaway_tail(prefix + unit * copies)

    assert trim is not None
    assert trim.content == expected


def test_unspaced_script_followed_by_doi_loop_keeps_paragraph_and_drops_doi():
    prefix = "本研究旨在探讨城市老年人睡眠质量与抑郁症状之间的关系。"
    text = prefix + "https://doi.org/10.1038/s0000" + "0" * 300

    trim = trim_runaway_tail(text)

    assert trim is not None
    assert trim.content == prefix


@pytest.mark.parametrize(
    "text",
    [
        "Authors: "
        + " ".join(
            str(i).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")) for i in range(1, 40)
        ),
        "Authors: x" + " ²" * 20,
        "步骤 " + " ".join("①②③④⑤⑥⑦⑧⑨"),
        "步骤：" + "、".join("①②③④⑤⑥⑦⑧⑨"),
        " ".join("9" * 4400 for _ in range(12)) + " ",
    ],
)
def test_superscript_circled_and_huge_digits_do_not_crash(text):
    # Must never raise IndexError or int-conversion ValueError.
    trim_runaway_tail(text)


def test_huge_number_before_counting_loop_still_trims_counting_tail():
    prefix = "x " + "1" * 5000
    text = prefix + " " + " ".join(str(i) for i in range(100, 160))

    trim = trim_runaway_tail(text)

    assert trim is not None
    assert trim.content == prefix


def test_arabic_indic_counting_loop_still_trims():
    trans = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
    text = "مراجع " + " ".join(f"[{str(i).translate(trans)}]" for i in range(1, 40))

    trim = trim_runaway_tail(text)

    assert trim is not None
    assert trim.content == "مراجع"


def test_reread_holds_first_checks_coverage_across_scripts():
    from bibr.ocr.runaway import reread_holds_first

    en = "The first paragraph of the paper has a good reading of its text."
    assert reread_holds_first(en, en + "\nAnd the second paragraph follows cleanly.")
    assert not reread_holds_first(en, "")
    assert not reread_holds_first(en, "last line only.")
    assert reread_holds_first("", "Recovered text from halves.")
    assert not reread_holds_first("", "")
    assert reread_holds_first("1", "1. First reference")
    zh = "本研究旨在探讨城市老年人睡眠质量与抑郁症状之间的关系。"
    assert reread_holds_first(zh, zh + "结果显示显著相关。")
    assert not reread_holds_first(zh, "结论。")
