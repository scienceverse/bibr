"""A printed line that two overlapping boxes both hold is read once, in the box where it belongs."""

from __future__ import annotations

import time

import pytest

from bibr.ocr.shared_lines import read_shared_lines_once
from bibr.pipeline.stages.ocr import _postprocess_ocr_regions

# A page of 800 points with letters of 4 points: a letter is 5 high in the units of the boxes.
_LINE = 15


def _box(top: float, text: str, *, label: str = "text", left: float = 100, **more) -> dict:
    """A box around the lines of *text*, the first of which is printed at *top*."""
    bottom = top + _LINE * len(text.split("\n"))
    return {
        "native_label": label,
        "label": "text",
        "bbox_2d": [left, top, 900, bottom],
        "content": text,
        "_native_text_used": True,
        "_font_size": 4.0,
        "_page_h": 800.0,
        **more,
    }


def _read(*boxes: dict) -> list[str]:
    page = list(boxes)
    read_shared_lines_once(page)
    return [box["content"] for box in page]


# --- Paragraphs ---------------------------------------------------------------------------------


def test_line_that_opens_the_next_paragraph_leaves_the_box_above():
    above = "The first study asked how people choose.\nSecond, does a larger sum change what the"
    below = "Second, does a larger sum change what the\ngroup decides?"
    assert _read(_box(100, above), _box(115, below)) == [
        "The first study asked how people choose.",
        below,
    ]


def test_line_that_ends_a_sentence_stays_in_the_box_above():
    above = "We counted how many of the samples in each of the rooms\nwere lost before the visit."
    below = "were lost before the visit.\nThe next step was a second count."
    assert _read(_box(100, above), _box(115, below)) == [above, "The next step was a second count."]


def test_line_that_runs_on_into_the_lower_box_is_read_there():
    above = "Short title\nMost of the visitors who came to the lake on a Sunday in"
    below = "Most of the visitors who came to the lake on a Sunday in\nspring had a boat."
    assert _read(_box(100, above), _box(115, below)) == ["Short title", below]


def test_line_of_its_own_keeps_its_box():
    above = "Several reports describe how rarely this was seen.\nThe Current Study"
    assert _read(_box(100, above), _box(115, "The Current Study")) == [
        "Several reports describe how rarely this was seen.",
        "The Current Study",
    ]


@pytest.mark.parametrize(
    "first, rest",
    [
        # A mark, a number or a letter opens the next line.
        ("Received: 3 May 2020 / Accepted: 4 June 2020", "© The Authors 2020"),
        ("1 Institute of Lakes, Musterstadt, Germany", "2 Institute of Boats, Exampletown"),
        ("a Institute of Lakes, Musterstadt, Germany", "b Institute of Boats, Exampletown"),
        # So does a label.
        ("Academic Editor: Anna Muster", "Received: 3 May 2020"),
        ("示例大学湖泊研究所，示例市 100000", "通信作者：张三，Email：zhang@example.org"),
        ("示例大学湖泊研究所，示例市 100000", "【摘要】 本研究调查了三个湖泊上的船只"),
        # The line above is short, or ends in a note number or a bracket.
        ("Keywords:", "boats, birds, lakes, visitors, spring,\nautumn"),
        ("Consent of all the visitors", "The visitors agreed to be counted."),
        ("All of the boats were counted as before.12,13", "Visitors came to the lake in"),
        ("[version 1; peer review: 2 approved]", "Anna Muster1, Ben Example2, Cora Test3"),
    ],
)
def test_line_above_a_break_keeps_its_box(first, rest):
    assert _read(_box(100, first), _box(100, f"{first}\n{rest}")) == [first, rest]


def test_line_is_short_only_next_to_ordinary_lines():
    # Two printed lines that a hyphen joined are one line in the box.
    joined = "The boats on the lake were counted from the shore and from the bridge in the morning"
    lines = [
        "In the evening they were counted once more.",
        "Most of the visitors to the lake on a Sunday",
        "Anna Muster counted in the first spring of",
        "the study, and Ben Example in the second one",
        "and in the autumn.",
    ]
    boxes = _box(100, "\n".join([joined, *lines[:3]])), _box(145, "\n".join(lines[2:]))
    assert _read(*boxes) == ["\n".join([joined, *lines])]


def test_first_line_of_a_paragraph_or_a_note_goes_back_to_it():
    for whole in (
        "2\nInstitute of Lakes, Musterstadt, Germany",
        "Lakes, rivers, boats,\nBirds, visitors and the weather in the spring",
        "This was seen at each of the lakes that we went to in the year.\nand boats were rare there.",
        "* Correspondence\nAnna Muster, Institute of Lakes",
        "Korrespondenzadresse\nAnna Muster, Institut für Seen",
        "* Autor para correspondencia.\nCorreo electrónico: anna.muster@example.org",
        "3 Institute of Lakes\nMusterstadt, Germany",
    ):
        first = whole.split("\n")[0]
        assert _read(_box(100, first), _box(100, whole)) == [whole]


def test_two_parts_of_one_paragraph_become_one_box():
    lines = [
        "Most of the visitors who came to the lake on a Sunday",
        "in spring had a boat, and some of them came with two",
        "or three children who had never been there before",
    ]
    above, below = _box(100, "\n".join(lines[:2])), _box(115, "\n".join(lines[1:]))
    page = [above, below]
    read_shared_lines_once(page)
    assert page == [above]
    assert above["content"] == "\n".join(lines)
    assert above["bbox_2d"] == [100, 100, 900, 145]


def test_items_of_a_list_keep_their_boxes():
    for items in (
        "(B) Mean number of boats that were seen on the lake.\n(C) Mean number of birds.",
        "(B) Mean number of boats that were seen on the lake.\n(C and D) Mean number of birds.",
        "7. Count the boats that you see on the lake.\n8. Count the birds.",
    ):
        first, rest = items.split("\n")
        assert _read(_box(100, first), _box(100, items)) == [first, rest]


def test_bold_line_above_a_paragraph_keeps_its_box():
    line, text = "Boats, birds and visitors on both of the lakes", "Table 3 shows how many we saw."
    bold = _box(100, line, _styled=f"<b>{line}</b>")
    whole = _box(100, f"{line}\n{text}", _styled=f"<b>{line}</b>\n{text}")
    assert _read(bold, whole) == [line, text]
    assert _read(_box(100, line), _box(100, f"{line}\n{text}")) == [f"{line}\n{text}"]


@pytest.mark.parametrize(
    "name", ["Anna B. Muster, PhD*", "Ben van der Example1,", "Muster-Example C."]
)
def test_name_stays_above_the_address(name):
    block = f"{name}\nInstitute of Lakes and Rivers, University of Musterstadt, Germany"
    assert _read(_box(100, name), _box(100, block)) == [block]


def test_address_of_an_author_stays_below_the_name():
    above = "CORRESPONDENCE\nAnna Muster\nanna.muster@example.org"
    below = "anna.muster@example.org\nRECEIVED 3 May 2020"
    assert _read(_box(100, above), _box(130, below)) == [above, "RECEIVED 3 May 2020"]


def test_raised_number_goes_with_the_address_below_it():
    above = "7\nInstitute of Lakes, Musterstadt, Germany\n8"
    below = "8\nInstitute of Boats, Musterstadt, Germany"
    assert _read(_box(100, above), _box(130, below)) == [
        "7\nInstitute of Lakes, Musterstadt, Germany",
        below,
    ]


def test_paragraphs_in_chinese():
    first, second, third = (
        "本研究调查了三个湖泊上的船只数量，并比较了春季和",
        "秋季的结果。",
        "第二项研究询问了游客为什么选择这些湖泊，以及他们",
    )
    fourth = "在那里停留了多长时间。"
    assert _read(
        _box(100, f"{first}\n{second}\n{third}"),
        _box(130, f"{third}\n{fourth}"),
    ) == [f"{first}\n{second}", f"{third}\n{fourth}"]
    assert _read(_box(100, f"{first}\n{second}"), _box(115, second)) == [f"{first}\n{second}"]


def test_chinese_and_latin_letters_of_a_line_have_their_own_width():
    # Three full lines, of which the second has the most characters.
    whole = (
        "研究人员在春天的每个星期天都在湖边的桥上各数\n"
        "一次 ABC-12、DEF-34 和 GHI-56 这三种船，并\n"
        "记录了每条船的颜色和大小。"
    )
    first, *_, last = whole.split("\n")
    assert _read(_box(100, first), _box(100, whole)) == [whole]
    assert _read(_box(100, whole), _box(130, last)) == [whole]


@pytest.mark.parametrize(
    "first, new, rest",
    [
        (
            "［1］ Muster A， Example B. Boats，2020，12（3）：\n1245",
            "［2］ Test C. Birds，2021，13：",
            "e10067",
        ),
        (
            "［1］ 张三，李四. 湖泊上的船只. 湖泊，2020，\n12：45",
            "［2］ 王五. 湖边的鸟. 湖泊，2021，",
            "13：67",
        ),
        (
            "山田太郎・鈴木花子．2020．湖の船．\n湖沼と河川の研究．12: 45–50．",
            "佐藤一郎．2021．湖の鳥と船．湖",
            "沼と河川の研究．13: 67–70．",
        ),
    ],
)
def test_new_reference_in_chinese_and_japanese_print(first, new, rest):
    boxes = [
        _box(100, f"{first}\n{new}", label="reference_content"),
        _box(130, f"{new}\n{rest}", label="reference_content"),
    ]
    assert _read(*boxes) == [first, f"{new}\n{rest}"]


def test_reference_in_two_languages_stays_in_one_box():
    # One number holds the English and the Chinese form, which opens with the same names and year.
    whole = "［1］ Zhang S，Li S. Lakes，2020\n（6）：44\n张三，李四. 湖泊研究，2020（6）：44"
    last = _box(130, whole.split("\n")[-1], label="reference_content")
    assert _read(_box(100, whole, label="reference_content"), last) == [whole]


def test_japanese_reference_goes_on_in_the_lower_box():
    upper = "山田太郎・鈴木花子．2020．湖の船の\n数と天気の関係について．夏の観察．"
    lower = "数と天気の関係について．夏の観察．\n湖沼研究．12: 45–50．"
    boxes = _box(100, upper, label="reference_content"), _box(115, lower, label="reference_content")
    assert _read(*boxes) == [upper + "\n湖沼研究．12: 45–50．"]


# --- A box that another one holds ---------------------------------------------------------------


def test_box_with_a_piece_of_a_sentence_goes():
    above = "What, if anything, do you think this choice says about the views\nof the visitors?"
    assert _read(_box(100, above), _box(115, "of the visitors?")) == [above]


def test_box_in_the_middle_of_another_goes():
    whole = "Lakes were visited twice.\nBoats were counted from the shore.\nBirds were not counted."
    small = _box(115, "Boats were counted from the shore.")
    assert _read(_box(100, whole), small) == [whole]
    small = _box(115, "Boats were counted from the shore.")
    assert _read(small, _box(100, whole)) == [whole]


def test_first_line_that_comes_after_its_box_goes():
    # A box in the wrong place would put the line behind the text below it.
    whole = "Number of boats\nThe boats were counted from the shore, twice a day."
    assert _read(_box(100, whole), _box(100, "Number of boats")) == [whole]
    heading = _box(100, "Number of boats", label="paragraph_title")
    assert _read(_box(100, whole), heading) == [whole, "Number of boats"]


def test_only_line_that_is_a_piece_of_a_line_goes():
    whole = (
        "Table 3 Boats on the lake in the spring of 2020\nEach number is the mean of two visits."
    )
    small = _box(100, "Boats on the lake", label="figure_title", left=200)
    assert _read(_box(100, whole, label="figure_title"), small) == [whole]


def test_label_of_a_table_is_not_lost_in_a_line_read_across():
    caption = "Table B1 | Boats on the lake."
    across = _box(100, f"Appendix B {caption}", label="figure_title")
    below = _box(105, f"{caption}\nEach number is the mean of two visits.", label="figure_title")
    assert caption in _read(across, below)[1]
    assert _read(across, _box(105, caption, label="figure_title"))[1:] == [caption]


def test_box_that_stays_keeps_its_kind_and_covers_the_other_one():
    whole = "Most of the visitors who came to the lake on\na Sunday in spring had a boat."
    small, abstract = _box(95, whole.split("\n")[0], left=90), _box(100, whole, label="abstract")
    page = [small, abstract]
    read_shared_lines_once(page)
    assert page == [abstract]
    assert abstract["bbox_2d"] == [90, 95, 900, 130]


# --- Headings -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "heading, text",
    [
        ("2.1 Number of boats", "We counted the boats on each lake from the shore, twice a day."),
        ("Number of boats and birds on the lakes in the spring", "We counted them twice a day."),
        ("KEYWORDS", "boats, birds, lakes, visitors, spring, autumn"),
        ("Author Affiliations", "Department of Lakes, University of Musterstadt, Germany"),
        ("Data Availability", "https://example.org/boats/2020"),
        ("Boat culture", "mBOAT counts were made on each of the lakes, twice a day."),
        (
            "2.4. Boat Extraction and mBOAT Analysis",
            "mBOAT levels were measured in each of the two lakes.",
        ),
        ("3.2 两个湖泊上船只和游客数量的统计", "本研究在春季统计了两个湖泊上的所有船只。"),
    ],
)
def test_heading_leaves_the_text_below_it(heading, text):
    boxes = _box(100, heading, label="paragraph_title"), _box(100, f"{heading}\n{text}")
    assert _read(*boxes) == [heading, text]


def test_heading_leaves_the_text_above_it():
    above = "Birds were not counted, as we could not tell them apart.\nVisitors"
    assert _read(_box(100, above), _box(115, "Visitors", label="paragraph_title")) == [
        "Birds were not counted, as we could not tell them apart.",
        "Visitors",
    ]


@pytest.mark.parametrize(
    "text",
    [
        "In spring we counted all of the boats that came to\nthe lake on a Sunday.",
        "*CORRESPONDENCE\nAnna Muster\nanna.muster@example.org",
        "Figure 1\nBoats on the Two Lakes in Spring",
    ],
)
def test_first_line_of_a_text_is_no_heading(text):
    first = _box(100, text.split("\n")[0], label="paragraph_title")
    assert _read(first, _box(100, text)) == [text]


def test_heading_in_the_line_of_its_text_ends_at_the_colon():
    line = "2.1 Boats on the lake: We counted all of the boats that came to"
    heading = _box(
        100, line, label="paragraph_title", _styled="<b>2.1 Boats on the lake:</b>" + line[22:]
    )
    text = _box(100, f"{line}\nthe lake on a Sunday in spring.")
    text["_styled"] = f"{heading['_styled']}\nthe lake on a <i>Sunday</i> in spring."
    assert _read(heading, text) == [
        "2.1 Boats on the lake:",
        "We counted all of the boats that came to\nthe lake on a Sunday in spring.",
    ]
    assert heading["_styled"] == "<b>2.1 Boats on the lake:</b>"
    assert text["_styled"].startswith("We counted")


def test_two_lines_of_a_heading_box_that_open_a_text_go_back_to_it():
    text = "Boats\n2.1 Number of boats: We counted all of the boats that came to\nthe lake."
    heading = _box(100, "\n".join(text.split("\n")[:2]), label="paragraph_title")
    assert _read(heading, _box(100, text)) == [text]


def test_colon_that_only_the_plain_line_has():
    # The styled line comes from another reading of the page and can lack a sign.
    line = "2.1 Boats on the lake: We counted all of the boats that came to"
    styled = "<b>2.1 Boats on the lake</b> We counted all of the boats that came to"
    heading = _box(100, line, label="paragraph_title", _styled=styled)
    text = _box(100, f"{line}\nthe lake on a Sunday.", _styled=f"{styled}\nthe lake on a Sunday.")
    assert _read(heading, text) == [
        "2.1 Boats on the lake:",
        "We counted all of the boats that came to\nthe lake on a Sunday.",
    ]
    assert "_styled" not in heading
    assert "_styled" not in text
    # Or it has the wide sign of Chinese print.
    line = "2.1 湖泊上的船只: 我们在春季统计了两个湖泊上的所有船只和"
    styled = "<b>2.1 湖泊上的船只</b>：我们在春季统计了<i>两个</i>湖泊上的所有船只和"
    heading = _box(100, line, label="paragraph_title", _styled=styled)
    text = _box(100, f"{line}\n游客。", _styled=f"{styled}\n游客。")
    assert _read(heading, text) == ["2.1 湖泊上的船只:", line[12:] + "\n游客。"]
    assert text["_styled"] == "我们在春季统计了<i>两个</i>湖泊上的所有船只和\n游客。"


def test_line_that_is_bold_as_a_whole_is_a_heading():
    line = "2.1 Study 1: Number of boats that were seen on each of the lakes in"
    rest = "the spring\nWe counted the boats twice a day, always from the same place."
    heading = _box(100, line, label="paragraph_title")
    text = _box(100, f"{line}\n{rest}", _styled=f"<b>{line}</b>\n{rest}")
    assert _read(heading, text) == [line, rest]
    label = _box(100, "*CORRESPONDENCE", label="paragraph_title")
    whole = "*CORRESPONDENCE\nAnna Muster"
    text = _box(100, whole, _styled="<b>*CORRESPONDENCE</b>\nAnna Muster")
    assert _read(label, text) == [whole]


def test_line_of_a_text_that_is_all_bold_is_no_heading():
    line = "boats/on-the-lakes/places/2011/1_327/"
    whole = f"{line}\ndefault.htm). We counted the boats twice a day,\nalways from the same place."
    heading = _box(100, line, label="paragraph_title")
    text = _box(100, whole, _styled=f"<b>{whole}</b>")
    assert _read(heading, text) == [whole]


def test_running_head_leaves_the_paragraph_that_goes_on_below_it():
    head = "BOATS AND BIRDS ON TWO LAKES IN THE SPRING"
    text = "ones that we saw in the year before (see Table S4), so that the number of"
    boxes = _box(100, head, label="paragraph_title"), _box(100, f"{head}\n{text}")
    assert _read(*boxes) == [head, text]


def test_heading_in_two_boxes_becomes_one():
    size = {"label": "paragraph_title", "_print_style": [10.0, 7, True, False]}
    whole = "3.2 Boats and Visitors on the\nTwo Lakes in Spring"
    first, second = whole.split("\n")
    assert _read(_box(100, first, **size), _box(100, whole, **size)) == [whole]
    assert _read(_box(100, whole, **size), _box(115, second, **size)) == [whole]
    last = f"{second}\nand Autumn"
    assert _read(_box(100, whole, **size), _box(115, last, **size)) == [f"{whole}\nand Autumn"]


def test_two_numbered_headings_of_one_size_stay_two():
    size = {"label": "paragraph_title", "_print_style": [10.0, 7, True, False]}
    both = "2 Methods\n2.1 Boats"
    assert _read(_box(100, both, **size), _box(115, "2.1 Boats", **size)) == both.split("\n")
    assert _read(_box(100, "2 Methods", **size), _box(100, both, **size)) == both.split("\n")


def test_two_headings_of_different_size_stay_two():
    both = _box(100, "Methods\nBoats", label="paragraph_title", _print_style=(10.2, 700, False))
    second = _box(115, "Boats", label="paragraph_title", _print_style=(8.7, 700, False))
    assert _read(both, second) == ["Methods", "Boats"]


def test_heading_that_reaches_into_the_text_keeps_its_own_line():
    heading = "2.1 Boats\nWe counted all of the boats that came to"
    text = "We counted all of the boats that came to\nthe lake on a Sunday in spring."
    boxes = _box(100, heading, label="paragraph_title"), _box(115, text)
    assert _read(*boxes) == [heading, text]


def test_text_box_around_the_last_line_of_a_heading_goes():
    heading = "3.6 Boats that were seen on the lakes\nin the spring of each year"
    for label in ("text", "paragraph_title"):
        last = _box(115, "in the spring of each year", label=label)
        assert _read(_box(100, heading, label="paragraph_title"), last) == [heading]


# --- References, captions and notes -------------------------------------------------------------


@pytest.mark.parametrize("label, left", [("text", 140), ("reference_content", 100)])
def test_reference_in_two_boxes_becomes_one(label, left):
    above = "Muster, A. B., & Example, C. (2020). Boats on two lakes.\nJournal of Boats, 5(1), 1–9."
    below = "Journal of Boats, 5(1), 1–9.\nhttps://doi.org/10.1000/boats.1"
    assert _read(_box(100, above, label=label), _box(115, below, label=label, left=left)) == [
        above + "\nhttps://doi.org/10.1000/boats.1"
    ]


@pytest.mark.parametrize("label", ["text", "reference_content"])
def test_new_reference_stays_in_the_lower_box(label):
    above = "boats on two lakes. Journal of Boats, 5(1), 1–9\nMuster, A. B. (2020). Boats on the"
    below = "Muster, A. B. (2020). Boats on the\nsmaller lake. Journal of Boats, 6(2), 11–19."
    assert _read(_box(100, above, label=label), _box(115, below, label=label)) == [
        "boats on two lakes. Journal of Boats, 5(1), 1–9",
        below,
    ]


def test_next_reference_of_a_numbered_list_has_the_next_number():
    def boxes(whole, *rows):
        lines = whole.split("\n")
        part = "\n".join(lines[rows[0] :])
        one = _box(100, "\n".join(lines[: rows[1]]), label="reference_content")
        return one, _box(100 + 15 * rows[0], part, label="reference_content")

    # The last line of the upper box is the first one of the lower box.
    for lines in (
        "12. Muster AB. Boats on two lakes. J Boats 2020;5:1.\n13. van den Example C. Birds.\nBirds 7.",
        "[8] Muster AB. Boats on two lakes. J Boats 2020;5:1.\n[9] “Birds on a lake”. Example Press.\n2021.",
        "12. Muster AB. Boats (accessed on\n18 May 2020).\n13. *Example C. Birds on a lake.\n2021.",
    ):
        rows = lines.split("\n")
        cut = len(rows) - 2
        upper, lower = boxes(lines, cut, cut + 1)
        assert _read(upper, lower) == ["\n".join(rows[:cut]), "\n".join(rows[cut:])]
    # A name or another number goes on with the reference above it.
    for lines in (
        "12. Muster AB, Example C, Sommer D, Winter EF, Regen GH and\nHerbst I. Boats. J Boats 5.",
        "[12] 张三, 李四. 湖泊上的船只[J]. 湖泊研究, 2020.\nZHANG San, LI Si. Boats on lakes[J].",
        "9. Muster AB. Boats on two lakes. Journal of Boats.\n10.1000/boats.1",
        "8. Muster AB. Boats on two lakes. J Boats 2020.\n9(2):11.",
        "12. Muster AB. Boats on two lakes. Example Press; 2019. Accessed\n18 May 2020.",
        "12. Muster AB. Boats on two lakes\nand rivers. Example Press; 2019. Accessed\n1 May 2020.",
    ):
        rows = lines.split("\n")
        whole = _box(100, lines, label="reference_content")
        last = _box(100 + 15 * (len(rows) - 1), rows[-1], label="reference_content")
        assert _read(whole, last) == [lines]


def test_reference_with_a_number_in_wide_brackets_below_the_end_of_another():
    above = "湖泊研究, 2019, 101\n（7）: 803-811\n［2］ 张三, 李四. 湖泊上的船只和游客［J］. 湖泊"
    below = "［2］ 张三, 李四. 湖泊上的船只和游客［J］. 湖泊\n研究, 2020."
    boxes = _box(100, above, label="reference_content"), _box(130, below, label="reference_content")
    assert _read(*boxes) == ["湖泊研究, 2019, 101\n（7）: 803-811", below]


def test_chinese_form_of_a_reference_goes_on_below_the_english_one():
    # The number of the reference stands at the end of the column before.
    whole = "Education, 2020(6): 44\n张三，李四，等. 湖泊研究，2020（6）：44"
    last = _box(115, whole.split("\n")[1], label="reference_content")
    assert _read(_box(100, whole, label="reference_content"), last) == [whole]


def test_volume_of_a_reference_is_no_item_of_a_list():
    whole = "Muster, A. B. Os barcos em dois lagos no verão. Revista de Barcos, Musterstadt,\nv. 5, p. 1-9."
    last = _box(115, "v. 5, p. 1-9.", label="reference_content")
    assert _read(_box(100, whole, label="reference_content"), last) == [whole]


def test_reference_of_one_line_keeps_its_box():
    first = "Muster, A. B. (2020). Boats on Two Lakes. Muster Press."
    below = f"{first}\nExample, C., & Muster, A. B. (2021). Birds on the smaller lake. Journal of"
    assert _read(_box(100, first), _box(100, below)) == [first, below.split("\n")[1]]


def test_caption_stays_in_one_box():
    whole = "Figure 2. Boats on the lake.\nEach bar is the mean of two visits."
    first = _box(100, "Figure 2. Boats on the lake.", label="figure_title")
    assert _read(first, _box(100, whole, label="figure_title")) == [whole]
    lines = [*whole.split("\n"), "Lines show the range."]
    above = _box(100, "\n".join(lines[:2]), label="figure_title")
    below = _box(115, "\n".join(lines[1:]), label="figure_title")
    assert _read(above, below) == ["\n".join(lines)]


@pytest.mark.parametrize("wide_first", [True, False])
def test_title_in_two_boxes_stands_where_the_tighter_one_is(wide_first):
    text = "Boats on the Lake by Month"
    label = _box(91, "Figure 4", label="figure_title")
    title, wide = _box(108, text, label="figure_title"), _box(96, text, label="figure_title")
    wide["bbox_2d"] = [98, 96, 950, 137]
    page = [label, wide, title] if wide_first else [label, title, wide]
    read_shared_lines_once(page)
    assert [(box["content"], box["bbox_2d"]) for box in page] == [
        ("Figure 4", [100, 91, 900, 106]),
        (text, [100, 108, 900, 123]),
    ]


def test_two_captions_stay_two():
    lines = ["Figure 2. Boats on the lake.", "Figure 3. Birds on the", "lake in spring."]
    above = _box(100, "\n".join(lines[:2]), label="figure_title")
    below = _box(115, "\n".join(lines[1:]), label="figure_title")
    assert _read(above, below) == [lines[0], "\n".join(lines[1:])]


@pytest.mark.parametrize("label", ["footnote", "vision_footnote"])
def test_notes_below_each_other_stay_two(label):
    for first, second in (
        ("* Each number is the mean of two visits.", "† Counted from the shore."),
        ("Institute of Lakes and Rivers, Musterstadt", "∗ Corresponding author: Anna Muster"),
        ("Institute of Lakes and Rivers, Musterstadt", "#These authors contributed equally"),
    ):
        boxes = _box(100, first, label=label), _box(100, f"{first}\n{second}", label=label)
        assert _read(*boxes) == [first, second]
    # A number of a grant that opens a line is no mark.
    whole = "The boats were paid for by the Society for Lakes and Rivers of Musterstadt with the grant\n#LAKES2020."
    assert _read(_box(100, whole, label=label), _box(115, "#LAKES2020.", label=label)) == [whole]


def test_letters_cut_off_by_one_box_are_read_from_the_other():
    whole = "Musterfrau, A., Example, B., & Muster, C. (2018)."
    cut = "terfrau, A., Example, B., & Muster, C. (2018).\nBoats on two lakes. Journal of Boats, 5."
    assert _read(_box(100, whole), _box(100, cut, left=140)) == [
        whole + "\nBoats on two lakes. Journal of Boats, 5."
    ]
    low = "Counts were made twice.\nAnydiscreanciesare due to rounding"
    note = "Any discrepancies, are due to rounding."
    boxes = (_box(100, low, label="footnote"), _box(115, note, label="footnote"))
    assert _read(*boxes) == ["Counts were made twice.", note]
    above = (
        "Boats were counted twice in the spring, and all of the\ndiscreanciesare due to rounding"
    )
    below = _box(115, "discrepancies are due to rounding.")
    assert _read(_box(100, above), below) == [
        "Boats were counted twice in the spring, and all of the\ndiscrepancies are due to rounding."
    ]


def test_box_that_cut_letters_off_does_not_tell_where_the_line_stands():
    line = "Musterfrau, A. (2018). Boats on the lake."
    whole = _box(100, line)
    cut = _box(100, line.removeprefix("Mus"), left=130)
    page = [cut, whole]
    read_shared_lines_once(page)
    assert [(box["content"], box["bbox_2d"]) for box in page] == [(line, [100, 100, 900, 115])]


def test_equal_lines_count_before_lines_that_are_nearly_equal():
    above = [f"Model {n}: boats and birds" for n in (1, 2, 3)]
    below = [f"Model {n}: boats and birds" for n in (3, 11, 12, 13)]
    boxes = _box(100, "\n".join(above)), _box(130, "\n".join(below))
    lines = "\n".join(_read(*boxes)).split("\n")
    assert sorted(lines) == sorted([*above, *below[1:]])


# --- What is no shared line ---------------------------------------------------------------------


def test_lines_that_only_look_alike_stay():
    boxes = [
        _box(100 + 11 * k, "*" * k + " Corresponding author.", label="footnote") for k in (1, 2)
    ]
    assert _read(*boxes) == ["* Corresponding author.", "** Corresponding author."]


def test_equal_lines_below_each_other_stay():
    assert _read(_box(100, "Was it clear?\nYes"), _box(130, "Yes\nWas it short?")) == [
        "Was it clear?\nYes",
        "Yes\nWas it short?",
    ]


def test_boxes_that_hardly_overlap_stay():
    # A letter is 5 high. Equal lines need three fifths of it, nearly equal ones all of it.
    whole, cut = "Boats were counted from the shore.", "ats were counted from the shore."
    for first, overlap, stay in ((whole, 2, 2), (whole, 4, 1), (cut, 4, 2), (cut, 6, 1)):
        boxes = _box(100, first), _box(115 - overlap, whole)
        assert len(_read(*boxes)) == stay, (first, overlap)


def test_boxes_side_by_side_stay():
    # The second time the boxes touch.
    for edge in (500, 502):
        right = _box(100, "Number of boats\nBirds")
        right["bbox_2d"][0] = 500
        left = _box(100, "Visits\nNumber of boats")
        left["bbox_2d"][2] = edge
        assert _read(left, right) == ["Visits\nNumber of boats", "Number of boats\nBirds"]


def test_boxes_of_two_kinds_and_text_from_ocr_stay():
    text = "Boats were counted from the shore."
    assert _read(_box(100, text), _box(100, text, label="footnote")) == [text, text]
    assert _read(*(_box(100, text, _native_text_used=False) for _ in range(2))) == [text, text]
    assert _read(_box(100, text), {"native_label": "text", "bbox_2d": None, "content": text}) == [
        text,
        text,
    ]


# --- The boxes afterwards -----------------------------------------------------------------------


def test_each_box_ends_where_its_text_ends():
    above = _box(
        100, "The first study asked how people choose.\nSecond, does a larger sum change the"
    )
    below = _box(115, "Second, does a larger sum change the\nviews of the group?")
    _read(above, below)
    assert above["bbox_2d"] == [100, 100, 900, 115]
    assert below["bbox_2d"] == [100, 115, 900, 145]

    above = _box(
        100, "We counted how many of the samples in the rooms\nwere lost before the visit."
    )
    below = _box(115, "were lost before the visit.\nThe next step was a second count.")
    _read(above, below)
    assert above["bbox_2d"] == [100, 100, 900, 130]
    assert below["bbox_2d"] == [100, 130, 900, 145]


def test_boxes_of_a_turned_page_keep_their_size():
    # The lines run upwards here, and the box around both of them is as high as the other.
    first, second = "* Each number is the mean of two visits.", "† Counted from the shore."
    whole, note = (_box(100, text, label="footnote") for text in (f"{first}\n{second}", second))
    whole["bbox_2d"], note["bbox_2d"] = [500, 100, 530, 700], [515, 100, 530, 700]
    assert _read(whole, note) == [first, second]
    assert whole["bbox_2d"] == [500, 100, 530, 700]
    assert note["bbox_2d"] == [515, 100, 530, 700]
    # The last of the shared lines ends the first note, and the boxes are not quite equally high.
    upper = _box(100, "* Each number is the mean\nof two visits.", label="footnote")
    lower = _box(100, "of two visits.\n† Counted from the shore.", label="footnote")
    upper["bbox_2d"], lower["bbox_2d"] = [500, 100, 530, 700], [515, 98, 545, 705]
    assert _read(upper, lower) == [upper["content"], "† Counted from the shore."]
    assert lower["bbox_2d"] == [515, 98, 545, 705]


def test_chain_of_three_boxes_and_boxes_out_of_order():
    a = "The lake was visited twice.\nBoats were counted from the shore."
    b = "Boats were counted from the shore.\nBirds were not counted."
    c = "Birds were not counted.\nThe weather was good."
    first, second = a.split("\n")[0], "The weather was good."
    for order in ([0, 1, 2], [2, 1, 0], [1, 0, 2]):
        boxes = [_box(100, a), _box(115, b), _box(130, c)]
        lines = "\n".join(_read(*(boxes[k] for k in order))).split("\n")
        assert sorted(lines) == sorted([first, *b.split("\n"), second])


def test_style_follows_the_lines():
    above = _box(
        100,
        "The first study was short.\nHomo sapiens was seen on each day of",
        _styled="The <b>first</b> study was short.\n<i>Homo sapiens</i> was seen on each day of",
    )
    below = _box(
        115,
        "Homo sapiens was seen on each day of\nthe second study.",
        _styled="<i>Homo sapiens</i> was seen on each day of\nthe <b>second</b> study.",
    )
    _read(above, below)
    assert above["_styled"] == "The <b>first</b> study was short."
    assert below["_styled"].startswith("<i>Homo sapiens</i> was")

    plain = _box(100, "Homo sapiens was seen.\nBoats were counted from the shore.")
    plain["_styled"] = "Homo sapiens was seen.\n<b>Boats were counted from the shore.</b>"
    _read(plain, _box(115, "Boats were counted from the shore."))
    assert plain["content"] == "Homo sapiens was seen."
    assert "_styled" not in plain


def test_style_of_both_parts_stays_when_two_boxes_become_one():
    lines = [
        "Most of the <i>visitors</i> who came to",
        "the lake on a Sunday had a",
        "<b>boat</b> or two",
    ]
    plain = [line.replace("<i>", "").replace("</i>", "") for line in lines]
    above = _box(100, "\n".join(plain[:2]), _styled="\n".join(lines[:2]))
    below = _box(115, f"{plain[1]}\nboat or two", _styled="\n".join(lines[1:]))
    assert _read(above, below) == ["\n".join([*plain[:2], "boat or two"])]
    assert above["_styled"] == "\n".join(lines)
    # Only the lower part has a style.
    above = _box(100, "\n".join(plain[:2]))
    below = _box(115, f"{plain[1]}\nboat or two", _styled="\n".join(lines[1:]))
    _read(above, below)
    assert above["_styled"] == "\n".join([*plain[:2], lines[2]])


def test_style_that_goes_on_over_a_line_is_not_broken():
    text = "Lakes were visited twice in the\nspring and in the fall.\nBoats were counted there."
    above = _box(100, text)
    above["_styled"] = "<b>Lakes were visited twice in the\nspring and</b> in the fall.\nBoats were"
    _read(above, _box(130, "Boats were counted there."))
    assert above["_styled"] == "<b>Lakes were visited twice in the\nspring and</b> in the fall."


def test_stage_reads_a_shared_line_once():
    above = "The first study asked how people choose.\r\nSecond, does a larger sum change what the"
    below = "Second, does a larger sum change what the\r\ngroup decides?"
    [page] = _postprocess_ocr_regions([[_box(100, above), _box(115, below)]])
    assert " ".join(box["content"] for box in page).count("Second, does a larger sum") == 1


def test_page_full_of_boxes_and_long_lines_is_read_quickly():
    boxes = [_box(100 + k / 50, f"Line {k} of the page\nwww." * 3) for k in range(300)]
    long = [_box(100, "www." * 20_000 + "\n" + "a, " * 20_000), _box(115, "a, " * 19_999 + "a")]
    genes = "Boat Genes" + ", EBOAT" * 30 + ", boats"
    names = [_box(100, genes), _box(100, f"{genes}\nInstitute of Lakes")]
    alike = [
        _box(100, "\n".join(["boats and birds" + "." * (n % 2)] * 2_000 + [f"end of box {n}"]))
        for n in range(20)
    ]
    start = time.perf_counter()
    _read(*boxes)
    _read(*long)
    _read(*names)
    _read(*alike)
    assert time.perf_counter() - start < 10
