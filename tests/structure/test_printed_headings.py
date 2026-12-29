"""Headings that the layout model took for text, on made-up pages."""

from __future__ import annotations

import pytest

from bibr.structure.pdf_parser import PDFParser

# Size in points, weight, upright, centred.
BOLD = (11.0, 7, True, False)
ROMAN = (10.0, 4, True, False)
ITALIC = (10.0, 4, False, False)
LINE = 20  # the height of a line, in thousandths of the page


def _box(label: str, text: str, style: tuple | None = None, **more) -> dict:
    return {"label": label, "native_label": label, "content": text, "_print_style": style, **more}


def _heading(text: str, style: tuple = BOLD) -> dict:
    return _box("paragraph_title", text, style)


def _line(text: str, style: tuple = BOLD) -> dict:
    """A line that the layout model took for text."""
    return _box("text", text, style)


def _prose(text: str = "The text of a section stands here. It has a second sentence.") -> dict:
    return _box("text", text)


def _opening(heading: str, below: str, box: tuple = (100, 120, 900, 240)) -> dict:
    """A box that holds a heading and the text below it."""
    lines = heading.split("\n")
    styled = "\n".join([*(f"<b>{line}</b>" for line in lines), below])
    return {
        **_box("text", f"{heading}\n{below}"),
        "bbox_2d": list(box),
        "_styled": styled,
        "_first_lines": (*BOLD, 120 + LINE * len(lines)),
    }


def _page(*boxes: dict) -> list[dict]:
    """The boxes one below the other."""
    page: list[dict] = []
    y = 120
    for box in boxes:
        bottom = y + LINE * (box["content"].count("\n") + 1)
        page.append({"bbox_2d": [100, y, 900, bottom], **box})
        y = page[-1]["bbox_2d"][3] + LINE
    return page


TITLE = "A study of made-up data"
FIRST = _page(_box("doc_title", TITLE), _prose())
# Two headings in the type of the headings, and single lines in the type of the text.
LAST = _page(
    _heading("Methods"),
    _prose(),
    _heading("Results"),
    _prose(),
    *(_line(f"A line of a list, number {n}.", ROMAN) for n in range(6)),
)


def _headings(*pages: list[dict], first: list[dict] = FIRST) -> list[str]:
    contents = PDFParser([first, *pages, LAST]).parse()
    headings = [s.header for s in contents.sections if s.level > 0 and not s.header_is_synthetic]
    return [text for text in headings if text not in (TITLE, "Methods", "Results")]


def test_a_line_in_the_type_of_the_headings_is_one():
    assert _headings(_page(_prose(), _line("Sample of schools"), _prose())) == ["Sample of schools"]
    assert _headings(_page(_prose(), _line("Sample of schools", ROMAN), _prose())) == []
    assert _headings(_page(_prose(), _line("Sample of schools", ITALIC), _prose())) == []
    page = _page(_heading("The schools"), _line("Sample of schools"), _prose())
    assert _headings(page) == ["The schools", "Sample of schools"]


@pytest.mark.parametrize(("size", "found"), [(11.1, True), (11.4, False)])
def test_a_size_is_measured_to_half_a_point(size: float, found: bool):
    page = _page(_prose(), _line("Sample of schools", (size, *BOLD[1:])), _prose())
    assert _headings(page) == ["Sample of schools"] * found


def test_one_heading_alone_makes_no_type():
    page = _page(_heading("Sample", ITALIC), _prose(), _line("Age of the pupils", ITALIC), _prose())
    assert _headings(page) == ["Sample"]


@pytest.mark.parametrize(
    "text",
    [
        "3 Sample of schools",
        "3.1. Sample of schools",
        "“We had no school”",
        "How old were the pupils?",
        "学校的地图",
        "Lessons that continued",
        "School no. 2000 in the town",
    ],
)
def test_a_heading_can_begin_and_end_in_many_ways(text: str):
    assert _headings(_page(_prose(), _line(text), _prose())) == [text]


def test_the_first_page_has_lines_of_its_own():
    first = _page(_box("doc_title", TITLE), _prose(), _line("Sample of schools"), _prose())
    assert _headings(first=first) == []
    contents = PDFParser([[], first, LAST], first_page_index=1).parse()  # below an empty page
    assert [s.header for s in contents.sections if s.level] == [TITLE, "Methods", "Results"]


def test_running_heads_make_no_type():
    """These were taken for headings. The authors stand over one page, the title over the next."""
    heads = [{**_heading(text, ITALIC), "bbox_2d": [100, 30, 900, 45]} for text in ("Doe", TITLE)]
    pages = [_page(head, _prose(), _line("Sample of schools", ITALIC), _prose()) for head in heads]
    assert "Sample of schools" not in _headings(*pages)


def test_the_type_of_most_single_lines_is_none_of_the_headings():
    """Two names were taken for headings, and the others for lines of the text."""
    names = [_line(f"Name {n} of a town", ITALIC) for n in range(7)]
    page = _page(_heading("North Town", ITALIC), _prose(), _heading("South Town", ITALIC), *names)
    opening = {**_opening("East Town", "It is small."), "_first_lines": (*ITALIC, 140)}
    opening["_styled"] = "<i>East Town</i>\nIt is small."
    assert _headings(page, _page(opening)) == ["North Town", "South Town"]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "TABLE 2: A map of the schools",
        "FIGURE 3",
        "Insert Table 1 about here",
        "Keywords: school, map",
        "Word count: 4,200",
        "See https://example.org/map",
        "See www.example.org",
        "DOI 10.1234/map",
        "Write to jane@example.org",
        "Jane Doe1,2 and John Roe3",
        "Doe and Roe (1999)",
        "Doe and Roe (1999a)",
        "Doe and Roe (1999, May 4)",
        "Doe, Jane, and John Roe. 1999. The schools",
        "Doe, Jane, and John Roe. 2004b. The schools",
        "and in the schools of the town",
        "A map of the schools,",
        "A map of the schools;",
        "A map of the schools.",
        "The schools. Of all towns",
        "(2024)",
        "● Schools of the town",
        "学校的地图。学校",
        "Word" + " word" * 25,
    ],
)
def test_other_lines_in_the_type_of_the_headings_are_none(text: str):
    assert _headings(_page(_prose(), _line(text), _prose())) == []


@pytest.mark.parametrize(
    ("text", "in_type", "in_another"),
    [
        ("3.1.4 | EEG", True, True),
        ("Best case.", True, False),
        ("The schools" + " of the towns" * 4 + ".", True, False),
        ("The schools" + " of the towns" * 8 + ".", False, False),
        ("The schools" + " of the towns" * 8 + "?", True, False),
        ("3.4 What of the schools" + " of the towns" * 4 + "?", True, False),
        ("2) What of the schools" + " of the towns" * 4 + "?", False, False),
        ("12) What of the schools" + " of the towns" * 4 + "?", False, False),
        ("2) What of the schools?", True, True),
    ],
)
def test_a_box_for_a_heading_can_end_like_a_sentence(text: str, in_type: bool, in_another: bool):
    for style, stays in ((BOLD, in_type), (ITALIC, in_another)):
        assert _headings(_page(_prose(), _heading(text, style), _prose())) == [text] * stays


def test_a_heading_ends_with_a_stop_only_where_others_do():
    page = _page(_prose(), _line("Sample of schools."), _prose())
    assert _headings(page) == []
    first = _page(_heading("A first part."), _prose())
    assert _headings(page, first) == ["A first part."]
    second = _page(_heading("A second part."), _prose())
    assert _headings(page, first, second) == [
        "Sample of schools.",
        "A first part.",
        "A second part.",
    ]
    page = _page(_opening("Sample of schools.", "They were small."))
    assert _headings(page) == []
    assert _headings(page, first, second)[0] == "Sample of schools."
    page = _page(_prose(), _line("1 Figure 2."), _prose())  # behind the number of the line
    assert _headings(page, first, second) == ["A first part.", "A second part."]


@pytest.mark.parametrize(
    ("above", "below"),
    [
        (_line("Age of the pupils (years)"), _prose()),  # a list
        (_prose(), _line("Age of the pupils")),
        (_prose("The schools were in the"), _prose()),  # inside a sentence
        # The title of a table or figure below its label.
        (_box("figure_title", "Table 1.1"), _prose()),
        (_box("paragraph_title", "Table 3"), _prose()),
        (_box("figure_title", "Figure S2."), _prose()),
        (_prose(), _prose("and in the villages around it.")),
        # Its label.
        (_prose(), _box("table", "<table><tr><td>1</td></tr></table>")),
        (_prose(), _box("image", "")),
        (_prose(), _box("chart", "")),
        (_prose(), _box("figure_title", "Figure 1. A map of the schools")),
    ],
)
def test_a_line_that_belongs_to_its_neighbours_is_no_heading(above: dict, below: dict):
    assert _headings(_page(_prose(), above, _line("Sample of schools"), below, _prose())) == []


def test_a_type_that_other_lines_have_more_often_says_nothing():
    notes = _page(*[box for n in range(3) for box in (_line(f"a note, {n}"), _prose())])
    page = _page(_prose(), _line("Sample of schools"), _prose())
    assert _headings(page, notes) == []
    # A number like "2.1" says it all the same.
    page = _page(_prose(), _line("2.1 Sample of schools"), _prose())
    assert _headings(page, notes) == ["2.1 Sample of schools"]


@pytest.mark.parametrize(
    ("style", "count", "found"),
    [
        (BOLD, 3, True),
        (ITALIC, 3, True),
        ((12.0, 4, True, False), 3, False),
        ((12.0, 4, True, False), 6, True),
    ],
)
def test_regular_letters_are_the_type_of_headings_where_few_other_lines_have_it(
    style: tuple, count: int, found: bool
):
    parts = [f"Part {n} of the study" for n in range(count)]
    others = _page(*[box for part in parts for box in (_heading(part, style), _prose())])
    page = _page(_prose(), _line("Sample of schools", style), _prose(), _line("a note, 1", style))
    assert _headings(others, page) == [*parts, *["Sample of schools"] * found]


@pytest.mark.parametrize("style", [None, BOLD])
def test_the_first_line_of_a_text_can_be_its_heading(style: tuple | None):
    page = _page({**_opening("Funding", "None"), "_print_style": style}, _prose())
    parser = PDFParser([FIRST, page, LAST])
    contents = parser.parse()
    parser.apply_segmentation(contents, [[text] for text in parser.assembler.segmentable_texts])
    funding = next(section for section in contents.sections if section.header == "Funding")
    texts = [s.text for s in contents.sentences if s.section_id == funding.section_id]
    assert texts == ["None", _prose()["content"]]
    boxes = parser.json_result[1]
    assert [(box.index, box.label, box.bbox_2d, box.print_style) for box in boxes] == [
        (0, "paragraph_title", [100, 120, 900, 140], BOLD),
        (1, "text", [100, 140, 900, 240], None),
        (2, "text", [100, 260, 900, 280], None),
    ]


def test_the_heading_and_the_text_keep_their_print():
    page = _page(
        {**_opening("Funding", "None at all"), "_styled": "<b>Funding</b>\n<i>None</i> at all"}
    )
    page[0].update({"_font_bold": False, "_font_weight": 400, "_is_italic": True})
    parser = PDFParser([FIRST, page, LAST])
    parser.parse()
    heading, text = parser.json_result[1]
    assert (heading.font_bold, heading.font_weight, heading.is_italic) == (True, 700, False)
    assert (heading.styled, text.styled) == (None, "<i>None</i> at all")


@pytest.mark.parametrize(("name", "found"), [("Funding", True), ("Jane Doe", False)])
def test_a_first_line_in_a_type_of_its_own_is_a_name_of_a_section(name: str, found: bool):
    page = _page({**_opening(name, "None"), "_first_lines": (*ITALIC, 140)})
    page[0]["_styled"] = f"<i>{name}</i>\nNone"
    assert _headings(page) == [name] * found


@pytest.mark.parametrize("styled", [None, "<b>Funding</b>\nNone The authors say so."])
def test_a_text_that_was_put_together_anew_stays_as_it_is(styled: str | None):
    page = _page({**_opening("Funding None", "The authors say so."), "_styled": styled})
    assert _headings(page) == []


def test_the_label_of_a_figure_stays_with_its_caption():
    page = _page(_prose(), _box("image", ""), _opening("FIGURE 1", "A map of the schools."))
    parser = PDFParser([FIRST, page, LAST])
    parser.parse()
    assert [box.content for box in parser.json_result[1]] == [box["content"] for box in page]


ROWS = "<tr><th>School</th><th>Pupils</th></tr><tr><td>North</td><td>12</td></tr>"
TABLE = _box("table", f"<table>{ROWS}</table>")
PICTURE = _box("image", "")


@pytest.mark.parametrize("own", ["paragraph_title", "figure_title", "text"])
@pytest.mark.parametrize(("label", "below"), [("Table 1.1", TABLE), ("FIGURE 2", PICTURE)])
def test_the_title_between_a_label_and_its_table_or_figure_is_no_heading(
    own: str, label: str, below: dict
):
    page = _page(_prose(), _box(own, label, BOLD), _heading("Schools and pupils"), below)
    contents = PDFParser([FIRST, page, LAST]).parse()
    assert _headings(page) == []
    floats = contents.tables if below is TABLE else contents.figures
    assert [" ".join(item.caption.split()) for item in floats] == [f"{label} Schools and pupils"]


def _spaced(label: str, below: dict, *tops: int) -> list[dict]:
    """A page of a manuscript in double spacing: label, title, table or figure, text."""
    boxes = [_box("paragraph_title", label, BOLD), _heading("Schools and pupils"), below, _prose()]
    return [
        {**box, "bbox_2d": [100, top, 900, top + 18]} for box, top in zip(boxes, tops, strict=True)
    ]


@pytest.mark.parametrize(("label", "below"), [("Table 3", TABLE), ("Figure 3", PICTURE)])
def test_the_title_can_be_printed_in_double_spacing(label: str, below: dict):
    page = _spaced(label, below, 90, 133, 226, 540)
    contents = PDFParser([FIRST, page, LAST]).parse()
    assert _headings(page) == []
    floats = contents.tables if below is TABLE else contents.figures
    assert [" ".join(item.caption.split()) for item in floats] == [f"{label} Schools and pupils"]


@pytest.mark.parametrize("tops", [(90, 145, 226, 540), (90, 133, 260, 540)])
def test_a_line_far_from_the_label_or_the_figure_can_be_a_heading(tops: tuple[int, ...]):
    assert _headings(_spaced("Figure 3", PICTURE, *tops)) == ["Schools and pupils"]


@pytest.mark.parametrize(
    ("heading", "around"),
    [
        # The label of the figure above it.
        ("Schools and pupils", (PICTURE, _box("figure_title", "Figure 2"), PICTURE)),
        ("Schools and pupils", (_prose(), _box("figure_title", "Table 2"), _prose())),
        ("Schools and pupils", (_prose(), _box("figure_title", "Table 2"), PICTURE)),
        ("Schools and pupils", (_prose(), _box("figure_title", "Table 2. Towns"), TABLE)),
        ("Discussion", (_prose(), _box("figure_title", "Table 2"), TABLE)),
        ("3.2 Schools and pupils", (_prose(), _box("figure_title", "Table 2"), TABLE)),
    ],
)
def test_a_heading_below_a_label_can_be_one(heading: str, around: tuple[dict, dict, dict]):
    above, label, below = around
    assert _headings(_page(above, label, _heading(heading), below)) == [heading]


def test_a_number_below_a_heading_is_not_part_of_it():
    assert _headings(_page(_opening("Number of schools", "12"))) == ["Number of schools"]


def test_the_first_two_lines_can_be_the_heading():
    page = _page(_opening("Differences between the schools\nof two towns", "They were small."))
    assert _headings(page) == ["Differences between the schools of two towns"]


@pytest.mark.parametrize(
    ("first", "below"),
    [("Sample of schools:", "The schools of the town."), ("The schools were", "small and old.")],
)
def test_the_first_line_of_a_text_can_be_something_else(first: str, below: str):
    assert _headings(_page(_opening(first, below))) == []


@pytest.mark.parametrize("own", [_heading("Funding"), _line("Funding")])
def test_a_heading_with_a_box_of_its_own_is_not_taken_twice(own: dict):
    page = _page(own, _opening("Funding", "None", (100, 122, 900, 240)))
    assert _headings(page) == ["Funding"]
    page = _page(own, _prose(), _opening("Data", "None", (100, 220, 900, 340)))
    assert _headings(page) == ["Funding", "Data"]


@pytest.mark.parametrize(
    "first",
    [
        _heading("Differences between"),
        _heading("Differences between\nthe schools"),
        _line("Differences between"),
        _box("doc_title", "Differences between", BOLD),
    ],
)
def test_a_heading_cut_into_two_boxes_is_one(first: dict):
    page = _page(_prose(), first, _heading("the schools"), _prose())
    assert _headings(page) == ["Differences between the schools"]


@pytest.mark.parametrize(
    ("above", "below"),
    [
        (_heading("Conditions"), _heading("a) Schools in a town")),
        (_heading("Conditions"), _heading("v SCHOOLS IN A TOWN")),
        (_heading("Conditions"), _heading("aMRI and other systems")),
        (_heading("Conditions"), _heading("k-means of the schools")),
        (_heading("Conditions"), _heading("and other systems", ITALIC)),
        (_heading("Conditions", None), _heading("and other systems", None)),
        (_heading("Conditions"), _prose("and other systems.")),
        (_heading("Conditions"), _line("and other systems, which we list here.")),
    ],
)
def test_a_line_below_a_heading_can_be_something_else(above: dict, below: dict):
    assert _headings(_page(_prose(), above, below, _prose()))[0] == "Conditions"


@pytest.mark.parametrize(
    "title",
    [
        "Small schools in the north:\nA study of the pupils and of their towns",
        "Small schools up north:\nWhat pupils say",
    ],
)
def test_a_title_printed_again_can_have_two_lines(title: str):
    first = _page(_box("doc_title", title), _prose())
    again = [_heading(line) for line in title.split("\n")]
    page = _page(*again, _heading("Aims"), _prose())
    assert _headings(page, first=first)[-2:] == [" ".join(title.split()), "Aims"]


def test_a_title_with_the_authors_in_its_box_is_known_when_it_is_printed_again():
    lines = ["Small schools in the north: A study of the pupils and of their", "Towns"]
    first = _page(_box("doc_title", " ".join([*lines, "Jane Doe1, Mary Roe2"])), _prose())
    again = [_box("doc_title", lines[0], BOLD), _heading(lines[1])]
    page = _page(*again, _heading("Aims"), _prose())
    assert _headings(page, first=first)[-2:] == [" ".join(lines), "Aims"]
