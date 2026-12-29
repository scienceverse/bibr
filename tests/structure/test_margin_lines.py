"""Lines of the text that the layout model took for running heads or feet, on made-up pages."""

from __future__ import annotations

import pytest

from bibr.structure.pdf_parser import PDFParser

# Size in points, weight, upright, centred.
BOLD = (11.0, 7, True, False)
ROMAN = (10.0, 4, True, False)
SMALL = (7.0, 4, True, False)
TOP, BOTTOM = 80, 930  # where the text of the pages begins and ends


def _box(label: str, text: str, top: int, bottom: int, style: tuple | None = None) -> dict:
    return {
        "label": label,
        "native_label": label,
        "content": text,
        "bbox_2d": [100, top, 900, bottom],
        "_print_style": style,
        "_font_size": style[0] if style else 10.0,
    }


def _page(number: int, *lines: dict, top: int = TOP, bottom: int = BOTTOM) -> list[dict]:
    """A page of text with a running head and a page number, and more *lines*."""
    text = f"Page {number} of the text says what the schools of the town are like."
    return [
        _box("header", "JOURNAL OF INVENTED STUDIES", 30, 45, SMALL),
        *(line for line in lines if line["bbox_2d"][1] < top),
        _box("text", text, top, 500),
        _box("paragraph_title", f"Part {number} of the study", 520, 540, BOLD),
        _box("text", f"{text} It has a second sentence.", 560, bottom),
        *(line for line in lines if line["bbox_2d"][1] >= top),
        _box("footer", str(number), 960, 975, SMALL),
    ]


def _header(text: str, style: tuple = ROMAN) -> dict:
    """A line at the top of the text; the text of the page goes on below it."""
    return _box("header", text, TOP, TOP + 15, style)


def _footer(text: str, style: tuple = ROMAN) -> dict:
    return _box("footer", text, BOTTOM - 15, BOTTOM, style)


def _top(line: dict) -> list[dict]:
    return _page(2, line, top=TOP + 20) if line else _page(2)


def _parse(*pages: list[dict]) -> list[tuple[str, str]]:
    """The heading above each text."""
    parser = PDFParser([_page(1), *pages, _page(3), _page(4)])
    contents = parser.parse()
    parser.apply_segmentation(contents, [[text] for text in parser.assembler.segmentable_texts])
    names = {section.section_id: section.header for section in contents.sections}
    return [(names[s.section_id], s.text) for s in contents.sentences]


def _headings(*pages: list[dict]) -> list[str]:
    contents = PDFParser([_page(1), *pages, _page(3), _page(4)]).parse()
    headings = [section.header for section in contents.sections if section.level > 0]
    return [text for text in headings if not text.startswith("Part ")]


@pytest.mark.parametrize(
    ("text", "style"),
    [
        ("Discussion", ROMAN),  # the name of a section
        ("2.1 Schools of the town", ROMAN),
        ("Appendix with the maps", ROMAN),
        ("Supplement", ROMAN),
        ("Schools of the town", BOLD),  # in the type of the other headings
        ("k-means of the schools", BOLD),
    ],
)
def test_a_heading_at_the_top_of_a_page_stays_one(text: str, style: tuple):
    assert _headings(_top(_header(text, style))) == [text]
    assert _headings(_page(2, _footer(text, style), bottom=BOTTOM - 30)) == [text]


@pytest.mark.parametrize(
    ("text", "style"),
    [
        ("Schools of the town", ROMAN),
        ("Results of the town", ROMAN),  # like the name of a section, but not one
        ("Table 2 (continued)", BOLD),
        ("Quadro 2 (continuação)", BOLD),
        ("Schools of the town, its streets,", BOLD),
        ("https://example.org/schools", BOLD),
        ("JOURNAL OF INVENTED STUDIES", BOLD),  # on every page
    ],
)
def test_other_lines_at_the_top_of_a_page_are_no_headings(text: str, style: tuple):
    assert _headings(_top(_header(text, style))) == []


def test_a_running_head_stands_above_the_text():
    line = _box("header", "Discussion", 50, 65)
    assert _headings(_page(2, line)) == []


def test_a_line_on_two_pages_is_a_running_head():
    pages = _top(_header("Discussion")), _top(_header("Discussion"))
    assert _headings(*pages) == []


@pytest.mark.parametrize(
    "line", [_box("header", "Discussion", 50, 65), _box("footer", "Discussion", 950, 965)]
)
def test_the_most_common_height_is_where_the_text_begins_and_ends(line: dict):
    """One page with less in its margins doesn't move the edge of the others."""
    longer = {"top": TOP - 40, "bottom": BOTTOM + 40}
    for pages in (
        [_page(1), _page(2, line), _page(3, **longer), _page(4)],
        [_page(1, **longer), _page(2, line), _page(3), _page(4)],
    ):
        assert "Discussion" not in [s.header for s in PDFParser(pages).parse().sections]


def test_pages_without_text_have_no_edge():
    page = [_box("header", "Discussion", 50, 65), _box("image", "", 80, 900)]
    assert [s.header for s in PDFParser([page, page]).parse().sections if s.level > 0] == []


@pytest.mark.parametrize("text", ["", "3.4", "12"])
def test_a_line_without_words_is_none(text: str):
    pages = [_page(1), _top(_header(text, BOLD)), _page(3)]
    without_numbers = [[box for box in page if box["label"] != "footer"] for page in pages]
    headings = [s.header for s in PDFParser(without_numbers).parse().sections if s.level > 0]
    assert headings == [f"Part {number} of the study" for number in (1, 2, 3)]


@pytest.mark.parametrize("above", [[], [[]]])
def test_the_first_page_has_margins_of_its_own(above: list):
    """Also below an empty page."""
    pages = [*above, _top(_header("Discussion")), _page(2), _page(3)]
    contents = PDFParser(pages, first_page_index=len(above)).parse()
    assert "Discussion" not in [section.header for section in contents.sections]


@pytest.mark.parametrize(
    ("style", "bottom"),
    [
        (ROMAN, BOTTOM - 20),
        (ROMAN, BOTTOM - 45),  # the lines of a manuscript stand far apart
        ((9.0, *ROMAN[1:]), BOTTOM - 20),  # a size is not exact
    ],
)
def test_the_end_of_a_paragraph_at_the_foot_of_a_page_is_text(style: tuple, bottom: int):
    page = _page(2, _footer("schools in a year of rain.", style), bottom=bottom)
    page[3]["content"] = "The town built the last of these"
    row = ("Part 2 of the study", "The town built the last of these schools in a year of rain.")
    assert row in _parse(page)


@pytest.mark.parametrize(
    ("text", "style", "bottom"),
    [
        ("schools in a year of rain.", SMALL, BOTTOM - 20),  # smaller letters
        ("schools in a year of rain.", ROMAN, BOTTOM - 120),  # far below the text
        ("10.9999/made.up.g002", ROMAN, BOTTOM - 20),
        ("3 https://example.org/schools", ROMAN, BOTTOM - 20),
        ("3 Schools of the town", ROMAN, BOTTOM - 20),  # a footnote
        ("† Schools of the town", ROMAN, BOTTOM - 20),
        ("42", ROMAN, BOTTOM - 20),
    ],
)
def test_other_lines_at_the_foot_of_a_page_are_no_text(text: str, style: tuple, bottom: int):
    page = _page(2, _footer(text, style), bottom=bottom)
    page[3]["content"] = "The town built the last of these"
    assert not any(text in row for _, row in _parse(page))


def test_a_line_in_the_box_of_a_text_is_not_read_twice():
    line = _footer("It has a second sentence.")
    rows = [text for _, text in _parse(_page(2, line))]
    assert sum("It has a second sentence." in text for text in rows) == 3 + 1


def test_a_line_that_is_half_in_the_box_of_a_text_is_read_there():
    line = _header("of the schools in the town")
    line["bbox_2d"][3] = TOP + 9
    text = _box("text", "It has another sentence.", TOP + 4, 400)
    assert "of the schools in the town" not in _labels(line, text, top=410)
    text["bbox_2d"][1] = TOP + 6
    assert _labels(line, text, top=410)["of the schools in the town"] == "text"


def test_a_line_that_is_read_in_another_box_is_no_running_head():
    """At the top of a page of references it can be the DOI of a work that the paper cites."""
    doi, entry = "https://doi.org/10.9999/cited", "Roe, J. (1999). A map of the schools."
    around = _box("reference", f"{doi}\n{entry}", TOP, 400)
    lines = [_header(doi), around, _box("reference_content", entry, TOP + 20, 390)]
    contents = PDFParser([_page(1), _page(2, *lines, top=410), _page(3), _page(4)]).parse()
    assert contents.detected_headers == ["JOURNAL OF INVENTED STUDIES"] * 4


def test_the_name_of_a_section_is_a_heading_in_any_type():
    assert _labels(_header("References"), top=TOP + 20)["References"] == "paragraph_title"


def _labels(*lines: dict, top: int = TOP, bottom: int = BOTTOM) -> dict[str, str]:
    """The labels of the boxes on a page with these lines, by their text."""
    parser = PDFParser([_page(1), _page(2, *lines, top=top, bottom=bottom), _page(3), _page(4)])
    parser.parse()
    return {region.content: region.label for region in parser.json_result[1]}


def test_a_line_goes_on_the_text_in_its_own_column():
    beside = _box("header", "of the schools in the town", TOP, TOP + 15, ROMAN)
    beside["bbox_2d"][:3] = [910, TOP, 990]
    assert _labels(beside, top=TOP + 20)["of the schools in the town"] == "header"
    above = _header("of the schools in the town")
    assert _labels(above, top=TOP + 20)["of the schools in the town"] == "text"


@pytest.mark.parametrize(
    ("beside", "label"),
    [
        ("text", "text"),
        ("abstract", "text"),
        ("paragraph_title", "text"),
        ("reference", "reference_content"),
        ("reference_content", "reference_content"),
        ("table", "header"),
    ],
)
def test_what_a_line_is_depends_on_the_box_beside_it(beside: str, label: str):
    text = "<table><tr><td>1</td></tr></table>" if beside == "table" else "Small gardens. 2002."
    page = [_header("of the schools in the town"), _box(beside, text, TOP + 20, 300)]
    parser = PDFParser([_page(1), page, _page(3), _page(4)])
    parser.parse()
    assert parser.json_result[1][0].label == label


def test_the_text_in_a_picture_is_not_read_there():
    line = _header("Figure 2. Schools of the town", BOLD)
    for label, kind in (("image", "figure_title"), ("chart", "figure_title"), ("text", None)):
        picture = _box(label, "", TOP - 10, TOP + 200)
        picture["bbox_2d"][0] = 90
        found = _labels(line, picture, top=TOP + 220).get("Figure 2. Schools of the town")
        assert found == kind


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("a map of its schools. 1999:12-15.", "reference_content"),
        ("10.9999/0123456789", "reference_content"),
        ("12. https://example.org/towns", "reference_content"),
        ("Processing, 29, 2986-2999. https://doi.org/10.9999/abc", "reference_content"),
        ("Planning Systems, 12(3), 4-15.", "reference_content"),
        ("Planning Systems, 26.", "reference_content"),
        ("Schools of the town, 12 School Road", "header"),
        ("Address for letters: Jane Doe, 12 School Road", "header"),
        ("Cite this as: Doe J. Small towns. https://example.org/towns", "header"),
    ],
)
def test_a_reference_goes_on_at_the_top_of_the_next_page(text: str, label: str):
    rest = _header(text)
    page = [
        rest,
        _box("reference_content", "Roe J. The streets of a town. 2001.", TOP + 20, 200),
        _box("reference_content", "Smith J. The gardens of a town. 2002.", 210, 900),
    ]
    before = [
        _box("paragraph_title", "References", TOP, 120, BOLD),
        _box("reference_content", "Doe J. The houses of a town, with", 130, BOTTOM),
    ]
    parser = PDFParser([_page(1), _page(2), before, page])
    parser.parse()
    regions = [region for region in parser.json_result[3] if region.content == rest["content"]]
    assert [region.label for region in regions] == [label]


@pytest.mark.parametrize(("gap", "label"), [(50, "reference_content"), (20, "header")])
def test_the_end_of_a_reference_stands_as_far_from_the_next_as_that_from_its_neighbour(
    gap: int, label: str
):
    """In a manuscript, the entries of the list can stand far apart."""
    rest = _header("of a town. Streets, 29, 2986-2999.")
    entries, top = [], TOP + 15 + 50
    for number in range(4):
        text = f"Roe, J. ({1990 + number}). The streets of town {number}. Streets, 4, 1-9."
        entries.append(_box("reference_content", text, top, top + 60))
        top += 60 + gap
    # Something else reaches to the foot of the page, as the text of the other pages does.
    page = [rest, *entries, _box("reference_content", "Smith, J. (2002). Gardens.", top, BOTTOM)]
    parser = PDFParser([_page(1), page, _page(3), _page(4)])
    parser.parse()
    assert parser.json_result[1][0].label == label


@pytest.mark.parametrize("text", ["Figure 2", "Table 2. Schools of the town"])
def test_the_label_of_a_figure_or_table_is_one_above_the_text_too(text: str):
    line = _box("header", text, 60, 75, BOLD)
    assert _labels(line, top=120)[text] == "figure_title"
    # A long table can have a page head of its own.
    parser = PDFParser([_page(1), _page(2, line, top=120), _page(3, line, top=120), _page(4)])
    parser.parse()
    assert [page[1].label for page in parser.json_result[1:3]] == ["header", "header"]
