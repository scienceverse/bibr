"""A table printed in several parts without its caption repeated is one table."""

from __future__ import annotations

import re

import pytest

from bibr.structure.pdf_parser import PDFParser


def _region(index, label, content="", bbox=None):
    return {"index": index, "label": label, "content": content, "bbox_2d": bbox}


_HEAD = "| Outcome | HR | 95% CI |\n|---|---|---|\n"
_BODY = "Stroke and related arterial events in the first weeks of follow-up after diagnosis."


def _two_page_table(continuation: str, between: list[dict] | None = None) -> list[list[dict]]:
    """A captioned table filling a page to its foot, continued at the top of
    the next page with no caption of its own (one report's Table 3, pp. 37-38)."""
    return [
        [
            _region(
                0, "figure_title", "Table 3. Hazard ratios by outcome", bbox=[80, 154, 899, 223]
            ),
            _region(1, "table", _HEAD + "| Stroke | 1.2 | 1.0-1.4 |", bbox=[78, 226, 922, 843]),
            *(between or []),
            _region(9, "footer", "Preprint", bbox=[21, 915, 66, 929]),
        ],
        [
            _region(0, "table", continuation, bbox=[78, 151, 922, 383]),
            _region(1, "footer", "Preprint", bbox=[21, 916, 66, 929]),
        ],
    ]


def test_uncaptioned_table_at_the_top_of_the_next_page_continues_the_table():
    contents = PDFParser(_two_page_table(_HEAD + "| Embolism | 2.1 | 1.7-2.6 |")).parse()

    (table,) = contents.tables
    assert table.caption == "Table 3. Hazard ratios by outcome"
    assert [part.page_number for part in table.parts] == [1, 2]
    assert table.contents == [
        ["Outcome", "HR", "95% CI"],
        ["Stroke", "1.2", "1.0-1.4"],
        ["Embolism", "2.1", "1.7-2.6"],
    ]


_WITH_CAPTION = (
    "<table><caption>Table 4 Deaths &amp; bleeding</caption>"
    "<thead><tr><th>Outcome</th><th>HR</th><th>95% CI</th></tr></thead>"
    "<tbody><tr><td>Bleeding</td><td>0.9</td><td>0.7-1.1</td></tr></tbody></table>"
)


def test_a_table_read_together_with_its_caption_is_a_table_of_its_own():
    first, second = PDFParser(_two_page_table(_WITH_CAPTION)).parse().tables

    assert (first.label, second.label) == ("3", "4")
    assert second.caption == "Table 4 Deaths & bleeding"
    assert second.contents == [["Outcome", "HR", "95% CI"], ["Bleeding", "0.9", "0.7-1.1"]]


def test_a_caption_that_was_read_twice_is_used_once():
    caption = _region(0, "figure_title", "Table 4 Deaths and bleeding", bbox=[78, 120, 922, 145])
    table = _region(1, "table", _WITH_CAPTION, bbox=[78, 151, 922, 383])

    contents = PDFParser([[caption, table]]).parse()

    assert [table.caption for table in contents.tables] == ["Table 4 Deaths and bleeding"]
    assert not any("bleeding" in sentence.text for sentence in contents.sentences)


def test_continuation_without_a_repeated_header_keeps_its_first_row():
    continuation = "| Embolism | 2.1 | 1.7-2.6 |\n|---|---|---|\n| Bleeding | 0.9 | 0.7-1.1 |"

    (table,) = PDFParser(_two_page_table(continuation)).parse().tables

    assert len(table.parts) == 2
    assert table.contents == [
        ["Outcome", "HR", "95% CI"],
        ["Stroke", "1.2", "1.0-1.4"],
        ["Embolism", "2.1", "1.7-2.6"],
        ["Bleeding", "0.9", "0.7-1.1"],
    ]


def test_uncaptioned_table_with_another_column_count_stays_separate():
    contents = PDFParser(_two_page_table("| Site | n |\n|---|---|\n| North | 12 |")).parse()

    assert [len(table.parts) for table in contents.tables] == [1, 1]
    assert contents.tables[1].caption is None


def test_a_table_note_and_body_text_between_end_the_first_table():
    """A two-column page: the table's note and the next column's paragraphs
    are read between the two tables, so the second is a table of its own
    whose caption the layout model missed."""
    between = [
        _region(
            2, "vision_footnote", "HR, hazard ratio; CI, confidence interval.", [80, 846, 600, 860]
        ),
        _region(3, "text", _BODY, bbox=[80, 862, 900, 905]),
    ]
    pages = _two_page_table(_HEAD + "| Embolism | 2.1 | 1.7-2.6 |", between)

    assert [len(table.parts) for table in PDFParser(pages).parse().tables] == [1, 1]


def _stacked_blocks(gap_region: dict | None = None) -> list[list[dict]]:
    """One caption over a table printed as two stacked blocks (an appendix
    table split by a parameter range)."""
    head = "| alpha | Accuracy | Loss |\n|---|---|---|\n"
    return [
        [
            _region(0, "figure_title", "Table 15. Results by alpha", bbox=[150, 100, 850, 130]),
            _region(1, "table", head + "| 256 | 0.91 | 0.30 |", bbox=[150, 135, 850, 400]),
            *([gap_region] if gap_region else []),
            _region(3, "table", head + "| 2048 | 0.94 | 0.21 |", bbox=[150, 412, 850, 690]),
            _region(4, "text", _BODY, bbox=[100, 720, 900, 800]),
        ]
    ]


def test_stacked_uncaptioned_block_is_a_part_of_the_captioned_table_above():
    contents = PDFParser(_stacked_blocks()).parse()

    (table,) = contents.tables
    assert table.caption == "Table 15. Results by alpha"
    assert len(table.parts) == 2
    assert [row[0] for row in table.contents] == ["alpha", "256", "2048"]


def test_stacked_block_after_a_paragraph_stays_a_table_of_its_own():
    paragraph = _region(2, "text", _BODY, bbox=[150, 402, 850, 410])

    tables = PDFParser(_stacked_blocks(paragraph)).parse().tables

    assert [len(table.parts) for table in tables] == [1, 1]


def test_continuation_with_ocr_drifted_headers_and_repeated_label_merges():
    pages = [
        [
            _region(0, "figure_title", "Table 2. Group comparisons", bbox=[80, 120, 900, 150]),
            _region(
                1,
                "table",
                "| Variable | Mean (SD) | p-value |\n|---|---|---|\n| Age | 32.1 (4.2) | 0.04 |",
                bbox=[80, 160, 900, 860],
            ),
        ],
        [
            _region(0, "figure_title", "Table 2 (continued)", bbox=[80, 100, 900, 130]),
            _region(
                1,
                "table",
                "| Variable | Mean(SD) | p value |\n|---|---|---|\n| BMI | 24.5 (3.1) | 0.12 |",
                bbox=[80, 140, 900, 400],
            ),
        ],
    ]
    (table,) = PDFParser(pages).parse().tables
    assert len(table.parts) == 2
    assert table.contents == [
        ["Variable", "Mean (SD)", "p-value"],
        ["Age", "32.1 (4.2)", "0.04"],
        ["BMI", "24.5 (3.1)", "0.12"],
    ]


def test_repeated_label_continuation_without_repeated_header_merges_and_keeps_first_row():
    pages = [
        [
            _region(0, "figure_title", "Table 4. Model estimates", bbox=[80, 120, 900, 150]),
            _region(
                1,
                "table",
                "| Term | Beta | SE |\n|---|---|---|\n| Intercept | 1.20 | 0.15 |",
                bbox=[80, 160, 900, 860],
            ),
        ],
        [
            _region(0, "figure_title", "Table 4. Model estimates", bbox=[80, 100, 900, 130]),
            _region(
                1,
                "table",
                "| Treatment | 0.45 | 0.11 |\n|---|---|---|\n| Age | -0.02 | 0.01 |",
                bbox=[80, 140, 900, 380],
            ),
        ],
    ]
    (table,) = PDFParser(pages).parse().tables
    assert len(table.parts) == 2
    assert table.contents == [
        ["Term", "Beta", "SE"],
        ["Intercept", "1.20", "0.15"],
        ["Treatment", "0.45", "0.11"],
        ["Age", "-0.02", "0.01"],
    ]


def test_aligned_continuation_merges_across_tall_journal_margins():
    pages = [
        [
            _region(0, "figure_title", "Table 1. Outcomes", bbox=[80, 150, 900, 190]),
            _region(1, "table", _HEAD + "| Stroke | 1.2 | 1.0-1.4 |", bbox=[80, 200, 900, 720]),
        ],
        [
            _region(0, "header", "Journal of Metascience", bbox=[80, 40, 900, 80]),
            _region(1, "table", _HEAD + "| Embolism | 2.1 | 1.7-2.6 |", bbox=[80, 230, 900, 500]),
        ],
    ]
    (table,) = PDFParser(pages).parse().tables
    assert [part.page_number for part in table.parts] == [1, 2]
    assert len(table.contents) == 3


def test_uncaptioned_adjacent_page_tables_with_identical_named_headers_merge():
    pages = [
        [
            _region(0, "table", _HEAD + "| Stroke | 1.2 | 1.0-1.4 |", bbox=[80, 220, 900, 780]),
        ],
        [
            _region(0, "table", _HEAD + "| Embolism | 2.1 | 1.7-2.6 |", bbox=[80, 160, 900, 420]),
        ],
    ]
    (table,) = PDFParser(pages).parse().tables
    assert [part.page_number for part in table.parts] == [1, 2]
    assert table.contents == [
        ["Outcome", "HR", "95% CI"],
        ["Stroke", "1.2", "1.0-1.4"],
        ["Embolism", "2.1", "1.7-2.6"],
    ]


def test_uncaptioned_adjacent_page_tables_with_intervening_prose_stay_separate():
    pages = [
        [
            _region(0, "table", _HEAD + "| Stroke | 1.2 | 1.0-1.4 |", bbox=[80, 220, 900, 780]),
            _region(1, "text", _BODY, bbox=[80, 790, 900, 880]),
        ],
        [
            _region(0, "table", _HEAD + "| Embolism | 2.1 | 1.7-2.6 |", bbox=[80, 160, 900, 420]),
        ],
    ]
    tables = PDFParser(pages).parse().tables
    assert [len(t.parts) for t in tables] == [1, 1]


def _three_page_table(under_second: str, last_caption_box: list[int]) -> list[list[dict]]:
    """A table over three pages whose caption is printed once, under its last part."""
    pages = [
        [
            _region(0, "table", _HEAD + f"| {name} | 1.2 | 1.0-1.4 |", bbox=[94, 78, 902, 924]),
            *([_region(1, "vision_footnote", note, bbox=[858, 930, 899, 941])] if note else []),
        ]
        for name, note in (("Stroke", "(Contd.)"), ("Embolism", under_second))
    ]
    caption = _region(0, "figure_title", "Table 2 Hazard ratios by outcome.", last_caption_box)
    table = _region(1, "table", _HEAD + "| Bleeding | 0.9 | 0.7-1.1 |", bbox=[94, 79, 900, 650])
    last = [caption, table] if last_caption_box[1] < 79 else [table, caption]
    return [*pages, last]


def test_a_caption_under_the_last_part_is_the_whole_tables():
    pages = _three_page_table("(Contd.)", [96, 659, 716, 674])

    (table,) = PDFParser(pages).parse().tables

    assert table.label == "2"
    assert [part.page_number for part in table.parts] == [1, 2, 3]
    assert [row[0] for row in table.contents] == ["Outcome", "Stroke", "Embolism", "Bleeding"]


def test_a_caption_over_a_later_part_starts_a_new_table():
    pages = _three_page_table("(Contd.)", [96, 60, 716, 75])

    assert [table.label for table in PDFParser(pages).parse().tables] == [None, "2"]


@pytest.mark.parametrize("under", ["HR, hazard ratio.", ""], ids=["a table note", "nothing"])
def test_a_caption_under_a_table_without_a_note_that_it_goes_on_is_its_own(under):
    """Two tables with the same columns and a caption under each; the first one was not found."""
    pages = _three_page_table(under, [96, 659, 716, 674])

    assert [table.label for table in PDFParser(pages).parse().tables] == [None, "2"]


def test_a_caption_under_the_last_part_keeps_its_page_and_its_type():
    pages = _three_page_table("(Contd.)", [96, 659, 716, 674])
    caption = next(region for region in pages[2] if region["label"] == "figure_title")
    caption.update(_native_text_used=True, _styled="<b>Table 2</b> Hazard ratios by outcome.")
    parser = PDFParser(pages)
    contents = parser.parse()
    parser.create_content_sections(contents)

    (sentence,) = [s for s in contents.sentences if s.text.startswith("Table 2")]
    assert sentence.page_number == 3
    assert sentence.styled_source == "<b>Table 2</b> Hazard ratios by outcome."
    assert contents.tables[0].page_number == 1


@pytest.mark.parametrize(
    ("first", "second", "rows"),
    [
        (
            [["Mode", "Correct", ""], ["Alone", "0.6", ""]],
            [["Mode", "Correct"], ["In pairs", "0.7"]],
            [["Alone", "0.6", ""], ["In pairs", "0.7", ""]],
        ),
        (
            [["", "Item", "n"], ["Men", "a", "1"]],
            [["", "Item", "n"], ["", "b", "2"]],
            [["Men", "a", "1"], ["", "b", "2"]],
        ),
    ],
    ids=["a strip of the page in the first part's box", "group names on the first page only"],
)
def test_an_empty_outer_column_does_not_part_a_table(first, second, rows):
    pages = _two_page_table("")
    for page, part in enumerate([first, second]):
        table = next(region for region in pages[page] if region["label"] == "table")
        cells = "".join(f"<tr>{''.join(f'<td>{c}</td>' for c in row)}</tr>" for row in part)
        table.update(content=f"<table>{cells}</table>", _text_layer_table_rows=part)

    (table,) = PDFParser(pages).parse().tables

    assert table.contents == [first[0], *rows]
    # The html has the same columns as the cells.
    assert len(re.findall("<t[dh]", table.tbl_html.split("</tr>")[0])) == len(first[0])


def test_a_row_title_boxed_between_two_blocks_stays_in_the_table():
    """The layout model cut the table at a row that names the next group of rows."""
    label = _region(0, "figure_title", "(Table 3 continued)", bbox=[78, 120, 200, 132])
    blocks = [
        _region(1, "table", _HEAD + "| Embolism | 2.1 | 1.7-2.6 |", bbox=[78, 135, 922, 296]),
        _region(2, "figure_title", "All events", bbox=[80, 293, 137, 304]),
        _region(
            3,
            "table",
            "| Men | 1.1 | 0.9-1.3 |\n|---|---|---|\n| Women | 1.3 | 1.1-1.6 |",
            bbox=[78, 303, 922, 431],
        ),
    ]
    pages = [_two_page_table(_HEAD)[0], [label, *blocks]]
    parser = PDFParser(pages)
    contents = parser.parse()

    (table,) = contents.tables
    assert table.caption == "Table 3. Hazard ratios by outcome"
    assert table.contents[1:] == [
        ["Stroke", "1.2", "1.0-1.4"],
        ["Embolism", "2.1", "1.7-2.6"],
        ["All events", "", ""],
        ["Men", "1.1", "0.9-1.3"],
        ["Women", "1.3", "1.1-1.6"],
    ]
    assert table.tbl_html.count("All events") == 1
    assert parser.assembler.segmentable_texts == []


@pytest.mark.parametrize(("name", "cell"), [("Note", ""), ("", ".01")], ids=["name", "cell"])
def test_a_last_column_with_a_name_or_a_cell_is_the_tables(name, cell):
    pages = _two_page_table("| Mode | Correct |\n|---|---|\n| In pairs | 0.7 |")
    rows = [["Mode", "Correct", name], ["Alone", "0.6", cell]]
    pages[0][1].update(
        content=f"<table><tr><td>{name}</td></tr></table>", _text_layer_table_rows=rows
    )

    assert [len(table.parts) for table in PDFParser(pages).parse().tables] == [1, 1]


def _two_blocks(title: str, title_box: list[int], second_names: str) -> list[list[dict]]:
    """Table 3, a line in a caption box, and a block of two rows right under the table."""
    regions = _two_page_table("")[0][:2]
    regions[1]["bbox_2d"] = [78, 226, 922, 400]
    second = f"| {second_names} |\n|---|---|---|\n| Women | 1.3 | 1.1-1.6 |"
    regions += [
        _region(2, "figure_title", title, bbox=title_box),
        _region(3, "table", second, bbox=[78, 418, 922, 580]),
    ]
    return [regions]


def test_a_block_under_a_row_title_can_repeat_the_column_names():
    pages = _two_blocks("Late events", [80, 403, 200, 414], "Outcome | HR | 95% CI")

    (table,) = PDFParser(pages).parse().tables

    assert [row[0] for row in table.contents] == ["Outcome", "Stroke", "Late events", "Women"]


@pytest.mark.parametrize(
    ("title", "box", "names"),
    [
        ("Reliability of the scales", [80, 403, 400, 414], "Scale | alpha | omega"),
        ("Costs by year", [80, 403, 400, 414], "Item | 2024 | 2025"),
        (
            "The rows below hold the second year of the study",
            [80, 403, 700, 414],
            "Men | 1.1 | 0.9",
        ),
        ("Late events", [300, 300, 400, 311], "Men | 1.1 | 0.9"),
        ("Late events", [930, 403, 990, 414], "Men | 1.1 | 0.9"),
    ],
    ids=["own names", "years as names", "a sentence", "inside the first block", "beside"],
)
def test_other_words_between_two_blocks_are_no_row(title, box, names):
    tables = PDFParser(_two_blocks(title, box, names)).parse().tables

    assert [len(table.contents) for table in tables] == [2, 2]


_NEXT = _HEAD + "| Embolism | 2.1 | 1.7-2.6 |"


def _parts_with_the_same_names(
    *between: dict,
    label: str = "C1",
    names: tuple[str, str] = (_HEAD, _HEAD),
    pages_between: list[list[dict]] | None = None,
    pages_after: list[list[dict]] | None = None,
) -> list[str | None]:
    """The labels of a table printed up the page and of the next page's block."""
    foot = [region for region in between if region["index"] < 10]
    head = [region for region in between if region["index"] >= 10]
    contents = PDFParser(
        [
            [
                _region(
                    0, "figure_title", f"Table {label}. Hazard ratios", bbox=[100, 500, 118, 855]
                ),
                _region(1, "table", names[0] + "| Stroke | 1.2 | 1.0 |", bbox=[141, 308, 817, 855]),
                *foot,
                _region(9, "footer", "Preprint", bbox=[242, 899, 668, 915]),
            ],
            *(pages_between or []),
            [
                _region(10, "header", "Li et al.", bbox=[123, 44, 169, 59]),
                *head,
                _region(19, "table", names[1] + "| Falls | 0.9 | 1.1 |", bbox=[86, 298, 416, 848]),
            ],
            *(pages_after or []),
        ]
    ).parse()
    return [table.label for table in contents.tables]


def test_a_table_printed_up_the_page_goes_on_over_the_page():
    assert _parts_with_the_same_names() == ["C1"]


def test_a_cell_that_was_boxed_as_a_note_does_not_end_the_table():
    cell = _region(2, "vision_footnote", "Vigorous exercise", bbox=[804, 738, 824, 851])

    assert _parts_with_the_same_names(cell) == ["C1"]


@pytest.mark.parametrize(
    "between",
    [
        # A note whose box touches the table's, and text on the next page.
        _region(2, "vision_footnote", "HR, hazard ratio.", bbox=[812, 738, 836, 851]),
        _region(12, "text", _BODY, bbox=[420, 298, 500, 848]),
    ],
)
def test_what_stands_beside_a_table_printed_up_the_page_ends_it(between):
    assert _parts_with_the_same_names(between) == ["C1", None]


@pytest.mark.parametrize(
    ("foot", "top", "labels"),
    [(420, 200, ["3", None]), (700, 300, ["3", None]), (700, 200, ["3"])],
)
def test_a_table_goes_on_from_the_foot_of_its_page_to_the_top_of_the_next(foot, top, labels):
    # Otherwise it is another table with the same columns, and its title was not read.
    pages = [
        [
            _region(0, "figure_title", "Table 3. Hazard ratios", bbox=[80, 154, 899, 223]),
            _region(1, "table", _HEAD + "| Stroke | 1.2 | 1.0 |", bbox=[78, 226, 922, foot]),
        ],
        # In a column of its own, so that only the names speak for it.
        [_region(0, "table", _HEAD + "| Falls | 0.9 | 1.1 |", bbox=[78, top, 480, 520])],
    ]
    assert [table.label for table in PDFParser(pages).parse().tables] == labels


@pytest.mark.parametrize(
    ("right", "left", "labels"),
    [(500, 86, ["C1", None]), (817, 420, ["C1", None]), (817, 86, ["C1"])],
)
def test_a_table_printed_up_the_page_goes_on_from_the_right_edge_to_the_left(right, left, labels):
    title = _region(0, "figure_title", "Table C1. Hazard ratios", bbox=[100, 500, 118, 855])
    pages = [
        [title, _region(1, "table", _HEAD + "| Stroke | 1.2 | 1.0 |", bbox=[141, 308, right, 855])],
        [_region(0, "table", _HEAD + "| Falls | 0.9 | 1.1 |", bbox=[left, 298, 900, 848])],
    ]
    assert [table.label for table in PDFParser(pages).parse().tables] == labels


@pytest.mark.parametrize(
    ("first", "second", "labels"),
    [
        ("Men beta", "Women beta", ["C1", None]),
        ("Men beta", "", ["C1", None]),
        # Cut off at the edge of the table.
        ("Men (n = 2", "Men (n = 265)", ["C1"]),
        ("Men (n = 265)", "Men (n = 2", ["C1"]),
    ],
)
def test_every_name_has_to_be_the_same(first, second, labels):
    names = "| Item | Estimate | Error | Days | Falls | Weight |"
    first_head, second_head = (f"{names} {name} |\n{'|---' * 7}|\n" for name in (first, second))
    row = "| A | 1 | 2 | 3 | 4 | 5 | 6 |"
    pages = [
        [
            _region(0, "figure_title", "Table C1. Falls", bbox=[100, 500, 118, 855]),
            _region(1, "table", first_head + row, bbox=[141, 308, 817, 855]),
        ],
        [_region(0, "table", second_head + row, bbox=[86, 298, 416, 848])],
    ]
    assert [table.label for table in PDFParser(pages).parse().tables] == labels


@pytest.mark.parametrize(
    "names",
    [
        (_HEAD, "| Drug | Dose | Days |\n|---|---|---|\n"),
        ("|  |  |  |\n|---|---|---|\n", "|  |  |  |\n|---|---|---|\n"),
    ],
    ids=["other names", "no names"],
)
def test_a_block_that_does_not_repeat_the_names_is_another_table(names):
    assert _parts_with_the_same_names(names=names) == ["C1", None]


def test_a_name_can_have_a_word_in_the_next_column():
    line = "|---|---|---|\n"
    names = (f"| Pond | Mean depth | Fish |\n{line}", f"| Pond Mean | depth | Fish |\n{line}")

    assert _parts_with_the_same_names(names=names) == ["C1"]


@pytest.mark.parametrize(
    ("between", "labels"),
    [
        ([_region(2, "vision_footnote", "(Continues)", bbox=[868, 860, 884, 930])], ["C1"]),
        ([_region(11, "header", "TABLE C1 (Continued)", bbox=[72, 808, 91, 934])], ["C1"]),
        ([_region(11, "header", "TABLE C1 | (Continued)", bbox=[72, 808, 91, 934])], ["C1"]),
        ([_region(11, "header", "TABLE C2 (Continued)", bbox=[72, 808, 91, 934])], ["C1", None]),
        ([], ["C1", None]),
    ],
)
def test_a_note_says_that_the_table_goes_on_whatever_else_stands_between(between, labels):
    words = _region(12, "figure_title", "Publications pertaining to", bbox=[95, 60, 120, 300])

    assert _parts_with_the_same_names(*between, words) == labels


@pytest.mark.parametrize(
    ("note", "place", "labels"),
    [
        ("(Continued on next page)", "foot", ["1", None]),
        ("Table 1 (Continued on next page)", "foot", ["1"]),
        ("(Continued)", "head", ["1"]),
    ],
)
def test_a_note_without_a_number_under_a_figure_is_the_figures(note, place, labels):
    first = [
        _region(0, "figure_title", "Table 1. Hazard ratios", bbox=[80, 54, 899, 70]),
        _region(1, "table", _HEAD + "| Stroke | 1.2 | 1.0 |", bbox=[78, 80, 922, 300]),
        _region(2, "image", bbox=[78, 320, 922, 800]),
    ]
    second = [
        _region(
            1,
            "table",
            "| Pond | Reed | Fen |\n|---|---|---|\n| 1 | 2 | 3 |",
            bbox=[78, 90, 922, 300],
        )
    ]
    if place == "foot":
        first.append(_region(3, "vision_footnote", note, bbox=[78, 810, 400, 825]))
    else:
        second.insert(0, _region(0, "vision_footnote", note, bbox=[78, 60, 400, 75]))
    assert [table.label for table in PDFParser([first, second]).parse().tables] == labels


def test_a_table_goes_on_only_in_a_block_that_can_be_its_part():
    note = _region(2, "vision_footnote", "(Continues)", bbox=[868, 860, 884, 930])
    other = _region(12, "figure_title", "Table C2. Falls (continued)", bbox=[60, 298, 80, 848])
    unnumbered = _region(12, "figure_title", "Table. Herons by pond", bbox=[60, 298, 80, 848])
    wide = "| Drug | Dose | Days | Route |\n|---|---|---|---|\n"

    assert _parts_with_the_same_names(note, other) == ["C1", "C2"]
    assert _parts_with_the_same_names(note, unnumbered) == ["C1", None]
    assert _parts_with_the_same_names(note, names=(_HEAD, wide)) == ["C1", None]
    assert _parts_with_the_same_names(note, pages_between=[[_region(0, "text", _BODY)]]) == [
        "C1",
        None,
    ]


def test_a_page_head_that_was_taken_for_a_caption_does_not_end_the_table():
    head, box = "Butt et al. Preservation fluids", [88, 34, 359, 47]
    words = _region(11, "figure_title", head, bbox=box)
    others = [[_region(0, "header", head, bbox=box), _region(1, "text", _BODY)] for _ in range(2)]

    assert _parts_with_the_same_names(words, pages_after=others) == ["C1"]
    assert _parts_with_the_same_names(words) == ["C1", None]


def test_a_long_page_head_that_was_taken_for_text_does_not_end_the_table():
    head = (
        "JOURNAL OF PRESERVATION RESEARCH Butt et al. Preservation fluids and the hazard of a "
        "stroke in the first year"
    )
    box = [88, 34, 859, 47]
    words = _region(11, "text", head, bbox=box)
    others = [[_region(0, "header", head, bbox=box), _region(1, "text", _BODY)] for _ in range(2)]

    assert _parts_with_the_same_names(words, pages_after=others) == ["C1"]
    assert _parts_with_the_same_names(words) == ["C1", None]


def test_a_third_part_can_repeat_the_names_of_the_second():
    names = "| (Continued from | previous page) | 95% CI |\n|---|---|---|\n"
    caption = _region(0, "figure_title", "Table 3. Hazard ratios", bbox=[80, 100, 899, 120])
    rows = [
        "| Stroke | 1.2 | 1.0-1.4 |",
        "| Embolism | 2.1 | 1.7-2.6 |",
        "| Falls | 0.9 | 0.7-1.1 |",
    ]
    heads = [_HEAD, names, names]
    pages = [
        [_region(1, "table", head + row, bbox=[78, 156, 922, 930])]
        for head, row in zip(heads, rows, strict=True)
    ]
    note = _region(
        2, "vision_footnote", "(Table 3 continues on next page)", bbox=[700, 931, 922, 940]
    )

    whole = PDFParser([[caption, *pages[0]], pages[1], pages[2]]).parse().tables
    unnamed = PDFParser([[*pages[0], note], pages[1], pages[2]]).parse().tables

    assert [len(table.parts) for table in whole] == [3]
    assert [len(table.parts) for table in unnamed] == [3]


_NAMES = ["Pond", "Herons", "Geese"]
_ROWS = [["North", "3", "14"], ["South", "5", "5"]]


def _html(rows: list[list[str]], names: str = "td", levels: int = 1) -> str:
    tags = [*[names] * levels, *["td"] * len(rows)]
    cells = ("".join(f"<{t}>{c}</{t}>" for c in row) for t, row in zip(tags, rows, strict=False))
    return "<table>" + "".join(f"<tr>{row}</tr>" for row in cells) + "</table>"


def _table_over_two_pages(
    above: list[list[str]],
    below: list[list[str]],
    *,
    foot: list[dict] | None = None,
    head: list[dict] | None = None,
    caption: str | None = "Table 2. Birds by pond",
    text_layer: bool = False,
    names: str = "td",
) -> PDFParser:
    """A table with the rows *above* at the foot of a page and those *below* on the next."""

    def table(rows: list[list[str]], box: list[int]) -> dict:
        grid = {"_text_layer_table_rows": rows, "_text_layer_table_header_rows": 0}
        return _region(5, "table", _html(rows, names), box) | (grid if text_layer else {})

    title = [_region(1, "figure_title", caption, [110, 800, 880, 820])] if caption else []
    return PDFParser(
        [
            [
                _region(0, "text", _BODY, [110, 90, 880, 780]),
                *title,
                table(above, [110, 830, 880, 890]),
                *(foot or []),
            ],
            [
                *(head or []),
                table(below, [110, 90, 880, 400]),
                _region(9, "text", _BODY, [110, 420, 880, 600]),
            ],
        ]
    )


@pytest.mark.parametrize("text_layer", [False, True])
@pytest.mark.parametrize("caption", ["Table 2. Birds by pond", None])
@pytest.mark.parametrize("above", [[_NAMES], [_NAMES, _ROWS[0]]], ids=["names", "last row"])
def test_a_row_that_the_page_break_leaves_alone_belongs_to_its_table(above, caption, text_layer):
    rows = [_NAMES, *_ROWS]
    parser = _table_over_two_pages(
        above, rows[len(above) :], caption=caption, text_layer=text_layer
    )

    contents = parser.parse()

    (table,) = contents.tables
    assert table.contents == rows
    assert table.caption == caption
    assert [part.page_number for part in table.parts] == [1, 2]
    assert not contents.processing_warnings


def test_the_text_of_the_row_is_that_of_the_other_rows():
    """The text layer gives the cells of all rows, not the markup."""
    parser = _table_over_two_pages([["Pond", "χ 2", "Geese"]], _ROWS, text_layer=True)
    region = parser.json_result[0][2]
    region.content = region.content.replace("χ 2", "χ<sup>2</sup>")

    (table,) = parser.parse().tables

    assert table.contents == [["Pond", "χ 2", "Geese"], *_ROWS]


def test_marked_names_alone_at_the_foot_of_a_page_need_no_caption():
    parser = _table_over_two_pages([_NAMES], _ROWS, caption=None)
    parser.json_result[0][1].content = _html([_NAMES], "th")

    (table,) = parser.parse().tables

    assert table.contents == [_NAMES, *_ROWS]


def test_two_rows_of_marked_names_are_read_as_before():
    parser = _table_over_two_pages([_NAMES], _ROWS)
    levels = [["Pond", "Birds", "Birds"], _NAMES]
    parser.json_result[0][2].content = _html(levels, "th", levels=2)

    (table,) = parser.parse().tables

    assert table.contents == [["Pond", "Birds / Herons", "Birds / Geese"], *_ROWS]


def test_marked_names_and_one_row_are_a_table_of_their_own():
    parser = _table_over_two_pages(
        [_NAMES, _ROWS[0]], [["Field", "Larks", "Owls"], _ROWS[1]], caption=None, names="th"
    )

    first, second = parser.parse().tables

    assert first.contents == [_NAMES, _ROWS[0]]
    assert second.contents == [["Field", "Larks", "Owls"], _ROWS[1]]


def test_the_table_above_on_the_page_is_another_one():
    parser = _table_over_two_pages([_NAMES], _ROWS, caption=None)
    other = [["Field", "Larks", "Owls"], ["East", "7", "1"]]
    text = _region(4, "text", _BODY, [110, 500, 880, 780])
    page = PDFParser([[_region(3, "table", _html(other), [110, 90, 880, 300]), text]]).json_result[
        0
    ]
    parser.json_result[0][:1] = page

    first, second = parser.parse().tables

    assert first.contents == other
    assert second.contents == [_NAMES, *_ROWS]


def test_a_blank_page_between_parts_a_table():
    parser = _table_over_two_pages([_NAMES], _ROWS)
    parser.json_result.insert(1, [])

    (table,) = parser.parse().tables

    assert table.contents == _ROWS


def test_names_that_are_printed_again_on_the_next_page_are_kept_once():
    (table,) = _table_over_two_pages([_NAMES], [_NAMES, *_ROWS]).parse().tables

    assert table.caption == "Table 2. Birds by pond"
    assert table.contents == [_NAMES, *_ROWS]


def test_the_rows_of_a_table_without_names_can_be_worded_alike():
    words = "herons egrets storks cranes geese swans ducks grebes rails coots gulls terns loons"
    rows = [[words, "184"], [f"{words}, ten years", "147"], [f"{words}, last year", "22"]]
    (table,) = _table_over_two_pages(rows[:1], rows[1:]).parse().tables

    assert table.contents == rows


def test_a_first_column_without_a_name_gets_an_empty_one():
    (table,) = _table_over_two_pages([_NAMES[1:]], _ROWS).parse().tables

    assert table.contents == [["", *_NAMES[1:]], *_ROWS]
    assert "<tr><td></td><td>Herons</td>" in table.tbl_html


_FOOTNOTE = _region(6, "footnote", "2 Counted at dawn.", [110, 895, 500, 905])
_PAGE_NUMBER = _region(7, "number", "14", [480, 930, 500, 940])
_RUNNING_HEAD = _region(8, "header", "BIRDS OF THE PONDS", [110, 40, 880, 55])


def test_notes_and_page_heads_between_do_not_part_a_table():
    parser = _table_over_two_pages(
        [_NAMES], _ROWS, foot=[_FOOTNOTE, _PAGE_NUMBER], head=[_RUNNING_HEAD]
    )

    (table,) = parser.parse().tables

    assert table.contents == [_NAMES, *_ROWS]


def test_a_page_head_that_was_taken_for_text_does_not_part_a_table():
    head = _RUNNING_HEAD | {"label": "text"}
    parser = _table_over_two_pages([_NAMES], _ROWS, head=[head])
    parser.json_result += PDFParser([[head], [head]]).json_result

    (table,) = parser.parse().tables

    assert table.contents == [_NAMES, *_ROWS]


@pytest.mark.parametrize("text_layer", [False, True])
@pytest.mark.parametrize(
    ("above", "below", "between"),
    [
        ([_NAMES[:2]], [[*row, "1"] for row in _ROWS], {}),
        ([["", "", "Supplement"]], _ROWS, {}),
        ([["Supplement"]], [row[:2] for row in _ROWS], {}),
        ([_NAMES], _ROWS, {"foot": [_FOOTNOTE | {"label": "vision_footnote"}]}),
        ([_NAMES], _ROWS, {"head": [_region(3, "text", "At dusk:", [110, 60, 880, 80])]}),
    ],
    ids=["columns", "one cell", "one cell of two", "note", "text"],
)
def test_a_row_that_does_not_fit_the_next_table_is_dropped(above, below, between, text_layer):
    parser = _table_over_two_pages(above, below, text_layer=text_layer, **between)

    (table,) = parser.parse().tables

    assert table.contents == below
    assert [part.page_number for part in table.parts] == [2]


def test_a_last_row_with_a_cell_missing_is_dropped():
    """Nothing tells which of its cells is empty."""
    (table,) = _table_over_two_pages([_NAMES, _ROWS[0]], [_ROWS[1][:2]]).parse().tables

    assert table.contents == [_NAMES, _ROWS[0]]


def test_two_single_rows_are_no_table():
    assert not _table_over_two_pages([_NAMES], _ROWS[:1]).parse().tables
