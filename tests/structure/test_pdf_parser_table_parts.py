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
