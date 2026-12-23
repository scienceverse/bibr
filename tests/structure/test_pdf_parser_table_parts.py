"""A table printed in several parts without its caption repeated is one table."""

from __future__ import annotations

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
