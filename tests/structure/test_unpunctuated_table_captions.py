"""Unpunctuated table captions mislabelled as body text or footnotes."""

from __future__ import annotations

import pytest

from bibr.structure.pdf_parser import PDFParser

_TABLE = "| Group | n | p |\n|---|---|---|\n| Treated | 95 | 0.012 |"


def _region(index: int, label: str, content: str, bbox: list[int]) -> dict:
    return {"index": index, "label": label, "content": content, "bbox_2d": bbox}


def _parse(pages: list[list[dict]]):
    parser = PDFParser(pages)
    return parser, parser.parse()


def test_unpunctuated_table_caption_in_body_text_on_table_page_attaches() -> None:
    """Ubiquity/Springer captions ('Table 1 Mixed Models…') read as plain text attach."""
    page = [
        _region(
            0,
            "text",
            "Table 1 Mixed Models on Reaction Times and Errors of Experiment 1.",
            [100, 120, 900, 155],
        ),
        _region(1, "table", _TABLE, [100, 165, 900, 480]),
    ]

    parser, contents = _parse([page])

    (table,) = contents.tables
    assert table.label == "1"
    assert table.caption == "Table 1 Mixed Models on Reaction Times and Errors of Experiment 1."
    assert [e.text for e in parser.assembler.entries] == []


def test_unpunctuated_table_caption_without_same_page_table_stays_body() -> None:
    """Without a table on the page, an unpunctuated 'Table 1 Title' line stays body text."""
    page = [
        _region(0, "text", "Table 1 Binary probit model", [100, 120, 900, 155]),
    ]

    parser, contents = _parse([page])

    assert contents.tables == []
    assert [e.text for e in parser.assembler.entries] == ["Table 1 Binary probit model"]


@pytest.mark.parametrize(
    "sentence",
    [
        "Table 1 shows the descriptives for the sample.",
        "Table 7.5 reports the residuals for each cohort.",
        "Supplementary Table S8 depicts how environmental factors moderate associations.",
        "Table 2 (see Appendix) compares the two models.",
    ],
)
def test_prose_table_mention_on_table_page_stays_body(sentence: str) -> None:
    """Prose mentions with lowercase verbs or parenthetical asides stay body text."""
    page = [
        _region(0, "text", sentence, [100, 100, 900, 140]),
        _region(1, "table", _TABLE, [100, 165, 900, 480]),
    ]

    parser, contents = _parse([page])

    (table,) = contents.tables
    assert table.caption is None
    assert [e.text for e in parser.assembler.entries] == [sentence]


@pytest.mark.parametrize("label", ["vision_footnote", "footnote"])
def test_frontiers_unpunctuated_table_caption_read_as_footnote_attaches(label: str) -> None:
    """Frontiers 'TABLE 4 Study 2 correlations.' read as footnote attaches to its table."""
    page = [
        _region(0, label, "TABLE 4 Study 2 correlations.", [100, 120, 900, 150]),
        _region(1, "table", _TABLE, [100, 160, 900, 500]),
        _region(2, label, "Notes. * p < 0.05; ** p < 0.01.", [100, 515, 900, 540]),
    ]

    parser, contents = _parse([page])

    (table,) = contents.tables
    assert table.label == "4"
    assert table.caption == "TABLE 4 Study 2 correlations."
    assert [note[0] for note in parser._footnotes] == ["Notes. * p < 0.05; ** p < 0.01."]


def test_frontiers_continued_table_caption_read_as_footnote_merges_continuation() -> None:
    """'TABLE 4 (Continued)' read as footnote promotes and merges with page-1 Table 4."""
    page1 = [
        _region(0, "footnote", "TABLE 4 Comparison of detection rates.", [100, 120, 900, 150]),
        _region(1, "table", _TABLE, [100, 160, 900, 820]),
    ]
    page2 = [
        _region(0, "footnote", "TABLE 4 (Continued)", [100, 80, 400, 105]),
        _region(
            1,
            "table",
            "| Group | n | p |\n|---|---|---|\n| Control | 92 | 0.041 |",
            [100, 115, 900, 400],
        ),
    ]

    parser, contents = _parse([page1, page2])

    (table,) = contents.tables
    assert table.label == "4"
    assert table.caption == "TABLE 4 Comparison of detection rates."
    assert table.df is not None
    assert len(table.df) == 2
    assert list(parser._footnotes) == []


def test_right_margin_table_caption_not_vetoed_by_lower_main_column_heading() -> None:
    """Column reading order reads lower main-column headings before a right-margin
    sidebar caption; same-page side-by-side captions must not suffer heading_boundary."""
    page = [
        _region(0, "table", _TABLE, [69, 366, 704, 641]),
        _region(1, "paragraph_title", "3.2 Discussion", [66, 851, 500, 870]),
        _region(
            2,
            "text",
            "Table 1 Mixed Models on Reaction Times and Errors of Experiment 1.",
            [737, 367, 915, 528],
        ),
    ]

    parser, contents = _parse([page])

    (table,) = contents.tables
    assert table.label == "1"
    assert table.caption == "Table 1 Mixed Models on Reaction Times and Errors of Experiment 1."
    assert [e.text for e in parser.assembler.entries] == []
    receipt = contents.caption_assignment_receipt
    assert receipt is not None
    assert all("heading_boundary" not in a.reasons for a in receipt.assignments)
