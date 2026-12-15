"""The note of a table that ends a page, boxed as a footer by the layout model."""

from __future__ import annotations

from bibr.structure.pdf_parser import PDFParser

_NOTE = (
    "Abbreviations: CHD Congenital Heart Disease, ED Emergency Department, "
    "GA General Anaesthesia, NR Not Reported"
)
_TABLE = {
    "label": "table",
    "content": (
        "<table><tr><th>Study</th><th>Setting</th></tr>"
        "<tr><td>First</td><td>ED</td></tr><tr><td>Second</td><td>GA</td></tr></table>"
    ),
    "bbox_2d": [90, 120, 905, 880],
}
_PROSE = {
    "label": "text",
    "content": "The included studies and their settings are listed in the table below.",
    "bbox_2d": [90, 60, 905, 100],
}


def _footer(text: str, box: list[float]) -> dict:
    return {"label": "footer", "native_label": "footer", "content": text, "bbox_2d": box}


def _notes(*pages: list[dict]) -> list[str]:
    parser = PDFParser([list(page) for page in pages])
    parser.parse()
    return [note[0] for note in parser._footnotes]


def test_a_footer_right_under_a_table_from_its_left_edge_is_its_note():
    assert _notes([_PROSE, _TABLE, _footer(_NOTE, [92, 884, 905, 910])]) == [_NOTE]


def test_a_footer_under_the_other_note_lines_of_a_table_is_its_note():
    table = {**_TABLE, "bbox_2d": [90, 120, 905, 850]}
    first = {
        "label": "vision_footnote",
        "content": "Scores are ranked according to their AUCs",
        "bbox_2d": [92, 850, 310, 862],
    }
    second = {
        "label": "text",
        "content": "In brackets, confidence intervals are shown",
        "bbox_2d": [90, 864, 340, 876],
    }
    # The footer's box starts in the line over it and has that line's comma.
    rest = ", \r\nSensitivity and specificity are reported at the optimal cut-off point"
    page = [_PROSE, table, first, second, _footer(rest, [90, 872, 850, 905])]

    notes = _notes(page)

    assert notes[-1] == "Sensitivity and specificity are reported at the optimal cut-off point"
    assert "Scores are ranked according to their AUCs" in notes


def test_a_journal_line_under_a_table_stays_furniture():
    for text, box in (
        ("Radiology and Oncology of the Northern Region 60 471 to 486", [560, 884, 905, 900]),
        ("Radiology and Oncology of the Northern Region 60 471 to 486", [92, 930, 600, 946]),
        ("Human Brain Mapping", [92, 884, 300, 900]),
    ):
        assert _notes([_PROSE, _TABLE, _footer(text, box)]) == []


def test_a_line_that_repeats_from_page_to_page_stays_furniture():
    running = "Vitria and colleagues on the management of dental emergencies in children"
    pages = [[_PROSE, _TABLE, _footer(running, [92, 884, 905, 900])] for _ in range(2)]

    assert _notes(*pages) == []


def test_a_notice_under_a_table_stays_furniture():
    notice = "This is an open access article distributed under the terms of the licence"

    assert _notes([_PROSE, _TABLE, _footer(notice, [92, 884, 905, 900])]) == []


def test_a_footer_under_a_paragraph_under_a_table_is_not_the_tables_note():
    table = {**_TABLE, "bbox_2d": [90, 120, 905, 500]}
    paragraph = {
        "label": "text",
        "content": "Most of the studies were set in emergency departments. " * 6,
        "bbox_2d": [90, 510, 905, 880],
    }
    footer = _footer(
        "Vitria and colleagues on dental emergencies in young children", [90, 884, 700, 900]
    )

    assert _notes([_PROSE, table, paragraph, footer]) == []
