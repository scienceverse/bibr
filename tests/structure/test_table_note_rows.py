"""A note the table's box took in is the table's last row until it is split off.

The grids are what the table recognizers give: a cell that spans columns has
its text in every column it spans.
"""

from __future__ import annotations

from bibr.structure.parse_media import table_html_without_last_rows, table_note_rows
from bibr.structure.pdf_parser import PDFParser

_ABBREVIATIONS = "Abbreviations: GI = gastrointestinal; GU = genitourinary; WSI = Wilson score."
_BODY = [
    ["Protocol", "Follow-up", "Grade 1"],
    ["All patients", "6 to 8 weeks", "13%"],
    ["With spacer", "6 to 8 weeks", "10%"],
]


def _spanning(text: str, width: int = 3) -> list[str]:
    return [text] * width


def _html(grid: list[list[str]], *, header_rows: int = 1) -> str:
    rows = []
    for at, row in enumerate(grid):
        tag = "th" if at < header_rows else "td"
        if len(row) > 1 and len(set(row)) == 1:
            rows.append(f'<tr><{tag} colspan="{len(row)}">{row[0]}</{tag}></tr>')
        else:
            rows.append("<tr>" + "".join(f"<{tag}>{cell}</{tag}>" for cell in row) + "</tr>")
    return "<table>" + "".join(rows) + "</table>"


def _table_region(grid: list[list[str]], **extra) -> dict:
    return {
        "label": "table",
        "content": _html(grid),
        "_text_layer_table_rows": grid,
        "bbox_2d": [60, 120, 940, 480],
        **extra,
    }


_PROSE = {
    "label": "text",
    "content": "Toxicity rates at each follow-up are listed for every protocol.",
    "bbox_2d": [60, 60, 940, 100],
}


def test_a_spanning_last_row_that_opens_as_a_note_is_split_off():
    assert table_note_rows([*_BODY, _spanning(_ABBREVIATIONS)]) == (3, [_ABBREVIATIONS])


def test_a_note_held_by_one_cell_of_the_last_row_is_split_off():
    assert table_note_rows([*_BODY, [_ABBREVIATIONS, "", ""]]) == (3, [_ABBREVIATIONS])


def test_marked_notes_are_split_off_one_by_one_with_their_wrapped_lines():
    first = "a At least two of: purpura, facial edema, desquamation."
    second = "*P < .05; these scores were higher than those of the"
    grid = [
        *_BODY,
        _spanning(first),
        _spanning(second),
        _spanning("comparison group."),
        ["Source: hospital records.", "", ""],
    ]

    assert table_note_rows(grid) == (
        3,
        [first, f"{second} comparison group.", "Source: hospital records."],
    )


def test_a_spanning_row_inside_the_table_is_a_group_heading():
    grid = [
        _BODY[0],
        _spanning("Note: patients with a rectal spacer"),
        _BODY[1],
        _spanning("Patients without one"),
        _BODY[2],
    ]

    assert table_note_rows(grid) == (len(grid), [])


def test_a_last_row_that_opens_as_no_note_is_the_tables_own():
    for last in (
        _spanning("Marginal R2 / Conditional R2 = 0.063 / 0.106"),
        _spanning("94 186 37 221 538"),
        ["Number of groups = 75", "", ""],
        _spanning("p Value for trend across the three groups"),
        _spanning("a Total"),
        _spanning("Notes"),
    ):
        assert table_note_rows([*_BODY, last]) == (4, [])


def test_a_heading_over_the_note_stays_with_the_table():
    grid = [*_BODY, _spanning("Patients without a spacer"), _spanning(_ABBREVIATIONS)]

    assert table_note_rows(grid) == (4, [_ABBREVIATIONS])


def test_a_list_of_single_texts_is_not_a_table_with_notes():
    glossary = [
        ["CLBP: chronic low back pain", "", ""],
        ["MDT: mechanical diagnosis and therapy", "", ""],
        ["SSQ: simulator sickness questionnaire", "", ""],
    ]

    assert table_note_rows(glossary) == (3, [])
    assert table_note_rows([[_ABBREVIATIONS], [_ABBREVIATIONS]]) == (2, [])
    assert table_note_rows([_spanning(_ABBREVIATIONS)]) == (1, [])


def test_the_first_row_is_never_a_note():
    grid = [_spanning("Note: all values are percentages."), _spanning(_ABBREVIATIONS)]

    assert table_note_rows(grid) == (1, [_ABBREVIATIONS])


def test_the_markup_loses_the_same_rows_as_the_grid():
    grid = [*_BODY, _spanning(_ABBREVIATIONS)]

    assert table_html_without_last_rows(_html(grid), 4, 3) == _html(_BODY)
    # Markup read with another number of rows than the grid has.
    assert table_html_without_last_rows(_html(grid), 5, 4) is None
    # One row of plain cells is no table.
    assert table_html_without_last_rows(_html(grid, header_rows=0), 4, 1) is None
    assert table_html_without_last_rows(_html(grid), 4, 1) == _html(_BODY[:1])


def test_a_cell_that_reaches_into_the_note_keeps_the_table_whole():
    html = (
        "<table><tr><th>Protocol</th><th>Grade 1</th></tr>"
        '<tr><td rowspan="2">All patients</td><td>13%</td></tr>'
        f"<tr><td>{_ABBREVIATIONS}</td></tr></table>"
    )

    assert table_html_without_last_rows(html, 3, 2) is None


def test_the_parser_gives_the_table_without_its_note_and_the_note_as_a_note():
    grid = [*_BODY, _spanning(_ABBREVIATIONS)]
    parser = PDFParser([[_PROSE, _table_region(grid)]])

    contents = parser.parse()

    assert [table.contents for table in contents.tables] == [_BODY]
    assert contents.tables[0].tbl_html == _html(_BODY)
    assert _ABBREVIATIONS not in contents.tables[0].tbl_html
    assert [note[0] for note in parser._footnotes] == [_ABBREVIATIONS]


def test_a_note_with_a_region_of_its_own_is_not_given_twice():
    # Beside a turned table the note has its own box inside the table's.
    grid = [*_BODY, _spanning(_ABBREVIATIONS)]
    own = {"label": "figure_title", "content": _ABBREVIATIONS, "bbox_2d": [60, 430, 940, 480]}
    parser = PDFParser([[_PROSE, _table_region(grid), own]])

    contents = parser.parse()

    assert [table.contents for table in contents.tables] == [_BODY]
    assert list(parser._footnotes) == []


def test_a_row_and_its_note_leave_the_row():
    # The last row of a table that runs over pages, alone on its page over the note.
    grid = [_BODY[1], _spanning(_ABBREVIATIONS)]
    parser = PDFParser([[_PROSE, _table_region(grid, _text_layer_table_header_rows=1)]])

    contents = parser.parse()

    assert [table.contents for table in contents.tables] == [[_BODY[1]]]
    assert [note[0] for note in parser._footnotes] == [_ABBREVIATIONS]


def test_a_table_that_ends_in_its_own_rows_is_left_as_it_was():
    grid = [*_BODY, _spanning("Patients without a spacer"), ["No spacer", "6 to 8 weeks", "17%"]]
    region = _table_region(grid)
    parser = PDFParser([[_PROSE, region]])

    contents = parser.parse()

    assert [table.contents for table in contents.tables] == [grid]
    assert contents.tables[0].tbl_html == region["content"]
    assert list(parser._footnotes) == []
