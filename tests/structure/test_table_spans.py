"""Shared span placement in HTML and JATS tables."""

from __future__ import annotations

from functools import partial

import pytest
from lxml import etree

from bibr.input.jats_native import JatsParser
from bibr.structure import html_table
from bibr.structure.html_table import TableBudget, html_table_frame


def _jats(markup: str, budget: TableBudget | None = None):
    return JatsParser._tables_to_df([etree.fromstring(markup)], budget)


_READERS = [
    pytest.param(html_table_frame, id="lxml"),
    pytest.param(partial(html_table_frame, parser="html5lib"), id="html5lib"),
    pytest.param(_jats, id="jats"),
]

_SHORT_ROW = (
    "<table><thead><tr><th>Label</th><th>Mean</th><th>Count</th></tr></thead>"
    '<tbody><tr><td>Men</td><td>0.3</td><td rowspan="2">120</td></tr>'
    "<tr><td>Women</td></tr></tbody></table>"
)


@pytest.mark.parametrize("read", _READERS)
def test_short_row_keeps_spanning_count_under_count(read):
    frame = read(_SHORT_ROW)

    assert frame is not None
    assert frame.iloc[1].to_dict() == {"Label": "Women", "Mean": "", "Count": "120"}


@pytest.mark.parametrize("read", _READERS)
def test_short_and_empty_rows_keep_gaps_between_separate_rowspans(read):
    frame = read(
        "<table><tr><th>A</th><th>B</th><th>C</th><th>D</th><th>E</th><th>F</th></tr>"
        '<tr><td>a</td><td>b</td><td rowspan="3">c</td><td>d</td>'
        '<td rowspan="2" colspan="2">ef</td></tr>'
        "<tr><td>g</td></tr><tr></tr></table>"
    )

    assert frame is not None
    assert frame.values.tolist() == [
        ["a", "b", "c", "d", "ef", "ef"],
        ["g", "", "c", "", "ef", "ef"],
        ["", "", "c", "", "", ""],
    ]


@pytest.mark.parametrize("read", _READERS)
def test_colspan_uses_free_columns_and_keeps_room_for_later_cells(read, monkeypatch):
    # A two-cell row allows four columns here. The oversized cell starts
    # before the open rowspan and spans the next free column after it.
    monkeypatch.setattr(html_table, "_FREE_COLUMNS", 0)
    frame = read(
        '<table><tr><th colspan="2">Group</th><th colspan="2">Results</th></tr>'
        '<tr><td>a</td><td rowspan="3">b</td></tr>'
        '<tr><td rowspan="2" colspan="999">x</td><td>y</td></tr>'
        "<tr><td>z</td></tr></table>"
    )

    assert frame is not None
    assert frame.values.tolist() == [
        ["a", "b", "", ""],
        ["x", "b", "x", "y"],
        ["x", "b", "x", "z"],
    ]


@pytest.mark.parametrize("read", _READERS)
def test_gaps_before_a_rowspan_count_toward_table_limits(read, monkeypatch):
    size = 9 * html_table._CELL_MARKUP_CHARS + len("LabelMeanCountMen0.3120Women120")
    budget = TableBudget()
    assert read(_SHORT_ROW, budget) is not None
    assert (budget.bytes, budget.slots) == (size, 9)

    for limit, value in [("MAX_TABLE_BYTES", size - 1), ("MAX_DOCUMENT_TABLE_SLOTS", 8)]:
        with monkeypatch.context() as patch:
            patch.setattr(html_table, limit, value)
            budget = TableBudget()
            assert read(_SHORT_ROW, budget) is None
            assert (budget.refused, budget.bytes, budget.slots) == (1, 0, 0)


def test_cals_rowspans_are_scoped_to_their_own_table_group():
    header = "<row><entry>A</entry><entry>B</entry><entry>C</entry></row>"
    frame = _jats(
        f"<table><tgroup>{header}"
        '<row><entry>a</entry><entry>b</entry><entry morerows="2">c</entry></row>'
        "<row><entry>d</entry></row></tgroup>"
        f"<tgroup>{header}<row><entry>e</entry></row></tgroup></table>"
    )

    assert frame is not None
    assert frame.values.tolist() == [["a", "b", "c"], ["d", "", "c"], ["e", "", ""]]


def test_cals_colname_and_namest_position_sparse_cells():
    frame = _jats(
        '<table><tgroup cols="4">'
        '<colspec colnum="1" colname="c1"/>'
        '<colspec colnum="2" colname="c2"/>'
        '<colspec colnum="3" colname="c3"/>'
        '<colspec colnum="4" colname="c4"/>'
        "<thead><row><entry>Group</entry><entry>Mean</entry>"
        "<entry>SD</entry><entry>p</entry></row></thead>"
        "<tbody>"
        '<row><entry morerows="1">Men</entry><entry colname="c4">0.01</entry></row>'
        '<row><entry namest="c2" nameend="c3">12.5</entry></row>'
        '<row><entry colname="c3">0.8</entry></row>'
        "</tbody></tgroup></table>"
    )

    assert frame is not None
    assert frame.values.tolist() == [
        ["Men", "", "", "0.01"],
        ["Men", "12.5", "12.5", ""],
        ["", "", "0.8", ""],
    ]
