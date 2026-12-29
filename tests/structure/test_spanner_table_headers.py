"""Multi-row spanner header promotion for OCR HTML tables without ``<thead>``/``<th>``."""

from __future__ import annotations

from bibr.structure.parse_media import MediaHandlersMixin


def test_promotes_two_level_td_spanner_header() -> None:
    html = (
        "<table>"
        '<tr><td rowspan="2">Dependent variable</td>'
        '<td colspan="3">LENA</td><td colspan="2">ACLEW</td></tr>'
        "<tr><td>beta</td><td>z</td><td>p</td><td>z</td><td>p</td></tr>"
        "<tr><td>Miss (%)</td><td>42.51</td><td>5.45</td><td>&lt;0.001</td>"
        "<td>2.86</td><td>0.004</td></tr>"
        "</table>"
    )
    df, _ = MediaHandlersMixin._parse_html_table_with_header_depth(html)
    assert df is not None
    assert list(df.columns) == [
        "Dependent variable",
        "LENA / beta",
        "LENA / z",
        "LENA / p",
        "ACLEW / z",
        "ACLEW / p",
    ]
    assert len(df) == 1
    assert df.iloc[0].tolist() == ["Miss (%)", "42.51", "5.45", "<0.001", "2.86", "0.004"]


def test_promotes_three_level_td_spanner_header() -> None:
    html = (
        "<table>"
        '<tr><td rowspan="3">Outcome</td>'
        '<td colspan="4">Treatment interaction</td>'
        '<td rowspan="2">Overall</td></tr>'
        '<tr><td colspan="2">Posttherapy</td><td colspan="2">Follow-up</td></tr>'
        "<tr><td>d</td><td>P value</td><td>d</td><td>P value</td><td>P value</td></tr>"
        "<tr><td>Primary</td><td>0.45</td><td>.012</td><td>0.31</td><td>.048</td><td>.009</td></tr>"
        "</table>"
    )
    df, _ = MediaHandlersMixin._parse_html_table_with_header_depth(html)
    assert df is not None
    assert list(df.columns) == [
        "Outcome",
        "Treatment interaction / Posttherapy / d",
        "Treatment interaction / Posttherapy / P value",
        "Treatment interaction / Follow-up / d",
        "Treatment interaction / Follow-up / P value",
        "Overall / P value",
    ]
    assert len(df) == 1


def test_does_not_promote_numeric_data_row_under_colspan() -> None:
    """Row 1 carrying numeric counts ('57 (20/37)') stays a data row."""
    html = (
        "<table>"
        '<tr><td>Characteristic</td><td colspan="2">ADHD</td><td colspan="2">Controls</td></tr>'
        "<tr><td>N (male/female)</td><td>57 (20/37)</td><td></td><td>60 (19/41)</td><td></td></tr>"
        "<tr><td>Age</td><td>12.1</td><td>2.3</td><td>12.4</td><td>2.1</td></tr>"
        "</table>"
    )
    df, _ = MediaHandlersMixin._parse_html_table_with_header_depth(html)
    assert df is not None
    assert list(df.columns) == ["Characteristic", "ADHD", "ADHD", "Controls", "Controls"]
    assert len(df) == 2
    assert df.iloc[0, 1] == "57 (20/37)"


def test_does_not_promote_data_rowspan_without_colspan() -> None:
    """A vertical data rowspan with no column spanner stays at single-row header promotion."""
    html = (
        "<table>"
        '<tr><td rowspan="2">Gender, n (%)</td><td>Women</td><td>1679 (54.65)</td></tr>'
        "<tr><td>Men</td><td>1393 (45.35)</td></tr>"
        "<tr><td>Age</td><td>Mean</td><td>42.1</td></tr>"
        "</table>"
    )
    df, _ = MediaHandlersMixin._parse_html_table_with_header_depth(html)
    assert df is not None
    assert list(df.columns) == ["Gender, n (%)", "Women", "1679 (54.65)"]
    assert len(df) == 2


def test_promotes_three_level_spanner_with_hyphenated_timepoint_and_ci_labels() -> None:
    """'3-month follow-up' and '95% CI' are header labels, not numeric data rows."""
    html = (
        "<table>"
        '<tr><td rowspan="3">Outcome</td>'
        '<td colspan="6">Treatment interaction by time point</td>'
        '<td rowspan="3">Overall</td></tr>'
        '<tr><td colspan="3">Posttherapy</td><td colspan="3">3-month follow-up</td></tr>'
        "<tr><td>Cohen d</td><td>95% CI</td><td>P value</td>"
        "<td>Cohen d</td><td>95% CI</td><td>P value</td></tr>"
        '<tr><td colspan="8">Primary Outcome</td></tr>'
        "<tr><td>Total score</td><td>0.45</td><td>0.10 to 0.80</td><td>.012</td>"
        "<td>0.31</td><td>0.01 to 0.61</td><td>.048</td><td>.009</td></tr>"
        "</table>"
    )
    df, _ = MediaHandlersMixin._parse_html_table_with_header_depth(html)
    assert df is not None
    assert list(df.columns) == [
        "Outcome",
        "Treatment interaction by time point / Posttherapy / Cohen d",
        "Treatment interaction by time point / Posttherapy / 95% CI",
        "Treatment interaction by time point / Posttherapy / P value",
        "Treatment interaction by time point / 3-month follow-up / Cohen d",
        "Treatment interaction by time point / 3-month follow-up / 95% CI",
        "Treatment interaction by time point / 3-month follow-up / P value",
        "Overall",
    ]
    assert len(df) == 2
    assert df.iloc[0, 0] == "Primary Outcome"


def test_promotes_nested_colspan_without_rowspan_and_stops_at_section_banner() -> None:
    """Nested colspans in row 1 advance depth to row 2, but a full-width banner stops promotion."""
    html = (
        "<table>"
        '<tr><td>Measure</td><td colspan="2">Time 1</td><td colspan="2">Time 2</td></tr>'
        '<tr><td></td><td colspan="2">4 years old</td><td colspan="2">5.5 years old</td></tr>'
        '<tr><td colspan="5">Theory of mind Measure</td></tr>'
        "<tr><td>Task A</td><td>1.2</td><td>0.4</td><td>1.8</td><td>0.5</td></tr>"
        "</table>"
    )
    df, _ = MediaHandlersMixin._parse_html_table_with_header_depth(html)
    assert df is not None
    assert list(df.columns) == [
        "Measure",
        "Time 1 / 4 years old",
        "Time 1 / 4 years old",
        "Time 2 / 5.5 years old",
        "Time 2 / 5.5 years old",
    ]
    assert len(df) == 2
    assert df.iloc[0, 0] == "Theory of mind Measure"


def test_nested_ci_colspan_in_row_one_stops_before_numeric_row_two() -> None:
    """Row 1 carrying a '95% CI' colspan stops at depth 2 when row 2 is numeric data."""
    html = (
        "<table>"
        '<tr><td></td><td></td><td></td><td colspan="2"></td><td colspan="2">Moral</td></tr>'
        '<tr><td></td><td>t</td><td>p</td><td colspan="2">95% CI</td><td>Mean</td><td>SD</td></tr>'
        "<tr><td>CRT</td><td>-0.63</td><td>0.528</td><td>-0.32</td><td>0.17</td>"
        "<td>2.18</td><td>0.91</td></tr>"
        "</table>"
    )
    df, _ = MediaHandlersMixin._parse_html_table_with_header_depth(html)
    assert df is not None
    assert list(df.columns) == [
        "",
        "t",
        "p",
        "95% CI",
        "95% CI",
        "Moral / Mean",
        "Moral / SD",
    ]
    assert len(df) == 1
    assert df.iloc[0, 1] == "-0.63"
