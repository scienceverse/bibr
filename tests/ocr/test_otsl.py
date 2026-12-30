"""Regression coverage for Paddle OTSL table decoding."""

import time

import pytest

from bibr.ocr.otsl import check_otsl_completeness, decode_otsl
from bibr.processing_warnings import WarningCode


@pytest.mark.parametrize(
    "raw",
    [
        "<fcel>A<fcel>B<nl><fcel>C<fcel>D<nl>",
        "<fcel>A<lcel><nl><ucel><xcel><nl>",
        "  <fcel>A<ecel><nl>\n",
    ],
)
def test_check_otsl_completeness_accepts_closed_rectangular_grid(raw):
    result = check_otsl_completeness(raw)

    assert result.complete is True
    assert result.reasons == ()


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        ("", "empty"),
        ("plain text", "no_grid_cells"),
        ("<fcel>A<fcel>B", "missing_terminal_nl"),
        ("<fcel>A<fcel>B<nl>trailing", "missing_terminal_nl"),
        ("<fcel>A<fcel>B<nl><fcel>C<nl>", "ragged_rows"),
        ("<lcel><nl>", "malformed_structure"),
    ],
)
def test_check_otsl_completeness_rejects_incomplete_raw_output(raw, reason):
    result = check_otsl_completeness(raw)

    assert result.complete is False
    assert reason in result.reasons


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "<fcel>A<fcel>B<nl><fcel>C<fcel>D<nl>",
            "<table><thead><tr><th>A</th><th>B</th></tr></thead><tbody><tr><td>C</td><td>D</td></tr></tbody></table>",
        ),
        (
            "<ecel><fcel>A<ecel><nl>",
            "<table><tr><td></td><td>A</td><td></td></tr></table>",
        ),
        (
            "<fcel>A<fcel>B",
            "<table><tr><td>A</td><td>B</td></tr></table>",
        ),
        (
            "<fcel>A<nl><fcel>B<fcel>C<nl>",
            "<table><thead><tr><th>A</th><th></th></tr></thead><tbody><tr><td>B</td><td>C</td></tr></tbody></table>",
        ),
        (
            "<fcel>A<lcel><fcel>B<nl>",
            '<table><tr><td colspan="2">A</td><td>B</td></tr></table>',
        ),
        (
            "<fcel>A<fcel>B<nl><ucel><fcel>C<nl>",
            '<table><tr><td rowspan="2">A</td><td>B</td></tr><tr><td>C</td></tr></table>',
        ),
        (
            "<fcel>A<lcel><nl><ucel><xcel><nl>",
            '<table><tr><td rowspan="2" colspan="2">A</td></tr><tr></tr></table>',
        ),
        (
            '<fcel>line one\nline two & <tag> "quoted" \\alpha<nl>',
            "<table><tr><td>line one<br>line two &amp; &lt;tag&gt; &quot;quoted&quot; α</td></tr></table>",
        ),
        (
            r"<fcel>line one\n line two<nl>",
            "<table><tr><td>line one<br> line two</td></tr></table>",
        ),
        (
            "<fcel>line one\r\nline two\rline three<nl>",
            "<table><tr><td>line one<br>line two<br>line three</td></tr></table>",
        ),
    ],
)
def test_decode_otsl_renders_canonical_rectangular_html(raw, expected):
    result = decode_otsl(raw)

    assert result.html == expected
    assert result.warnings == ()


@pytest.mark.parametrize(
    "raw",
    [
        "<lcel><nl>",
        "<ucel><nl>",
        "<fcel>A<fcel>B<nl><ucel><xcel><nl>",
        "<fcel>A<lcel><nl><ucel><fcel>B<nl>",
    ],
)
def test_decode_otsl_malformed_spans_degrade_to_unmerged_text_preserving_html(raw):
    result = decode_otsl(raw)

    assert result.warnings
    assert result.warnings[0].code == WarningCode.OCR_TABLE_MALFORMED
    assert result.warnings[0].message.startswith("Malformed Paddle OTSL:")
    assert "<table>" in result.html
    assert "rowspan" not in result.html
    assert "colspan" not in result.html


def test_decode_otsl_malformed_input_keeps_all_anchor_text():
    result = decode_otsl("<fcel>A<fcel>B<nl><ucel><xcel><nl>")

    assert result.html == "<table><tr><td>A</td><td>B</td></tr><tr><td></td><td></td></tr></table>"


@pytest.mark.parametrize(
    ("command", "printed"),
    [(r"\nu", "ν"), (r"\nabla", "∇"), (r"\neq", "≠"), (r"\newcommand", r"\newcommand")],
)
def test_decode_otsl_takes_no_latex_command_for_a_line_break(command, printed):
    result = decode_otsl(f"<fcel>{command}<nl>")

    assert result.html == f"<table><tr><td>{printed}</td></tr></table>"


def test_decode_otsl_converts_literal_encoded_newline_before_non_command_text():
    result = decode_otsl(r"<fcel>line one\n line two\n2<nl>")

    assert result.html == "<table><tr><td>line one<br> line two<br>2</td></tr></table>"


_SPANNED = '<table><thead><tr><th colspan="2">A</th></tr></thead><tbody><tr><td>B</td><td>C</td></tr></tbody></table>'


def test_decode_otsl_reads_inline_latex_in_cells():
    raw = r"<fcel>Model$^{a}$<fcel>$\mathbf{\beta}$<nl><fcel>Age & sex<fcel>$7.96^{**}$, $p < .05$<nl>"

    assert decode_otsl(raw).html == (
        "<table><thead><tr><th>Model<sup>a</sup></th><th>β</th></tr></thead>"
        "<tbody><tr><td>Age &amp; sex</td><td>7.96<sup>**</sup>, p &lt; .05</td></tr></tbody></table>"
    )


def test_numbers_with_raised_stars_are_no_header():
    raw = (
        "<ecel><fcel>(1)<fcel>(2)<nl>"
        "<ecel><fcel>Sales<fcel>Profit<nl>"
        "<fcel>Size<fcel>$7.9620^{**}$<fcel>$0.6359^{*}$<nl>"
        "<ecel><fcel>(2.12)<fcel>(1.24)<nl>"
    )

    html = decode_otsl(raw).html

    assert "Profit" in html.split("</thead>")[0]
    assert "7.9620" in html.split("</thead>")[1]


@pytest.mark.parametrize(
    "raw",
    [
        "<fcel>A<lcel><nl><fcel>B<fcel>C<nl>",
        "<fcel>A<lcel><nl><fcel>B<fcel>C<nl>\n",
        "\n<fcel>A<lcel><nl><fcel>B<fcel>C<nl>",
        "  <fcel>A<lcel><nl><fcel>B<fcel>C<nl>  \n",
    ],
)
def test_decode_otsl_ignores_surrounding_whitespace(raw):
    """check_otsl_completeness normalises with .strip() and decode_otsl did
    not, so a single trailing newline — routine from OpenAI-compatible chat
    completions, i.e. the default PaddleOCR-VL path — became a phantom cell
    and the colspan was lost."""
    assert decode_otsl(raw).html == _SPANNED


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "<fcel>Group<lcel> <fcel>N<nl>",
            '<table><tr><td colspan="2">Group</td><td>N</td></tr></table>',
        ),
        (
            "<fcel>A<fcel>B<nl><ucel> <fcel>C<nl>",
            '<table><tr><td rowspan="2">A</td><td>B</td></tr><tr><td>C</td></tr></table>',
        ),
        (
            "<fcel>A<lcel><nl><ucel> <xcel><nl>",
            '<table><tr><td rowspan="2" colspan="2">A</td></tr><tr></tr></table>',
        ),
        (
            "<ecel> <fcel>A<ecel><nl>",
            "<table><tr><td></td><td>A</td><td></td></tr></table>",
        ),
    ],
)
def test_decode_otsl_whitespace_after_continuation_keeps_spans(raw, expected):
    """Whitespace-only content after a continuation/empty marker is layout,
    not a cell: it must not flatten the table and lose its spans."""
    result = decode_otsl(raw)

    assert result.html == expected
    assert result.warnings == ()


def test_decode_otsl_stray_text_after_nl_opens_next_row():
    """Text after a row terminator precedes the next row — attributing it to
    the closed row shifts columns in the fallback rendering."""
    result = decode_otsl("<fcel>a<fcel>b<nl>stray<fcel>c<fcel>d<nl>")

    assert result.html == (
        "<table><tr><td>a</td><td>b</td><td></td></tr>"
        "<tr><td>stray</td><td>c</td><td>d</td></tr></table>"
    )


def test_decode_otsl_non_whitespace_after_continuation_stays_malformed():
    """Guard: real text on a continuation marker is still a structure error."""

    result = decode_otsl("<fcel>A<lcel>x<fcel>B<nl>")

    assert result.warnings
    assert result.warnings[0].code == WarningCode.OCR_TABLE_MALFORMED
    assert "rowspan" not in result.html
    assert "colspan" not in result.html


def test_decode_otsl_anchor_space_is_content():
    """Guard: a single space inside an anchor cell is kept, not stripped."""

    result = decode_otsl("<fcel> <nl>")

    assert result.html == "<table><tr><td> </td></tr></table>"
    assert result.warnings == ()


def test_the_title_of_a_group_of_rows_is_no_header():
    result = decode_otsl(
        "<ecel><fcel>M<fcel>SD<nl><fcel>Women<lcel><lcel><nl><fcel>Age<fcel>31.2<fcel>4.1<nl>"
    )

    assert result.html == (
        "<table><thead><tr><th></th><th>M</th><th>SD</th></tr></thead>"
        '<tbody><tr><td colspan="3">Women</td></tr>'
        "<tr><td>Age</td><td>31.2</td><td>4.1</td></tr></tbody></table>"
    )


@pytest.mark.parametrize("rest", ["<lcel><lcel>", "<ecel><ecel> "])
def test_a_caption_read_as_the_first_row_is_no_header(rest):
    result = decode_otsl(
        f"<fcel>Table 2 Self-harm & sex{rest}<nl>"
        "<ecel><fcel>Cases<fcel>Controls<nl><fcel>Age<fcel>25.3<fcel>24.2<nl>"
    )

    assert result.html == (
        "<table><caption>Table 2 Self-harm &amp; sex</caption>"
        "<thead><tr><th></th><th>Cases</th><th>Controls</th></tr></thead>"
        "<tbody><tr><td>Age</td><td>25.3</td><td>24.2</td></tr></tbody></table>"
    )
    assert result.warnings == ()


@pytest.mark.parametrize(
    "first_row",
    [
        "<fcel>Study 2 Cases<lcel><lcel><nl>",
        "<fcel>Table 2<lcel><lcel><nl>",
        "<fcel>Table 2 Cases<fcel>M<fcel>SD<nl>",
        "<fcel>Table 2 Cases<lcel><fcel>SD<nl>",
    ],
)
def test_a_first_row_that_is_no_caption_stays_in_the_table(first_row):
    result = decode_otsl(first_row + "<ecel><fcel>M<fcel>SD<nl><fcel>Age<fcel>25.3<fcel>4.2<nl>")

    assert "<caption>" not in result.html
    assert result.html.count("<tr>") == 3


@pytest.mark.parametrize("marker", ["<lcel>", "<nl><ucel>"])
def test_a_model_stuck_in_continuation_marks_takes_no_long_time(marker):
    started = time.perf_counter()
    result = decode_otsl("<fcel>Total" + marker * 20_000 + "<nl>")

    assert time.perf_counter() - started < 5
    assert 'span="20001">Total<' in result.html


@pytest.mark.parametrize("raw", ["", "   ", "\n\t "])
def test_decode_otsl_blank_input_decodes_to_empty(raw):
    """A blank table result carries no grid: decoding it to
    ``<table></table>`` used to count as filled content and dilute the OCR
    success-rate gate."""
    result = decode_otsl(raw)

    assert result.html == ""
    assert result.warnings == ()


def test_normalize_blank_paddle_table_is_empty():
    from bibr.ocr.normalization import normalize_ocr_output
    from bibr.ocr.profiles import PADDLE_PROFILE

    normalized = normalize_ocr_output(PADDLE_PROFILE, "table", "   ")

    assert normalized.content == ""
    assert normalized.warnings == ()


def test_decode_otsl_preserves_raw_html_table_without_escaping():
    raw = (
        '<table><thead><tr><th colspan="2">Group</th></tr></thead>'
        "<tbody><tr><td>A &amp; B</td><td>1.2<sup>a</sup></td></tr></tbody></table>"
    )
    assert check_otsl_completeness(raw).complete is True
    result = decode_otsl(raw)
    assert result.warnings == ()
    assert result.html == raw
    assert "&lt;table&gt;" not in result.html


def test_decode_otsl_sanitizes_fenced_raw_html_table_and_handles_unclosed_html():
    fenced = '```html\n<table onclick="evil()"><tr><td>A<script>x()</script></td><td>1</td></tr></table>\n```'
    res = decode_otsl(fenced)
    assert res.warnings == ()
    assert res.html == "<table><tr><td>A</td><td>1</td></tr></table>"

    truncated = "<table><tr><td>A</td><td>1</td>"
    comp = check_otsl_completeness(truncated)
    assert not comp.complete
    assert "unclosed_html_table" in comp.reasons
    res_trunc = decode_otsl(truncated)
    assert res_trunc.warnings and res_trunc.warnings[0].code == WarningCode.OCR_TABLE_MALFORMED
    assert res_trunc.html == "<table><tr><td>A</td><td>1</td></tr></table>"


@pytest.mark.parametrize(
    ("cell", "expected"),
    [
        ("<5", "&lt;5"),
        ("<LLOQ", "&lt;LLOQ"),
        ("<n.d.>", "&lt;n.d.&gt;"),
        ("R&D", "R&amp;D"),
        ("a &lt; b &amp; c &#945;", "a &lt; b &amp; c &#945;"),
        ("<div><u>x</u></div>", "x"),
    ],
)
def test_less_than_and_ampersand_stay_in_the_cells_of_a_raw_html_table(cell, expected):
    result = decode_otsl(f"<table><tr><td>{cell}</td><td>1</td></tr></table>")

    assert result.html == f"<table><tr><td>{expected}</td><td>1</td></tr></table>"
    assert result.warnings == ()


def test_a_note_behind_a_raw_html_table_does_not_leave_it_unclosed():
    raw = "<table><tr><td>A</td><td>1</td></tr></table>\nNote: values are means."

    assert check_otsl_completeness(raw).complete
    assert decode_otsl(raw).warnings == ()


def test_decode_otsl_isolates_single_malformed_span_keeping_valid_spans_and_headers():
    # Row 0 has a valid colspan="2" spanner, row 1 is a valid header row,
    # row 2-3 has a valid rowspan="2" on "Cohort", and row 4 has ONE stray <lcel> in col 0!
    raw = (
        "<ecel><fcel>Treatment<lcel><nl>"
        "<fcel>Group<fcel>Mean<fcel>SD<nl>"
        "<fcel>Cohort<fcel>12.4<fcel>1.1<nl>"
        "<ucel><fcel>15.2<fcel>1.4<nl>"
        "<lcel><fcel>18.0<fcel>2.0<nl>"
    )
    assert not check_otsl_completeness(raw).complete
    result = decode_otsl(raw)
    assert result.warnings and result.warnings[0].code == WarningCode.OCR_TABLE_MALFORMED
    assert '<th colspan="2">Treatment</th>' in result.html
    assert "<thead>" in result.html
    assert '<td rowspan="2">Cohort</td>' in result.html
    assert "<td></td><td>18.0</td><td>2.0</td>" in result.html


def test_decode_otsl_isolates_non_rectangular_body_span_preserving_valid_header_span():
    raw = (
        "<ecel><fcel>Results<lcel><nl>"
        "<fcel>Item<fcel>Mean<fcel>SD<nl>"
        "<fcel>A<lcel><ecel><nl>"
        "<ucel><fcel>1.2<fcel>0.3<nl>"
    )
    result = decode_otsl(raw)
    assert result.warnings and result.warnings[0].code == WarningCode.OCR_TABLE_MALFORMED
    assert '<th colspan="2">Results</th>' in result.html
    assert "<thead>" in result.html
    assert "<td>A</td><td></td><td></td>" in result.html
    assert "<td></td><td>1.2</td><td>0.3</td>" in result.html
