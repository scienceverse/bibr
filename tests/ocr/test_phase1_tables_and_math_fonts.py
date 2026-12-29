"""Unit tests for Phase 1 zero-ML table improvements (B1-B10), shared headers, and Schema 12.7."""

from __future__ import annotations

import time

import pandas as pd
import pypdfium2
import pytest

from bibr.export.json_export import export_paper_to_json
from bibr.export.models import PaperExport, PaperExportReader
from bibr.ocr.math_font_repair import (
    font_repair_map,
    normalize_pdf_font_name,
    repair_legacy_math_code,
)
from bibr.ocr.otsl import decode_otsl
from bibr.ocr.table_headers import (
    _is_numeric_cell,
    count_html_header_rows,
    detect_header_rows,
    flatten_dataframe_columns,
    flatten_header_levels,
)
from bibr.ocr.text_layer import _fill_region, _PageText
from bibr.ocr.text_layer_tables import (
    RulingLine,
    build_table_structure,
    extract_page_ruling_lines,
)
from bibr.paper_contents import PaperTable
from bibr.structure.pdf_parser import PDFParser
from evaluation.table_metrics import check_html_contents_consistency


def _glyphs(word: str, x: float, y: float, *, cw: float = 6.0, ch: float = 10.0):
    return [(c, x + cw * k, y, x + cw * (k + 1) - 1.5, y + ch) for k, c in enumerate(word)]


def _placed(
    lines: list[list[tuple[str, float]]], tops: list[float], *, cw: float = 6.0, ch: float = 10.0
):
    out = []
    for cells, top in zip(lines, tops, strict=True):
        for text, x in cells:
            out.extend(_glyphs(text, x, top, cw=cw, ch=ch))
            out.append((" ", 0.0, 0.0, 0.0, 0.0))
    return out


class TestSharedTableHeadersAndFlattening:
    def test_detect_header_rows_never_promotes_single_row_table(self):
        assert detect_header_rows([["Only", "One", "Row"]]) == 0
        assert detect_header_rows([]) == 0

    def test_detect_header_rows_handles_booktabs_two_and_three_row_headers(self):
        grid_2 = [
            ["", "Treatment A", "Treatment A", "Treatment B", "Treatment B"],
            ["Metric", "Mean", "SD", "Mean", "SD"],
            ["Accuracy", "0.92", "0.04", "0.85", "0.06"],
        ]
        treatments = [(0, 0, 1, 2, 1.0), (0, 0, 3, 4, 1.0)]
        assert detect_header_rows(grid_2, h_rule_after_row=[False, True, False]) == 2
        assert detect_header_rows(grid_2, treatments) == 2

        grid_3 = [
            ["", "Phase 1", "Phase 1"],
            ["", "Arm A", "Arm B"],
            ["Var", "Mean", "Mean"],
            ["Age", "42.1", "41.8"],
        ]
        assert detect_header_rows(grid_3, h_rule_after_row=[False, False, True, False]) == 3

    def test_whole_numbers_under_a_spanner_are_column_labels(self):
        """10.1016_j.mmr.2026.100085, 10.3389_fendo.2026.1955445, 10.34865_mb744074d9_2or."""
        years = [
            ["Indicator", "Number (million)", "Number (million)", "ASR", "ASR", "ASR"],
            ["", "1990", "2023", "1990", "2023", "EAPC, 1990–2023"],
            ["Incidence", "6.20", "9.38", "495.05", "605.58", "0.75 (0.59–0.91)"],
            ["Prevalence", "125.68", "288.65", "11,806.18", "15,052.83", "0.89 (0.72–1.06)"],
        ]
        classes = [
            [
                "",
                "Number of classes",
                "Number of classes",
                "Number of classes",
                "Number of classes",
            ],
            ["Fit statistic", "1", "2", "3", "4"],
            ["AIC", "699571.59", "612251.24", "593408.57", "587015.91"],
        ]
        doses = [
            ["", "Konzentration", "Konzentration", "Konzentration", "Konzentration"],
            ["", "0", "1", "3", "10"],
            ["Lunge", "0,2", "1,4", "3,9", "12,1"],
        ]
        mixed = [
            ["", "Study 1", "Study 1", "Study 2", "Study 2", "", "", ""],
            ["", "M", "SD", "M", "SD", "1", "2", "3"],
            ["1 AI attitude", "5.58", "1.57", "7.41", "1.82", "", "−.07", "−.07"],
        ]
        assert detect_header_rows(years, [(0, 0, 1, 2, 1.0), (0, 0, 3, 5, 1.0)]) == 2
        assert detect_header_rows(classes, [(0, 0, 1, 4, 1.0)]) == 2
        assert detect_header_rows(doses, [(0, 0, 1, 4, 1.0)]) == 2
        assert detect_header_rows(mixed, [(0, 0, 1, 2, 1.0), (0, 0, 3, 4, 1.0)]) == 2

    def test_a_first_data_row_of_whole_numbers_stays_in_the_body(self):
        """10.1007_s11150-026-09856-y, 10.1021_acs.inorgchem.6c04386: every column has its label."""
        labelled = [
            ["Year (20xx)", "00", "01", "02", "03"],
            ["Production", "257", "298", "312", "354"],
            ["GDP, mining", "160", "183", "213", "220"],
        ]
        assert detect_header_rows(labelled) == 1
        entries = [
            ["entry", "CuI complex", "NMI load (mol %)", "reaction time", "conversion (%)"],
            ["1", "[Cubipy]", "10", "25", "100"],
            ["2", "[CuL2]", "10", "60", "51"],
        ]
        assert detect_header_rows(entries) == 1
        # Counts under a spanner over two unlabelled columns: neither years nor in sequence.
        counts = [
            ["", "Group A", "Group A", "Group B", "Group B"],
            ["N", "120", "135", "110", "140"],
            ["Age", "45.2", "12.1", "44.9", "11.8"],
        ]
        assert detect_header_rows(counts, [(0, 0, 1, 2, 1.0), (0, 0, 3, 4, 1.0)]) == 1
        # Measurements under a spanner.
        measured = [
            ["", "NSCLC", "NSCLC", "SCLC", "SCLC"],
            ["Age", "72,0", "±10,0", "67,5", "±8,8"],
            ["Size", "31,2", "±4,0", "29,5", "±3,8"],
        ]
        assert detect_header_rows(measured, [(0, 0, 1, 2, 1.0), (0, 0, 3, 4, 1.0)]) == 1

    def test_detect_header_rows_stops_at_confidence_interval_data_row(self):
        # Scientific tables with mean [CI_low, CI_high] or mean (SD) data cells
        # under repeated "[95%CI]" sub-headers must stop at header_rows=3, not eat row 3.
        grid = [
            ["", "POST4 vs 24POST", "POST4 vs 24POST", "24POST vs 48POST", "24POST vs 48POST"],
            ["", "Mean diff", "Effect size", "Mean diff", "Effect size"],
            ["Variables", "[95%CI]", "[95%CI]", "[95%CI]", "[95%CI]"],
            [
                "MF",
                "−20.4 [‐40.5, −0.2]",
                "−1.04 [−2.02, −0.01]a",
                "−8.1 [−22.3, 6.1]",
                "−0.35 [−0.91, 0.22]",
            ],
            [
                "PF",
                "−13.8 [−27.6, 0]",
                "−0.69 [−1.34, 0]a",
                "−14.4 [−36.7, 8]",
                "−0.68 [−1.64, 0.31]a",
            ],
        ]
        assert detect_header_rows(grid, [(0, 0, 1, 2, 1.0), (0, 0, 3, 4, 1.0)]) == 3

        for pos in (
            "−20.4 [‐40.5, −0.2]",
            "−1.04 [−2.02, −0.01]a",
            "0.94 (0.80; 0.99)",
            "170482 (62.9%)",
            "11,508,280",
            "30.7 ± 4.4",
            "26–30",
            "P<0.001*",
        ):
            assert _is_numeric_cell(pos), f"expected numeric: {pos!r}"
        for neg in ("[95%CI]", "(N=528)", "(n=198)", "n (%)", "18–65 , people", "POST4 vs 24POST"):
            assert not _is_numeric_cell(neg), f"expected non-numeric: {neg!r}"

    @pytest.mark.parametrize(
        "line",
        ["31 (" + "7, " * 24, "31 [" + "111," * 18, "1" + " ± 2" * 24 + " x"],
        ids=["open bracket", "without spaces", "chain"],
    )
    def test_number_check_does_not_backtrack_exponentially(self, line):
        started = time.perf_counter()
        assert not _is_numeric_cell(line)
        assert time.perf_counter() - started < 1.0

    @pytest.mark.parametrize(
        "cell", ["31 (7, 8, 9,10)", "5 [2;-1,0.53]", "5 (2,1,234,5.5)", "5 (2;12,3456)"]
    )
    def test_number_check_reads_every_comma_in_brackets(self, cell):
        assert _is_numeric_cell(cell)

    def test_detect_header_rows_does_not_cross_rowspan_in_otsl(self):
        # 2-row table where col 0 has rowspan=2 across the whole table -> 0 header rows.
        res = decode_otsl("<fcel>Group<fcel>Val<nl><ucel><fcel>1.0<nl>")
        assert "<thead>" not in res.html

        # 3-row table with rowspan=2 header stub + colspan=2 spanner over sub-headers.
        res2 = decode_otsl(
            "<fcel>Group<fcel>Arm A<lcel><nl>"
            "<ucel><fcel>Mean<fcel>SD<nl>"
            "<fcel>Ctrl<fcel>1.2<fcel>0.3<nl>"
        )
        assert res2.html.startswith(
            '<table><thead><tr><th rowspan="2">Group</th><th colspan="2">Arm A</th></tr>'
            "<tr><th>Mean</th><th>SD</th></tr></thead><tbody>"
        )

    def test_detect_header_rows_terminates_when_rowspan_crosses_into_body_or_cap(self):
        # Regression: a multi-row rowspan crossing concise non-numeric rows into
        # either a numeric body row or max_header_rows used to oscillate
        # indefinitely (hdr += 1 then hdr -= 1) inside detect_header_rows.
        grid_into_numeric = [
            ["Category", "Subgroup", "Value"],
            ["Category", "Sub A", "Label"],
            ["Category", "Sub B", "12.3"],
            ["Other", "Sub C", "45.6"],
        ]
        assert detect_header_rows(grid_into_numeric, [(0, 2, 0, 0, 1.0)]) == 0

        # Rowspan crossing past cap (default max_header_rows=4) across concise rows.
        grid_past_cap = [
            ["Stub", "Col A", "Col B"],
            ["Stub", "Sub 1", "Sub 2"],
            ["Stub", "Sub 3", "Sub 4"],
            ["Stub", "Sub 5", "Sub 6"],
            ["Stub", "Sub 7", "Sub 8"],
            ["Body", "1.0", "2.0"],
        ]
        assert detect_header_rows(grid_past_cap, [(0, 4, 0, 0, 1.0)]) == 0

        # Rowspan starting on row 1 (leaving row 0 unspanned) and crossing into
        # numeric row 3 must shrink back to row 1 (header_rows=1), not hang.
        grid_after_row0 = [
            ["Header", "Col A", "Col B"],
            ["Block", "Sub A", "Label"],
            ["Block", "Sub B", "Note"],
            ["Block", "Sub C", "9.8"],
            ["Next", "Sub D", "7.6"],
        ]
        assert detect_header_rows(grid_after_row0, [(1, 3, 0, 0, 1.0)]) == 1

        # OTSL end-to-end with a 3-row <ucel> spanning from row 0 into numeric body.
        otsl_hang_repro = (
            "<fcel>Group<fcel>Metric<fcel>Note<nl>"
            "<ucel><fcel>Subgroup<fcel>Text<nl>"
            "<ucel><fcel>Score<fcel>42.5<nl>"
            "<fcel>Control<fcel>Score<fcel>38.1<nl>"
        )
        res = decode_otsl(otsl_hang_repro)
        assert "<thead>" not in res.html
        assert 'rowspan="3"' in res.html

        # Exhaustive combinatorial termination & invariant check across all
        # 5-row rowspan/numeric patterns, below a title over two columns.
        import itertools

        text_row = ["Stub", "Label A", "Label B"]
        num_row = ["Item", "1.23", "4.56"]
        for num_mask in itertools.product((False, True), repeat=5):
            grid = [num_row if is_num else text_row for is_num in num_mask]
            for cross_mask in itertools.product((False, True), repeat=4):
                spans = [(0, 0, 1, 2, 1.0)]
                top = 0
                for row, crosses in enumerate([*cross_mask, False]):
                    if not crosses:
                        spans.append((top, row, 0, 0, 1.0))
                        top = row + 1
                hdr = detect_header_rows(grid, spans, max_header_rows=3)
                assert 0 <= hdr <= 3
                if hdr > 0:
                    assert not cross_mask[hdr - 1]

    def test_flatten_header_levels_and_multiindex_paper_table_contents(self):
        hdrs = [
            ["Group", "Treatment A", "Treatment A", "Unnamed: 3_level_0"],
            ["Group", "Mean", "SD", "p-value"],
        ]
        assert flatten_header_levels(hdrs) == [
            "Group",
            "Treatment A / Mean",
            "Treatment A / SD",
            "p-value",
        ]

        mi = pd.MultiIndex.from_tuples(
            [
                ("Group", "Group"),
                ("Treatment A", "Mean"),
                ("Treatment A", "SD"),
                ("Unnamed: 3_level_0", "p-value"),
            ]
        )
        df = pd.DataFrame([["Control", "12.4", "1.2", "0.03"]], columns=mi)
        tbl = PaperTable(
            table_id=1,
            df=df,
            tbl_html="<table><thead><tr><th rowspan='2'>Group</th><th colspan='2'>Treatment A</th><th></th></tr><tr><th>Mean</th><th>SD</th><th>p-value</th></tr></thead><tbody><tr><td>Control</td><td>12.4</td><td>1.2</td><td>0.03</td></tr></tbody></table>",
            section_id=1,
            header_rows=2,
        )
        assert tbl.contents == [
            ["Group", "Treatment A / Mean", "Treatment A / SD", "p-value"],
            ["Control", "12.4", "1.2", "0.03"],
        ]
        assert flatten_dataframe_columns(mi) == tbl.contents[0]
        chk = check_html_contents_consistency(
            {"html": tbl.tbl_html, "contents": tbl.contents, "header_rows": tbl.header_rows}
        )
        assert chk is not None
        assert chk["consistent"] == 1.0
        assert chk["has_multiindex_tuple_header"] == 0.0
        assert count_html_header_rows(tbl.tbl_html, df) == 2

    @pytest.mark.parametrize(
        ("html", "rows"),
        [
            ("<table><THEAD class='a'><tr><th>p</th></tr><TR></TR></THEAD><tr></tr></table>", 2),
            ("<table><thead><tr></tr></thead><thead><tr></tr><tr></tr></thead></table>", 1),
            ("<table><thead></thead><tr></tr></table>", None),
            ("<table><thead><tr></tr></table>", None),
            ("<table><thead", None),
            ("<table><theader><tr></tr></theader></table>", None),
            ("</thead><table><tr></tr></table>", None),
        ],
    )
    def test_header_rows_are_the_rows_of_the_first_closed_thead(self, html, rows):
        assert count_html_header_rows(html) == rows

    @pytest.mark.parametrize("tag", ["<thead>", "<thead", "<thead><tr>"])
    def test_unclosed_thead_tags_are_read_once(self, tag):
        # Looking for the closing tag again from each of them would take hours.
        assert count_html_header_rows("<table>" + tag * 200_000 + "</table>") is None


class TestTableBuilderBugfixes:
    def test_b1_rotated_a4_narrow_gutters_split_identically_to_upright(self):
        # On A4 (aspect = sqrt(2)), a narrow gutter just above 0.8 * width must stay
        # split when the table is rotated 90° CCW; the old 2x bug merged these columns.
        aspect = 2**0.5
        # Upright glyph height = 10 -> width = 10 -> min gap = 8.0 layout units.
        # Put col 0 ending at 130 and col 1 starting at 141 (gap = 11 units > 8, < 16).
        lines = [
            [("Var1", 100), ("Val1", 141), ("Val2", 182)],
            [("RowA", 100), ("1.23", 141), ("4.56", 182)],
            [("RowB", 100), ("7.89", 141), ("0.12", 182)],
        ]
        upright = _placed(lines, [100, 122, 144], cw=6.5, ch=10.0)
        # Physically scaled 90° CCW rotation on A4 page.
        turned = [
            (ch, y0 * aspect, 1000.0 - x1 / aspect, y1 * aspect, 1000.0 - x0 / aspect)
            for ch, x0, y0, x1, y1 in upright
        ]
        res_up = build_table_structure(upright, aspect=aspect)
        res_rot = build_table_structure(turned, aspect=aspect)
        assert res_up is not None and res_rot is not None
        assert len(res_up.grid[0]) == 3
        assert res_rot.grid == res_up.grid

    def test_b2_cmidrule_does_not_merge_body_numeric_or_populated_rows(self):
        # A partial \cline{2-3} below a numeric body row (e.g. before a totals row)
        # must NOT merge cols 1 and 2 of that body row.
        lines = [
            [("Item", 80), ("Q1", 190), ("Q2", 290)],
            [("Alpha", 80), ("12.4", 190), ("18.1", 290)],
            [("Beta", 80), ("10.0", 190), ("15.5", 290)],
            [("Total", 80), ("22.4", 190), ("33.6", 290)],
        ]
        chars = _placed(lines, [100, 124, 148, 174])
        rules = [
            RulingLine("h", 75, 95, 340, 95),
            RulingLine("h", 75, 118, 340, 118),
            RulingLine("h", 185, 165, 330, 165),  # \cline{2-3} before Total
            RulingLine("h", 75, 190, 340, 190),
        ]
        res = build_table_structure(chars, rules=rules)
        assert res is not None
        assert "colspan=" not in res.html
        assert res.grid[2] == ["Beta", "10.0", "15.5"]
        assert res.header_rows == 1

    def test_b3_wide_note_does_not_demote_full_rules_to_cmidrules(self):
        # A wide note below the bottomrule inflates text ink width to 680 while the
        # table's full rules are 320 wide. True full rules must still count as full.
        lines = [
            [("Group", 80), ("Mean", 200), ("SD", 300)],
            [("Ctrl", 80), ("1.2", 200), ("0.4", 300)],
            [("Treat", 80), ("2.4", 200), ("0.5", 300)],
            [
                (
                    "Note: Values represent means and standard deviations across all enrolled study participants.",
                    80,
                )
            ],
        ]
        chars = _placed(lines, [100, 124, 148, 176])
        rules = [
            RulingLine("h", 75, 95, 360, 95),
            RulingLine("h", 75, 118, 360, 118),
            RulingLine("h", 75, 166, 360, 166),
        ]
        res = build_table_structure(chars, rules=rules)
        assert res is not None
        assert "colspan=" not in res.html
        assert res.grid[0] == ["Group", "Mean", "SD"]
        assert res.header_rows == 1

    def test_wide_stub_rows_do_not_spawn_phantom_column(self):
        # 14 short stub rows + 2 slightly longer stub labels ("180° CODL (s)") extending
        # into a wide gap before column 1 must stay 3 columns, never creating a phantom empty col.
        lines: list[list[tuple[str, float]]] = [[("Test", 80), ("ICC", 280), ("CV", 380)]]
        for i in range(1, 13):
            lines.append([(f"T{i} (cm)", 80), (f"0.9{i % 9}", 280), (f"1.{i}", 380)])
        lines.append([("180° CODL (s)", 80), ("0.93", 280), ("2.19", 380)])
        lines.append([("180° CODR (s)", 80), ("0.93", 280), ("2.11", 380)])
        tops = [100 + 18 * i for i in range(len(lines))]
        res = build_table_structure(_placed(lines, tops))
        assert res is not None
        assert len(res.grid[0]) == 3
        assert res.grid[13] == ["180° CODL (s)", "0.93", "2.19"]

    def test_b5_row_ruled_table_merges_wrapped_lines_between_full_rules(self):
        # Bordered table with full horizontal rules around each row; row 1 wraps onto
        # two lines spaced 12 units apart (wider than _CELL_LEADING=10, but enclosed
        # between the same pair of full horizontal rules).
        lines = [
            [("Topic", 80), ("Details", 240)],
            [("Access", 80), ("First line of note", 240)],
            [("second line inside cell", 240)],
            [("Cost", 80), ("Single line", 240)],
            [("Safety", 80), ("Another row", 240)],
        ]
        chars = _placed(lines, [100, 128, 150, 182, 210])
        rules = [
            RulingLine("h", 75, 95, 420, 95),
            RulingLine("h", 75, 118, 420, 118),
            RulingLine("h", 75, 170, 420, 170),
            RulingLine("h", 75, 198, 420, 198),
            RulingLine("h", 75, 226, 420, 226),
        ]
        res = build_table_structure(chars, rules=rules)
        assert res is not None
        assert len(res.grid) == 4
        assert res.grid[1] == ["Access", "First line of note second line inside cell"]

    def test_b6_vertical_column_headers_in_upright_table_collapse_cleanly(self):
        # Two upward-running 90°-rotated headers ("Age", "Sex") above an upright body.
        chars = []
        # Vertical "Age" at x=200 running upward (y=120 -> 108 -> 96)
        for k, ch in enumerate("Age"):
            y = 120.0 - k * 10.0
            chars.append((ch, 200.0, y, 208.0, y + 8.0))
        chars.append((" ", 0.0, 0.0, 0.0, 0.0))
        # Vertical "Sex" at x=280 running upward
        for k, ch in enumerate("Sex"):
            y = 120.0 - k * 10.0
            chars.append((ch, 280.0, y, 288.0, y + 8.0))
        chars.append((" ", 0.0, 0.0, 0.0, 0.0))
        # Upright body rows below y=145
        chars.extend(
            _placed(
                [
                    [("P1", 100), ("34", 200), ("F", 280)],
                    [("P2", 100), ("41", 200), ("M", 280)],
                ],
                [145, 168],
            )
        )
        res = build_table_structure(chars)
        assert res is not None
        assert res.grid[0] == ["", "Age", "Sex"]
        assert res.grid[1] == ["P1", "34", "F"]
        assert res.grid[2] == ["P2", "41", "M"]

    def test_b8_extracts_ruling_lines_inside_translated_form_xobject(self):
        pdf_bytes = (
            b"%PDF-1.4\n"
            b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
            b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800]"
            b" /Resources << /XObject << /F1 5 0 R >> >> /Contents 4 0 R >> endobj\n"
            b"4 0 obj << /Length 26 >> stream\n"
            b"q 1 0 0 1 100 200 cm /F1 Do Q\n"
            b"endstream endobj\n"
            b"5 0 obj << /Type /XObject /Subtype /Form /BBox [0 0 300 300] /Length 21 >> stream\n"
            b"0 50 200 1 re f\n"
            b"endstream endobj\n"
            b"xref\n"
            b"0 6\n"
            b"0000000000 65535 f \n"
            b"0000000009 00000 n \n"
            b"0000000058 00000 n \n"
            b"0000000115 00000 n \n"
            b"0000000241 00000 n \n"
            b"0000000317 00000 n \n"
            b"trailer << /Size 6 /Root 1 0 R >>\n"
            b"startxref\n"
            b"415\n"
            b"%%EOF"
        )
        doc = pypdfium2.PdfDocument(pdf_bytes)
        try:
            page = doc[0]
            rules = extract_page_ruling_lines(page, (0.0, 0.0, 600.0, 800.0), 0)
        finally:
            doc.close()
        assert len(rules) == 1
        r = rules[0]
        assert r.orientation == "h"
        # Translated local (0..200, 50..51) + (100, 200) -> page x=100..300 (166.7..500), y=250.5 -> norm y=686.9
        assert 165.0 <= r.x0 <= 168.0
        assert 498.0 <= r.x1 <= 502.0
        assert 685.0 <= r.y0 <= 689.0


class TestB9AndB10AndSchema127:
    def test_b9_table_bbox_pad_recovers_edge_glyph_without_stealing_caption(self):
        # 't' of 'Percent' sits 2 units outside right edge of bbox (x1=360), while
        # a sibling table_title caption sits 2 units above top edge (y=88..98).
        chars = [
            *[
                (ch, (x0, y0, x1, y1))
                for ch, x0, y0, x1, y1 in _placed(
                    [
                        [("Table 1.", 100)],
                        [("Group", 100), ("Percent", 322)],
                        [("Ctrl", 100), ("41.3", 322)],
                    ],
                    [88, 104, 126],
                )
            ],
        ]
        page = _PageText(
            index=0,
            crop_box=(0.0, 0.0, 600.0, 800.0),
            rotation=0,
            char_count=len(chars),
            invisible=False,
            records=[],
            chars=chars,
            lines=[],
        )
        caption_region = {"label": "table_title", "bbox_2d": [95.0, 85.0, 400.0, 99.0]}
        table_region = {"label": "table", "bbox_2d": [98.0, 100.0, 360.0, 140.0]}
        outcome = _fill_region(
            page,
            table_region,
            min_printable_ratio=0.85,
            page_regions=[caption_region, table_region],
        )
        assert outcome == "filled"
        assert table_region["_text_layer_table_rows"] == [["Group", "Percent"], ["Ctrl", "41.3"]]
        assert table_region["_text_layer_table_header_rows"] == 1
        assert "Table 1." not in table_region["content"]

    def test_b9_baseline_matched_top_edge_recovers_ascenders_without_unlabeled_caption_bleed(self):
        # Table box top y0=102 cuts slightly below the center of tall uppercase 'V' (y=96..105,
        # cy=100.5) while lowercase 'a','l' share baseline y1=105 (y=100..105, cy=102.5 inside).
        # Meanwhile an un-labeled caption line sits 2.5 units above y0 (y=90..99.5, baseline 99.5):
        # 'V' MUST be recovered, and the un-labeled caption MUST NOT bleed in.
        chars = [
            # Un-labeled caption line just above y0=102 (no sibling region!)
            ("C", (100.0, 90.0, 106.0, 99.5)),
            ("a", (107.0, 92.0, 112.0, 99.5)),
            ("p", (113.0, 92.0, 118.0, 101.5)),  # descender stays above y0=102
            (" ", (0.0, 0.0, 0.0, 0.0)),
            # Row 0: "Val" at x=100, "Num" at x=220 (baseline y1=105.0)
            ("V", (100.0, 96.0, 106.0, 105.0)),  # cy=100.5 < 102, shares y1=105.0!
            ("a", (107.0, 100.0, 112.0, 105.0)),  # cy=102.5 >= 102
            ("l", (113.0, 96.0, 116.0, 105.0)),  # cy=100.5 < 102, shares y1=105.0!
            (" ", (0.0, 0.0, 0.0, 0.0)),
            ("N", (220.0, 96.0, 226.0, 105.0)),
            ("u", (227.0, 100.0, 232.0, 105.0)),
            ("m", (233.0, 100.0, 240.0, 105.0)),
            (" ", (0.0, 0.0, 0.0, 0.0)),
            # Row 1: "A" at x=100, "10" at x=220
            ("A", (100.0, 118.0, 106.0, 126.0)),
            (" ", (0.0, 0.0, 0.0, 0.0)),
            ("1", (220.0, 118.0, 226.0, 126.0)),
            ("0", (227.0, 118.0, 233.0, 126.0)),
        ]
        page = _PageText(
            index=0,
            crop_box=(0.0, 0.0, 600.0, 800.0),
            rotation=0,
            char_count=len(chars),
            invisible=False,
            records=[],
            chars=chars,
            lines=[],
        )
        table_region = {"label": "table", "bbox_2d": [98.0, 102.0, 260.0, 130.0]}
        outcome = _fill_region(
            page, table_region, min_printable_ratio=0.85, page_regions=[table_region]
        )
        assert outcome == "filled"
        assert table_region["_text_layer_table_rows"] == [["Val", "Num"], ["A", "10"]]
        assert "Cap" not in table_region["content"]

    def test_b10_math_font_repair_maps_legacy_fonts_and_preserves_standard_fonts(self):
        assert normalize_pdf_font_name("ABCDEF+AdvP4C4E74") == "advp4c4e74"
        assert normalize_pdf_font_name("ABCDEF+GHIJKL+ AdvP4C4E74") == "advp4c4e74"
        assert font_repair_map("Times-Roman") is None
        assert chr(repair_legacy_math_code("ABCDEF+AdvP4C4E74", ord("¼"))) == "="
        assert chr(repair_legacy_math_code("ABCDEF+AdvP4C4E74", ord("ð"))) == "("
        assert chr(repair_legacy_math_code("ABCDEF+AdvP4C4E74", ord("Þ"))) == ")"
        assert chr(repair_legacy_math_code("ABCDEF+AdvP4C4E74", ord("þ"))) == "+"
        assert chr(repair_legacy_math_code("XYZABC+AdvPS586B", ord("5"))) == "="
        assert chr(repair_legacy_math_code("MathematicalPi-Four", ord("5"))) == "="
        assert chr(repair_legacy_math_code("MathematicalPi-One", ord("2"))) == "−"
        assert chr(repair_legacy_math_code("MathematicalPi-One", ord(","))) == "<"
        assert chr(repair_legacy_math_code("AdvP4C4E46", ord("Z"))) == "∫"
        assert chr(repair_legacy_math_code("TeX_CM_Maths_Symbols", ord("¼"))) == "="
        assert chr(repair_legacy_math_code("TeX_CM_Maths_Symbols", ord("þ"))) == "+"
        assert chr(repair_legacy_math_code("Times-Roman", ord("5"))) == "5"

    def test_b10_pua_glyph_downgrades_formula_and_stashes_plain_text(self):
        # Formula containing a PUA operator U+E103 must be downgraded (rejected) so a
        # specialist reads it, while stashing the plain reading in _text_layer_formula_plain.
        records = [
            ("x", 100.0, 500.0, False),
            ("\ue103", 108.0, 500.0, False),
            ("1", 116.0, 500.0, False),
        ]
        page = _PageText(
            index=0,
            crop_box=(0.0, 0.0, 600.0, 800.0),
            rotation=0,
            char_count=3,
            invisible=False,
            records=records,
            chars=[],
            lines=[],
        )
        region = {"label": "display_formula", "bbox_2d": [100.0, 350.0, 300.0, 400.0]}
        outcome = _fill_region(page, region, min_printable_ratio=0.85)
        assert outcome == "rejected"
        assert region["_native_gate"] == "pua_math_glyph"
        assert region["_text_layer_formula_plain"] == "x1"

    def test_parse_media_preparsed_multi_row_headers_and_schema127_export(self, tmp_path):
        from bibr.paper import Paper
        from bibr.paper_contents import PaperContents

        html = (
            '<table><thead><tr><th></th><th colspan="2">Treatment A</th></tr>'
            "<tr><th>Metric</th><th>Mean</th><th>SD</th></tr></thead>"
            "<tbody><tr><td>Acc</td><td>0.92</td><td>0.04</td></tr></tbody></table>"
        )
        grid = [
            ["", "Treatment A", "Treatment A"],
            ["Metric", "Mean", "SD"],
            ["Acc", "0.92", "0.04"],
        ]

        h = PDFParser([])
        h._current_section_id = 1
        h._source_region_index = 0
        h._handle_table(
            html,
            1,
            [100, 100, 500, 300],
            preparsed_rows=grid,
            preparsed_header_rows=2,
        )
        assert len(h.tables) == 1
        t = h.tables[0]
        assert t.header_rows == 2
        assert t.contents == [
            ["Metric", "Treatment A / Mean", "Treatment A / SD"],
            ["Acc", "0.92", "0.04"],
        ]
        chk = check_html_contents_consistency(
            {"html": t.tbl_html, "contents": t.contents, "header_rows": t.header_rows}
        )
        assert chk is not None and chk["consistent"] == 1.0

        # Repeated continuation header with a token shifted across a column boundary
        # must still be recognized as a repeated header (not restored as a body row).
        from bibr.structure.floats_normalize import _continuation_pieces

        s_cols = pd.Index(["", "Patients (N=528)", "Parents/carers (N=280)", "HCPs | (N=188)"])
        c_df = pd.DataFrame(
            [["Age", "10", "5", "2"]],
            columns=["", "Patients (N=528)", "Parents/carers", "(N=280) HCPs | (N=188)"],
        )
        pieces = _continuation_pieces(s_cols, c_df)
        assert pieces is not None and len(pieces) == 1
        assert len(pieces[0]) == 1

        # Verify strict Schema 12.7 export & lenient reader validation
        from bibr.input.file import InputFile, InputFormat
        from bibr.paper import PaperMetadata

        dummy_pdf = tmp_path / "demo.pdf"
        dummy_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
        contents = PaperContents(
            sentences=[],
            sections=[],
            tables=[t],
            links=[],
            sections_text={},
        )
        paper = Paper(
            input_file=InputFile(
                path=dummy_pdf,
                input_format=InputFormat(".pdf", "application/pdf", "pdf"),
                sha256="0" * 64,
            ),
            metadata=PaperMetadata(title="Demo", doi="10.1234/demo"),
            contents=contents,
        )
        payload = export_paper_to_json(paper)
        assert payload["schema_version"] == "13.0"
        assert payload["table"][0]["header_rows"] == 2
        assert payload["table"][0]["contents"] == t.contents
        PaperExport.model_validate(payload)
        PaperExportReader.model_validate(payload)
