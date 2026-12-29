"""Tests for PDF vector ruling-line extraction and rule-guided table recovery."""

from __future__ import annotations

import pypdfium2

from bibr.ocr.native_text import _page_crop_box, _page_rotation
from bibr.ocr.text_layer import read_text_layer
from bibr.ocr.text_layer_tables import (
    RulingLine,
    build_table_grid,
    extract_page_ruling_lines,
    merge_ruling_lines,
)
from bibr.structure.parse_media import MediaHandlersMixin


def _glyphs(text: str, x: float, y: float, *, step: float = 6.0, height: float = 10.0) -> list:
    return [(ch, x + i * step, y, x + (i + 1) * step, y + height) for i, ch in enumerate(text)]


def _placed(lines: list[list[tuple[str, float]]], tops: list[float]) -> list:
    chars: list = []
    for cells, top in zip(lines, tops, strict=True):
        for cell, x in cells:
            chars += _glyphs(cell, x, top) + [(" ", 0, 0, 0, 0)]
    return chars


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_vector_pdf(
    stream_cmds: list[str],
    *,
    width: int = 612,
    height: int = 792,
    rotate: int = 0,
) -> bytes:
    """Build a valid single-page PDF 1.4 with arbitrary PDF vector/text drawing operators."""
    stream = "\n".join(stream_cmds).encode("latin-1")
    rot_entry = f" /Rotate {rotate}" if rotate else ""
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}]{rot_entry} "
            f"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ).encode("ascii"),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offs: list[int] = []
    for i, body in enumerate(objs, start=1):
        offs.append(len(out))
        out.extend(f"{i} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")
    xp = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offs:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xp}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(out)


def _booktabs_pdf(*, include_paper_chrome: bool = False) -> bytes:
    """Real born-digital PDF containing a 5-column LaTeX-booktabs table with two \\cmidrules."""
    cmds: list[str] = []
    if include_paper_chrome:
        cmds += [
            "BT /F1 13 Tf 1 0 0 1 72 740 Tm (Booktabs Vector Ruling Evaluation Study) Tj ET",
            "BT /F1 9 Tf 1 0 0 1 72 720 Tm (DOI: 10.1234/booktabs.2026) Tj ET",
            "BT /F1 10 Tf 1 0 0 1 72 685 Tm (We compare two treatment arms across accuracy metrics.) Tj ET",
            "BT /F1 10 Tf 1 0 0 1 72 645 Tm (Table 1. Performance across treatment arms.) Tj ET",
        ]
    # \toprule at y=625 (x=72..500)
    cmds.append("0 0 0 rg 72 625 428 1.2 re f")
    # Super-header row at y=608: Treatment A over cols 2-3, Treatment B over cols 4-5
    cmds.append("BT /F1 9 Tf 1 0 0 1 205 608 Tm (Treatment A) Tj ET")
    cmds.append("BT /F1 9 Tf 1 0 0 1 385 608 Tm (Treatment B) Tj ET")
    # Two \cmidrule(lr) segments at y=600: cols 2-3 (185..315) and cols 4-5 (355..495)
    cmds.append("0 0 0 rg 185 600 130 0.7 re f")
    cmds.append("0 0 0 rg 355 600 140 0.7 re f")
    # Sub-header row at y=584
    cmds.append("BT /F1 9 Tf 1 0 0 1 76 584 Tm (Metric) Tj ET")
    cmds.append("BT /F1 9 Tf 1 0 0 1 190 584 Tm (Mean) Tj ET")
    cmds.append("BT /F1 9 Tf 1 0 0 1 280 584 Tm (SD) Tj ET")
    cmds.append("BT /F1 9 Tf 1 0 0 1 360 584 Tm (Mean) Tj ET")
    cmds.append("BT /F1 9 Tf 1 0 0 1 455 584 Tm (SD) Tj ET")
    # \midrule at y=576
    cmds.append("0 0 0 rg 72 576 428 0.8 re f")
    # Data rows at y=560, 544
    cmds.append("BT /F1 9 Tf 1 0 0 1 76 560 Tm (Accuracy) Tj ET")
    cmds.append("BT /F1 9 Tf 1 0 0 1 190 560 Tm (0.92) Tj ET")
    cmds.append("BT /F1 9 Tf 1 0 0 1 280 560 Tm (0.04) Tj ET")
    cmds.append("BT /F1 9 Tf 1 0 0 1 360 560 Tm (0.85) Tj ET")
    cmds.append("BT /F1 9 Tf 1 0 0 1 455 560 Tm (0.06) Tj ET")
    cmds.append("BT /F1 9 Tf 1 0 0 1 76 544 Tm (Precision) Tj ET")
    cmds.append("BT /F1 9 Tf 1 0 0 1 190 544 Tm (0.90) Tj ET")
    cmds.append("BT /F1 9 Tf 1 0 0 1 280 544 Tm (0.05) Tj ET")
    cmds.append("BT /F1 9 Tf 1 0 0 1 360 544 Tm (0.81) Tj ET")
    cmds.append("BT /F1 9 Tf 1 0 0 1 455 544 Tm (0.07) Tj ET")
    # \bottomrule at y=534
    cmds.append("0 0 0 rg 72 534 428 1.2 re f")
    return _build_vector_pdf(cmds)


# ---------------------------------------------------------------------------
# Low-level PDFium vector ruling-line extraction
# ---------------------------------------------------------------------------


class TestRulingLineExtraction:
    def test_extracts_filled_stroked_grid_and_batched_rules_and_skips_shading_and_diagonals(self):
        pdf = _build_vector_pdf(
            [
                # Thin filled \toprule
                "0 0 0 rg 72 700 400 1.2 re f",
                # Stroked horizontal line
                "72 680 m 472 680 l S",
                # Stroked rectangle (2 horizontal + 2 vertical rules)
                "72 580 400 80 re S",
                # Batched filled path with two separate \cmidrule rectangles (gap = 40 pt)
                "0 0 0 rg 150 690 120 0.8 re 310 690 120 0.8 re f",
                # Tall shaded zebra-stripe band (height = 24 pt -> NOT a rule!)
                "0.9 0.9 0.9 rg 72 500 400 24 re f",
                # Diagonal plot line (NOT axis-aligned -> NOT a rule!)
                "72 400 m 300 480 l S",
            ]
        )
        doc = pypdfium2.PdfDocument(pdf)
        try:
            page = doc[0]
            rules = extract_page_ruling_lines(page, _page_crop_box(page), _page_rotation(page))
        finally:
            doc.close()

        h_rules = [r for r in rules if r.orientation == "h"]
        v_rules = [r for r in rules if r.orientation == "v"]
        # Expect: toprule (700), 2 separate cmidrules (690), stroked line (680), rect top (660), rect bottom (580)
        assert len(h_rules) == 6
        # Expect: rect left (72), rect right (472)
        assert len(v_rules) == 2

    def test_merge_ruling_lines_stitches_touching_borders_but_preserves_cmidrule_gaps(self):
        rules = [
            # Three touching cell-bottom borders -> merge into one continuous rule
            RulingLine("h", 100.0, 200.0, 200.0, 200.0),
            RulingLine("h", 200.0, 200.5, 300.0, 200.5),
            RulingLine("h", 301.0, 200.0, 400.0, 200.0),
            # Two \cmidrule(lr) segments separated by 25 units -> stay distinct
            RulingLine("h", 150.0, 150.0, 270.0, 150.0),
            RulingLine("h", 295.0, 150.0, 420.0, 150.0),
        ]
        merged = merge_ruling_lines(rules)
        assert len(merged) == 3
        by_y = sorted(merged, key=lambda r: (r.y0, r.x0))
        assert (round(by_y[0].x0), round(by_y[0].x1)) == (150, 270)
        assert (round(by_y[1].x0), round(by_y[1].x1)) == (295, 420)
        assert (round(by_y[2].x0), round(by_y[2].x1)) == (100, 400)


# ---------------------------------------------------------------------------
# Rule-guided build_table_grid behavior
# ---------------------------------------------------------------------------


class TestRuleGuidedTableGrid:
    def test_booktabs_cmidrules_emit_colspan_headers_and_expanded_grid(self):
        lines = [
            [("Treatment A", 215), ("Treatment B", 415)],
            [("Metric", 80), ("Mean", 190), ("SD", 280), ("Mean", 390), ("SD", 480)],
            [("Accuracy", 80), ("0.92", 190), ("0.04", 280), ("0.85", 390), ("0.06", 480)],
            [("F1", 80), ("0.90", 190), ("0.05", 280), ("0.81", 390), ("0.07", 480)],
        ]
        chars = _placed(lines, [100, 124, 148, 166])
        rules = [
            RulingLine("h", 75, 95, 515, 95),  # \toprule
            RulingLine("h", 188, 117, 305, 117),  # \cmidrule(lr){2-3}
            RulingLine("h", 388, 117, 505, 117),  # \cmidrule(lr){4-5}
            RulingLine("h", 75, 140, 515, 140),  # \midrule
            RulingLine("h", 75, 182, 515, 182),  # \bottomrule
        ]

        rebuilt = build_table_grid(chars, rules=rules)
        assert rebuilt is not None
        html, grid = rebuilt

        assert html.startswith(
            '<table><thead><tr><th></th><th colspan="2">Treatment A</th><th colspan="2">Treatment B</th></tr>'
            "<tr><th>Metric</th><th>Mean</th><th>SD</th><th>Mean</th><th>SD</th></tr></thead><tbody>"
        )
        assert grid[0] == ["", "Treatment A", "Treatment A", "Treatment B", "Treatment B"]
        assert grid[1] == ["Metric", "Mean", "SD", "Mean", "SD"]
        assert grid[2] == ["Accuracy", "0.92", "0.04", "0.85", "0.06"]
        assert grid[3] == ["F1", "0.90", "0.05", "0.81", "0.07"]
        # Downstream HTML parser reads the colspan header cleanly into 5 columns.
        frame, _ = MediaHandlersMixin._parse_html_table_with_header_depth(html)
        assert frame.shape[1] == 5

    def test_vertical_rules_split_tight_columns_without_creating_outer_ghost_columns(self):
        # Gap between "Alpha" (ends at x=130) and "Beta" (starts at x=136) is 6 units
        # (< _MIN_COLUMN_GAP * width = 8), so whitespace alone merges them; a vertical
        # rule at x=133 splits them cleanly while outer borders at x=90 and x=230 are ignored.
        lines = [
            [("Alpha", 100), ("Beta", 136), ("Val", 190)],
            [("1.000", 100), ("2.00", 136), ("3.0", 190)],
            [("4.000", 100), ("5.00", 136), ("6.0", 190)],
        ]
        chars = _placed(lines, [100, 120, 140])

        without_rules = build_table_grid(chars)
        assert without_rules is not None
        assert len(without_rules[1][0]) == 2  # merged without vertical rule

        rules = [
            RulingLine("v", 90, 95, 90, 155),  # outer left border (ignored)
            RulingLine("v", 133, 95, 133, 155),  # interior divider!
            RulingLine("v", 178, 95, 178, 155),  # interior divider
            RulingLine("v", 230, 95, 230, 155),  # outer right border (ignored)
        ]
        with_rules = build_table_grid(chars, rules=rules)
        assert with_rules is not None
        assert with_rules[1] == [
            ["Alpha", "Beta", "Val"],
            ["1.000", "2.00", "3.0"],
            ["4.000", "5.00", "6.0"],
        ]

    def test_vertical_rule_inside_wide_empty_gap_snaps_without_ghost_column(self):
        # Wide left-aligned stub column (x=150..200) followed by a vertical rule
        # at x=405 right before col 2 (x=420): whitespace midpoint sits at ~310,
        # far from 405, yet zero words lie between them — must snap, never duplicate.
        lines = [
            [("Group", 150), ("N", 420), ("SD", 560)],
            [("A", 150), ("12", 420), ("0.14", 560)],
            [("Control", 150), ("12", 420), ("0.16", 560)],
        ]
        chars = _placed(lines, [100, 124, 148])
        rules = [
            RulingLine("v", 140, 95, 140, 162),
            RulingLine("v", 405, 95, 405, 162),
            RulingLine("v", 540, 95, 540, 162),
            RulingLine("v", 650, 95, 650, 162),
        ]
        rebuilt = build_table_grid(chars, rules=rules)
        assert rebuilt is not None
        assert rebuilt[1] == [
            ["Group", "N", "SD"],
            ["A", "12", "0.14"],
            ["Control", "12", "0.16"],
        ]

    def test_horizontal_rule_prevents_merging_tightly_spaced_rows_as_wrapped_cell(self):
        # Second line sits only 6 units below first (within _CELL_LEADING=10), so
        # without a horizontal rule it would merge as a wrapped cell.
        lines = [
            [("Category", 100), ("Notes", 250)],
            [("Group A", 100), ("Baseline", 250)],
            [("Group B", 100), ("Followup", 250)],
        ]
        chars = _placed(lines, [100, 116, 132])

        rules = [
            RulingLine("h", 95, 113, 330, 113),  # separates header from Group A
            RulingLine("h", 95, 129, 330, 129),  # separates Group A from Group B
        ]
        rebuilt = build_table_grid(chars, rules=rules)
        assert rebuilt is not None
        assert rebuilt[1] == [
            ["Category", "Notes"],
            ["Group A", "Baseline"],
            ["Group B", "Followup"],
        ]

    def test_bordered_grid_absent_vertical_divider_emits_colspan_without_affecting_l_ccc(self):
        # Grid table: row 0 spans cols 1..2 ("Outcomes"), while rows 1..2 have a
        # vertical divider between cols 1 and 2 (x=260).
        lines = [
            [("Group", 100), ("Outcomes", 235)],
            [("Control", 100), ("1.2", 200), ("0.04", 290)],
            [("Treated", 100), ("2.4", 200), ("0.01", 290)],
        ]
        chars = _placed(lines, [100, 124, 146])
        rules = [
            RulingLine("h", 90, 94, 340, 94),
            RulingLine("h", 90, 118, 340, 118),
            RulingLine("h", 90, 140, 340, 140),
            RulingLine("h", 90, 160, 340, 160),
            RulingLine("v", 175, 94, 175, 160),  # active on ALL rows
            RulingLine("v", 265, 118, 265, 160),  # starts BELOW row 0!
        ]
        rebuilt = build_table_grid(chars, rules=rules)
        assert rebuilt is not None
        html, grid = rebuilt
        assert '<thead><tr><th>Group</th><th colspan="2">Outcomes</th></tr></thead>' in html
        assert grid[0] == ["Group", "Outcomes", "Outcomes"]

        # Guard: an APA l|ccc table (vertical rule ONLY after col 0) must NOT merge cols 1..2.
        l_ccc_lines = [
            [("Group", 100), ("Mean", 200), ("SD", 290)],
            [("Control", 100), ("1.2", 200), ("0.04", 290)],
            [("Treated", 100), ("2.4", 200), ("0.01", 290)],
        ]
        l_ccc_rules = [RulingLine("v", 175, 94, 175, 160)]
        l_ccc = build_table_grid(_placed(l_ccc_lines, [100, 124, 146]), rules=l_ccc_rules)
        assert l_ccc is not None
        assert "colspan=" not in l_ccc[0]
        assert l_ccc[1][0] == ["Group", "Mean", "SD"]

    def test_turned_booktabs_table_matches_upright_colspan_grid(self):
        # B1: construct physically scaled A4 coordinates (aspect = sqrt(2)) so the
        # turned glyph height (in page x-units) and line gaps (in page y-units) match
        # upright physical points on an actual A4 page.
        aspect = 2**0.5
        lines = [
            [("Arm A", 215), ("Arm B", 415)],
            [("Var", 80), ("M", 190), ("SD", 280), ("M", 390), ("SD", 480)],
            [("X", 80), ("1.0", 190), ("0.1", 280), ("2.0", 390), ("0.2", 480)],
        ]
        upright_chars = _placed(lines, [100, 124, 148])
        upright_rules = [
            RulingLine("h", 188, 117, 305, 117),
            RulingLine("h", 388, 117, 505, 117),
            RulingLine("h", 75, 140, 515, 140),
        ]
        # Scale physical points onto a turned A4 page: page-x = upright-y * aspect,
        # page-y = 1000 - upright-x / aspect (inverse of physical 90° CCW rotation).
        turned_chars = [
            (ch, y0 * aspect, 1000.0 - x1 / aspect, y1 * aspect, 1000.0 - x0 / aspect)
            for ch, x0, y0, x1, y1 in upright_chars
        ]
        turned_rules = [
            RulingLine(
                "v",
                r.y0 * aspect,
                1000.0 - r.x1 / aspect,
                r.y1 * aspect,
                1000.0 - r.x0 / aspect,
            )
            for r in upright_rules
        ]
        upright = build_table_grid(upright_chars, aspect=aspect, rules=upright_rules)
        turned = build_table_grid(turned_chars, aspect=aspect, rules=turned_rules)
        assert upright is not None
        assert turned == upright


# ---------------------------------------------------------------------------
# End-to-end text_layer backend integration on real PDFs
# ---------------------------------------------------------------------------


class TestEndToEndRulingLines:
    def test_read_text_layer_rebuilds_booktabs_pdf_with_colspan(self):
        pdf = _booktabs_pdf(include_paper_chrome=True)
        # Region covering the booktabs table on page 1 (y=530..630 in PDF pts -> ~200..335 in 0..1000)
        layout = [
            [
                {
                    "label": "text",
                    "bbox_2d": [100, 50, 900, 175],
                    "content": "",
                },
                {
                    "label": "table",
                    "bbox_2d": [100, 200, 860, 340],
                    "content": "",
                },
            ]
        ]
        result = read_text_layer(pdf, layout)
        assert result.pages[0].ok is True
        tbl_region = next(r for r in result.layout_results[0] if r["label"] == "table")
        assert '<th colspan="2">Treatment A</th>' in tbl_region["content"]
        assert '<th colspan="2">Treatment B</th>' in tbl_region["content"]
        assert tbl_region["_text_layer_table_header_rows"] == 2
        rows = tbl_region["_text_layer_table_rows"]
        assert rows[0] == ["", "Treatment A", "Treatment A", "Treatment B", "Treatment B"]
        assert rows[1] == ["Metric", "Mean", "SD", "Mean", "SD"]
        assert rows[2] == ["Accuracy", "0.92", "0.04", "0.85", "0.06"]
