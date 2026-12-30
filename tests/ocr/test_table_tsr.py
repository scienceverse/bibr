"""The table model's boxes, the rows and columns made of them, and the stage that runs the model."""

from __future__ import annotations

from itertools import accumulate, chain, pairwise
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from bibr.config import GlobalSettings, OcrOptions, Settings
from bibr.local.cli import dry_run
from bibr.local.cli.run_config import ResolvedRunConfig
from bibr.ocr.profiles import text_layer_identity
from bibr.ocr.table_tsr import (
    TSR_DEFAULT_MODEL_ID,
    TSR_MODEL_FILE,
    TableObject,
    TableRecognizer,
    decode_table_objects,
    join_cell_words,
    join_cell_words_html,
    normalize_words_to_crop,
    objects_in_table,
    padded_table_box,
    reason_to_keep_text_layer,
    resolve_table_model_file,
)
from bibr.ocr.text_layer_tables import _turn
from bibr.pipeline.context import RunConfig
from bibr.pipeline.ocr_cache import _key as ocr_cache_key
from bibr.pipeline.ocr_specialists import run_table_specialist
from bibr.processing_warnings import ProcessingWarning, WarningCode
from evaluation.table_metrics import check_html_contents_consistency


def table_objects(
    detections: list[tuple[int, float, tuple[float, float, float, float]]],
) -> list[TableObject]:
    """The model's objects from ``(class, score, (x0, y0, x1, y1))``."""
    return [TableObject(cls, score, *box) for cls, score, box in detections]


class TestDecoding:
    def test_decode_multi_row_header_span_and_numeric_header_guard(self):
        # 4 rows x 3 cols:
        #   Row 0: "" | Treatment (colspan=2)
        #   Row 1: Var | Mean | SD
        #   Row 2: MF  | −20.4 [−40.5, −0.2] | −1.04 [−2.02, −0.01]a  (header box falsely overlaps it -> guarded!)
        #   Row 3: PF  | −13.8 [−27.6, 0]    | −0.69 [−1.34, 0]a
        dets = [
            # 3 columns
            (1, 0.99, (0.00, 0.00, 0.30, 1.00)),
            (1, 0.99, (0.31, 0.00, 0.65, 1.00)),
            (1, 0.99, (0.66, 0.00, 1.00, 1.00)),
            # 4 rows
            (2, 0.99, (0.00, 0.00, 1.00, 0.24)),
            (2, 0.99, (0.00, 0.25, 1.00, 0.49)),
            (2, 0.99, (0.00, 0.50, 1.00, 0.74)),
            (2, 0.99, (0.00, 0.75, 1.00, 1.00)),
            # Column header box over-extending down to 0.74 (covers numeric row 2!)
            (3, 0.95, (0.00, 0.00, 1.00, 0.74)),
            # Spanning cell on row 0 cols 1..2, and an unsure one on row 1
            (5, 0.95, (0.31, 0.00, 1.00, 0.24)),
            (5, 0.52, (0.31, 0.25, 1.00, 0.49)),
        ]
        words = [
            ("Treatment", 0.55, 0.05, 0.75, 0.18),
            ("Var", 0.05, 0.30, 0.15, 0.42),
            ("Mean", 0.40, 0.30, 0.55, 0.42),
            ("SD", 0.75, 0.30, 0.85, 0.42),
            ("MF", 0.05, 0.55, 0.15, 0.68),
            ("−20.4", 0.34, 0.55, 0.45, 0.68),
            ("[−40.5,", 0.46, 0.55, 0.56, 0.68),
            ("−0.2]", 0.57, 0.55, 0.63, 0.68),
            ("−1.04", 0.68, 0.55, 0.76, 0.68),
            ("[−2.02,", 0.77, 0.55, 0.88, 0.68),
            ("−0.01]a", 0.89, 0.55, 0.98, 0.68),
            ("PF", 0.05, 0.80, 0.15, 0.92),
            ("−13.8", 0.34, 0.80, 0.45, 0.92),
            ("[−27.6,", 0.46, 0.80, 0.56, 0.92),
            ("0]", 0.57, 0.80, 0.62, 0.92),
            ("−0.69", 0.68, 0.80, 0.76, 0.92),
            ("[−1.34,", 0.77, 0.80, 0.88, 0.92),
            ("0]a", 0.89, 0.80, 0.96, 0.92),
        ]
        pred = decode_table_objects(table_objects(dets), words)

        assert pred.rebuilt is not None
        assert (pred.n_rows, pred.rebuilt.header_rows, pred.kept) == (4, 2, 1.0)
        assert '<th colspan="2">Treatment</th>' in pred.rebuilt.html
        assert pred.rebuilt.grid[0] == ["", "Treatment", "Treatment"]
        assert pred.rebuilt.grid[1] == ["Var", "Mean", "SD"]
        assert pred.rebuilt.grid[2][0] == "MF"

        # Flattened contents vs HTML consistency must be 1.0!
        from bibr.ocr.table_headers import flatten_header_levels

        contents = [flatten_header_levels(pred.rebuilt.grid[:2]), *pred.rebuilt.grid[2:]]
        chk = check_html_contents_consistency(
            {"html": pred.rebuilt.html, "contents": contents, "header_rows": 2}
        )
        assert chk is not None and chk["consistent"] == 1.0

    def test_years_under_a_spanner_stay_in_the_header_the_model_boxed(self):
        """10.1016_j.mmr.2026.100085 Table 1: "Number (million)" over the columns 1990 and 2023.

        The column-header box covers both rows; the guard against numeric
        rows took the years for data and ended the header after the spanner.
        """

        def decode(second_row: tuple[str, str, str]):
            dets = [
                (1, 0.99, (0.00, 0.00, 0.30, 1.00)),
                (1, 0.99, (0.31, 0.00, 0.65, 1.00)),
                (1, 0.99, (0.66, 0.00, 1.00, 1.00)),
                (2, 0.99, (0.00, 0.00, 1.00, 0.24)),
                (2, 0.99, (0.00, 0.25, 1.00, 0.49)),
                (2, 0.99, (0.00, 0.50, 1.00, 0.74)),
                (2, 0.99, (0.00, 0.75, 1.00, 1.00)),
                (3, 0.95, (0.00, 0.00, 1.00, 0.49)),
                (5, 0.95, (0.31, 0.00, 1.00, 0.24)),
            ]
            words = [
                ("Indicator", 0.05, 0.05, 0.20, 0.18),
                ("Number", 0.40, 0.05, 0.55, 0.18),
                ("(million)", 0.70, 0.05, 0.90, 0.18),
                *(((second_row[0], 0.05, 0.30, 0.25, 0.42),) if second_row[0] else ()),
                (second_row[1], 0.40, 0.30, 0.55, 0.42),
                (second_row[2], 0.75, 0.30, 0.90, 0.42),
                ("Incidence", 0.05, 0.55, 0.25, 0.68),
                ("6.20", 0.40, 0.55, 0.50, 0.68),
                ("9.38", 0.75, 0.55, 0.85, 0.68),
                ("Prevalence", 0.05, 0.80, 0.27, 0.92),
                ("125.68", 0.40, 0.80, 0.55, 0.92),
                ("288.65", 0.75, 0.80, 0.90, 0.92),
            ]
            return decode_table_objects(table_objects(dets), words)

        years = decode(("", "1990", "2023"))
        assert years.rebuilt is not None
        assert (years.n_rows, years.rebuilt.header_rows) == (4, 2)
        assert "<th>1990</th><th>2023</th>" in years.rebuilt.html
        classes = decode(("Fit", "1", "2"))
        assert classes.rebuilt is not None
        assert classes.rebuilt.header_rows == 2
        # A first data row of counts under the same spanner is still data.
        counts = decode(("N", "120", "135"))
        assert counts.rebuilt is not None
        assert counts.rebuilt.header_rows == 1

    def test_bounded_one_row_header_lookahead_promotes_label_rows_and_rejects_data_rows(self):
        """Strictly bounded 1-row lookahead at ``in_box`` promotes whole-number label rows
        (``Item | 1 | 2 | 3``, repeated years, supported dose levels) under a genuine
        geometric spanner, while strictly rejecting observation rows like
        ``["Alice", "1", "2", "4"]`` or unspanned / boundary-crossing / non-distinct rows."""
        from bibr.ocr.table_headers import flatten_header_levels

        def decode_case(
            rows_text: list[list[str]],
            *,
            spanners: list[tuple[int, int, int, int]] | None = None,
            header_rows_in_box: int = 1,
        ):
            nrows = len(rows_text)
            ncols = len(rows_text[0])
            rh = 1.0 / nrows
            cw = 1.0 / ncols
            dets: list[tuple[int, float, tuple[float, float, float, float]]] = [
                (1, 0.99, (c * cw, 0.0, (c + 1) * cw, 1.0)) for c in range(ncols)
            ]
            dets += [(2, 0.99, (0.0, r * rh, 1.0, (r + 1) * rh - 0.01)) for r in range(nrows)]
            dets.append((3, 0.95, (0.0, 0.0, 1.0, header_rows_in_box * rh - 0.01)))
            for r0, r1, c0, c1 in spanners or ():
                dets.append((5, 0.95, (c0 * cw, r0 * rh, (c1 + 1) * cw, (r1 + 1) * rh - 0.01)))
            words = [
                (
                    text,
                    c * cw + 0.08 * cw,
                    r * rh + 0.2 * rh,
                    c * cw + 0.85 * cw,
                    r * rh + 0.75 * rh,
                )
                for r, row in enumerate(rows_text)
                for c, text in enumerate(row)
                if text
            ]
            return decode_table_objects(table_objects(dets), words)

        # 1. "Item | 1 | 2 | 3" below a geometric spanner promotes header_rows: 1 -> 2.
        promoted = decode_case(
            [
                ["", "", "Factor", ""],
                ["Item", "1", "2", "3"],
                ["pH", "4.3", "4.2", "4.6"],
                ["Salt", "1.1", "1.4", "1.7"],
            ],
            spanners=[(0, 0, 1, 3)],
        )
        assert promoted.rebuilt is not None
        assert promoted.rebuilt.header_rows == 2
        assert "<th>Item</th><th>1</th><th>2</th><th>3</th>" in promoted.rebuilt.html
        contents = [
            flatten_header_levels(promoted.rebuilt.grid[:2]),
            *promoted.rebuilt.grid[2:],
        ]
        chk = check_html_contents_consistency(
            {"html": promoted.rebuilt.html, "contents": contents, "header_rows": 2}
        )
        assert chk is not None and chk["consistent"] == 1.0

        # 2. Repeated year block under two geometric spanners promotes header_rows: 1 -> 2.
        years = decode_case(
            [
                ["Indicator", "Cases", "", "Deaths", ""],
                ["", "1990", "2023", "1990", "2023"],
                ["Global", "6.20", "9.38", "1.10", "1.45"],
            ],
            spanners=[(0, 0, 1, 2), (0, 0, 3, 4)],
        )
        assert years.rebuilt is not None
        assert years.rebuilt.header_rows == 2

        # 3. Supported dose pattern under geometric spanner promotes header_rows: 1 -> 2.
        doses = decode_case(
            [
                ["Outcome", "", "Dose (mg/kg)", "", "", ""],
                ["", "0", "1", "3", "10", "30"],
                ["Alive", "99", "95", "80", "40", "12"],
            ],
            spanners=[(0, 0, 1, 5)],
        )
        assert doses.rebuilt is not None
        assert doses.rebuilt.header_rows == 2

        # 4. Data row ["Alice", "1", "2", "4"] is strictly REJECTED.
        alice_124 = decode_case(
            [
                ["", "", "Scores", ""],
                ["Alice", "1", "2", "4"],
                ["Bob", "4.3", "4.2", "4.6"],
            ],
            spanners=[(0, 0, 1, 3)],
        )
        assert alice_124.rebuilt is not None
        assert alice_124.rebuilt.header_rows == 1

        # 5. Even consecutive ["Alice", "1", "2", "3"] is rejected (non-header stub).
        alice_123 = decode_case(
            [
                ["", "", "Scores", ""],
                ["Alice", "1", "2", "3"],
                ["Bob", "4.3", "4.2", "4.6"],
            ],
            spanners=[(0, 0, 1, 3)],
        )
        assert alice_123.rebuilt is not None
        assert alice_123.rebuilt.header_rows == 1

        # 6. Without a genuine geometric spanner (weak blank text only), strictly REJECTED.
        no_spanner = decode_case(
            [
                ["", "", "Factor", ""],
                ["Item", "1", "2", "3"],
                ["pH", "4.3", "4.2", "4.6"],
            ],
            spanners=[],
        )
        assert no_spanner.rebuilt is not None
        assert no_spanner.rebuilt.header_rows == 1

        # 7. Row span crossing the proposed header/body boundary (rows 1..2) is REJECTED.
        crossing_span = decode_case(
            [
                ["", "", "Factor", ""],
                ["Item", "1", "2", "3"],
                ["", "4.3", "4.2", "4.6"],
                ["Salt", "1.1", "1.4", "1.7"],
            ],
            spanners=[(0, 0, 1, 3), (1, 2, 0, 0)],
        )
        assert crossing_span.rebuilt is not None
        assert crossing_span.rebuilt.header_rows == 1

        # 8. No body row remaining after in_box -> strictly REJECTED.
        no_body = decode_case(
            [
                ["", "", "Factor", ""],
                ["Item", "1", "2", "3"],
            ],
            spanners=[(0, 0, 1, 3)],
        )
        assert no_body.rebuilt is not None
        assert no_body.rebuilt.header_rows == 1

        # 9. Next row lacks independent body structure (same integer run or non-numeric) -> REJECTED.
        same_dist = decode_case(
            [
                ["", "", "Factor", ""],
                ["Item", "1", "2", "3"],
                ["Bob", "2", "3", "4"],
            ],
            spanners=[(0, 0, 1, 3)],
        )
        assert same_dist.rebuilt is not None
        assert same_dist.rebuilt.header_rows == 1

        text_body = decode_case(
            [
                ["", "", "Options", ""],
                ["Item", "1", "2", "3"],
                ["Row A", "Yes", "No", "Maybe"],
            ],
            spanners=[(0, 0, 1, 3)],
        )
        assert text_body.rebuilt is not None
        assert text_body.rebuilt.header_rows == 1

        # 10. Col-0 header rowspan (rows 0..1) stays intact inside thead on promotion.
        header_rowspan = decode_case(
            [
                ["Item", "", "Factor", ""],
                ["", "1", "2", "3"],
                ["pH", "4.3", "4.2", "4.6"],
            ],
            spanners=[(0, 1, 0, 0), (0, 0, 1, 3)],
        )
        assert header_rowspan.rebuilt is not None
        assert header_rowspan.rebuilt.header_rows == 2
        assert '<th rowspan="2">Item</th>' in header_rowspan.rebuilt.html
        chk2 = check_html_contents_consistency(
            {
                "html": header_rowspan.rebuilt.html,
                "contents": [
                    flatten_header_levels(header_rowspan.rebuilt.grid[:2]),
                    *header_rowspan.rebuilt.grid[2:],
                ],
                "header_rows": 2,
            }
        )
        assert chk2 is not None and chk2["consistent"] == 1.0

    def test_a_group_heading_gets_the_whole_width_only_when_its_text_needs_it(self):
        # 5 rows x 3 cols:
        #   Row 0: Header (Metric, A, B)
        #   Row 1: "Demographics" (only in col 0 -> projected_row_header must NOT span!)
        #   Row 2: "" | "10.0" | "11.0"
        #   Row 3: "Subgroup analysis sites" (crosses col 0 -> projected_row_header SPANS!)
        #   Row 4: "Age" | "12.0" | "14.0"
        dets = [
            (1, 0.99, (0.00, 0.00, 0.30, 1.00)),
            (1, 0.99, (0.31, 0.00, 0.65, 1.00)),
            (1, 0.99, (0.66, 0.00, 1.00, 1.00)),
            (2, 0.99, (0.00, 0.00, 1.00, 0.19)),
            (2, 0.99, (0.00, 0.20, 1.00, 0.39)),
            (2, 0.99, (0.00, 0.40, 1.00, 0.59)),
            (2, 0.99, (0.00, 0.60, 1.00, 0.79)),
            (2, 0.99, (0.00, 0.80, 1.00, 1.00)),
            (3, 0.95, (0.00, 0.00, 1.00, 0.19)),
            (4, 0.90, (0.00, 0.20, 1.00, 0.39)),  # row 1: text stays in col 0
            (4, 0.90, (0.00, 0.60, 1.00, 0.79)),  # row 3: text crosses past col 0
        ]
        words = [
            ("Metric", 0.05, 0.04, 0.20, 0.15),
            ("A", 0.45, 0.04, 0.50, 0.15),
            ("B", 0.80, 0.04, 0.85, 0.15),
            ("Demographics", 0.02, 0.24, 0.24, 0.35),
            ("10.0", 0.42, 0.44, 0.54, 0.55),
            ("11.0", 0.78, 0.44, 0.90, 0.55),
            ("Subgroup", 0.02, 0.64, 0.20, 0.75),
            ("analysis", 0.22, 0.64, 0.40, 0.75),
            ("sites", 0.42, 0.64, 0.55, 0.75),
            ("Age", 0.05, 0.84, 0.15, 0.95),
            ("12.0", 0.42, 0.84, 0.54, 0.95),
            ("14.0", 0.78, 0.84, 0.90, 0.95),
        ]
        pred = decode_table_objects(table_objects(dets), words)
        assert pred.rebuilt is not None
        assert '<td colspan="3">Subgroup analysis sites</td>' in pred.rebuilt.html
        assert "<td>Demographics</td><td></td><td></td>" in pred.rebuilt.html

    def test_a_merged_name_in_the_first_column_belongs_to_all_its_rows(self):
        # "Sham" stands in the first of its two rows; the model says that it covers both.
        dets = [
            *((1, 0.99, (x, 0.0, x + 0.3, 1.0)) for x in (0.0, 0.33, 0.66)),
            *((2, 0.99, (0.0, y, 1.0, y + 0.2)) for y in (0.0, 0.2, 0.4, 0.6)),
            (3, 0.95, (0.0, 0.0, 1.0, 0.2)),
            (5, 0.90, (0.0, 0.2, 0.3, 0.6)),
        ]
        lines = [
            ["Arm", "Face", "Time"],
            ["Sham", "upright", "1090"],
            ["", "inverted", "1194"],
            ["Active", "upright", "1156"],
        ]
        words = [
            (text, 0.33 * col + 0.02, 0.2 * row + 0.05, 0.33 * col + 0.2, 0.2 * row + 0.15)
            for row, texts in enumerate(lines)
            for col, text in enumerate(texts)
            if text
        ]
        pred = decode_table_objects(table_objects(dets), words)
        assert pred.rebuilt is not None
        assert '<td rowspan="2">Sham</td>' in pred.rebuilt.html
        assert pred.rebuilt.grid == [*lines[:2], ["Sham", "inverted", "1194"], lines[3]]

    def test_raised_letters_stay_raised_and_no_merged_cell_leaves_the_header(self):
        dets = [
            *((1, 0.99, (x, 0.0, x + 0.45, 1.0)) for x in (0.0, 0.5)),
            *((2, 0.99, (0.0, y, 1.0, y + 0.2)) for y in (0.0, 0.2, 0.4)),
            (3, 0.95, (0.0, 0.0, 1.0, 0.2)),
            (5, 0.90, (0.0, 0.0, 0.45, 0.4)),
        ]
        words = [
            ("Drug", 0.02, 0.05, 0.20, 0.15),
            ("Dose", 0.52, 0.05, 0.70, 0.15),
            ("A", 0.02, 0.25, 0.10, 0.35),
            ("10a", 0.52, 0.25, 0.70, 0.35),
            ("B", 0.02, 0.45, 0.10, 0.55),
            ("20", 0.52, 0.45, 0.70, 0.55),
            ("a", 0.02, 0.70, 0.04, 0.75),
            ("mg", 0.06, 0.70, 0.12, 0.80),
        ]
        html = [None, None, None, "10<sup>a</sup>", None, None, "<sup>a</sup>", None]
        pred = decode_table_objects(table_objects(dets), words, words_html=html)
        assert pred.rebuilt is not None
        assert pred.rebuilt.html == (
            "<table><thead><tr><th>Drug</th><th>Dose</th></tr></thead><tbody>"
            "<tr><td>A</td><td>10<sup>a</sup></td></tr><tr><td>B</td><td>20</td></tr>"
            '<tr><td colspan="2"><sup>a</sup> mg</td></tr></tbody></table>'
        )

    def test_collapses_degenerate_all_rowspan_empty_header_row_preserving_words(self):
        # All 3 columns have rowspan="2" across rows 0..1 (emitting <tr></tr> without collapse).
        # Words in BOTH row 0 and row 1 must be preserved and HTML must have 3 cols, 1 header row, no <tr></tr>.
        dets = [
            (1, 0.99, (0.00, 0.00, 0.32, 1.00)),
            (1, 0.99, (0.33, 0.00, 0.66, 1.00)),
            (1, 0.99, (0.67, 0.00, 1.00, 1.00)),
            (2, 0.99, (0.00, 0.00, 1.00, 0.24)),
            (2, 0.99, (0.00, 0.25, 1.00, 0.49)),
            (2, 0.99, (0.00, 0.50, 1.00, 0.74)),
            (2, 0.99, (0.00, 0.75, 1.00, 1.00)),
            (3, 0.95, (0.00, 0.00, 1.00, 0.49)),
            (5, 0.92, (0.00, 0.00, 0.32, 0.49)),
            (5, 0.92, (0.33, 0.00, 0.66, 0.49)),
            (5, 0.92, (0.67, 0.00, 1.00, 0.49)),
        ]
        words = [
            ("Symptom", 0.05, 0.05, 0.22, 0.18),
            ("score", 0.05, 0.30, 0.20, 0.42),
            ("Vit", 0.40, 0.05, 0.50, 0.18),
            ("A", 0.40, 0.30, 0.45, 0.42),
            ("Vit", 0.75, 0.05, 0.85, 0.18),
            ("C", 0.75, 0.30, 0.80, 0.42),
            ("Dep", 0.05, 0.55, 0.15, 0.68),
            ("1.2", 0.40, 0.55, 0.50, 0.68),
            ("0.3", 0.75, 0.55, 0.85, 0.68),
            ("Anx", 0.05, 0.80, 0.15, 0.92),
            ("0.8", 0.40, 0.80, 0.50, 0.92),
            ("0.1", 0.75, 0.80, 0.85, 0.92),
        ]
        pred = decode_table_objects(table_objects(dets), words)
        assert pred.rebuilt is not None
        assert "<tr></tr>" not in pred.rebuilt.html
        assert "rowspan=" not in pred.rebuilt.html
        assert (pred.n_rows, pred.rebuilt.header_rows) == (3, 1)
        assert pred.rebuilt.grid[0] == ["Symptom score", "Vit A", "Vit C"]
        chk = check_html_contents_consistency(
            {"html": pred.rebuilt.html, "contents": pred.rebuilt.grid, "header_rows": 1}
        )
        assert chk is not None and chk["consistent"] == 1.0 and chk["html_cols"] == 3

    def test_continuation_header_token_jaccard_handles_different_spanner_depth(self):
        import pandas as pd

        from bibr.structure.floats_normalize import _continuation_pieces

        s_cols = pd.Index(
            [
                "Variables",
                "PRE versus POST Mean difference [95%CI]",
                "Effect size [95%CI]",
                "Changes between days (effect size [95%CI]) vs day 2",
                "vs day 3",
                "vs day 4",
            ]
        )
        c_df = pd.DataFrame(
            [["PF", "1", "2", "3", "4", "5"]],
            columns=[
                "Variables",
                "PRE versus POST | Mean difference [95%CI]",
                "PRE versus POST | Effect size [95%CI]",
                "Changes between days (effect size [95%CI]) | vs day 2",
                "Changes between days (effect size [95%CI]) | vs day 3",
                "Changes between days (effect size [95%CI]) | vs day 4",
            ],
        )
        pieces = _continuation_pieces(s_cols, c_df)
        assert pieces is not None and len(pieces) == 1 and len(pieces[0]) == 1

    def test_a_page_can_repeat_only_the_first_row_of_the_header(self):
        import pandas as pd

        from bibr.structure.floats_normalize import _continuation_pieces

        first = pd.Index(["VARIABLES", "(1) / y1", "(2) / y1", "(3) / y1"])
        rows = [["", "(0.070)", "(0.066)", "(0.064)"]]
        repeated = pd.DataFrame(rows, columns=["", "(1)", "(2)", "(3)"])
        assert [len(p) for p in _continuation_pieces(first, repeated)] == [1]
        # A page without a header starts with a row of data, which stays.
        data = pd.DataFrame(rows, columns=["South", "-0.105", "-0.099", "-0.113*"])
        assert [len(p) for p in _continuation_pieces(first, data)] == [1, 1]
        blank = pd.DataFrame(rows, columns=["", "", "", ""])
        assert [len(p) for p in _continuation_pieces(first, blank)] == [1, 1]

    def test_rows_with_the_same_words_and_other_numbers_are_data(self):
        import pandas as pd

        from bibr.structure.floats_normalize import _continuation_pieces

        birds = "herons egrets storks cranes geese swans ducks grebes rails coots gulls terns loons"
        first = pd.Index([f"{birds} (n)", "2014", "all"])
        rows = [["North", "3", "14"]]
        for names, dropped in (
            (["birds", "2014", "all"], True),
            (["birds", "2014", "7"], True),
            (["birds", "years", "all"], True),
            (["birds", "2015", "all"], False),
        ):
            page = pd.DataFrame(rows, columns=[f"{birds}, {names[0]}", *names[1:]])
            pieces = _continuation_pieces(first, page)
            assert [len(p) for p in pieces] == ([1] if dropped else [1, 1]), names


class TestLinesOfACell:
    @pytest.mark.parametrize(
        ("words", "text", "html"),
        [
            # A raised mark stands before or after its word, a lowered one between two.
            ([("χ", 1, 10, 6, 20), ("2", 6, 6, 9, 12)], "χ 2", "χ <sup>2</sup>"),
            (
                [("η", 1, 10, 6, 20), ("p", 6, 17, 9, 23), ("2", 10, 7, 13, 13)],
                "η p 2",
                "η <sub>p</sub> <sup>2</sup>",
            ),
            # An exponent can stand right above an index. LaTeX sets both at 0.7 of the size.
            (
                [("η", 1, 10, 6, 20), ("p", 6, 16.7, 9, 23.7), ("2", 5.9, 5, 9, 12)],
                "η p 2",
                "η <sub>p</sub> <sup>2</sup>",
            ),
            # Beside it, the marks keep their order.
            (
                [("x", 1, 10, 6, 20), ("a", 6, 5, 9, 12), ("p", 9.5, 16.7, 12.5, 23.7)],
                "x a p",
                "x <sup>a</sup> <sub>p</sub>",
            ),
            (
                [("5", 1, 13, 4, 20), ("(2)", 6, 10, 12, 20), ("7", 1, 25, 4, 32)]
                + [("(3)", 6, 22, 12, 32)],
                "5 (2) 7 (3)",
                None,
            ),
            (
                [("in", 1, 10, 9, 20), ("the", 12, 10, 24, 20), ("past", 1, 22, 15, 32)]
                + [("a", 15, 18.3, 18, 24.3), ("year", 20, 22, 40, 32)],
                "in the past a year",
                "in the past <sup>a</sup> year",
            ),
            (
                [("GFR,", 1, 10, 12, 20), ("mL/min/1.73", 14, 10, 40, 20)]
                + [("m", 1, 24.5, 5, 29), ("2", 5, 21, 7, 25)],
                "GFR, mL/min/1.73 m 2",
                "GFR, mL/min/1.73 m <sup>2</sup>",
            ),
            # An underscore lies just below the letters.
            (
                [("CEAS", 1, 10, 20, 20), ("_", 20, 20.5, 24, 21.5), ("Self", 24, 10, 40, 20)],
                "CEAS _ Self",
                None,
            ),
            # A bracket is as high as the lines it holds together, and they stay three lines.
            (
                [("{", 1, 10, 3, 44), ("Mean", 10, 10, 20, 20), ("(SD)", 4, 22, 9, 32)]
                + [("range", 6, 34, 30, 44)],
                "Mean { (SD) range",
                None,
            ),
            # The boxes of some fonts end where the letters end. "Black" and "KO" are low there.
            (
                [("juicy", 1, 13, 14, 23), ("in", 16, 13, 19, 20), ("Japanese", 21, 13, 40, 23)]
                + [("Black", 3, 22.7, 16, 30), ("beef", 18, 22.7, 28, 30)],
                "juicy in Japanese Black beef",
                None,
            ),
            (
                [("Myeloid", 6, 13, 24, 23), ("KO", 1, 23, 8, 30), ("vs.", 10, 25.3, 16, 30)]
                + [("WT", 18, 23, 26, 30)],
                "Myeloid KO vs. WT",
                None,
            ),
            (
                [("Sorgin", 1, 13, 20, 24), ("health", 24, 12.7, 43, 21.4)]
                + [("centre", 12.5, 28, 31.5, 35.4)],
                "Sorgin health centre",
                None,
            ),
            # "in" belongs to "juicy", so "one" above it cannot. "means" stands under "I".
            (
                [("one", 16, 3, 22, 10), ("juicy", 1, 13, 14, 23), ("in", 16, 13, 19, 20)],
                "one juicy in",
                None,
            ),
            ([("Group", 10, 10, 22, 20), ("I", 6, 10, 8, 20), ("means", 1, 22, 13, 29)],)
            + ("I Group means", None),
            # A sign with more than one character is no bracket.
            (
                [("sr", 1, 13, 6, 18), ("2", 6, 8, 8, 12), ("(%)", 10, 10, 18, 20)],
                "sr 2 (%)",
                None,
            ),
            # Words of this size are not marks.
            ([("Mean", 10, 10, 20, 20), ("run", 1, 22, 8, 29.5)], "Mean run", None),
            # Two lines stay two lines, also when the second is set smaller.
            ([("Mean", 5, 10, 20, 20), ("(SD)", 1, 22, 20, 29)], "Mean (SD)", None),
            (
                [("Mean", 5, 10, 20, 20), ("(SD)", 3, 22, 16, 28), ("[min]", 1, 30, 16, 36)],
                "Mean (SD) [min]",
                None,
            ),
            ([("(n", 1, 22, 8, 29), ("=", 9, 24, 12, 27), ("5)", 13, 22, 20, 29)], "(n = 5)", None),
        ],
    )
    def test_a_small_mark_stays_on_the_line_of_its_word(self, words, text, html):
        assert join_cell_words(words[::-1]) == text
        if html:
            tags = {"2": "<sup>2</sup>", "p": "<sub>p</sub>", "a": "<sup>a</sup>"}
            assert join_cell_words_html(text, words, [tags.get(w[0]) for w in words]) == html


class TestPlaceOnThePage:
    def test_the_padded_box_keeps_its_margin_and_stays_on_the_page(self):
        assert padded_table_box([100, 200, 900, 600], (500, 1000)) == (92.0, 196.0, 908.0, 604.0)
        assert padded_table_box([2, 0, 999, 1000], (500, 1000)) == (0.0, 0.0, 1000.0, 1000.0)

    @pytest.mark.parametrize("turn", [-1, 0, 1])
    def test_boxes_and_words_of_a_turned_table_meet(self, turn):
        table = (100.0, 200.0, 900.0, 600.0)
        printed = (300.0, 250.0, 500.0, 450.0)
        # The model sees the turned page and gives shares of it.
        _, *seen = _turn(("", *printed), turn) if turn else ("", *printed)
        on_page = TableObject(1, 0.9, *(v / 1000.0 for v in seen))
        [found] = objects_in_table([on_page], table, turn)
        [word] = normalize_words_to_crop([("a", *seen)], table, turn)
        assert found[2:] == pytest.approx(word[1:])
        assert found[:2] == (1, 0.9)

    def test_only_objects_that_lie_mostly_in_the_table_belong_to_it(self):
        table = (0.0, 0.0, 1000.0, 500.0)
        inside = TableObject(2, 0.9, 0.1, 0.38, 0.9, 0.58)  # 60% of it
        other_table = TableObject(2, 0.9, 0.1, 0.41, 0.9, 0.61)  # 45%
        empty = TableObject(2, 0.9, 0.1, 0.30, 0.1, 0.30)
        found = objects_in_table([inside, other_table, empty], table)
        assert [round(o.y0, 6) for o in found] == [0.76]


_A = ["A", "12.5", "0.02"]
_C = ["C", "18.3", "0.12"]


class TestRowsOfPrintedLines:
    """Each line is (y, texts), a text for each column; rows are the model's boxes."""

    @staticmethod
    def _table(lines, rows, *, header=0.1, height=0.04, missed_columns=(), unsure_columns=()):
        """The table that is read from *lines* with boxes of the model for *rows* and the *header*."""
        header = header if isinstance(header, tuple) else (0.0, header)
        n = len(lines[0][1])
        found = [i for i in range(n) if i not in missed_columns]
        dets = [(1, 0.99, (i / n, 0.0, (i + 1) / n, 1.0)) for i in found]
        dets += [
            (1, 0.2 + i / 100, (x0, 0.0, x1, 1.0)) for i, (x0, x1) in enumerate(unsure_columns)
        ]
        dets += [(2, 0.99, (0.0, top, 1.0, bottom)) for top, bottom in rows]
        dets.append((3, 0.99, (0.0, header[0], 1.0, header[1])))
        words = [
            (text, (col + 0.1) / n, y, (col + 0.6) / n, y + height)
            for y, texts in lines
            for col, text in enumerate(texts)
            if text
        ]
        return decode_table_objects(table_objects(dets), words).rebuilt

    def _read(self, lines, rows, **kwargs):
        return self._table(lines, rows, **kwargs).grid

    def test_two_printed_rows_in_one_box_are_divided(self):
        lines = [
            (0.02, ["Group", "Mean", "p"]),
            (0.12, ["A", "12.5", "0.02"]),
            (0.22, ["B", "15.1", "0.04"]),
            (0.32, ["C", "18.3", "0.12"]),
            (0.42, ["D", "19.8", "0.31"]),
        ]
        rows = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.4), (0.4, 0.5)]
        assert self._read(lines, rows) == [texts for _, texts in lines]

    def test_a_line_belongs_to_the_box_that_it_lies_in(self):
        # The middle of the third line is nearer to the thin row below than to its own box.
        lines = [
            (0.02, ["Group", "Mean", "p"]),
            (0.12, ["A", "12.5", "0.02"]),
            (0.25, ["B", "15.1", "0.04"]),
            (0.31, ["C", "18.3", "0.12"]),
            (0.42, ["D", "19.8", "0.31"]),
            (0.52, ["E", "20.4", "0.44"]),
        ]
        rows = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.35), (0.4, 0.5), (0.5, 0.6)]
        assert self._read(lines, rows) == [texts for _, texts in lines]

    def test_a_cell_with_two_values_on_purpose_stays_one(self):
        # Every row has the mean and, below it, the median.
        lines = [
            (0.02, ["Group", "Score", "p"]),
            (0.12, ["Age", "12.5", "0.02"]),
            (0.18, ["(years)", "13.0", ""]),
            (0.32, ["Weight", "70.1", "0.04"]),
            (0.38, ["(kg)", "69.0", ""]),
        ]
        rows = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.5)]
        grid = self._read(lines, rows)
        assert grid[1:] == [
            ["Age (years)", "12.5 13.0", "0.02"],
            ["Weight (kg)", "70.1 69.0", "0.04"],
        ]

    @pytest.mark.parametrize(
        ("women", "men", "divided"),
        [
            # Whatever the number of decimals.
            ([("Women", "9 (45.5)")], [("Men", "10 (50)")], True),
            # More lines of the lower row: a p-value, a second line of the name.
            ([("Women", "9 (45)"), ("", "0.02")], [("Men", "10 (50)"), ("", "0.04")], True),
            ([("Women", "9 (45)"), ("in all", "(1.2)")], [("Men", "10 (50)")], True),
            # Other numbers below: a p-value and its estimate.
            ([("Women", "0.027")], [("Men", "0.638")], False),
            # The names go on.
            ([("women", "9 (45)")], [("(men)", "10 (50)")], False),
            # The numbers stand beside the heading, a line above their names.
            ([("Low", "9 (45)"), ("High", "")], [("Low", "10 (50)"), ("High", "")], False),
            ([("Women", "9 (45)"), ("65-74", "")], [("Men", "10 (50)"), ("65-74", "")], False),
            # One box of two is not enough.
            ([("Women", "9 (45)")], [("Men", "0.638")], False),
            ([("Women", "9 (45)")], [("men", "10 (50)")], False),
            ([("Women", "9 (45)")], [("Low", "10 (50)"), ("High", "")], False),
        ],
    )
    def test_boxes_with_rows_of_their_own_are_divided(self, women, men, divided):
        boxes = [[("Young", "11 (55)"), *women], [("Old", "6 (30)"), *men]]
        lines = [(0.02, ["Group", "n (%)"])]
        for top, box in zip((0.12, 0.32), boxes, strict=True):
            lines += [(top + 0.06 * i, list(texts)) for i, texts in enumerate(box)]
        grid = self._read(lines, [(0.0, 0.1), (0.1, 0.3), (0.3, 0.5)])
        names = [row[0] for row in grid[1:]]
        if divided:
            assert names[0::2] == ["Young", "Old"]
            assert [row[1][:2] for row in grid[1:]] == ["11", "9 ", "6 ", "10"]
        else:
            assert names == [" ".join(name for name, _ in box) for box in boxes]

    @pytest.mark.parametrize("name", ["", "2018 [35]", "et al."])
    def test_a_box_whose_lines_have_no_name_of_their_own_stays_one_row(self, name):
        # A list of studies with the sample size and, below it, the mean age.
        lines = [
            (0.02, ["Study", "Country", "Sample"]),
            (0.12, ["Kumar", "India", "135"]),
            (0.18, [name, "Low income", "60"]),
            (0.32, ["Park", "Korea", "3615"]),
            (0.38, [name, "High income", "72.5"]),
        ]
        rows = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.5)]
        assert self._read(lines, rows)[1:] == [
            [f"Kumar {name}".strip(), "India Low income", "135 60"],
            [f"Park {name}".strip(), "Korea High income", "3615 72.5"],
        ]

    @pytest.mark.parametrize(
        ("second", "joined"),
        [
            (["(years)", "(4.1)", ""], ["Age (years)", "12.5 (4.1)", "0.02"]),
            (["(years)", "P = 0.3", ""], ["Age (years)", "12.5 P = 0.3", "0.02"]),
            (["", "14.8", ""], ["Age", "12.5 14.8", "0.02"]),
            (["", "0.31", "***"], ["Age", "12.5 0.31", "0.02 ***"]),
        ],
    )
    def test_the_second_line_of_a_row_stays_with_it(self, second, joined):
        # An interval in brackets, a p-value, and a line without a name of its own.
        lines = [
            (0.02, ["Group", "Score", "p"]),
            (0.12, ["Age", "12.5", "0.02"]),
            (0.18, second),
            (0.32, ["B", "15.1", "0.04"]),
            (0.42, ["C", "18.3", "0.12"]),
            (0.52, ["D", "19.8", "0.31"]),
        ]
        rows = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6)]
        assert self._read(lines, rows)[1] == joined

    def test_the_rest_of_a_value_that_breaks_after_a_sign_stays_with_it(self):
        lines = [
            (0.02, ["Group", "Score", "p"]),
            (0.12, ["Peak", "868.8 ±", "0.02"]),
            (0.18, ["power", "85.8", ""]),
            (0.32, ["B", "15.1", "0.04"]),
            (0.42, ["C", "18.3", "0.12"]),
            (0.52, ["D", "19.8", "0.31"]),
        ]
        rows = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6)]
        assert self._read(lines, rows)[1] == ["Peak power", "868.8 ± 85.8", "0.02"]

    def test_a_header_of_two_lines_is_not_divided(self):
        lines = [
            (0.02, ["Year", "2019", "2020"]),
            (0.08, ["n", "120", "130"]),
            (0.22, ["A", "12.5", "14.8"]),
            (0.32, ["B", "15.1", "16.2"]),
            (0.42, ["C", "18.3", "19.4"]),
            (0.52, ["D", "19.8", "20.1"]),
        ]
        rows = [(0.0, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6)]
        assert self._read(lines, rows, header=0.2)[0] == ["Year n", "2019 120", "2020 130"]

    @pytest.mark.parametrize(
        ("header", "read"),
        [
            # The model's box is right about years and other numbers in a header,
            (0.2, 2),
            # also when it ends above the names, unless these are the first group of the rows,
            (0.1, 1),
            # but a row of numbers with a name is data.
            (0.3, 2),
            (0.5, 2),
        ],
    )
    def test_numbers_in_the_header(self, header, read):
        lines = [
            (0.02, ["", "Women", "Men"]),
            (0.12, ["", "2019", "2020"]),
            (0.22, ["A", "12.5", "14.8"]),
            (0.32, ["B", "15.1", "16.2"]),
            (0.42, ["C", "18.3", "19.4"]),
        ]
        rows = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5)]
        assert self._table(lines, rows, header=header).header_rows == read
        # The name can stand in the first of several rows.
        lines[3] = (0.32, ["", "15.1", "16.2"])
        assert self._table(lines, rows, header=header).header_rows == read

    @pytest.mark.parametrize(
        ("second", "read"),
        [
            (["", "lnTIS", "THEIL"], 2),
            (["Outcome", "lnTIS", "THEIL"], 1),  # it can be a row of data
            (["", "lnTIS", ""], 1),
            (["", "year 1", "year 2"], 1),
        ],
    )
    def test_the_header_goes_on_with_a_row_that_only_names_columns(self, second, read):
        lines = [
            (0.02, ["", "OLS", "GMM"]),
            (0.12, second),
            (0.22, ["Age", "12.5", "14.8"]),
            (0.32, ["", "(0.46)", "(0.33)"]),
        ]
        rows = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4)]
        assert self._table(lines, rows).header_rows == read
        # Column numbers name nothing, so the names stand below them.
        lines[0] = (0.02, ["", "(1)", "(2)"])
        assert self._table(lines, rows).header_rows == (2 if read == 2 or second[0] else 1)
        # Without numbers below it the row is one of the table's texts.
        words = [(y, [text and "text" for text in texts]) for y, texts in lines[2:]]
        assert self._table([*lines[:2], *words], rows).header_rows == 1

    @pytest.mark.parametrize(
        ("first", "names", "read"),
        [
            # A column without a name shows that the header goes on.
            (["", "Diabetes", ""], ["Age", "uOR (95% CI)", "aOR (95 CI)"], 2),
            (["", "Diabetes", ""], ["Age", "uOR (99.9%-CI)", "aOR"], 2),
            (["", "Diabetes", ""], ["Age", "uOR 95", "aOR"], 1),
            (["", "Diabetes", "Stroke"], ["Age", "uOR (95% CI)", "aOR (95% CI)"], 1),
        ],
    )
    def test_the_header_goes_on_until_every_column_has_a_name(self, first, names, read):
        lines = [
            (0.02, first),
            (0.12, names),
            (0.22, ["Women", "", ""]),  # a heading, not the first row with numbers
            (0.32, ["15-24", "2.69", "1.83"]),
            (0.42, ["25-34", "9.63", "6.94"]),
        ]
        rows = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5)]
        assert self._table(lines, rows).header_rows == read

    @pytest.mark.parametrize(
        ("texts", "header", "read"),
        [
            ([["A", "12.5"]], 0.1, 0),
            ([["Group", "Mean"], ["A", "12.5"]], 0.1, 1),
            ([["Group", ""], ["", "Mean"], ["A", "12.5"]], 0.1, 2),
            # A row counts when more than half of it lies in the model's header.
            ([["Group", ""], ["", "year 1"], ["A", "12.5"]], 0.16, 2),
            ([["Group", ""], ["", "year 1"], ["A", "12.5"]], 0.14, 1),
        ],
    )
    def test_the_header_of_a_small_table(self, texts, header, read):
        lines = [(0.1 * n + 0.02, row) for n, row in enumerate(texts)]
        rows = [(0.1 * n, 0.1 * n + 0.1) for n in range(len(texts))]
        assert self._table(lines, rows, header=header).header_rows == read

    def test_a_row_that_the_model_missed_is_added(self):
        lines = [
            (0.02, ["Group", "Mean", "p"]),
            (0.12, ["A", "12.5", "0.02"]),
            (0.22, ["B with a", "15.1", "0.04"]),
            (0.34, ["long name", "", ""]),
            (0.42, ["C", "18.3", "0.12"]),
            (0.52, ["D", "19.8", "0.31"]),
        ]
        rows = [(0.0, 0.1), (0.1, 0.2), (0.4, 0.5)]
        assert self._read(lines, rows)[1:] == [
            ["A", "12.5", "0.02"],
            ["B with a long name", "15.1", "0.04"],
            ["C", "18.3", "0.12"],
            ["D", "19.8", "0.31"],
        ]

    def _between(self, *lines, header=0.0):
        """The rows that are read when the model has a box for the first and the last line only."""
        placed = [(0.02 + 0.1 * n, texts) for n, texts in enumerate(lines)]
        last = 0.1 * len(lines)
        return self._read(placed, [(0.0, 0.1), (last - 0.1, last)], header=header)

    @pytest.mark.parametrize(
        ("between", "last", "read"),
        [
            # A heading of one line, one of two lines, a line of standard errors, one of dashes.
            ([["Duration", "", ""]], _C, [_A, ["Duration", "", ""], _C]),
            ([["Sex", "", ""]], ["male", "9", "1"], [_A, ["Sex", "", ""], ["male", "9", "1"]]),
            (
                [["Duration", "", ""], ["(weeks)", "", ""]],
                _C,
                [_A, ["Duration (weeks)", "", ""], _C],
            ),
            ([["", "(0.5)", "(0.01)"]], _C, [_A, ["", "(0.5)", "(0.01)"], _C]),
            ([["", "(0.5)", ""]], _C, [_A, ["", "(0.5)", ""], _C]),
            ([["B", "-", "-"]], _C, [_A, ["B", "-", "-"], _C]),
            # The rest of the row above: a bracket, a small letter, some of its columns.
            ([["(all)", "", ""]], _C, [["A (all)", "12.5", "0.02"], _C]),
            ([["(all)", "", ""], ["(new)", "", ""]], _C, [["A (all) (new)", "12.5", "0.02"], _C]),
            (
                [["(all)", "", ""]],
                ["(new)", "", ""],
                [["A (all)", "12.5", "0.02"], ["(new)", "", ""]],
            ),
            ([["and B", "", ""]], _C, [["A and B", "12.5", "0.02"], _C]),
            ([["", "Low", ""]], _C, [["A", "12.5 Low", "0.02"], _C]),
            ([["Low", "", "(n = 5)"]], _C, [["A Low", "12.5", "0.02 (n = 5)"], _C]),
            # A row of its own although a text starts with a small letter or a bracket.
            ([["B", "in part", ""]], _C, [_A, ["B", "in part", ""], _C]),
            ([["B", "High", "(low)"]], _C, [_A, ["B", "High", "(low)"], _C]),
            ([["", "Low", "0.04"]], _C, [_A, ["", "Low", "0.04"], _C]),
            # The start of the row below: a hyphen, an open bracket, some of its columns.
            ([["Con-", "", ""]], ["trol", "9", "1"], [_A, ["Control", "9", "1"]]),
            (
                [["Con-", "", ""], ["trol (US", "", ""]],
                ["Dollar)", "9", "1"],
                [_A, ["Control (US Dollar)", "9", "1"]],
            ),
            ([["Cost (US", "", ""]], ["Dollar)", "9", "1"], [_A, ["Cost (US Dollar)", "9", "1"]]),
            ([["C", "High", "0.12"]], ["", "Low", ""], [_A, ["C", "High Low", "0.12"]]),
            # All three.
            (
                [["(all)", "", ""], ["Duration", "", ""], ["Con-", "", ""]],
                ["trol", "9", "1"],
                [["A (all)", "12.5", "0.02"], ["Duration", "", ""], ["Control", "9", "1"]],
            ),
        ],
    )
    def test_a_line_between_two_rows(self, between, last, read):
        assert self._between(_A, *between, last) == read

    def test_lines_between_two_rows_of_other_tables(self):
        # The same columns twice are two rows.
        lines = [["", "Any", "All"], ["", "Yes", "No"], _C]
        assert self._between(*lines) == lines
        # So are the same brackets.
        lines = [["A", "High", "(n = 7)"], ["B", "", "(n = 5)"], _C]
        assert self._between(*lines) == lines
        # And a name below a row without one.
        lines = [["", "(0.5)", "(0.01)"], ["Duration", "", ""], _C]
        assert self._between(*lines) == lines
        lines = [["A"], ["Duration"], ["(weeks)"], ["C"]]
        assert self._between(*lines) == [["A"], ["Duration (weeks)"], ["C"]]
        # The model has a row below the last line.
        lines = [(0.02, _A), (0.12, ["Duration", "", ""])]
        assert self._read(lines, [(0.0, 0.1), (0.3, 0.4)], header=0.0) == [t for _, t in lines]

    def test_texts_in_empty_columns_go_on(self):
        lines = [["Dose", "", ""], ["", "12.5", "0.02"], _C]
        assert self._between(*lines) == [["Dose", "12.5", "0.02"], _C]
        # But not when the row above has other texts in these columns.
        lines = [["B", "15.1", "0.04"], ["with a long name", "", ""], ["", "18.3", "0.12"], _C]
        placed = [(0.02 + 0.1 * n, texts) for n, texts in enumerate(lines)]
        read = [["B with a long name", "15.1", "0.04"], *lines[2:]]
        assert self._read(placed, [(0.0, 0.2), (0.3, 0.4)], header=0.0) == read
        assert self._between(_A, *lines) == [_A, *read]
        # Nor in a row that has a text for them in its next line.
        lines = [_A, ["B", "High", ""], ["", "", "0.04"], ["C", "Low", ""]]
        placed = [(0.02 + 0.1 * n, texts) for n, texts in enumerate(lines)]
        read = [_A, ["B", "High", ""], ["C", "Low", "0.04"]]
        assert self._read(placed, [(0.0, 0.1), (0.2, 0.4)], header=0.0) == read

    @pytest.mark.parametrize(
        ("rows", "goes_on"),
        [
            # The model joins such numbers with those above them, or gives them a row, or both.
            ([(0.0, 0.2), (0.2, 0.3), (0.3, 0.4)], True),
            ([(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4)], False),
            ([(0.0, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5)], False),
        ],
    )
    def test_numbers_in_brackets_stand_as_in_the_other_rows(self, rows, goes_on):
        lines = [_A, ["", "[1.5]", "[0.01]"], ["(weeks)", "", ""], _C, ["", "(1.7)", "(0.02)"]]
        lines += [["D", "19.8", "0.31"], ["", "(1.9)", "(0.03)"], ["E", "20.2", "0.44"]]
        placed = [(0.02 + 0.1 * n, texts) for n, texts in enumerate(lines)]
        read = self._read(placed, [*rows, (0.5, 0.6), (0.7, 0.8)], header=0.0)
        joined = [["D", "19.8 (1.9)", "0.31 (0.03)"]]
        assert read[-3:-1][-1:] == (joined if goes_on else lines[6:7])
        assert read[-1] == lines[-1]

    def test_the_header_does_not_go_on_in_the_first_row(self):
        # A header that a page repeats is dropped, and with it all words that stand in it.
        header = ["Group", "Mean", "p"]
        read = self._between(header, ["Con-", "", ""], ["trol", "9", "1"], header=0.1)
        assert read == [header, ["Control", "9", "1"]]
        read = self._between(header, ["(all)", "", ""], _C, header=0.1)
        assert read == [header, ["(all)", "", ""], _C]

    def test_words_far_from_the_table_are_kept_in_the_note(self):
        lines = [
            (0.02, ["Appendix", "", ""]),
            (0.32, ["Group", "Mean", "p"]),
            (0.42, _A),
            (0.52, _C),
        ]
        rows = [(0.3, 0.4), (0.4, 0.5), (0.5, 0.6)]
        read = self._read(lines, rows, header=(0.3, 0.4))
        assert read == [*(t for _, t in lines[1:]), ["Appendix"] * 3]

    @pytest.mark.parametrize(
        ("last", "is_row"),
        [(["", "12", ""], True), (["", "", "12"], True), (["12", "", ""], False)],
    )
    def test_a_number_below_the_last_row(self, last, is_row):
        # In the first column it is the number of the page.
        lines = [(0.02, ["Group", "Mean", "p"]), (0.12, _A), (0.22, _C), (0.32, last)]
        read = self._read(lines, [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3)])
        assert read[3:] == [last if is_row else ["12"] * 3]

    def test_a_merged_cell_outside_the_rows_is_ignored(self):
        dets = [(1, 0.99, (0.0, 0.0, 0.5, 1.0)), (1, 0.99, (0.5, 0.0, 1.0, 1.0))]
        dets += [(2, 0.99, (0.0, top, 1.0, top + 0.2)) for top in (0.2, 0.4)]
        dets.append((5, 0.99, (0.0, 0.7, 1.0, 0.9)))
        words = [
            (text, x, top + 0.05, x + 0.1, top + 0.15)
            for top, texts in ((0.2, ("A", "12.5")), (0.4, ("C", "18.3")))
            for x, text in zip((0.1, 0.6), texts, strict=True)
        ]
        grid = decode_table_objects(table_objects(dets), words).rebuilt.grid
        assert grid == [["A", "12.5"], ["C", "18.3"]]

    def test_names_of_columns_without_a_row_are_the_header(self):
        lines = [
            (0.12, ["", "Mean", ""]),
            (0.15, ["Group", "", "p"]),
            (0.18, ["", "(SD)", ""]),
            (0.32, ["Duration", "", ""]),
            (0.42, _A),
            (0.52, _C),
        ]
        table = self._table(lines, [(0.4, 0.5), (0.5, 0.6)], header=(0.1, 0.24))
        assert table.grid == [["Group", "Mean (SD)", "p"], ["Duration", "", ""], _A, _C]
        assert table.html.count("<th>") == 3

    @pytest.mark.parametrize(
        ("header", "last", "is_list"),
        # Not below a header, nor when a number leaves fewer than two thirds as entries.
        [(0.0, "Interval", True), (0.1, "Interval", False), (0.0, "0.95", False)],
    )
    def test_each_entry_of_a_list_is_a_row(self, header, last, is_list):
        # Among them a title, a text and a name of two lines, and a name with a small letter.
        entries = [["Names", ""], ["AIC", "Akaike"], ["", "criterion"], ["aBIC", "adjusted"]]
        entries += [["(new)", "one"], ["BIC", "Bayesian"], ["CI", last], ["SD", "Deviation"]]
        entries += [["SE", "Error"], ["RR", "Risk"], ["OR", "Odds"], ["HR", "Hazard"]]
        # A second line can stand nearer to the entry below it.
        lines = [(0.02 + 0.08 * n + 0.02 * (n == 2), entry) for n, entry in enumerate(entries)]
        read = self._read(lines, [(0.0, 0.08), (0.08, 1.0)], header=header)
        if is_list:
            joined = [["AIC", "Akaike criterion"], ["aBIC (new)", "adjusted one"]]
            assert read == [entries[0], *joined, *entries[5:]]
        else:
            assert len(read) == 2

    def test_a_list_can_explain_its_names_in_small_letters(self):
        entries = [["AIC", "akaike criterion"], ["CI", "interval"], ["OR", "odds ratio"]]
        lines = [(0.1 * n + 0.02, entry) for n, entry in enumerate(entries)]
        assert self._read(lines, [(0.0, 1.0)], header=0.0) == entries

    def test_a_bracket_that_closes_in_the_next_row_joins_them(self):
        # The model takes each line of the long intervals for a row. The short ones stand between.
        lines = [
            (0.02, ["Call", "Plain", "Contrast", "Other"]),
            (0.12, ["", "13.6 (8.5–", "28.3 (23.3–", ""]),
            (0.15, ["Urgent", "", "", "4.4 (1.2–5.1)"]),
            (0.18, ["", "18.7)", "33.3)", ""]),
            (0.32, ["Planned (by", "3.2 (0.7–", "21.2 (11.7–", "6.6 (2.1–8.4)"]),
            (0.38, ["phone)", "12.1)", "30.8)", ""]),
            (0.52, ["Late", "2.7 (0.9–4.4)", "17.1 (7.6–22.3)", "NA"]),
        ]
        rows = [(0.0, 0.1), (0.1, 0.17), (0.17, 0.3), (0.3, 0.37), (0.37, 0.5), (0.5, 0.6)]
        assert self._read(lines, rows) == [
            lines[0][1],
            ["Urgent", "13.6 (8.5– 18.7)", "28.3 (23.3– 33.3)", "4.4 (1.2–5.1)"],
            ["Planned (by phone)", "3.2 (0.7– 12.1)", "21.2 (11.7– 30.8)", "6.6 (2.1–8.4)"],
            lines[-1][1],
        ]

    def _read_rows(self, *rows):
        """The rows that are read below a header; each is given with the lines in its box."""
        rows = ([["Name", "Group", "Mean"]], *rows)
        ends = list(accumulate(map(len, rows), initial=0))
        lines = [(0.005 + n / 20, line) for n, line in enumerate(chain.from_iterable(rows))]
        boxes = [(top / 20, bottom / 20) for top, bottom in pairwise(ends)]
        return self._read(lines, boxes, header=0.05)[1:]

    @pytest.mark.parametrize(
        "rows",
        [
            [[["Boys", "all", "5.1 [4.0–"]], [["", "", "6.0]"]]],
            [[["Team (led by", "", "12"]], [["Smith)", "", ""]]],
            # A number above or below a text is not a number in both rows.
            [[["Cost (in", "all", "over"]], [["euros)", "", "15.4"]]],
            [[["Age (in", "all", "12.1"]], [["years)", "", "or more"]]],
            # The end of the bracket is not all that a box holds.
            [[["", "", "12.1 (3–"]], [["Age", "all", "15)"]]],
            [[["Age", "all", "12.1 (3–"]], [["", "", "15)"], ["(years)", "", ""]]],
            [[["", "", "12.1 (3–"], ["Age", "all", ""]], [["", "", "15)"]]],
            # The name goes on over three rows, the interval over two.
            [[["Sent (by", "", "3.2 (1–"]], [["mail or", "", "12.1)"]], [["phone)", "", ""]]],
            # The second row opens a bracket, too.
            [[["", "", "5.1 (4–"]], [["", "", "6), 7 (5–"]], [["", "", "9)"]]],
        ],
    )
    def test_the_rest_of_a_text_in_brackets_is_no_row(self, rows):
        columns = zip(*chain.from_iterable(rows), strict=True)
        joined = [" ".join(filter(None, texts)) for texts in columns]
        last = ["Total", "all", "13.3"]
        assert self._read_rows(*rows, [last]) == [joined, last]

    @pytest.mark.parametrize(
        "rows",
        [
            # The name in brackets belongs to a merged cell beside two rows.
            [[["Score (of", "boys", "12.1"]], [["nine items)", "girls", "15.4"]]],
            [[["Theme (in", "Too little time", ""]], [["our words)", "No quiet room", ""]]],
            # The bracket ends in the same line, in the next column, or in the same row.
            [[["Survey (at the", "end) for all", ""]], [["1) staff", "", "4.4"]]],
            [[["Age (years)", "all", "12.1"]], [["1) boys", "", ""]]],
            [[["Age [years]", "all", "12.1"]], [["1] boys", "", ""]]],
            [[["Age (in", "all", "12.1"], ["years)", "", ""]], [["1) boys", "", ""]]],
            # The second row has brackets of its own.
            [[["Score (of", "all", "12.1"]], [["(new) items", "", ""]]],
            [[["Score (of", "all", "12.1"]], [["items (in", "", ""], ["all)", "", ""]]],
        ],
    )
    def test_other_rows_with_brackets_stay_apart(self, rows):
        assert len(self._read_rows(*rows, [["Total", "all", "13.3"]])) == 3

    def test_a_line_over_the_end_of_the_header_belongs_to_it(self):
        lines = [
            (0.02, ["Group", "2019"]),
            (0.075, ["(sent in)", "2020"]),
            (0.12, ["Boys", "12.1"]),
            (0.22, ["Girls", "15.4"]),
        ]
        rows = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3)]
        assert self._read(lines, rows)[0] == ["Group (sent in)", "2019 2020"]

    def test_a_box_without_a_line_is_not_between_two_rows(self):
        # The model finds a row twice, the second time as a small part of the first.
        lines = [
            (0.02, ["Group", "Answers"]),
            (0.12, ["Boys", "how often"]),
            (0.22, ["", "(never, seldom,"]),
            (0.32, ["", "often)"]),
            (0.42, ["Girls", "how often"]),
        ]
        rows = [(0.0, 0.1), (0.1, 0.3), (0.21, 0.28), (0.3, 0.4), (0.4, 0.5)]
        assert self._read(lines, rows) == [
            lines[0][1],
            ["Boys", "how often (never, seldom, often)"],
            lines[-1][1],
        ]

    def test_a_bracket_joins_no_rows_of_the_header(self):
        lines = [
            (0.02, ["Group", "Mean (95%"]),
            (0.12, ["", "interval)"]),
            (0.22, ["Boys", "5.1 (4.0–6.0)"]),
            (0.32, ["Girls", "4.2 (3.1–5.5)"]),
        ]
        table = self._table(lines, [(n / 10, (n + 1) / 10) for n in range(4)], header=0.2)
        assert table.grid == [texts for _, texts in lines]
        assert table.header_rows == 2

    def test_a_blank_word_is_no_text(self):
        texts = [["AIC", "Akaike"], [" ", "criterion"], ["CI", "Interval"], ["OR", "Odds"]]
        lines = [(0.02 + 0.1 * n, line) for n, line in enumerate(texts)]
        read = self._read(lines, [(0.0, 0.4)], header=0.0)
        assert [[text.strip() for text in row] for row in read] == [
            ["AIC", "Akaike criterion"],
            *texts[2:],
        ]

    def test_a_text_in_one_column_is_no_list(self):
        lines = [(0.02 + 0.1 * n, [f"Line {n}"]) for n in range(6)]
        assert len(self._read(lines, [(0.0, 0.3), (0.3, 0.6)], header=0.0)) == 2

    @pytest.mark.parametrize("missed", [0, 1, 2, 3])
    def test_a_column_that_the_model_missed_is_added(self, missed):
        lines = [
            (0.02, ["Place", "Kind", "Mean", "p"]),
            (0.12, ["Amusement", "Playground", "12.5", "0.02"]),
            (0.22, ["", "Beach", "15.1", "0.04"]),
            (0.32, ["Work", "Office", "18.3", ""]),
            (0.42, ["", "", "19.8", ""]),
            (0.52, ["", "", "20.4", ""]),
        ]
        rows = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6)]
        assert self._read(lines, rows, missed_columns=[missed]) == [texts for _, texts in lines]

    def test_an_unsure_column_fills_a_gap(self):
        # A long text has many lines, and its number and name only one.
        lines = [
            (0.02, ["No.", "Study", "Findings"]),
            (0.12, ["1", "Ames", "Fewer"]),
            *((0.17 + 0.05 * n, ["", "", f"text {n}"]) for n in range(6)),
        ]
        rows = [(0.0, 0.1), (0.1, 0.5)]
        findings = "Fewer text 0 text 1 text 2 text 3 text 4 text 5"
        third = 1 / 3
        read = self._read(
            lines, rows, missed_columns=[0, 1], unsure_columns=[(third, 2 * third), (0.0, third)]
        )
        assert read == [["No.", "Study", "Findings"], ["1", "Ames", findings]]
        # The surest first, and that is the last one in _table().
        unsure = [(0.0, 0.65), (third, 2 * third), (0.0, third)]
        read = self._read(lines, rows, missed_columns=[0, 1], unsure_columns=unsure)
        assert read == [["No.", "Study", "Findings"], ["1", "Ames", findings]]
        # Not one that lies over a sure one, nor one without words of its own.
        unsure = [(0.0, 0.5), (0.27, third), (0.6, 0.7), (0.55, 0.66)]
        read = self._read(lines, rows, missed_columns=[1], unsure_columns=unsure)
        assert read == [["No. Study", "Findings"], ["1 Ames", findings]]
        # Two words without a name reach over from the text on their left, three do not.
        for count, columns in ((2, 2), (3, 3)):
            lines = [(0.02, ["Risk", "", "Findings"])]
            lines += [(0.12 + 0.05 * n, ["", "or" * (n < count), f"text {n}"]) for n in range(6)]
            read = self._read(lines, rows, missed_columns=[1], unsure_columns=[(third, 2 * third)])
            assert len(read[0]) == columns

    def test_an_unsure_column_with_a_name_can_be_empty(self):
        lines = [
            (0.02, ["Study", "Mean", "Notes"]),
            (0.12, ["Ames", "1.5", ""]),
            (0.22, ["Bell", "2.5", ""]),
        ]
        rows = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3)]
        read = self._read(lines, rows, missed_columns=[2], unsure_columns=[(2 / 3, 1.0)])
        assert read == [texts for _, texts in lines]

    @pytest.mark.parametrize("between", [["Beach", "", "", "", ""], ["—", "—", "—", "—", "—"]])
    def test_a_few_words_or_signs_between_two_columns_are_not_a_column(self, between):
        lines = [(0.02, ["Place", "", "Mean"])]
        lines += [(0.12 + 0.1 * n, [f"Place {n}", t, f"{n}.5"]) for n, t in enumerate(between)]
        rows = [(0.1 * n, 0.1 * n + 0.1) for n in range(6)]
        assert {len(row) for row in self._read(lines, rows, missed_columns=[1])} == {2}

    def test_words_that_reach_into_a_gap_make_no_column(self):
        columns = [(0.0, 0.25), (0.5, 0.75), (0.75, 1.0)]
        dets = [(1, 0.99, (x0, 0.0, x1, 1.0)) for x0, x1 in columns]
        dets += [(2, 0.99, (0.0, n / 10, 1.0, (n + 1) / 10)) for n in range(5)]
        words = [
            (text, x0, n / 10 + 0.02, x1, n / 10 + 0.06)
            for n in range(5)
            for text, x0, x1 in (("Patients", 0.02, 0.2), ("treated", 0.22, 0.35))
            + (("12", 0.6, 0.65), ("15", 0.8, 0.85))
        ]
        grid = decode_table_objects(table_objects(dets), words).rebuilt.grid
        assert grid == [["Patients treated", "12", "15"]] * 5

    @pytest.mark.parametrize("missed", [0, 1])
    def test_a_note_below_the_table_stands_in_a_row_of_its_own(self, missed):
        lines = [
            (0.02, ["Group", "Mean", "SD", "p"]),
            (0.12, ["A", "12.5", "3.1", "0.02"]),
            (0.22, ["B", "15.1", "2.9", "0.04"]),
            (0.32, ["C", "18.3", "2.7", "0.12"]),
            (0.42, ["D", "19.8", "3.3", "0.31"]),
            (0.47, ["Note.", "95", "patients", "in all;"]),
            (0.52, ["SD,", "standard", "devi-", ""]),
            (0.57, ["ation.", "", "", ""]),
        ]
        rows = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.465)]
        table = self._table(lines, rows[: len(rows) - missed])
        note = "Note. 95 patients in all; SD, standard deviation."
        assert table.grid == [*(texts for _, texts in lines[:5]), [note] * 4]
        assert table.html.endswith(f'<tr><td colspan="4">{note}</td></tr></tbody></table>')

    def test_a_row_without_text_is_dropped(self):
        lines = [
            (0.02, ["Group", "Mean", "p"]),
            (0.12, ["A", "12.5", "0.02"]),
            (0.32, ["B", "15.1", "0.04"]),
        ]
        rows = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4)]
        assert self._read(lines, rows) == [texts for _, texts in lines]


class TestWhichReadingIsKept:
    @staticmethod
    def _choice(*, rows=4, cols=3, last_column=4, notes=()):
        """Boxes for the first *rows* and *cols* only, and *last_column* texts in the last column."""
        dets = [(1, 0.99, (c / 3, 0.0, (c + 1) / 3 - 0.2, 1.0)) for c in range(cols)]
        dets += [(2, 0.99, (0.0, r / 4, 1.0, r / 4 + 0.12)) for r in range(rows)]
        words = [
            (f"r{r}c{c}", c / 3, r / 4, c / 3 + 0.1, r / 4 + 0.1)
            for r in range(4)
            for c in range(3)
            if c < 2 or r < last_column
        ]
        return reason_to_keep_text_layer(
            decode_table_objects(table_objects(dets), [*words, *notes])
        )

    def test_the_model_is_trusted_when_it_has_all_words(self):
        assert self._choice() is None

    def test_no_grid(self):
        assert self._choice(rows=0) == "no_grid"
        # One row with everything else below it is no table either, but two rows are one.
        assert self._choice(rows=1) == "no_grid"
        assert self._choice(rows=2) is None

    @pytest.mark.parametrize(("letters", "choice"), [(4, None), (5, "words_lost")])
    def test_a_fifth_of_the_words_can_stand_outside_all_columns(self, letters, choice):
        # Two columns have 32 letters in all, the third has a text of four and this one.
        notes = [("x" * letters, 0.8, 0.0, 0.9, 0.1)]
        assert self._choice(cols=2, last_column=1, notes=notes) == choice

    def test_a_column_that_is_added_loses_no_words(self):
        assert self._choice(cols=2) is None

    def test_a_note_below_the_last_row_is_no_loss(self):
        notes = [("Notes", 0.0, 0.93, 0.2, 0.96), ("on" * 20, 0.0, 0.97, 0.9, 1.0)]
        assert self._choice(notes=notes) is None


class TestDoubtfulTables:
    """Two signs of a hard table make it doubtful. The default table has none."""

    SIGNS = {"row": 0.69, "column": 0.89, "lines": 51, "merged": 4, "words": ("none",)}
    LIMITS = {"row": 0.70, "column": 0.90, "lines": 50, "merged": 3, "words": ()}

    @staticmethod
    def _doubtful(
        *,
        row=0.99,
        column=0.99,
        lines=8,
        merged=0,
        words=(),
        names=(),
        missed_row=None,
        heading=False,
    ):
        """Three columns and *lines* rows: a name, a number (or one of *words*) and 1.5."""
        height = 1 / (lines + 1)
        dets = [
            (1, score, (c / 3, 0.0, (c + 1) / 3, 1.0))
            for c, score in enumerate((0.99, 0.99, column))
        ]
        dets += [
            (2, row if r == lines else 0.99, (0.0, r * height, 1.0, (r + 1) * height))
            for r in range(lines + 1)
            if r != missed_row
        ]
        dets.append((3, 0.99, (0.0, 0.0, 1.0, height)))
        dets += [(5, 0.99, (0.34, r * height, 1.0, (r + 1) * height)) for r in range(3, 3 + merged)]
        texts = [("Item", "Mean", "SD")]
        texts += [
            (
                names[r] if r < len(names) else f"i{r}",
                words[r] if r < len(words) else str(r),
                "" if 2 <= r < 2 + merged else "1.5",
            )
            for r in range(lines)
        ]
        if heading:
            dets.append((4, 0.99, (0.0, height, 1.0, 2 * height)))
            texts[1] = ("Patients", "without", "")
        placed = [
            (text, c / 3 + 0.02, (r + 0.2) * height, c / 3 + 0.2, (r + 0.8) * height)
            for r, cells in enumerate(texts)
            for c, text in enumerate(cells)
            if text
        ]
        prediction = decode_table_objects(table_objects(dets), placed)
        assert prediction.rebuilt is not None
        assert len(prediction.rebuilt.grid) == lines + 1
        assert (prediction.rebuilt.grid[1] == ["Patients without"] * 3) == heading
        return prediction.doubtful

    @pytest.mark.parametrize("one", SIGNS)
    def test_it_takes_two_signs(self, one):
        sign = {one: self.SIGNS[one]}
        assert not self._doubtful(**sign)
        for other in self.SIGNS.keys() - {one}:
            assert self._doubtful(**sign, **{other: self.SIGNS[other]})
            # A value at the limit is no sign.
            assert not self._doubtful(**sign, **{other: self.LIMITS[other]})

    def test_words_count_only_among_numbers(self):
        assert self._doubtful(row=0.69, words=("a",) * 4)
        # Something else: a column of words with a few numbers, an empty cell, the names
        # of the rows, and a heading over the whole width.
        assert not self._doubtful(row=0.69, words=("a",) * 5)
        assert not self._doubtful(row=0.69, words=("",))
        assert not self._doubtful(row=0.69, names=("1", "2", "3", "4", "5", "All"))
        assert not self._doubtful(row=0.69, heading=True)
        # Legitimate missing-value / reference placeholders must not falsely trigger doubtful.
        for placeholder in ("-", "—", "–", "NA", "N/A", "n/a", "ND", "NR", "NS", "Ref."):
            assert not self._doubtful(row=0.69, words=(placeholder,)), placeholder

    def test_an_added_row_or_column_is_an_unsure_one(self):
        assert self._doubtful(column=0.89, missed_row=4)
        dets = [(1, 0.99, (0.0, 0.0, 0.3, 1.0)), (1, 0.99, (0.7, 0.0, 1.0, 1.0))]
        dets += [(2, 0.69, (0.0, r / 4, 1.0, (r + 1) / 4)) for r in range(4)]
        words = [
            (text, x, r / 4 + 0.05, x + 0.1, r / 4 + 0.2)
            for r, texts in enumerate((("Item", "Mean", "SD"), *((n, "2", "1") for n in "abc")))
            for x, text in zip((0.05, 0.45, 0.75), texts, strict=True)
        ]
        assert decode_table_objects(table_objects(dets), words).doubtful
        two_columns = [w for w in words if w[1] != 0.45]
        assert not decode_table_objects(table_objects(dets), two_columns).doubtful

    def test_the_rest_of_an_interval_is_no_unsure_row(self):
        # The model is not sure of the column, nor that "6.0)" is a row. It is none.
        dets = [(1, 0.99, (0.0, 0.0, 0.5, 1.0)), (1, 0.89, (0.5, 0.0, 1.0, 1.0))]
        dets += [
            (2, score, (0.0, r / 4, 1.0, (r + 1) / 4))
            for r, score in enumerate((0.99, 0.99, 0.51, 0.99))
        ]
        dets.append((3, 0.99, (0.0, 0.0, 1.0, 0.25)))
        texts = (("Group", "Mean"), ("Boys", "5.1 (4.0–"), ("", "6.0)"), ("Girls", "7.2 (5.5–8.8)"))
        words = [
            (text, x, r / 4 + 0.05, x + 0.2, r / 4 + 0.2)
            for r, cells in enumerate(texts)
            for x, text in zip((0.05, 0.55), cells, strict=True)
            if text
        ]
        prediction = decode_table_objects(table_objects(dets), words)
        assert prediction.n_rows == 3
        assert not prediction.doubtful

    def test_the_entries_of_a_list_are_sure(self):
        # The model has one row for all, which is not sure, and neither is a column.
        dets = [(1, 0.99, (0.0, 0.0, 0.3, 1.0)), (1, 0.51, (0.3, 0.0, 1.0, 1.0))]
        dets.append((2, 0.51, (0.0, 0.0, 1.0, 1.0)))
        words = [
            (text, x, r / 4 + 0.05, x + 0.1, r / 4 + 0.2)
            for r, texts in enumerate((("AIC", "Akaike"), ("CI", "Interval"), ("OR", "Odds")))
            for x, text in zip((0.05, 0.45), texts, strict=True)
        ]
        prediction = decode_table_objects(table_objects(dets), words)
        assert prediction.n_rows == 3
        assert not prediction.doubtful


class TestPageModel:
    def _recognizer(self, monkeypatch, tmp_path, *, outputs=None, run=None):
        """A recogniser whose ONNX session is a stand-in with the given outputs."""
        model = tmp_path / "model.onnx"
        model.write_bytes(b"stub")
        outputs = outputs or {"logits": ["batch", 300, 16], "boxes": ["batch", 300, 4]}
        session = SimpleNamespace(
            get_outputs=lambda: [SimpleNamespace(name=n, shape=s) for n, s in outputs.items()],
            get_inputs=lambda: [SimpleNamespace(name="images")],
            run=run,
        )
        monkeypatch.setattr(
            "bibr.utils.onnx_providers.create_session", lambda *a, **kw: (session, "cpu")
        )
        return TableRecognizer(model_id=str(model), revision=None)

    def test_another_kind_of_model_is_refused(self, monkeypatch, tmp_path):
        # TATR, the table model up to bibr 0.10.0, has other classes and reads cut-out tables.
        with pytest.raises(ValueError, match="not an AE3-TL page model"):
            self._recognizer(
                monkeypatch,
                tmp_path,
                outputs={"logits": ["batch", 125, 7], "pred_boxes": ["batch", 125, 4]},
            )

    def test_each_page_becomes_a_square_and_its_objects_shares_of_it(self, monkeypatch, tmp_path):
        seen = []

        def run(names, feed):
            assert names == ["logits", "boxes"]
            seen.append(feed["images"])
            logits = np.full((1, 300, 16), -8.0, dtype=np.float32)
            boxes = np.zeros((1, 300, 4), dtype=np.float32)
            boxes[0, 5] = [0.5, 0.25, 0.8, 0.1]
            logits[0, 5, 2] = 3.0  # a row that is also the heading of a group
            logits[0, 5, 4] = 0.5
            logits[0, 6, 2] = -0.1  # just below one half
            logits[0, 8, 1] = -0.1  # a column can still fill a gap,
            logits[0, 9, 1] = -3.0  # but not with a score below 0.1
            logits[0, 7, 10] = 5.0  # a row of a turned table (preserved for turn=0 fallback)
            logits[0, 10, 0] = 5.0  # whole table box (ignored)
            logits[0, 11, 8] = 5.0  # rotated whole table box (ignored)
            logits[0, 12, 14] = 5.0  # rotated caption (ignored)
            return [logits, boxes]

        rec = self._recognizer(monkeypatch, tmp_path, run=run)
        page = Image.new("L", (850, 1100), 255)
        [first, second] = rec.recognize_batch([(page, 0), (page, 0)])
        assert first == second == rec.recognize(page)
        assert [obj.cls for obj in first] == [2, 4, 10, 1]
        assert first[0].score == pytest.approx(0.953, abs=1e-3)
        assert first[0][2:] == pytest.approx((0.1, 0.2, 0.9, 0.3))
        assert all(x.shape == (1, 3, 768, 768) and x.dtype == np.float32 for x in seen)
        assert all(x.min() == x.max() == 1.0 for x in seen)

    @pytest.mark.parametrize(("turn", "corner"), [(0, (0, 0)), (1, (0, -1)), (-1, (-1, 0))])
    def test_a_turned_page_stands_upright_for_the_model(self, turn, corner):
        page = Image.new("RGB", (600, 800), "white")
        page.paste((255, 0, 0), (0, 0, 60, 80))
        pixels = TableRecognizer.preprocess(page, turn)[0]
        assert pixels[:, corner[0], corner[1]].tolist() == [1.0, 0.0, 0.0]
        # The layout's own turn moves the same corner to the same place.
        if turn:
            _, x0, y0, _, _ = _turn(("", 0.0, 0.0, 100.0, 100.0), turn)
            assert (int(y0 > 500), int(x0 > 500)) == (-corner[0], -corner[1])


class TestModelFileAndSettings:
    def test_local_paths_and_a_missing_download(self, tmp_path, monkeypatch):
        assert resolve_table_model_file("", None) is None
        assert resolve_table_model_file(str(tmp_path), None) is None

        plain = tmp_path / "model.onnx"
        plain.write_bytes(b"stub")
        assert resolve_table_model_file(str(tmp_path), None) == plain
        assert resolve_table_model_file(str(plain), None) == plain
        pinned = tmp_path / TSR_MODEL_FILE
        pinned.parent.mkdir()
        pinned.write_bytes(b"stub")
        assert resolve_table_model_file(str(tmp_path), None) == pinned

        from bibr.utils import hf_cache

        monkeypatch.setattr(
            hf_cache,
            "hf_download_or_cached",
            lambda *a, **kw: (_ for _ in ()).throw(OSError("offline")),
        )
        for offline in (True, False):
            monkeypatch.setattr(hf_cache, "hub_offline", lambda offline=offline: offline)
            assert resolve_table_model_file(TSR_DEFAULT_MODEL_ID, "0" * 40) is None

    def test_settings_cache_key_and_dry_run_specs(self, monkeypatch):
        assert OcrOptions().table_specialist == "auto"
        monkeypatch.setenv("OCR_TABLE_SPECIALIST", "off")
        assert OcrOptions().table_specialist == "off"

        fs = SimpleNamespace(content_sha256="abc" * 20, file_hash="abc")
        cfg = RunConfig(ocr_backend="text-layer")
        ident = text_layer_identity()

        s_auto = GlobalSettings()
        s_auto.ocr.table_specialist = "auto"
        s_off = GlobalSettings()
        s_off.ocr.table_specialist = "off"
        s_rev = GlobalSettings()
        s_rev.ocr.table_specialist = "auto"
        s_rev.ocr.table_specialist_revision = "2" * 40
        assert ocr_cache_key(fs, cfg, ident, s_auto) != ocr_cache_key(fs, cfg, ident, s_off)
        assert ocr_cache_key(fs, cfg, ident, s_auto) != ocr_cache_key(fs, cfg, ident, s_rev)

        rcfg = ResolvedRunConfig(
            ocr_backend="text-layer",
            memory_mode="balanced",
            llm_backend="vllm",
            ocr_url=None,
            ocr_model=None,
            ocr_profile=None,
            ocr_summary_model="pdf-text-layer",
        )
        monkeypatch.setattr(Settings.ocr, "table_specialist", "auto")
        specs_on = dict(dry_run._dry_run_model_specs(rcfg, "geom", "ner", needs_ocr=True))
        assert specs_on.get("table specialist (AE3-TL)") == TSR_DEFAULT_MODEL_ID

        monkeypatch.setattr(Settings.ocr, "table_specialist", "off")
        specs_off = dict(dry_run._dry_run_model_specs(rcfg, "geom", "ner", needs_ocr=True))
        assert "table specialist (AE3-TL)" not in specs_off


_BOX = (100.0, 100.0, 900.0, 400.0)
# Columns, rows, the header and a merged header cell, as shares of the table's box.
_ARM = [
    (1, 0.99, (0.00, 0.00, 0.31, 1.00)),
    (1, 0.99, (0.31, 0.00, 0.68, 1.00)),
    (1, 0.99, (0.68, 0.00, 1.00, 1.00)),
    (2, 0.99, (0.00, 0.00, 1.00, 0.15)),
    (2, 0.99, (0.00, 0.15, 1.00, 0.33)),
    (2, 0.99, (0.00, 0.33, 1.00, 0.53)),
    (3, 0.95, (0.00, 0.00, 1.00, 0.33)),
    (5, 0.95, (0.31, 0.00, 1.00, 0.15)),
]
_ARM_GRID = [["", "Arm", "Arm"], ["Var", "Mean", "SD"], ["Age", "30", "4"]]


def _on_page(detections, box=_BOX):
    """Objects as the model gives them: shares of the whole page."""
    x, y, width, height = box[0], box[1], box[2] - box[0], box[3] - box[1]
    return [
        TableObject(
            cls,
            score,
            (x + x0 * width) / 1000.0,
            (y + y0 * height) / 1000.0,
            (x + x1 * width) / 1000.0,
            (y + y1 * height) / 1000.0,
        )
        for cls, score, (x0, y0, x1, y1) in detections
    ]


def _table_region(top=100.0, *, turn=0):
    """A table that the text layer read with one header row; its box starts at *top*."""
    words = [
        ("Arm", 500.0, 10.0, 560.0, 30.0),
        ("Var", 120.0, 60.0, 180.0, 80.0),
        ("Mean", 400.0, 60.0, 480.0, 80.0),
        ("SD", 700.0, 60.0, 740.0, 80.0),
        ("Age", 120.0, 120.0, 180.0, 140.0),
        ("30", 400.0, 120.0, 440.0, 140.0),
        ("4", 700.0, 120.0, 720.0, 140.0),
    ]
    return {
        "label": "table",
        "task_type": "table",
        "bbox_2d": [100, int(top), 900, int(top) + 300],
        "content": "<table><tr><td>Var</td><td>Mean</td><td>SD</td></tr></table>",
        "_native_text_used": True,
        "_text_layer_table": True,
        "_text_layer_kind": "table_rebuilt",
        "_text_layer_table_rows": [["Arm Var", "Mean", "SD"], ["Age", "30", "4"]],
        "_text_layer_table_header_rows": 1,
        "_text_layer_table_tsr_meta": {
            "words_turned": [(t, x0, y0 + top, x1, y1 + top) for t, x0, y0, x1, y1 in words],
            "crop_bbox": [100.0, top, 900.0, top + 300.0],
            "turn": turn,
        },
    }


def _paper(*pages, warnings=()):
    return SimpleNamespace(
        path=Path("paper.pdf"),
        layout_results=[list(regions) for regions in pages],
        page_images=[Image.new("RGB", (600, 800), "white") for _ in pages],
        page_indices=list(range(len(pages))),
        pdf_inspection=SimpleNamespace(
            pages=[SimpleNamespace(index=i, text_layer_ok=True) for i in range(len(pages))]
        ),
        warnings=list(warnings),
    )


def _stage(recognizer):
    resources = SimpleNamespace(ensure_table_tsr=MagicMock(return_value=recognizer))
    return SimpleNamespace(settings=GlobalSettings(), resources=resources, scratch={})


class TestTableStage:
    async def test_a_paper_without_tables_does_not_load_the_model(self):
        ctx = _stage(None)
        text = {"label": "text", "content": "Hello", "_native_text_used": True}
        assert await run_table_specialist(ctx, [_paper([text])]) == set()
        ctx.resources.ensure_table_tsr.assert_not_called()

    async def test_the_models_table_replaces_the_rebuilt_one_and_its_warning(self):
        region = _table_region()
        rebuilt = ProcessingWarning(
            WarningCode.TEXT_LAYER_TABLE_REBUILT,
            "1 table(s) were rebuilt from text-layer glyph positions, not read by an OCR model",
        )
        fs = _paper([region], warnings=[rebuilt])
        ctx = _stage(SimpleNamespace(recognize=lambda page, turn: _on_page(_ARM)))
        assert await run_table_specialist(ctx, [fs]) == set()
        assert region["_text_layer_kind"] == "table_tsr"
        assert region["_tsr_gate"] == "accept"
        assert region["_text_layer_table_header_rows"] == 2
        assert region["_text_layer_table_rows"] == _ARM_GRID
        assert region["_text_layer_table_doubtful"] is False
        assert '<th colspan="2">Arm</th>' in region["content"]
        assert "_text_layer_table_tsr_meta" not in region
        assert not fs.warnings

    async def test_the_stage_says_which_tables_are_doubtful(self):
        unsure = [(cls, 0.55 if cls in (1, 2) else score, box) for cls, score, box in _ARM]
        region = _table_region()
        ctx = _stage(SimpleNamespace(recognize=lambda page, turn: _on_page(unsure)))
        await run_table_specialist(ctx, [_paper([region])])
        assert (region["_text_layer_table_rows"], region["_text_layer_table_doubtful"]) == (
            _ARM_GRID,
            True,
        )

    @pytest.mark.parametrize(
        ("found", "reason"),
        [([], "no_grid"), ([d for d in _ARM if d[:2] != (1, 0.99)] + _ARM[2:3], "words_lost")],
    )
    async def test_a_refused_table_keeps_the_text_layers_reading(self, found, reason):
        region = _table_region()
        before = region["content"]
        ctx = _stage(SimpleNamespace(recognize=lambda page, turn: _on_page(found)))
        # This is a decision, so the paper is complete and can be cached.
        assert await run_table_specialist(ctx, [_paper([region])]) == set()
        assert region["_tsr_gate"] == f"reject:{reason}"
        assert (region["_text_layer_kind"], region["content"]) == ("table_rebuilt", before)
        assert "_text_layer_table_tsr_meta" not in region

    async def test_a_missing_model_leaves_the_paper_incomplete(self):
        fs = _paper([_table_region()])
        assert await run_table_specialist(_stage(None), [fs]) == {id(fs)}

    async def test_the_tables_of_a_page_share_one_run_of_the_model(self):
        both = [*_on_page(_ARM), *_on_page(_ARM, (100.0, 550.0, 900.0, 850.0))]
        rec = SimpleNamespace(
            recognize=MagicMock(return_value=both),
            recognize_batch=MagicMock(side_effect=lambda pages: [both for _ in pages]),
        )
        upper, lower = _table_region(), _table_region(550.0)
        await run_table_specialist(_stage(rec), [_paper([upper, lower])])
        assert rec.recognize.call_count == 1
        assert upper["_text_layer_table_rows"] == lower["_text_layer_table_rows"] == _ARM_GRID

        # Several pages go to the model together in one sliding-window / batched call.
        regions = [_table_region() for _ in range(6)]
        await run_table_specialist(_stage(rec), [_paper(*([r] for r in regions))])
        assert [len(call.args[0]) for call in rec.recognize_batch.call_args_list] == [6]
        assert rec.recognize.call_count == 1
        assert all(r["_text_layer_table_rows"] == _ARM_GRID for r in regions)

    async def test_an_upright_and_a_turned_table_need_two_runs(self):
        rec = SimpleNamespace(recognize=MagicMock(return_value=[]))
        await run_table_specialist(
            _stage(rec), [_paper([_table_region(), _table_region(550.0, turn=1)])]
        )
        assert [call.args[1] for call in rec.recognize.call_args_list] == [0, 1]


def test_count_header_rows_ignores_spurious_full_table_header_box():
    from bibr.ocr.table_tsr import _count_header_rows

    rows = [(i * 0.12, (i + 1) * 0.12, 0.95) for i in range(8)]
    texts = [
        ["Group", "Quant", "Qual"],
        ["", "Metric", "Notes"],
        ["A", "Area", "Landscape"],
        ["B", "Species", "Diversity"],
        ["C", "Height", "Canopy"],
        ["D", "Shape", "Structure"],
        ["E", "Cover", "Density"],
        ["F", "Texture", "Foliage"],
    ]
    # AE3-TL emits both the real 2-row header box and a spurious full-table header box.
    hdr_boxes = [(0.0, 0.24), (0.0, 0.95)]
    assert _count_header_rows(rows, hdr_boxes, texts) == 2

    # Even if only a single spurious full-table header box exists on a pure-text table,
    # fall back to 1 header row instead of marking half or nearly all rows as <thead>.
    assert _count_header_rows(rows, [(0.0, 0.95)], texts) == 1

    # A legitimate 3-row header in a 5-row table is preserved even beside a stray 1-row box.
    five_rows = [(i * 0.2, (i + 1) * 0.2, 0.95) for i in range(5)]
    five_texts = [
        ["", "Group A", "Group B"],
        ["", "Sub 1", "Sub 2"],
        ["Variable", "M", "SD"],
        ["Age", "24.1", "3.2"],
        ["Score", "88.5", "4.1"],
    ]
    assert _count_header_rows(five_rows, [(0.0, 0.2), (0.0, 0.6)], five_texts) == 3


def test_count_header_rows_keeps_three_rows_of_names_above_two_rows_of_text():
    from bibr.ocr.table_tsr import _count_header_rows

    rows = [(i * 0.2, (i + 1) * 0.2, 0.95) for i in range(5)]
    texts = [
        ["", "Contextual factors", "Contextual factors"],
        ["", "Question", "Source"],
        ["", "Survey", "Interview"],
        ["Clinic", "How large was the team?", "Head of the team"],
        ["Person", "What was the motive?", "Each member"],
    ]
    assert _count_header_rows(rows, [(0.0, 0.6)], texts) == 3


def test_count_header_rows_advances_past_panel_banner_above_starred_estimates():
    from bibr.ocr.table_tsr import _count_header_rows

    rows = [(i * 0.2, (i + 1) * 0.2, 0.95) for i in range(4)]
    texts = [
        ["Panel A. Better income", "", ""],
        ["Variables", "II (LT products)", "III (EGs)"],
        ["logLTPI", "−0.155*** (0.036)", ""],
        ["logEGI", "", "−0.100*** (0.038)"],
    ]
    assert _count_header_rows(rows, [(0.0, 0.2)], texts) == 2


def test_dedupe_nested_columns_drops_empty_nested_duplicate_column():
    from bibr.ocr.table_tsr import _dedupe_nested_columns

    # (0.708, 0.789, 0.50) is 100% inside (0.708, 0.896, 0.77) with IoU 0.43 (< 0.45)
    # and zero words in the uncovered right strip (0.789, 0.896).
    cols = [
        (0.025, 0.245, 0.92),
        (0.245, 0.489, 0.94),
        (0.493, 0.709, 0.91),
        (0.708, 0.789, 0.50),
        (0.708, 0.896, 0.77),
    ]
    words = [
        ("P", 0.73, 0.03, 0.75, 0.05),
        (".85", 0.72, 0.20, 0.76, 0.23),
        (".45", 0.72, 0.30, 0.76, 0.33),
    ]
    deduped = _dedupe_nested_columns(cols, words)
    assert len(deduped) == 4
    assert deduped[-1] == (0.708, 0.896, 0.77)

    # When the uncovered strip actually holds its own words (>= 2), keep both boxes.
    words_two_cols = [
        *words,
        ("CI", 0.83, 0.03, 0.87, 0.05),
        ("0.1-0.9", 0.82, 0.20, 0.88, 0.23),
    ]
    assert len(_dedupe_nested_columns(cols, words_two_cols)) == 5
