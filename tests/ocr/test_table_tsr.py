"""Unit and integration tests for Phase 3 TATR v1.1 FP32 gated table-structure specialist."""

from __future__ import annotations

import re
from html import escape, unescape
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
    TATR_DEFAULT_MODEL_ID,
    TatrPrediction,
    arbitrate_table_structure,
    crop_table_image_with_norm_box,
    decode_tatr_predictions,
    normalize_words_to_crop,
    resolve_tatr_model_file,
    retag_table_header_rows,
    tatr_model_cached,
)
from bibr.ocr.text_layer_tables import RebuiltTable
from bibr.pipeline.context import RunConfig
from bibr.pipeline.ocr_cache import _key as ocr_cache_key
from bibr.pipeline.ocr_specialists import run_table_specialist
from bibr.processing_warnings import ProcessingWarning, WarningCode
from evaluation.table_metrics import check_html_contents_consistency


def _cells(html: str) -> list[list[str]]:
    return [
        [unescape(cell) for cell in re.findall(r"<t[dh]>(.*?)</t[dh]>", row)]
        for row in re.findall(r"<tr>(.*?)</tr>", html)
    ]


def _make_tatr_outputs(
    detections: list[tuple[int, float, tuple[float, float, float, float]]],
    *,
    n_queries: int = 125,
) -> tuple[np.ndarray, np.ndarray]:
    """Build synthetic ``(logits, boxes)`` tensors from ``(cls_id, prob, (x0, y0, x1, y1))``."""
    logits = np.full((1, n_queries, 7), -10.0, dtype=np.float32)
    logits[0, :, 6] = 10.0  # default no-object
    boxes = np.zeros((1, n_queries, 4), dtype=np.float32)
    for i, (cls_id, _prob, (x0, y0, x1, y1)) in enumerate(detections):
        logits[0, i, :] = -10.0
        logits[0, i, cls_id] = 10.0
        boxes[0, i] = [(x0 + x1) / 2.0, (y0 + y1) / 2.0, x1 - x0, y1 - y0]
    return logits, boxes


class TestTatrDecodingAndGuards:
    def test_decode_multi_row_header_span_and_numeric_header_guard(self):
        # 4 rows x 3 cols:
        #   Row 0: "" | Treatment (colspan=2)
        #   Row 1: Var | Mean | SD
        #   Row 2: MF  | −20.4 [−40.5, −0.2] | −1.04 [−2.02, −0.01]a  (TATR falsely overlaps col_hdr -> guarded!)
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
            # Spanning cell on row 0 cols 1..2
            (5, 0.95, (0.31, 0.00, 1.00, 0.24)),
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
        logits, boxes = _make_tatr_outputs(dets)
        pred = decode_tatr_predictions(logits, boxes, words)

        assert not pred.failed and pred.rebuilt is not None
        assert (pred.n_rows, pred.n_cols, pred.header_rows) == (4, 3, 2)
        assert pred.has_spans is True
        assert '<th colspan="2">Treatment</th>' in pred.rebuilt.html
        assert pred.rebuilt.grid[0] == ["", "Treatment", "Treatment"]
        assert pred.rebuilt.grid[1] == ["Var", "Mean", "SD"]
        assert pred.rebuilt.grid[2][0] == "MF"
        assert pred.char_coverage == 1.0

        # Flattened contents vs HTML consistency must be 1.0!
        from bibr.ocr.table_headers import flatten_header_levels

        contents = [
            flatten_header_levels(pred.rebuilt.grid[: pred.header_rows]),
            *pred.rebuilt.grid[pred.header_rows :],
        ]
        chk = check_html_contents_consistency(
            {"html": pred.rebuilt.html, "contents": contents, "header_rows": pred.header_rows}
        )
        assert chk is not None and chk["consistent"] == 1.0

    def test_projected_row_header_and_top_aligned_stub_rowspan_guards(self):
        # 5 rows x 3 cols:
        #   Row 0: Header (Metric, A, B)
        #   Row 1: "Demographics" (only in col 0 -> projected_row_header must NOT span!)
        #   Row 2: "" | "10.0" | "11.0" (blank col 0 below Row 1 -> spurious col-0 rowspan rows 1..2 suppressed!)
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
            (5, 0.90, (0.00, 0.20, 0.30, 0.59)),  # spurious body rowspan over rows 1..2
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
        logits, boxes = _make_tatr_outputs(dets)
        pred = decode_tatr_predictions(logits, boxes, words)
        assert pred.rebuilt is not None
        assert "rowspan=" not in pred.rebuilt.html
        assert '<td colspan="3">Subgroup analysis sites</td>' in pred.rebuilt.html
        assert "<td>Demographics</td><td></td><td></td>" in pred.rebuilt.html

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
        logits, boxes = _make_tatr_outputs(dets)
        pred = decode_tatr_predictions(logits, boxes, words)
        assert pred.rebuilt is not None
        assert "<tr></tr>" not in pred.rebuilt.html
        assert "rowspan=" not in pred.rebuilt.html
        assert (pred.n_rows, pred.n_cols, pred.header_rows) == (3, 3, 1)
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

    def test_crop_and_word_normalization_aligns_upright_and_rotated(self):
        img = Image.new("RGB", (500, 1000), "white")
        crop, exact_norm = crop_table_image_with_norm_box(
            img, [100, 200, 900, 600], turn=0, pad_px=4
        )
        assert crop.size == (408, 408)
        words = normalize_words_to_crop([("hello", 500.0, 400.0, 520.0, 420.0)], exact_norm, turn=0)
        assert 0.48 <= words[0][1] <= 0.52 and 0.48 <= words[0][2] <= 0.52

        crop_rot, exact_rot = crop_table_image_with_norm_box(
            img, [100, 200, 900, 600], turn=1, pad_px=0
        )
        assert crop_rot.size == (400, 400)
        assert exact_rot == (100.0, 200.0, 900.0, 600.0)


class TestArbitrationGateAndRetag:
    def _tl(self, rows: int = 4, cols: int = 3, hdr: int = 1) -> RebuiltTable:
        grid = [[f"r{r}c{c}" for c in range(cols)] for r in range(rows)]
        return self._grid(grid, hdr)

    @staticmethod
    def _grid(grid: list[list[str]], hdr: int = 1) -> RebuiltTable:
        head = "".join(
            "<tr>" + "".join(f"<th>{escape(c)}</th>" for c in row) + "</tr>" for row in grid[:hdr]
        )
        body = "".join(
            "<tr>" + "".join(f"<td>{escape(c)}</td>" for c in row) + "</tr>" for row in grid[hdr:]
        )
        return RebuiltTable(f"<table><thead>{head}</thead><tbody>{body}</tbody></table>", grid, hdr)

    def test_only_overlapping_empty_boxes_are_removed_and_header_span_survives(self):
        tl = self._grid(
            [["", "Study", ""], ["Group", "n", "p"], ["A", "15", "0.02"], ["B", "18", "0.12"]],
            hdr=2,
        )
        words = [
            (cell, col / 3 + 0.02, y, col / 3 + 0.20, y + 0.05)
            for row, y in zip(tl.grid, [0.05, 0.25, 0.48, 0.86], strict=True)
            for col, cell in enumerate(row)
            if cell
        ]
        for overlap in (False, True):
            bounds = [(0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1)]
            if overlap:
                bounds[2:] = [(0.4, 0.69), (0.56, 0.82), (0.69, 1)]
            dets = [(1, 0.99, (i / 3, 0, (i + 1) / 3, 1)) for i in range(3)]
            dets.extend((2, 0.99, (0, lo, 1, hi)) for lo, hi in bounds)
            dets += [(3, 0.99, (0, 0, 1, 0.4)), (5, 0.99, (0.34, 0, 1, 0.2))]
            pred = decode_tatr_predictions(*_make_tatr_outputs(dets), words)
            assert pred.n_rows == 5 and pred.overlapping_empty_rows == overlap
            chosen, _, used = arbitrate_table_structure(tl, pred, words_rel=words)
            assert used and chosen.header_rows == 2 and 'colspan="2"' in chosen.html
            assert chosen.html.count("<tr>") == len(chosen.grid) == (4 if overlap else 5)
            assert chosen.grid[-1] == ["B", "18", "0.12"]
            ruled, _, _ = arbitrate_table_structure(tl, pred, words_rel=words, n_h_rules=6)
            assert ruled is pred.rebuilt

    def test_preserve_complete_measurements_when_the_pdf_grid_splits_a_cell(self):
        head = ["Group", "n (%)", "p"]
        tl = self._grid([head, ["A", "20", "0.02"], ["", "(50%)", ""], ["B", "15", "0.04"]])
        detected = self._grid(
            [head, ["A", "20 (50%)", "0.02"], [""] * 3, [""] * 3, ["B", "15", "0.04"]]
        )
        pred = TatrPrediction(detected, 5, 3, 1, char_coverage=1.0, overlapping_empty_rows=True)
        words = [(row[1], 0.4, i / 4, 0.5, i / 4 + 0.08) for i, row in enumerate(tl.grid)]
        chosen, _, _ = arbitrate_table_structure(tl, pred, words_rel=words)
        assert len(chosen.grid) == 3 and chosen.grid[1] == ["A", "20 (50%)", "0.02"]

    def test_gate_rejects_failed_saturated_coverage_drop_and_oversplit(self):
        tl = self._tl(rows=4, cols=3, hdr=1)
        words = [(f"r{r}c{c}", 0.1, 0.1, 0.2, 0.2) for r in range(4) for c in range(3)]

        # Failed
        chosen, reason, used = arbitrate_table_structure(
            tl, TatrPrediction(None, failed=True), words_rel=words
        )
        assert chosen == tl and reason == "reject:failed" and not used

        # Query saturated (120/125 >= 0.92 * 125)
        pred_sat = TatrPrediction(
            tl, n_rows=4, n_cols=3, header_rows=1, n_raw_preds=120, n_queries=125, char_coverage=1.0
        )
        chosen, reason, used = arbitrate_table_structure(tl, pred_sat, words_rel=words)
        assert reason == "reject:query_saturated" and not used

        # Char coverage drop
        pred_cov = TatrPrediction(
            tl, n_rows=4, n_cols=3, header_rows=1, n_raw_preds=20, char_coverage=0.80
        )
        chosen, reason, used = arbitrate_table_structure(tl, pred_cov, words_rel=words)
        assert reason == "reject:char_coverage_drop" and not used

        # Narrow unruled wrapped-prose oversplit (4 -> 8 rows on 3-col table with 2 h-rules)
        tl_big = self._tl(rows=8, cols=3, hdr=1)
        pred_split = TatrPrediction(
            tl_big, n_rows=8, n_cols=3, header_rows=1, n_raw_preds=20, char_coverage=1.0
        )
        chosen, reason, used = arbitrate_table_structure(
            tl, pred_split, words_rel=words, n_h_rules=2
        )
        assert reason == "reject:wrapped_prose_oversplit" and not used

    def test_agreement_fast_path_adopts_header_count_or_spans(self):
        tl = self._tl(rows=4, cols=3, hdr=1)
        words = [(f"r{r}c{c}", 0.1, 0.1, 0.2, 0.2) for r in range(4) for c in range(3)]

        # Same shape, no spans -> keeps exact tl cell text, promotes header_rows 1 -> 2.
        pred_hdr2 = TatrPrediction(
            self._tl(rows=4, cols=3, hdr=2),
            n_rows=4,
            n_cols=3,
            header_rows=2,
            has_spans=False,
            n_raw_preds=10,
            char_coverage=1.0,
        )
        chosen, reason, used = arbitrate_table_structure(tl, pred_hdr2, words_rel=words)
        assert used and reason == "accept:fast_path_agree"
        assert chosen.header_rows == 2
        assert chosen.grid == tl.grid
        assert chosen.html.count("<th>") == 6

        # Same shape, TATR adds spans that tl lacked -> adopts TATR table.
        tsr_spanned = RebuiltTable(
            '<table><thead><tr><th>r0c0</th><th colspan="2">Span</th></tr></thead><tbody><tr><td>a</td><td>b</td><td>c</td></tr><tr><td>d</td><td>e</td><td>f</td></tr><tr><td>g</td><td>h</td><td>i</td></tr></tbody></table>',
            [["r0c0", "Span", "Span"], ["a", "b", "c"], ["d", "e", "f"], ["g", "h", "i"]],
            1,
        )
        pred_span = TatrPrediction(
            tsr_spanned,
            n_rows=4,
            n_cols=3,
            header_rows=1,
            has_spans=True,
            n_raw_preds=10,
            char_coverage=1.0,
        )
        chosen2, reason2, used2 = arbitrate_table_structure(
            tl, pred_span, words_rel=words, tl_has_spans=False
        )
        assert used2 and reason2 == "accept:fast_path_spans" and chosen2 == tsr_spanned

        # Direct helper test
        retagged = retag_table_header_rows(tl, 2)
        assert retagged.header_rows == 2 and retagged.html.count("<th>") == 6

    @pytest.mark.parametrize(
        ("read", "detected", "empty_rows", "takes_the_models"),
        [
            # The end of a long name was given to the next column.
            (["Group", "Mean score P", "value"], ["Group", "Mean score", "P value"], 0, True),
            (["Group", "Mean score P", "value"], ["Group", "Mean score", "P value"], 2, True),
            # The same words in every column, in another order.
            (["Group", "Mean χ 2", "P value"], ["Group", "Mean 2 χ", "P value"], 0, False),
            # The model lost a word.
            (["Group", "Mean score P", "value"], ["Group", "Mean", "P value"], 0, False),
        ],
    )
    def test_a_header_word_goes_to_the_column_the_model_gives_it(
        self, read, detected, empty_rows, takes_the_models
    ):
        rows = [["A", "12.5", "0.02"], ["B", "15.1", "0.04"], ["C", "18.3", "0.12"]]
        tl = self._grid([read, *rows])
        model = self._grid([detected, *([[""] * 3] * empty_rows), *rows])
        pred = TatrPrediction(
            model, len(model.grid), 3, 1, char_coverage=1.0, overlapping_empty_rows=empty_rows > 0
        )
        words = [
            (cell, col / 3 + 0.02, y / 4, col / 3 + 0.2, y / 4 + 0.08)
            for y, row in enumerate(tl.grid)
            for col, cell in enumerate(row)
        ]

        chosen, _, _ = arbitrate_table_structure(tl, pred, words_rel=words)

        head = detected if takes_the_models else read
        assert chosen.grid == [head, *rows]
        assert _cells(chosen.html) == [head, *rows]


class TestTsrModelResolutionConfigAndOcrStage:
    def test_resolve_local_paths_and_offline_fallback(self, tmp_path, monkeypatch):
        assert resolve_tatr_model_file(str(tmp_path), None) is None
        assert not tatr_model_cached(str(tmp_path), None)

        onnx_dir = tmp_path / "onnx"
        onnx_dir.mkdir()
        model_file = onnx_dir / "model.onnx"
        model_file.write_bytes(b"stub")
        assert resolve_tatr_model_file(str(tmp_path), None) == model_file
        assert resolve_tatr_model_file(str(model_file), None) == model_file
        assert tatr_model_cached(str(tmp_path), None)

        from bibr.utils import hf_cache

        monkeypatch.setattr(
            hf_cache,
            "hf_download_or_cached",
            lambda *a, **kw: (_ for _ in ()).throw(OSError("offline")),
        )
        monkeypatch.setattr(hf_cache, "hub_offline", lambda: True)
        assert resolve_tatr_model_file(TATR_DEFAULT_MODEL_ID, "0" * 40) is None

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
        assert specs_on.get("table specialist (TATR v1.1)") == TATR_DEFAULT_MODEL_ID

        monkeypatch.setattr(Settings.ocr, "table_specialist", "off")
        specs_off = dict(dry_run._dry_run_model_specs(rcfg, "geom", "ner", needs_ocr=True))
        assert "table specialist (TATR v1.1)" not in specs_off

    async def test_ocr_stage_table_specialist_upgrade_warning_cleanup_and_lazy_skip(self):
        # 1. Zero-table paper never loads TATR.
        rm_skip = SimpleNamespace(ensure_table_tsr=MagicMock(return_value=None))
        ctx_skip = SimpleNamespace(settings=GlobalSettings(), resources=rm_skip, scratch={})
        fs_plain = SimpleNamespace(
            path=Path("prose.pdf"),
            layout_results=[[{"label": "text", "content": "Hello", "_native_text_used": True}]],
            page_images=[Image.new("RGB", (600, 800), "white")],
            page_indices=[0],
            pdf_inspection=SimpleNamespace(pages=[SimpleNamespace(index=0, text_layer_ok=True)]),
            warnings=[],
        )
        await run_table_specialist(ctx_skip, [fs_plain])
        rm_skip.ensure_table_tsr.assert_not_called()

        # 2. Table paper upgraded by TATR -> read_as="table_tsr", warning dropped, meta popped.
        upgraded = RebuiltTable(
            '<table><thead><tr><th></th><th colspan="2">Arm</th></tr><tr><th>Var</th><th>Mean</th><th>SD</th></tr></thead><tbody><tr><td>Age</td><td>30</td><td>4</td></tr></tbody></table>',
            [["", "Arm", "Arm"], ["Var", "Mean", "SD"], ["Age", "30", "4"]],
            2,
        )
        pred = TatrPrediction(
            upgraded,
            n_rows=3,
            n_cols=3,
            header_rows=2,
            has_spans=True,
            n_raw_preds=12,
            char_coverage=1.0,
        )
        rm = SimpleNamespace(
            ensure_table_tsr=MagicMock(
                return_value=SimpleNamespace(recognize=lambda crop, words: pred)
            )
        )
        ctx = SimpleNamespace(settings=GlobalSettings(), resources=rm, scratch={})
        tbl_region = {
            "label": "table",
            "task_type": "table",
            "bbox_2d": [100, 100, 900, 400],
            "content": "<table><thead><tr><th>Var</th><th>Mean</th><th>SD</th></tr></thead><tbody><tr><td>Age</td><td>30</td><td>4</td></tr></tbody></table>",
            "_native_text_used": True,
            "_text_layer_table": True,
            "_text_layer_kind": "table_rebuilt",
            "_text_layer_table_rows": [["Var", "Mean", "SD"], ["Age", "30", "4"]],
            "_text_layer_table_header_rows": 1,
            "_text_layer_table_tsr_meta": {
                "words_turned": [
                    ("Arm", 500.0, 110.0, 560.0, 130.0),
                    ("Var", 120.0, 160.0, 180.0, 180.0),
                    ("Mean", 400.0, 160.0, 480.0, 180.0),
                    ("SD", 700.0, 160.0, 740.0, 180.0),
                    ("Age", 120.0, 220.0, 180.0, 240.0),
                    ("30", 400.0, 220.0, 440.0, 240.0),
                    ("4", 700.0, 220.0, 720.0, 240.0),
                ],
                "crop_bbox": [100.0, 100.0, 900.0, 400.0],
                "turn": 0,
                "n_h_rules": 3,
                "tl_has_spans": False,
            },
        }
        fs = SimpleNamespace(
            path=Path("table.pdf"),
            layout_results=[[tbl_region]],
            page_images=[Image.new("RGB", (600, 800), "white")],
            page_indices=[0],
            pdf_inspection=SimpleNamespace(pages=[SimpleNamespace(index=0, text_layer_ok=True)]),
            warnings=[
                ProcessingWarning(
                    WarningCode.TEXT_LAYER_TABLE_REBUILT,
                    "1 table(s) were rebuilt from text-layer glyph positions, not read by an OCR model",
                )
            ],
        )
        await run_table_specialist(ctx, [fs])
        assert tbl_region["_text_layer_kind"] == "table_tsr"
        assert tbl_region["_text_layer_table_header_rows"] == 2
        assert tbl_region["_text_layer_table_rows"] == upgraded.grid
        assert "_text_layer_table_tsr_meta" not in tbl_region
        assert not fs.warnings

        # 3. Offline missing model -> only the candidate file must be retried.
        rm_off = SimpleNamespace(ensure_table_tsr=MagicMock(return_value=None))
        ctx_off = SimpleNamespace(settings=GlobalSettings(), resources=rm_off, scratch={})
        tbl_region2 = dict(tbl_region)
        tbl_region2["_text_layer_kind"] = "table_rebuilt"
        tbl_region2["_text_layer_table_tsr_meta"] = {
            "words_turned": [("Var", 120.0, 160.0, 180.0, 180.0)],
            "crop_bbox": [100.0, 100.0, 900.0, 400.0],
            "turn": 0,
            "n_h_rules": 0,
            "tl_has_spans": False,
        }
        fs_off = SimpleNamespace(
            path=Path("offline.pdf"),
            layout_results=[[tbl_region2]],
            page_images=[Image.new("RGB", (600, 800), "white")],
            page_indices=[0],
            pdf_inspection=SimpleNamespace(pages=[SimpleNamespace(index=0, text_layer_ok=True)]),
            warnings=[],
        )
        assert await run_table_specialist(ctx_off, [fs_off]) == {id(fs_off)}

    async def test_preprocess_lut_bit_exact_and_uses_recognize_batch(self):
        from bibr.ocr.table_tsr import _IMAGENET_MEAN, _IMAGENET_STD, TatrTableRecognizer

        arr = np.arange(400 * 800 * 3, dtype=np.uint8).reshape(400, 800, 3)
        img = Image.fromarray(arr, mode="RGB")
        got = TatrTableRecognizer.preprocess(img)
        ref = np.ascontiguousarray(
            np.transpose(
                (arr.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD,
                (2, 0, 1),
            )[None, ...]
        )
        assert np.array_equal(got, ref)

        upgraded = RebuiltTable(
            "<table><thead><tr><th>A</th><th>B</th></tr></thead><tbody><tr><td>1</td><td>2</td></tr></tbody></table>",
            [["A", "B"], ["1", "2"]],
            1,
        )
        pred = TatrPrediction(
            upgraded, n_rows=2, n_cols=2, header_rows=1, n_raw_preds=6, char_coverage=1.0
        )
        batch_calls: list[int] = []

        def _rec_batch(items):
            batch_calls.append(len(items))
            return [pred for _ in items]

        rec = SimpleNamespace(recognize=MagicMock(), recognize_batch=_rec_batch)
        rm = SimpleNamespace(ensure_table_tsr=MagicMock(return_value=rec))
        ctx = SimpleNamespace(settings=GlobalSettings(), resources=rm, scratch={})
        regs = [
            {
                "label": "table",
                "task_type": "table",
                "bbox_2d": [100, 100 + i * 350, 900, 400 + i * 350],
                "content": upgraded.html,
                "_native_text_used": True,
                "_text_layer_table": True,
                "_text_layer_kind": "table_rebuilt",
                "_text_layer_table_rows": upgraded.grid,
                "_text_layer_table_header_rows": 1,
                "_text_layer_table_tsr_meta": {
                    "words_turned": [
                        ("A", 150.0, 120.0 + i * 350, 200.0, 150.0 + i * 350),
                        ("B", 550.0, 120.0 + i * 350, 600.0, 150.0 + i * 350),
                        ("1", 150.0, 220.0 + i * 350, 200.0, 250.0 + i * 350),
                        ("2", 550.0, 220.0 + i * 350, 600.0, 250.0 + i * 350),
                    ],
                    "crop_bbox": [100.0, 100.0 + i * 350, 900.0, 400.0 + i * 350],
                    "turn": 0,
                    "n_h_rules": 2,
                    "tl_has_spans": False,
                },
            }
            for i in range(2)
        ]
        fs = SimpleNamespace(
            path=Path("two_tables.pdf"),
            layout_results=[regs],
            page_images=[Image.new("RGB", (600, 800), "white")],
            page_indices=[0],
            pdf_inspection=SimpleNamespace(pages=[SimpleNamespace(index=0, text_layer_ok=True)]),
            warnings=[],
        )
        await run_table_specialist(ctx, [fs])
        assert batch_calls == [2]
        rec.recognize.assert_not_called()
        assert [r["_text_layer_kind"] for r in regs] == ["table_tsr", "table_tsr"]


class TestRowspanAndStackedContinuationStability:
    def test_decode_collapses_phantom_empty_and_stacked_paren_rows_under_col0_rowspan(self):
        # 5 rows x 3 cols:
        #   Row 0: Header ("Group", "Mean", "SD")
        #   Row 1: "A (N=34)" (rowspan=3!) | "6.5" | "11.9"
        #   Row 2: (covered)               | "(2.2)" | "(2.1)"  -> merged into Row 1!
        #   Row 3: (covered)               | ""      | ""       -> phantom empty row dropped!
        #   Row 4: "D (N=54)"              | "6.4"   | "10.5"
        dets = [
            (1, 0.99, (0.00, 0.00, 0.32, 1.00)),
            (1, 0.99, (0.33, 0.00, 0.66, 1.00)),
            (1, 0.99, (0.67, 0.00, 1.00, 1.00)),
            (2, 0.99, (0.00, 0.00, 1.00, 0.19)),
            (2, 0.99, (0.00, 0.20, 1.00, 0.39)),
            (2, 0.99, (0.00, 0.40, 1.00, 0.59)),
            (2, 0.99, (0.00, 0.60, 1.00, 0.79)),
            (2, 0.99, (0.00, 0.80, 1.00, 1.00)),
            (3, 0.95, (0.00, 0.00, 1.00, 0.19)),
            (5, 0.92, (0.00, 0.20, 0.32, 0.79)),  # col 0 rowspan across rows 1..3
        ]
        words = [
            ("Group", 0.05, 0.05, 0.22, 0.15),
            ("Mean", 0.40, 0.05, 0.55, 0.15),
            ("SD", 0.75, 0.05, 0.85, 0.15),
            ("A", 0.05, 0.40, 0.10, 0.52),
            ("(N=34)", 0.12, 0.40, 0.28, 0.52),
            ("6.5", 0.40, 0.24, 0.52, 0.35),
            ("11.9", 0.75, 0.24, 0.88, 0.35),
            ("(2.2)", 0.40, 0.44, 0.52, 0.55),
            ("(2.1)", 0.75, 0.44, 0.88, 0.55),
            ("D", 0.05, 0.84, 0.10, 0.95),
            ("(N=54)", 0.12, 0.84, 0.28, 0.95),
            ("6.4", 0.40, 0.84, 0.52, 0.95),
            ("10.5", 0.75, 0.84, 0.88, 0.95),
        ]
        pred = decode_tatr_predictions(*_make_tatr_outputs(dets), words)
        assert pred.rebuilt is not None
        assert (pred.n_rows, pred.n_cols, pred.header_rows) == (3, 3, 1)
        assert "rowspan=" not in pred.rebuilt.html
        assert pred.rebuilt.grid == [
            ["Group", "Mean", "SD"],
            ["A (N=34)", "6.5 (2.2)", "11.9 (2.1)"],
            ["D (N=54)", "6.4", "10.5"],
        ]

    def test_decode_does_not_merge_standalone_paren_row_without_col0_rowspan(self):
        # Without a col-0 rowspan, a separate "(0.024)" row stays its own row.
        dets = [
            (1, 0.99, (0.00, 0.00, 0.32, 1.00)),
            (1, 0.99, (0.33, 0.00, 0.66, 1.00)),
            (1, 0.99, (0.67, 0.00, 1.00, 1.00)),
            (2, 0.99, (0.00, 0.00, 1.00, 0.32)),
            (2, 0.99, (0.00, 0.33, 1.00, 0.66)),
            (2, 0.99, (0.00, 0.67, 1.00, 1.00)),
            (3, 0.95, (0.00, 0.00, 1.00, 0.32)),
        ]
        words = [
            ("Var", 0.05, 0.10, 0.20, 0.22),
            ("B1", 0.40, 0.10, 0.50, 0.22),
            ("B2", 0.75, 0.10, 0.85, 0.22),
            ("Age", 0.05, 0.42, 0.18, 0.55),
            ("0.12", 0.40, 0.42, 0.52, 0.55),
            ("0.34", 0.75, 0.42, 0.88, 0.55),
            ("(0.02)", 0.40, 0.75, 0.55, 0.88),
            ("(0.04)", 0.75, 0.75, 0.90, 0.88),
        ]
        pred = decode_tatr_predictions(*_make_tatr_outputs(dets), words)
        assert pred.rebuilt is not None
        assert pred.n_rows == 3
        assert pred.rebuilt.grid[2] == ["", "(0.02)", "(0.04)"]

    def test_decode_does_not_merge_sporadic_col0_rowspan_when_other_paren_rows_are_unspanned(self):
        # Regression tables (e.g., econometrics coef + separate (t-stat) rows) may
        # have one spurious col-0 rowspan across a (t-stat) row while other (t-stat)
        # rows in the same table are unspanned; keep all rows consistently separate.
        dets = [
            (1, 0.99, (0.00, 0.00, 0.32, 1.00)),
            (1, 0.99, (0.33, 0.00, 0.66, 1.00)),
            (1, 0.99, (0.67, 0.00, 1.00, 1.00)),
            (2, 0.99, (0.00, 0.00, 1.00, 0.13)),  # r0: header
            (2, 0.99, (0.00, 0.14, 1.00, 0.27)),  # r1: Var1 coef (unspanned)
            (2, 0.99, (0.00, 0.28, 1.00, 0.41)),  # r2: Var1 (t-stat) (unspanned)
            (2, 0.99, (0.00, 0.42, 1.00, 0.55)),  # r3: Var2 coef (spurious col-0 rowspan)
            (2, 0.99, (0.00, 0.56, 1.00, 0.69)),  # r4: Var2 (t-stat)
            (2, 0.99, (0.00, 0.70, 1.00, 0.84)),  # r5: Var3 coef (unspanned)
            (2, 0.99, (0.00, 0.85, 1.00, 1.00)),  # r6: Var3 (t-stat) (unspanned)
            (3, 0.95, (0.00, 0.00, 1.00, 0.13)),
            (5, 0.92, (0.00, 0.42, 0.32, 0.69)),  # spurious col-0 rowspan over r3..r4
        ]
        words = [
            ("Var", 0.05, 0.03, 0.20, 0.10),
            ("M1", 0.42, 0.03, 0.55, 0.10),
            ("M2", 0.76, 0.03, 0.88, 0.10),
            ("Age", 0.05, 0.17, 0.18, 0.24),
            ("0.12", 0.42, 0.17, 0.55, 0.24),
            ("0.34", 0.76, 0.17, 0.88, 0.24),
            ("(1.10)", 0.42, 0.31, 0.55, 0.38),
            ("(2.20)", 0.76, 0.31, 0.88, 0.38),
            ("Size", 0.05, 0.52, 0.18, 0.59),  # vertically centered across r3..r4 so rowspan holds
            ("0.56", 0.42, 0.45, 0.55, 0.52),
            ("0.78", 0.76, 0.45, 0.88, 0.52),
            ("(3.30)", 0.42, 0.59, 0.55, 0.66),
            ("(4.40)", 0.76, 0.59, 0.88, 0.66),
            ("Cash", 0.05, 0.73, 0.18, 0.80),
            ("0.91", 0.42, 0.73, 0.55, 0.80),
            ("0.22", 0.76, 0.73, 0.88, 0.80),
            ("(0.50)", 0.42, 0.88, 0.55, 0.96),
            ("(0.80)", 0.76, 0.88, 0.88, 0.96),
        ]
        pred = decode_tatr_predictions(*_make_tatr_outputs(dets), words)
        assert pred.rebuilt is not None
        assert pred.n_rows == 7
        assert pred.rebuilt.grid[3] == ["Size", "0.56", "0.78"]
        assert pred.rebuilt.grid[4] == ["Size", "(3.30)", "(4.40)"]
