"""Unit tests for evaluation.table_metrics and evaluation.aspect_metrics."""

from __future__ import annotations

import json

import pytest

from evaluation.aspect_metrics import (
    canonicalize_formula,
    normalize_url,
    score_affiliations,
    score_equations,
    score_statements,
    score_urls,
    score_xrefs,
)
from evaluation.table_metrics import (
    evaluate_table_exports,
    grits_score,
    has_latex_residue,
    is_numeric_cell,
    parse_table,
    score_paper_tables,
    score_table_pair,
    teds_score,
)


class TestTableMetrics:
    HTML_GOLD = (
        "<table><thead><tr><th>Group</th><th>Mean</th><th>p-value</th></tr></thead>"
        "<tbody><tr><td>Control</td><td>12.4</td><td>0.03</td></tr>"
        "<tr><td>Treated</td><td>18.1</td><td>0.001</td></tr></tbody></table>"
    )

    def test_exact_match_scores_1_on_simple_and_advanced(self):
        res = score_table_pair(self.HTML_GOLD, self.HTML_GOLD)
        assert res["exact_row_count_acc"] == 1.0
        assert res["exact_col_count_acc"] == 1.0
        assert res["exact_shape_acc"] == 1.0
        assert res["header_rows_exact_acc"] == 1.0
        assert res["cell_text_f1"] == 1.0
        assert res["numeric_cell_f1"] == 1.0
        assert res["latex_residue_rate"] == 0.0
        assert res["teds"] == 1.0
        assert res["teds_struct"] == 1.0
        assert res["grits_top"] == 1.0
        assert res["grits_con"] == 1.0

    def test_structure_preserved_but_ocr_typo_separates_teds_and_teds_struct(self):
        pred = self.HTML_GOLD.replace("12.4", "12.9").replace("Treated", "Trated")
        res = score_table_pair(pred, self.HTML_GOLD)
        assert res["teds_struct"] == 1.0
        assert res["grits_top"] == 1.0
        assert 0.5 < res["teds"] < 1.0
        assert 0.5 < res["grits_con"] < 1.0
        assert res["numeric_cell_f1"] == pytest.approx(0.75)

    def test_colspan_rowspan_and_contents_fallback(self):
        html_span = (
            "<table><tr><th colspan='2'>Metrics</th></tr><tr><td>A</td><td>1.0</td></tr></table>"
        )
        t_span = parse_table(html_span)
        assert (t_span.n_rows, t_span.n_cols) == (2, 2)
        assert t_span.grid[0][0].colspan == 2
        assert teds_score(t_span, t_span) == 1.0
        assert grits_score(t_span, t_span, mode="topology") == 1.0

        # Contents-array fallback when html is absent
        dict_table = {
            "header_rows": 1,
            "contents": [
                ["Group", "Mean", "p-value"],
                ["Control", "12.4", "0.03"],
                ["Treated", "18.1", "0.001"],
            ],
        }
        res = score_table_pair(dict_table, self.HTML_GOLD)
        assert res["exact_shape_acc"] == 1.0
        assert res["header_rows_exact_acc"] == 1.0
        assert res["teds"] == 1.0

    def test_latex_residue_and_numeric_detection(self):
        assert is_numeric_cell("12.4 ± 0.5")
        assert is_numeric_cell("< 0.001*")
        assert not is_numeric_cell("Control group")
        assert has_latex_residue(r"\textbf{12.4}")
        assert has_latex_residue(r"$p < 0.05$")
        assert not has_latex_residue("p < 0.05")

        bad_pred = {
            "header_rows": 1,
            "contents": [[r"\textbf{Group}", "Mean"], ["A", r"$12.4$"]],
        }
        res = score_table_pair(bad_pred, bad_pred)
        assert res["latex_residue_rate"] == pytest.approx(0.5)

    def test_paper_and_directory_table_evaluation(self, tmp_path):
        paper_res = score_paper_tables([self.HTML_GOLD], [self.HTML_GOLD])
        assert paper_res["tables_found_f1"] == 1.0
        assert paper_res["teds"] == 1.0

        pred_dir = tmp_path / "pred"
        gold_dir = tmp_path / "gold"
        pred_dir.mkdir()
        gold_dir.mkdir()
        (pred_dir / "p1.json").write_text(json.dumps({"table": [{"html": self.HTML_GOLD}]}))
        (gold_dir / "p1.json").write_text(json.dumps({"table": [{"html": self.HTML_GOLD}]}))
        report = evaluate_table_exports(pred_dir, gold_dir)
        assert report["simple_summary"]["tables_found_f1"] == 1.0
        assert report["metrics"]["teds"]["mean"] == 1.0


class TestAspectMetrics:
    def test_urls_exact_norm_and_truncation(self):
        assert (
            normalize_url("http://www.Example.org/repo/data/.") == "https://example.org/repo/data"
        )
        res = score_urls(
            ["http://www.github.com/org/repo", "https://osf.io/abc"],
            ["https://github.com/org/repo", "https://osf.io/abcdef"],
            pred_table_urls=["https://zenodo.org/record/1"],
            gold_table_urls=["https://zenodo.org/record/1"],
        )
        assert res["url_exact_f1"] == 0.0
        assert res["url_norm_f1"] == 0.5
        assert res["url_truncated_count"] == 1
        assert res["url_truncated_rate"] == 0.5
        assert res["url_table_f1"] == 1.0

    def test_xrefs_span_and_target_accuracy(self):
        gold = [
            {"target_type": "bib", "text_id": 1, "start": 10, "end": 22, "target_id": 3},
            {"target_type": "bib", "text_id": 1, "start": 40, "end": 52, "target_id": 7},
            {"target_type": "figure", "text_id": 2, "start": 0, "end": 8, "target_id": 1},
        ]
        pred = [
            {"target_type": "bib", "text_id": 1, "start": 10, "end": 22, "target_id": 3},
            {"target_type": "bib", "text_id": 1, "start": 41, "end": 52, "target_id": None},
            {"target_type": "figure", "text_id": 2, "start": 0, "end": 8, "target_id": 1},
        ]
        res = score_xrefs(pred, gold)
        assert res["xref_span_f1"] == 1.0
        assert res["xref_target_acc"] == 0.5
        assert res["xref_unlinked_rate"] == 0.5
        assert res["xref_figure_f1"] == 1.0

    def test_statements_presence_and_overrun(self):
        gold = [{"coi": "No conflicts of interest.", "funding": "Funded by NIH grant R01."}]
        pred = [
            {
                "coi": "No conflicts of interest. Extra leaked paragraph from appendix here.",
                "funding": "",
            }
        ]
        res = score_statements(pred, gold, statement_types=("coi", "funding"))
        assert res["presence_precision"] == 1.0
        assert res["presence_recall"] == 0.5
        assert res["by_type"]["coi"]["overrun_rate"] > 0.4

    def test_equations_and_stat_triples(self):
        assert canonicalize_formula(r"$$E = m \, c^2$$") == "E=mc^2"
        gold = [
            {"latex": r"E = mc^2"},
            {"test": "t", "df": 42, "statistic": 2.45, "p_value": 0.018},
        ]
        pred = [
            {"latex": r"$E = m\, c^2$"},
            {"test": "t", "df": "42", "statistic": "2.450", "p_value": "0.018"},
        ]
        res = score_equations(pred, gold)
        assert res["eq_count_exact"] == 1.0
        assert res["stat_triple_exact_f1"] == 1.0
        assert res["formula_norm_match"] == 1.0
        assert res["formula_ned"] == 1.0

    def test_affiliations_linkage_fragmentation_and_bleed(self):
        gold_affs = [
            {
                "text": "MIT, Cambridge, MA, USA",
                "country": "USA",
                "ror_id": "https://ror.org/042nb2s44",
                "author_ids": [1],
            }
        ]
        pred_affs = [
            {
                "text": "MIT, Cambridge, MA, USA",
                "country": "USA",
                "ror_id": "https://ror.org/042nb2s44",
                "author_ids": [1],
            },
            {
                "text": "leaked@mit.edu",
                "country": "",
                "ror_id": "",
                "author_ids": [1],
            },
        ]
        authors = [{"author_id": 1, "family": "Lovelace"}]
        res = score_affiliations(pred_affs, gold_affs, pred_authors=authors, gold_authors=authors)
        assert res["fragmentation_ratio"] == 2.0
        assert res["bleed_rate"] == 0.5
        assert res["country_f1"] == 1.0
        assert res["ror_exact_f1"] == 1.0
        assert res["author_affil_pair_f1"] == pytest.approx(2 / 3, abs=1e-3)

    def test_affiliations_supports_gold_authors_aff_ids_direction(self):
        gold_affs = [{"aff_id": 1, "text": "University of Zurich"}]
        gold_authors = [{"author_id": 1, "family": "Noether", "aff_ids": [1]}]
        pred_affs = [{"affiliation_id": 1, "text": "University of Zurich", "author_ids": [1]}]
        pred_authors = [{"author_id": 1, "family": "Noether"}]
        res = score_affiliations(
            pred_affs, gold_affs, pred_authors=pred_authors, gold_authors=gold_authors
        )
        assert res["author_affil_pair_f1"] == 1.0

    def test_affiliations_reads_schema12_ror_and_normalizes_url_prefix(self):
        gold_affs = [{"text": "MIT", "ror_id": "042nb2s44"}]
        pred_affs = [{"text": "MIT", "ror": "https://ror.org/042nb2s44/"}]
        res = score_affiliations(pred_affs, gold_affs)
        assert res["ror_exact_f1"] == 1.0

    def test_per_family_metric_versions_are_stamped(self, tmp_path):
        from evaluation.aspect_metrics import ASPECT_FAMILY_VERSIONS, ASPECT_METRICS_VERSION
        from evaluation.section_metrics import SECTION_METRICS_VERSION
        from evaluation.table_metrics import TABLE_METRICS_VERSION

        assert TABLE_METRICS_VERSION >= 1
        assert ASPECT_METRICS_VERSION >= 1
        assert SECTION_METRICS_VERSION >= 8
        assert set(ASPECT_FAMILY_VERSIONS) == {
            "urls",
            "xref",
            "statements",
            "equations",
            "affiliations",
        }

        gold_dir = tmp_path / "gold"
        pred_dir = tmp_path / "pred"
        gold_dir.mkdir()
        pred_dir.mkdir()
        doc = {"table": [{"contents": [["A", "1"], ["B", "2"]], "header_rows": 1}]}
        (gold_dir / "p1.json").write_text(json.dumps(doc), encoding="utf-8")
        (pred_dir / "p1.json").write_text(json.dumps(doc), encoding="utf-8")
        out = evaluate_table_exports(pred_dir, gold_dir)
        assert out["metric_family"] == "tables"
        assert out["table_metrics_version"] == TABLE_METRICS_VERSION

    def test_score_xrefs_supports_schema12_xref_type_contents_and_gold_marker_target(self):
        preds = [
            {"xref_id": 1, "xref_type": "table", "target_id": 1, "contents": "Table 1"},
            {"xref_id": 2, "xref_type": "figure", "target_id": 3, "contents": "Figure 2A"},
            {"xref_id": 3, "xref_type": "bib", "target_id": 8, "contents": "Smith, 2020"},
        ]
        golds = [
            {"xref_type": "table", "target": "T a b l e 1.", "marker": "1"},
            {"xref_type": "figure", "target": "FIGURE 2", "marker": "2A"},
            {"xref_type": "bib", "target": 8, "marker": "Smith, 2020"},
        ]
        res = score_xrefs(
            preds,
            golds,
            pred_figures=[{"figure_id": 1, "label": "1"}, {"figure_id": 3, "label": "2"}],
            pred_tables=[{"table_id": 1, "label": "1"}],
        )
        assert res["xref_bib_f1"] == 1.0
        assert res["xref_table_f1"] == 1.0
        assert res["xref_figure_f1"] == 1.0
        assert res["xref_target_acc"] == 1.0

    def test_evaluate_table_exports_supports_table_cells_v1_schema(self, tmp_path):
        gold_dir = tmp_path / "gold"
        pred_dir = tmp_path / "pred"
        gold_dir.mkdir()
        pred_dir.mkdir()
        html = "<table><thead><tr><th>Var</th><th>M</th></tr></thead><tbody><tr><td>Age</td><td>24.5</td></tr></tbody></table>"
        gold_doc = {
            "schema": "table-cells/1",
            "tables": [
                {
                    "gold_id": "T1",
                    "caption": "Demographics",
                    "html": html,
                    "header_rows": 1,
                    "exclusion": None,
                },
                {"gold_id": "T2", "caption": "Nested", "html": None, "exclusion": "nested_table"},
            ],
        }
        pred_doc = {"table": [{"table_id": 1, "caption": "Demographics", "html": html}]}
        (gold_dir / "p1.json").write_text(json.dumps(gold_doc), encoding="utf-8")
        (pred_dir / "p1.json").write_text(json.dumps(pred_doc), encoding="utf-8")
        out = evaluate_table_exports(pred_dir, gold_dir)
        assert out["simple_summary"]["gold_tables"] == 1
        assert out["simple_summary"]["matched_tables"] == 1
        assert out["metrics"]["teds"]["mean"] == pytest.approx(1.0)
        assert out["metrics"]["grits_con"]["mean"] == pytest.approx(1.0)
