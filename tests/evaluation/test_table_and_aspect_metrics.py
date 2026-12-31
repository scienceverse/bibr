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
    check_html_contents_consistency,
    evaluate_table_exports,
    grits_score,
    has_latex_residue,
    has_multiindex_tuple_header,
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
        # Sidecar files emitted by `bibr chew -o DIR` must not count as unexpected predictions.
        (pred_dir / "p1.core.json").write_text(json.dumps({"paper_id": "p1"}))
        (pred_dir / "p1.json.receipt.json").write_text(json.dumps({"schema_version": "1"}))
        (pred_dir / "p1.json.enrichment.json").write_text(json.dumps({"schema_version": "1"}))
        report = evaluate_table_exports(pred_dir, gold_dir)
        assert report["simple_summary"]["tables_found_f1"] == 1.0
        assert report["metrics"]["teds"]["mean"] == 1.0
        assert report["unexpected_pred_ids"] == []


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

    def test_score_equations_supports_schema13_stat_rows_for_triples(self):
        from evaluation.aspect_metrics import ASPECT_FAMILY_VERSIONS

        assert ASPECT_FAMILY_VERSIONS["equations"] == 3

        v13_stats = [
            {
                "stat_id": 1,
                "text_id": 12,
                "grp_id": 1,
                "verbatim": "t(28) = 2.10",
                "lhs": "t",
                "df": "28",
                "comp": "=",
                "rhs": "2.10",
            },
            {
                "stat_id": 2,
                "text_id": 12,
                "grp_id": 1,
                "verbatim": "p = .02",
                "lhs": "p",
                "df": None,
                "comp": "=",
                "rhs": ".02",
            },
            {
                "stat_id": 3,
                "text_id": 15,
                "grp_id": 2,
                "verbatim": "F(2, 45) = 3.45",
                "lhs": "F",
                "df": "2, 45",
                "comp": "=",
                "rhs": "3.45",
            },
            {
                "stat_id": 4,
                "text_id": 15,
                "grp_id": 2,
                "verbatim": "p < .001",
                "lhs": "p",
                "df": None,
                "comp": "<",
                "rhs": ".001",
            },
        ]
        # Identical v13 stat rows match each other.
        self_res = score_equations(v13_stats, v13_stats)
        assert self_res["stat_triple_exact_f1"] == 1.0
        assert self_res["formula_norm_match"] == 1.0

        # v13 stat rows also match legacy combined gold records without comparators.
        legacy_gold = [
            {"test": "t", "df": 28, "statistic": 2.1, "p_value": 0.02},
            {"test": "F", "df": [2, 45], "statistic": 3.45, "p_value": 0.001},
        ]
        cross_res = score_equations(v13_stats, legacy_gold)
        assert cross_res["stat_triple_exact_f1"] == 1.0

    def test_score_equations_preserves_multi_test_groups_formats_and_comparators(self):
        # Multiple comparisons inside one grp_id must all be scored.
        same_group_gold = [
            {"text_id": 1, "grp_id": 1, "lhs": "t", "df": "28", "comp": "=", "rhs": "2.10"},
            {"text_id": 1, "grp_id": 1, "lhs": "p", "df": None, "comp": "=", "rhs": ".02"},
            {"text_id": 1, "grp_id": 1, "lhs": "F", "df": "2, 45", "comp": "=", "rhs": "3.45"},
            {"text_id": 1, "grp_id": 1, "lhs": "p", "df": None, "comp": "<", "rhs": ".001"},
        ]
        dropped_second = same_group_gold[:2]
        multi_res = score_equations(dropped_second, same_group_gold)
        assert multi_res["stat_triple_recall"] == pytest.approx(0.5)
        assert multi_res["stat_triple_exact_f1"] == pytest.approx(2 / 3, abs=1e-3)

        # Decimal commas, middle-dot decimals, and scientific notation must be scored.
        comma_rows = [
            {"text_id": 2, "grp_id": 1, "lhs": "t", "df": "28", "comp": "=", "rhs": "2,45"},
            {"text_id": 2, "grp_id": 1, "lhs": "p", "df": None, "comp": "=", "rhs": "0,05"},
        ]
        assert score_equations(comma_rows, comma_rows)["stat_triple_exact_f1"] == 1.0

        dot_rows = [
            {"text_id": 3, "grp_id": 1, "lhs": "p", "df": None, "comp": "=", "rhs": "0·008"}
        ]
        assert score_equations(dot_rows, dot_rows)["stat_triple_exact_f1"] == 1.0

        sci_gold = [
            {"text_id": 4, "grp_id": 1, "lhs": "t", "df": "28", "comp": "=", "rhs": "5.10"},
            {
                "text_id": 4,
                "grp_id": 1,
                "lhs": "p",
                "df": None,
                "comp": "=",
                "rhs": "2.3 × 10\u20116",
            },
        ]
        assert score_equations(sci_gold, sci_gold)["stat_triple_exact_f1"] == 1.0
        assert score_equations(sci_gold[:1], sci_gold)["stat_triple_exact_f1"] == 0.0

        # Opposite comparators must not match each other.
        p_lt = [{"text_id": 5, "grp_id": 1, "lhs": "p", "df": None, "comp": "<", "rhs": ".05"}]
        p_gt = [{"text_id": 5, "grp_id": 1, "lhs": "p", "df": None, "comp": ">", "rhs": ".05"}]
        assert score_equations(p_lt, p_gt)["stat_triple_exact_f1"] == 0.0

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

    def test_xref_normalizes_multilingual_float_labels_on_either_side(self):
        for kind, word in [
            ("table", "Tableau"),
            ("table", "Tabla"),
            ("table", "Таблица"),
            ("table", "表"),
            ("figure", "Figura"),
            ("figure", "Abb."),
            ("figure", "Рис."),
            ("figure", "図"),
        ]:
            bare = [{"xref_type": kind, "target": "2", "marker": "2"}]
            labelled = [{"xref_type": kind, "target": f"{word} ２.", "marker": f"{word} ２"}]
            for pred, gold in ((bare, labelled), (labelled, bare)):
                assert score_xrefs(pred, gold)[f"xref_{kind}_f1"] == 1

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

    def test_html_contents_consistency_catches_header_leak_and_multiindex_tuples(self, tmp_path):
        two_hdr_html = (
            "<table><thead>"
            "<tr><th rowspan='2'>Group</th><th colspan='2'>Treatment A</th></tr>"
            "<tr><th>Mean</th><th>SD</th></tr>"
            "</thead><tbody>"
            "<tr><td>Control</td><td>12.4</td><td>1.2</td></tr>"
            "<tr><td>Treated</td><td>18.1</td><td>2.3</td></tr>"
            "</tbody></table>"
        )
        # Good Schema 12.7 export: flattened header row + 2 body rows + header_rows=2
        good_table = {
            "html": two_hdr_html,
            "header_rows": 2,
            "contents": [
                ["Group", "Treatment A / Mean", "Treatment A / SD"],
                ["Control", "12.4", "1.2"],
                ["Treated", "18.1", "2.3"],
            ],
        }
        chk_good = check_html_contents_consistency(good_table)
        assert chk_good is not None
        assert chk_good["consistent"] == 1.0
        assert chk_good["cols_match"] == 1.0
        assert chk_good["body_rows_match"] == 1.0
        assert chk_good["header_rows_match"] == 1.0
        assert chk_good["has_multiindex_tuple_header"] == 0.0

        # Bug 1: preparsed_rows shortcut leaks 2nd header row into body rows
        leaked_hdr_table = {
            "html": two_hdr_html,
            "contents": [
                ["Group", "Treatment A", "Treatment A"],
                ["Group", "Mean", "SD"],
                ["Control", "12.4", "1.2"],
                ["Treated", "18.1", "2.3"],
            ],
        }
        chk_leak = check_html_contents_consistency(leaked_hdr_table)
        assert chk_leak is not None
        assert chk_leak["consistent"] == 0.0
        assert chk_leak["body_rows_match"] == 0.0
        assert chk_leak["html_body_rows"] == 2
        assert chk_leak["contents_body_rows"] == 3

        # Bug 2: pandas MultiIndex str(c) emits literal Python tuple strings
        tuple_hdr_table = {
            "html": two_hdr_html,
            "contents": [
                ["('Group', 'Group')", "('Treatment A', 'Mean')", "('Treatment A', 'SD')"],
                ["Control", "12.4", "1.2"],
                ["Treated", "18.1", "2.3"],
            ],
        }
        chk_tuple = check_html_contents_consistency(tuple_hdr_table)
        assert chk_tuple is not None
        assert chk_tuple["consistent"] == 0.0
        assert chk_tuple["has_multiindex_tuple_header"] == 1.0

        # Normal parenthesized headers must NOT false-positive as MultiIndex tuples
        assert not has_multiindex_tuple_header(["Mean (SD)", "(n, %)", "p-value"])
        assert has_multiindex_tuple_header(["Group", "('Treatment A', 'Mean')"])

        # Continued multi-<table> HTML with repeated header on piece 2 stays consistent
        continued_table = {
            "html": (
                "<table><thead><tr><th>Var</th><th>Val</th></tr></thead>"
                "<tbody><tr><td>A</td><td>1</td></tr></tbody></table>\n"
                "<table><thead><tr><th>Var</th><th>Val</th></tr></thead>"
                "<tbody><tr><td>B</td><td>2</td></tr></tbody></table>"
            ),
            "contents": [["Var", "Val"], ["A", "1"], ["B", "2"]],
        }
        chk_cont = check_html_contents_consistency(continued_table)
        assert chk_cont is not None
        assert chk_cont["consistent"] == 1.0

        # parse_table merges multi-<table> Schema v13 continuations and strips repeated <thead>,
        # scoring TEDS=1.0 and exact_shape=1.0 against the single logical gold table.
        gold_logical = (
            "<table><thead><tr><th>Var</th><th>Val</th></tr></thead>"
            "<tbody><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr></tbody></table>"
        )
        res_cont = score_table_pair(continued_table, gold_logical)
        assert res_cont["exact_shape_acc"] == 1.0
        assert res_cont["teds"] == 1.0
        assert res_cont["grits_con"] == 1.0

        # Headerless continuation piece (no <thead>) keeps all its rows intact.
        continued_headerless = {
            "html": (
                "<table><thead><tr><th>Var</th><th>Val</th></tr></thead>"
                "<tbody><tr><td>A</td><td>1</td></tr></tbody></table>\n"
                "<table><tbody><tr><td>B</td><td>2</td></tr><tr><td>C</td><td>3</td></tr></tbody></table>"
            ),
            "contents": [["Var", "Val"], ["A", "1"], ["B", "2"], ["C", "3"]],
            "header_rows": 1,
        }
        parsed_hl = parse_table(continued_headerless)
        assert (parsed_hl.n_rows, parsed_hl.n_cols, parsed_hl.header_rows) == (4, 2, 1)
        assert [row[0].text for row in parsed_hl.grid] == ["Var", "A", "B", "C"]
        chk_hl = check_html_contents_consistency(continued_headerless)
        assert chk_hl is not None and chk_hl["consistent"] == 1.0

        # Directory-level summary exposes html_contents_consistency_rate & tuple rate
        gold_dir = tmp_path / "gold"
        pred_dir = tmp_path / "pred"
        gold_dir.mkdir()
        pred_dir.mkdir()
        (gold_dir / "p1.json").write_text(
            json.dumps({"table": [{"html": two_hdr_html}, {"html": two_hdr_html}]}),
            encoding="utf-8",
        )
        (pred_dir / "p1.json").write_text(
            json.dumps({"table": [good_table, tuple_hdr_table]}),
            encoding="utf-8",
        )
        rep = evaluate_table_exports(pred_dir, gold_dir)
        assert rep["simple_summary"]["html_contents_checked"] == 2
        assert rep["simple_summary"]["html_contents_consistency_rate"] == pytest.approx(0.5)
        assert rep["simple_summary"]["multiindex_tuple_header_rate"] == pytest.approx(0.5)

    def test_equation_canonicalization_tags_and_matched_counts(self):
        assert canonicalize_formula(r"$$\displaystyle E = m \, c^2 \tag{1}$$") == "E=mc^2"
        assert (
            canonicalize_formula(r"x = \sum\limits_{i=1}^n a_i \tag*{2a}") == r"x=\sum_{i=1}^na_i"
        )
        res = score_equations(
            [{"latex": r"$$a + b = c \tag{1}$$"}],
            [{"latex": r"a + b = c"}, {"latex": r"x^2 + y^2 = z^2"}],
        )
        assert res["n_pred_formulas"] == 1
        assert res["n_gold_formulas"] == 2
        assert res["n_matched_formulas"] == 1
        assert res["formula_ned_matched"] == 1.0
        assert res["formula_ned"] == 0.5
        assert res["formula_norm_match"] == 0.5

    def test_score_equations_supports_schema12_lhs_comp_rhs(self):
        schema12_preds = [
            {
                "eq_id": 1,
                "text_id": 10,
                "start": None,
                "end": None,
                "grp_id": 1,
                "verbatim": None,
                "lhs": "E",
                "df": None,
                "comp": "=",
                "rhs": "m c^2",
            },
            {
                "eq_id": 2,
                "text_id": 12,
                "start": 5,
                "end": 18,
                "grp_id": 2,
                "verbatim": "t(28) = 2.10",
                "lhs": "t",
                "df": "28",
                "comp": "=",
                "rhs": "2.10",
            },
        ]
        gold = [{"latex": "E = mc^2"}, {"latex": "t(28) = 2.10"}]
        res = score_equations(schema12_preds, gold)
        assert res["n_pred_formulas"] == 2
        assert res["n_matched_formulas"] == 2
        assert res["formula_norm_match"] == 1.0
        assert res["formula_ned"] == 1.0

    def test_html_contents_consistency_catches_row_swaps_and_preserves_repeated_data_rows(self):
        # Swapping ".05" and ".02" between rows preserves flat multiset F1=1.0, but MUST fail
        # row-positional consistency!
        swapped_table = {
            "html": (
                "<table><thead><tr><th>Group</th><th>p</th></tr></thead>"
                "<tbody><tr><td>A</td><td>.05</td></tr><tr><td>B</td><td>.02</td></tr></tbody></table>"
            ),
            "header_rows": 1,
            "contents": [["Group", "p"], ["A", ".02"], ["B", ".05"]],
        }
        chk_swap = check_html_contents_consistency(swapped_table)
        assert chk_swap is not None
        assert chk_swap["body_cell_f1"] == 1.0
        assert chk_swap["body_cell_positional_acc"] == pytest.approx(0.5)
        assert chk_swap["consistent"] == 0.0

        # Legitimate repeated first data row in a headerless continuation (piece 2 has no <thead>)
        # MUST NOT be discarded by either parse_table() or check_html_contents_consistency().
        repeated_data_cont = {
            "html": (
                "<table><tbody><tr><td>Control</td><td>0.05</td></tr></tbody></table>\n"
                "<table><tbody><tr><td>Control</td><td>0.05</td></tr>"
                "<tr><td>Treated</td><td>0.01</td></tr></tbody></table>"
            ),
            "header_rows": 0,
            "contents": [["Control", "0.05"], ["Control", "0.05"], ["Treated", "0.01"]],
        }
        parsed = parse_table(repeated_data_cont)
        assert (parsed.n_rows, parsed.n_cols, parsed.header_rows) == (3, 2, 0)
        assert [[c.text for c in row] for row in parsed.grid] == [
            ["Control", "0.05"],
            ["Control", "0.05"],
            ["Treated", "0.01"],
        ]
        chk_rep = check_html_contents_consistency(repeated_data_cont)
        assert chk_rep is not None
        assert chk_rep["consistent"] == 1.0
        assert chk_rep["html_body_rows"] == 3

        # Flattened contents-only table with header_rows=2 MUST treat contents[0] as the single
        # flattened header row, NOT mark contents[1] (first data row) as a second header row!
        flat_contents_only = {
            "header_rows": 2,
            "contents": [
                ["Group", "Treatment A / Mean", "Treatment A / SD"],
                ["Control", "12.4", "1.2"],
                ["Treated", "18.1", "2.3"],
            ],
        }
        parsed_flat = parse_table(flat_contents_only)
        assert parsed_flat.header_rows == 1
        assert all(c.is_header for c in parsed_flat.grid[0])
        assert all(not c.is_header for c in parsed_flat.grid[1])
        assert all(not c.is_header for c in parsed_flat.grid[2])

    def test_html_contents_consistency_handles_varying_piece_widths(self):
        # Continuation piece narrower than piece 0 (piece 0 captured a trailing empty column
        # and contents right-pads piece 1 with "" via _with_empty_last_columns) MUST NOT
        # raise ValueError in strict zip and MUST report consistent=1.0.
        padded_cont = {
            "html": (
                "<table><thead><tr><th>Var</th><th>Val</th><th></th></tr></thead>"
                "<tbody><tr><td>A</td><td>1</td><td></td></tr></tbody></table>\n"
                "<table><thead><tr><th>Var</th><th>Val</th></tr></thead>"
                "<tbody><tr><td>B</td><td>2</td></tr></tbody></table>"
            ),
            "header_rows": 1,
            "contents": [["Var", "Val", ""], ["A", "1", ""], ["B", "2", ""]],
        }
        chk_ok = check_html_contents_consistency(padded_cont)
        assert chk_ok is not None
        assert chk_ok["consistent"] == 1.0
        assert chk_ok["cols_match"] == 1.0
        assert chk_ok["body_cell_positional_acc"] == 1.0
        assert chk_ok["html_cols"] == 3

        # If contents puts non-empty data in the padded trailing column where piece 1 has
        # no cell, positional consistency MUST fail without crashing.
        mismatch_padded = {
            "html": padded_cont["html"],
            "header_rows": 1,
            "contents": [["Var", "Val", ""], ["A", "1", ""], ["B", "2", "EXTRA"]],
        }
        chk_bad = check_html_contents_consistency(mismatch_padded)
        assert chk_bad is not None
        assert chk_bad["consistent"] == 0.0
        assert chk_bad["body_cell_positional_acc"] < 1.0

        # Continuation piece wider than piece 0 while contents truncates to piece 0's width
        # MUST fail cols_match without crashing.
        wider_cont_truncated = {
            "html": (
                "<table><thead><tr><th>Var</th><th>Val</th></tr></thead>"
                "<tbody><tr><td>A</td><td>1</td></tr></tbody></table>\n"
                "<table><thead><tr><th>Var</th><th>Val</th><th>Extra</th></tr></thead>"
                "<tbody><tr><td>B</td><td>2</td><td>3</td></tr></tbody></table>"
            ),
            "header_rows": 1,
            "contents": [["Var", "Val"], ["A", "1"], ["B", "2"]],
        }
        chk_trunc = check_html_contents_consistency(wider_cont_truncated)
        assert chk_trunc is not None
        assert chk_trunc["html_cols"] == 3
        assert chk_trunc["cols_match"] == 0.0
        assert chk_trunc["consistent"] == 0.0

    def test_score_xrefs_aligns_renumbered_bibs_and_rejects_unrelated_markers(self):
        # 1. Completely unrelated citation markers targeting the same positional bib_id
        # MUST NEVER receive perfect span or link F1.
        unrelated = score_xrefs(
            [{"xref_type": "bib", "target_id": 3, "contents": "Unrelated, 1999"}],
            [{"xref_type": "bib", "target": 3, "marker": "Smith, 2020"}],
        )
        assert unrelated["xref_span_f1"] == 0.0
        assert unrelated["xref_bib_f1"] == 0.0

        # 2. Bibliography renumbering: predicted bib list recovers an extra entry at bib_id=1,
        # shifting Dupuy (1977) from gold bib_id=2 to pred bib_id=3. Alignment by bibliographic
        # identity preserves perfect xref_bib_f1=1.0!
        gold_bibs = [
            {"bib_id": 1, "authors": "Birnie, P.", "title": "International Law", "year": 2020},
            {"bib_id": 2, "authors": "Dupuy, P. M.", "title": "Essais nucleaires", "year": 1977},
        ]
        pred_bibs = [
            {"bib_id": 1, "authors": "Extra, A.", "title": "Recovered Earlier Entry", "year": 2018},
            {"bib_id": 2, "authors": "Birnie, P.", "title": "International Law", "year": 2020},
            {"bib_id": 3, "authors": "Dupuy, P. M.", "title": "Essais nucleaires", "year": 1977},
        ]
        gold_xrefs = [
            {"xref_type": "bib", "target": 1, "marker": "Birnie, 2020"},
            {"xref_type": "bib", "target": 2, "marker": "Dupuy, 1977"},
        ]
        pred_xrefs = [
            {"xref_type": "bib", "target_id": 2, "contents": "Birnie, 2020"},
            {"xref_type": "bib", "target_id": 3, "contents": "Dupuy, 1977"},
        ]
        aligned = score_xrefs(pred_xrefs, gold_xrefs, pred_bibs=pred_bibs, gold_bibs=gold_bibs)
        assert aligned["xref_span_f1"] == 1.0
        assert aligned["xref_bib_f1"] == 1.0
        assert aligned["xref_target_acc"] == 1.0

        # 3. Swapped bibliography linking to the wrong work at the same positional bib_id MUST fail!
        wrong_link_preds = [
            {"xref_type": "bib", "target_id": 1, "contents": "Birnie, 2020"},
            {"xref_type": "bib", "target_id": 2, "contents": "Dupuy, 1977"},
        ]
        mislinked = score_xrefs(
            wrong_link_preds, gold_xrefs, pred_bibs=pred_bibs, gold_bibs=gold_bibs
        )
        assert mislinked["xref_span_f1"] == 1.0
        assert mislinked["xref_bib_f1"] == 0.0
        assert mislinked["xref_target_acc"] == 0.0
