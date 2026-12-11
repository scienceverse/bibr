"""Unit tests for evaluation.stats and evaluation.compare_runs."""

from __future__ import annotations

import json

import pytest

from evaluation.compare_runs import (
    compare_eval_artifacts,
    evaluate_regression_gate,
    load_facets,
    render_markdown_report,
)
from evaluation.compare_runs import (
    main as compare_main,
)
from evaluation.stats import (
    clopper_pearson_ci,
    cluster_bootstrap_ci,
    mcnemar_exact_pvalue,
    paired_bootstrap_delta_ci,
    summarize_metric,
    wilson_ci,
)


class TestStats:
    def test_clopper_pearson_open_side_bounds(self):
        # k == n must not return degenerate [1.0, 1.0]
        lo, hi = clopper_pearson_ci(20, 20)
        assert 0.80 < lo < 0.90
        assert hi == 1.0

        # k == 0 must not return degenerate [0.0, 0.0]
        lo0, hi0 = clopper_pearson_ci(0, 20)
        assert lo0 == 0.0
        assert 0.10 < hi0 < 0.20

        # Symmetric midpoint
        lo5, hi5 = clopper_pearson_ci(10, 20)
        assert lo5 == pytest.approx(1.0 - hi5, abs=1e-4)

    def test_wilson_and_cluster_bootstrap(self):
        lo, hi = wilson_ci(18, 20)
        assert 0.65 < lo < 0.90 < hi <= 1.0

        # Binary all-1s falls back to Clopper-Pearson open bound instead of [1.0, 1.0]
        c_lo, c_hi = cluster_bootstrap_ci([1.0] * 10)
        assert c_lo < 0.75 and c_hi == 1.0

        # Cluster resampling respects cluster_ids
        vals = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
        cids = ["p1", "p1", "p1", "p2", "p2", "p2"]
        lo_c, hi_c = cluster_bootstrap_ci(vals, cluster_ids=cids, n_boot=500, seed=7)
        assert 0.0 <= lo_c <= 0.5 <= hi_c <= 1.0

    def test_mcnemar_and_paired_delta(self):
        assert mcnemar_exact_pvalue(0, 0) == 1.0
        assert mcnemar_exact_pvalue(0, 10) < 0.005
        assert mcnemar_exact_pvalue(5, 5) == 1.0

        a = [0.5] * 20
        b = [0.9] * 20
        res = paired_bootstrap_delta_ci(a, b)
        assert res["delta"] == pytest.approx(0.4, abs=1e-4)
        assert res["improved"] == 20
        assert res["regressed"] == 0
        assert res["significant"] is True

    def test_summarize_metric_emits_simple_and_advanced(self):
        s = summarize_metric([1.0, 1.0, 0.0, 1.0])
        assert s["k"] == 3
        assert s["n"] == 4
        assert s["mean"] == 0.75
        assert s["ci_95"] is not None and len(s["ci_95"]) == 2


class TestCompareRuns:
    def _artifact(self, rows: list[dict], *, version: int = 8, commit: str = "aaa") -> dict:
        return {
            "metrics_version": version,
            "bibr_commit": commit,
            "papers_attempted": len(rows),
            "papers_missing": sum(1 for r in rows if r.get("missing")),
            "abstention_rate": 0.0,
            "per_paper": rows,
        }

    def test_detects_significant_regression_and_gates(self, tmp_path):
        base_rows = [
            {
                "file_name": f"p{i}.pdf",
                "title_soft": 1.0,
                "doi_match": 1.0,
                "authors_fullname_f1": 1.0,
                "ref_matching_f1": 0.95,
            }
            for i in range(15)
        ]
        cand_rows = [
            {
                "file_name": f"p{i}.pdf",
                "title_soft": 0.0 if i < 10 else 1.0,
                "doi_match": 1.0,
                "authors_fullname_f1": 1.0,
                "ref_matching_f1": 0.95,
            }
            for i in range(15)
        ]
        base = self._artifact(base_rows, commit="base123")
        cand = self._artifact(cand_rows, commit="cand456")
        diff = compare_eval_artifacts(base, cand, n_boot=500)
        assert diff["cohort"]["paired_n"] == 15
        assert diff["metrics"]["title_soft"]["regressed"] == 10
        assert diff["metrics"]["title_soft"]["significant"] is True
        assert diff["metrics"]["pass_rate"]["mcnemar_p"] < 0.005

        failures = evaluate_regression_gate(diff)
        assert any("title_soft" in f for f in failures)
        assert any("pass_rate" in f for f in failures)

        md = render_markdown_report(diff, failures=failures)
        assert "## Gate Result: FAIL" in md
        assert "+0 / -10 / =5" in md

        # End-to-end CLI check
        p_a = tmp_path / "a.json"
        p_b = tmp_path / "b.json"
        p_out = tmp_path / "diff.json"
        p_a.write_text(json.dumps(base))
        p_b.write_text(json.dumps(cand))
        rc = compare_main([str(p_a), str(p_b), "--fail-on-regression", "--output", str(p_out)])
        assert rc == 1
        assert json.loads(p_out.read_text())["gate"]["passed"] is False

    def test_refuses_mismatched_metrics_version(self):
        with pytest.raises(ValueError, match="Incompatible metrics_version"):
            compare_eval_artifacts(self._artifact([], version=7), self._artifact([], version=8))

    def test_stratified_facets_catch_subgroup_regression(self, tmp_path):
        # Overall average improves slightly, but 'scan' slice drops dramatically!
        base_rows = []
        cand_rows = []
        facet_lines = ["paper_id,is_scan"]
        for i in range(12):
            base_rows.append(
                {
                    "file_name": f"d{i}.pdf",
                    "title_soft": 1.0,
                    "doi_match": 1.0,
                    "authors_fullname_f1": 0.90,
                    "ref_matching_f1": 0.9,
                }
            )
            cand_rows.append(
                {
                    "file_name": f"d{i}.pdf",
                    "title_soft": 1.0,
                    "doi_match": 1.0,
                    "authors_fullname_f1": 1.0,
                    "ref_matching_f1": 0.9,
                }
            )
            facet_lines.append(f"d{i},false")
        for i in range(6):
            base_rows.append(
                {
                    "file_name": f"s{i}.pdf",
                    "title_soft": 1.0,
                    "doi_match": 1.0,
                    "authors_fullname_f1": 0.95,
                    "ref_matching_f1": 0.9,
                }
            )
            cand_rows.append(
                {
                    "file_name": f"s{i}.pdf",
                    "title_soft": 1.0,
                    "doi_match": 1.0,
                    "authors_fullname_f1": 0.70,
                    "ref_matching_f1": 0.9,
                }
            )
            facet_lines.append(f"s{i},true")

        facet_csv = tmp_path / "facets.csv"
        facet_csv.write_text("\n".join(facet_lines))
        facets = load_facets(facet_csv)
        diff = compare_eval_artifacts(
            self._artifact(base_rows), self._artifact(cand_rows), facets=facets, n_boot=500
        )
        failures = evaluate_regression_gate(diff, min_slice_n=5, slice_tolerance=0.02)
        assert any("is_scan=true" in f and "authors_fullname_f1" in f for f in failures)
