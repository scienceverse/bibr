"""Regression tests for compare_runs None CI formatting on n < 2 slices."""

from __future__ import annotations

from evaluation.compare_runs import (
    compare_eval_artifacts,
    evaluate_regression_gate,
    render_markdown_report,
)


def _single_paper_artifact(title_soft: float, *, commit: str) -> dict:
    return {
        "metrics_version": 8,
        "bibr_commit": commit,
        "papers_attempted": 1,
        "papers_missing": 0,
        "abstention_rate": 0.0,
        "per_paper": [
            {
                "file_name": "solo.pdf",
                "title_soft": title_soft,
                "doi_match": 1.0,
                "authors_fullname_f1": 1.0,
                "ref_matching_f1": 0.95,
            }
        ],
    }


def test_render_markdown_and_gate_handle_single_paper_none_ci():
    base = _single_paper_artifact(1.0, commit="base1")
    cand = _single_paper_artifact(0.5, commit="cand2")

    diff = compare_eval_artifacts(base, cand, n_boot=200)
    assert diff["cohort"]["paired_n"] == 1
    assert diff["metrics"]["title_soft"]["ci_lo"] is None
    assert diff["metrics"]["title_soft"]["ci_hi"] is None
    assert diff["metrics"]["title_soft"]["insufficient_clusters"] is True

    failures = evaluate_regression_gate(diff)
    assert failures == []

    md = render_markdown_report(diff, failures=failures)
    assert "| `title_soft` | 1.0000 | 0.5000 | -0.5000 | — |" in md
    assert "## Gate Result: PASS" in md


def test_regression_gate_formats_none_ci_without_type_error():
    diff = {
        "cohort": {"paired_n": 1, "missing_rate_delta": 0.0, "abstention_rate_delta": 0.0},
        "metrics": {
            "pass_rate": {
                "mean_a": 1.0,
                "mean_b": 0.0,
                "delta": -1.0,
                "ci_lo": None,
                "ci_hi": None,
                "significant": True,
                "improved": 0,
                "regressed": 1,
                "unchanged": 0,
            }
        },
        "facets": {
            "domain": {
                "physics": {
                    "n": 5,
                    "metrics": {
                        "pass_rate": {
                            "mean_a": 1.0,
                            "mean_b": 0.0,
                            "delta": -1.0,
                            "ci_lo": None,
                            "ci_hi": None,
                            "significant": True,
                        }
                    },
                }
            }
        },
    }
    failures = evaluate_regression_gate(diff, min_slice_n=5)
    assert len(failures) == 2
    assert all("95% CI —" in msg for msg in failures)
