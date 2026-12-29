"""Paired A/B comparator and regression gate for bibr evaluation artifacts.

Compares a baseline ``evaluate.py`` JSON artifact against a candidate artifact
on the exact paired intersection of papers, reporting:
- **Simple explanatory numbers**: wins, losses, ties, exact-match changes, and
  the top-N worst paper regressions / best improvements.
- **Advanced statistical rigor**: paired bootstrap 95% CIs on every metric
  delta, exact two-sided McNemar p-values on binary metrics and ``pass_rate``,
  and optional stratified facet breakdowns (``language``, ``domain``,
  ``is_scan``, ``input_format``, etc.) so aggregate gains never mask subgroup
  regressions.

CLI usage::

    uv run python -m evaluation.compare_runs baseline.json candidate.json \\
        --facets cohort_facets.csv \\
        --output diff.json \\
        --markdown diff.md \\
        --fail-on-regression
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from evaluation.evaluate import DIAGNOSTIC_METRIC_COLS, PRIMARY_METRIC_COLS
from evaluation.stats import paired_bootstrap_delta_ci
from evaluation.validation_metrics import FLOORS, paper_passes_floors


def _paper_key(row: Mapping[str, Any]) -> str:
    fname = str(row.get("file_name") or "").strip()
    if fname:
        return Path(fname).stem.lower()
    doi = str(row.get("doi") or "").strip().lower()
    return doi


def _row_passed(row: Mapping[str, Any]) -> float:
    if row.get("missing") or row.get("abstained"):
        return 0.0
    return 1.0 if paper_passes_floors(row, FLOORS) else 0.0


def load_facets(path: Path) -> dict[str, dict[str, str]]:
    """Load per-paper facet metadata from CSV or JSONL.

    Expects a ``paper_id`` (or ``file_name`` / ``id``) column; all other
    non-empty columns become facet dimensions (e.g. ``language``, ``domain``,
    ``is_scan``, ``input_format``).
    """
    facets: dict[str, dict[str, str]] = {}
    if path.suffix.lower() == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                continue
            raw_id = obj.get("paper_id") or obj.get("file_name") or obj.get("id")
            if not raw_id:
                continue
            key = Path(str(raw_id)).stem.lower()
            facets[key] = {
                str(k): str(v)
                for k, v in obj.items()
                if k not in ("paper_id", "file_name", "id") and v not in (None, "")
            }
        return facets

    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw_id = row.get("paper_id") or row.get("file_name") or row.get("id")
            if not raw_id:
                continue
            key = Path(str(raw_id)).stem.lower()
            facets[key] = {
                str(k): str(v).strip()
                for k, v in row.items()
                if k not in ("paper_id", "file_name", "id") and v is not None and v.strip()
            }
    return facets


def _compare_pair_rows(
    paired_ids: list[str],
    rows_a: Mapping[str, Mapping[str, Any]],
    rows_b: Mapping[str, Mapping[str, Any]],
    *,
    metric_cols: list[str],
    n_boot: int = 2000,
    seed: int = 42,
    top_n: int = 10,
) -> dict[str, Any]:
    """Compare paired rows across ``pass_rate`` and every metric in ``metric_cols``."""
    metrics_out: dict[str, Any] = {}

    # Paper-level pass_rate first (headline simple + McNemar/bootstrap).
    pass_a = [_row_passed(rows_a[pid]) for pid in paired_ids]
    pass_b = [_row_passed(rows_b[pid]) for pid in paired_ids]
    pass_stats = paired_bootstrap_delta_ci(pass_a, pass_b, n_boot=n_boot, seed=seed)
    pass_stats["regressed_ids"] = [
        pid for pid, av, bv in zip(paired_ids, pass_a, pass_b, strict=True) if bv < av
    ][:top_n]
    pass_stats["improved_ids"] = [
        pid for pid, av, bv in zip(paired_ids, pass_a, pass_b, strict=True) if bv > av
    ][:top_n]
    metrics_out["pass_rate"] = pass_stats

    for col in metric_cols:
        valid_ids: list[str] = []
        vals_a: list[float] = []
        vals_b: list[float] = []
        for pid in paired_ids:
            va = rows_a[pid].get(col)
            vb = rows_b[pid].get(col)
            if va is None or vb is None:
                continue
            valid_ids.append(pid)
            vals_a.append(float(va))
            vals_b.append(float(vb))
        stats = paired_bootstrap_delta_ci(vals_a, vals_b, n_boot=n_boot, seed=seed)
        per_paper_deltas = [
            (bv - av, pid, round(av, 4), round(bv, 4))
            for pid, av, bv in zip(valid_ids, vals_a, vals_b, strict=True)
        ]
        regressions = sorted(
            (item for item in per_paper_deltas if item[0] < -1e-9), key=lambda x: (x[0], x[1])
        )
        improvements = sorted(
            (item for item in per_paper_deltas if item[0] > 1e-9), key=lambda x: (-x[0], x[1])
        )
        stats["top_regressions"] = [
            {"paper_id": pid, "baseline": av, "candidate": bv, "delta": round(d, 4)}
            for d, pid, av, bv in regressions[:top_n]
        ]
        stats["top_improvements"] = [
            {"paper_id": pid, "baseline": av, "candidate": bv, "delta": round(d, 4)}
            for d, pid, av, bv in improvements[:top_n]
        ]
        metrics_out[col] = stats

    return metrics_out


def compare_eval_artifacts(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    facets: Mapping[str, Mapping[str, str]] | None = None,
    allow_version_mismatch: bool = False,
    n_boot: int = 2000,
    seed: int = 42,
    top_n: int = 10,
) -> dict[str, Any]:
    """Compare two ``evaluate.py`` JSON payloads on their paired paper intersection."""
    ver_a = baseline.get("metrics_version")
    ver_b = candidate.get("metrics_version")
    if ver_a != ver_b and not allow_version_mismatch:
        raise ValueError(
            f"Incompatible metrics_version: baseline={ver_a}, candidate={ver_b}. "
            "Re-score both runs with the same evaluator (or pass allow_version_mismatch=True)."
        )

    rows_a = {_paper_key(r): r for r in baseline.get("per_paper") or [] if _paper_key(r)}
    rows_b = {_paper_key(r): r for r in candidate.get("per_paper") or [] if _paper_key(r)}
    paired_ids = sorted(rows_a.keys() & rows_b.keys())
    only_a = sorted(rows_a.keys() - rows_b.keys())
    only_b = sorted(rows_b.keys() - rows_a.keys())

    present_cols = [
        col
        for col in (PRIMARY_METRIC_COLS + DIAGNOSTIC_METRIC_COLS)
        if any(
            rows_a[pid].get(col) is not None and rows_b[pid].get(col) is not None
            for pid in paired_ids
        )
    ]

    overall = _compare_pair_rows(
        paired_ids, rows_a, rows_b, metric_cols=present_cols, n_boot=n_boot, seed=seed, top_n=top_n
    )

    # Cohort-health deltas (missing / abstention rates).
    miss_a = baseline.get("missing_rate")
    if miss_a is None and baseline.get("papers_attempted"):
        miss_a = baseline.get("papers_missing", 0) / baseline["papers_attempted"]
    miss_b = candidate.get("missing_rate")
    if miss_b is None and candidate.get("papers_attempted"):
        miss_b = candidate.get("papers_missing", 0) / candidate["papers_attempted"]
    abs_a = baseline.get("abstention_rate") or 0.0
    abs_b = candidate.get("abstention_rate") or 0.0

    # Stratified facet slices (e.g. language=de, is_scan=true, domain=physics).
    facet_slices: dict[str, dict[str, Any]] = {}
    if facets:
        buckets: dict[tuple[str, str], list[str]] = {}
        for pid in paired_ids:
            meta = facets.get(pid) or {}
            for dim, val in meta.items():
                buckets.setdefault((dim, val), []).append(pid)
        for (dim, val), slice_ids in sorted(buckets.items()):
            facet_slices.setdefault(dim, {})[val] = {
                "n": len(slice_ids),
                "metrics": _compare_pair_rows(
                    slice_ids,
                    rows_a,
                    rows_b,
                    metric_cols=[c for c in PRIMARY_METRIC_COLS if c in present_cols],
                    n_boot=n_boot,
                    seed=seed,
                    top_n=min(top_n, 5),
                ),
            }

    return {
        "baseline": {
            "metrics_version": ver_a,
            "bibr_commit": baseline.get("bibr_commit"),
            "bibr_dirty": baseline.get("bibr_dirty"),
            "eval_code_sha256": baseline.get("eval_code_sha256"),
            "gold_tree_sha256": baseline.get("gold_tree_sha256"),
            "papers_attempted": baseline.get("papers_attempted"),
            "papers_missing": baseline.get("papers_missing"),
            "missing_rate": round(miss_a, 4) if miss_a is not None else None,
            "abstention_rate": round(abs_a, 4),
        },
        "candidate": {
            "metrics_version": ver_b,
            "bibr_commit": candidate.get("bibr_commit"),
            "bibr_dirty": candidate.get("bibr_dirty"),
            "eval_code_sha256": candidate.get("eval_code_sha256"),
            "gold_tree_sha256": candidate.get("gold_tree_sha256"),
            "papers_attempted": candidate.get("papers_attempted"),
            "papers_missing": candidate.get("papers_missing"),
            "missing_rate": round(miss_b, 4) if miss_b is not None else None,
            "abstention_rate": round(abs_b, 4),
        },
        "cohort": {
            "paired_n": len(paired_ids),
            "only_in_baseline": only_a,
            "only_in_candidate": only_b,
            "missing_rate_delta": (
                round(miss_b - miss_a, 4) if miss_a is not None and miss_b is not None else None
            ),
            "abstention_rate_delta": round(abs_b - abs_a, 4),
        },
        "metrics": overall,
        "facets": facet_slices,
    }


def _fmt_ci(ci_lo: float | None, ci_hi: float | None) -> str:
    """Format a 95% confidence interval, guarding ``None`` bounds on ``n < 2`` slices."""
    if ci_lo is None or ci_hi is None:
        return "—"
    return f"[{ci_lo:+.4f}, {ci_hi:+.4f}]"


def evaluate_regression_gate(
    diff: Mapping[str, Any],
    *,
    tolerance: float = 0.0,
    max_missing_delta: float = 0.0,
    max_abstention_delta: float = 0.02,
    min_slice_n: int = 5,
    slice_tolerance: float = 0.02,
) -> list[str]:
    """Return a list of gate failure reasons (empty list = PASS)."""
    failures: list[str] = []
    cohort = diff.get("cohort") or {}
    if cohort.get("paired_n", 0) == 0:
        failures.append("No paired papers between baseline and candidate.")
        return failures

    miss_delta = cohort.get("missing_rate_delta")
    if miss_delta is not None and miss_delta > max_missing_delta:
        failures.append(
            f"missing_rate increased by +{miss_delta:.4f} (max allowed +{max_missing_delta:.4f})"
        )
    abs_delta = cohort.get("abstention_rate_delta")
    if abs_delta is not None and abs_delta > max_abstention_delta:
        failures.append(
            f"abstention_rate increased by +{abs_delta:.4f} (max allowed +{max_abstention_delta:.4f})"
        )

    metrics = diff.get("metrics") or {}
    for col in ("pass_rate", *PRIMARY_METRIC_COLS):
        block = metrics.get(col)
        if not block or block.get("delta") is None:
            continue
        delta = float(block["delta"])
        ci_hi = block.get("ci_hi")
        significant = bool(block.get("significant"))
        if delta < -tolerance and (significant or (ci_hi is not None and ci_hi < -tolerance)):
            failures.append(
                f"{col} regressed: {block['mean_a']:.4f} -> {block['mean_b']:.4f} "
                f"(delta={delta:+.4f}, 95% CI {_fmt_ci(block.get('ci_lo'), ci_hi)}, "
                f"wins={block['improved']}, losses={block['regressed']})"
            )

    for dim, slices in (diff.get("facets") or {}).items():
        for val, sdata in slices.items():
            if sdata.get("n", 0) < min_slice_n:
                continue
            for col in ("pass_rate", *PRIMARY_METRIC_COLS):
                block = (sdata.get("metrics") or {}).get(col)
                if not block or block.get("delta") is None:
                    continue
                delta = float(block["delta"])
                if delta < -slice_tolerance and bool(block.get("significant")):
                    failures.append(
                        f"slice {dim}={val} (n={sdata['n']}) {col} regressed: "
                        f"{block['mean_a']:.4f} -> {block['mean_b']:.4f} "
                        f"(delta={delta:+.4f}, 95% CI {_fmt_ci(block.get('ci_lo'), block.get('ci_hi'))})"
                    )

    return failures


def render_markdown_report(diff: Mapping[str, Any], failures: list[str] | None = None) -> str:
    """Render a crisp PR-ready Markdown comparison report (simple + advanced stats)."""
    cohort = diff["cohort"]
    base = diff["baseline"]
    cand = diff["candidate"]
    lines = [
        "# Paired Evaluation Comparison",
        "",
        f"- **Baseline**: commit `{base.get('bibr_commit') or 'unknown'}` (metrics v{base.get('metrics_version')})",
        f"- **Candidate**: commit `{cand.get('bibr_commit') or 'unknown'}` (metrics v{cand.get('metrics_version')})",
        f"- **Paired papers**: `{cohort['paired_n']}` "
        f"(only in baseline: `{len(cohort['only_in_baseline'])}`, only in candidate: `{len(cohort['only_in_candidate'])}`)",
        f"- **Cohort health deltas**: missing `{cohort['missing_rate_delta']}`, "
        f"abstention `{cohort['abstention_rate_delta']:+.4f}`",
        "",
        "## Headline & Primary Metrics",
        "",
        "| Metric | Baseline | Candidate | Delta | 95% CI | Win / Loss / Tie | Sig? |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]

    def _fmt_row(name: str, b: Mapping[str, Any]) -> str:
        if b.get("delta") is None:
            return f"| `{name}` | — | — | — | — | 0 / 0 / 0 | — |"
        sig = "YES" if b.get("significant") else "no"
        if b.get("mcnemar_p") is not None:
            sig = f"{sig} (p={b['mcnemar_p']:.3f})"
        return (
            f"| `{name}` | {b['mean_a']:.4f} | {b['mean_b']:.4f} | {b['delta']:+.4f} "
            f"| {_fmt_ci(b.get('ci_lo'), b.get('ci_hi'))} "
            f"| +{b['improved']} / -{b['regressed']} / ={b['unchanged']} | {sig} |"
        )

    metrics = diff["metrics"]
    for col in ("pass_rate", *PRIMARY_METRIC_COLS):
        if col in metrics:
            lines.append(_fmt_row(col, metrics[col]))

    diag_cols = [c for c in DIAGNOSTIC_METRIC_COLS if c in metrics]
    if diag_cols:
        lines.extend(
            [
                "",
                "## Diagnostic Metrics",
                "",
                "| Metric | Baseline | Candidate | Delta | 95% CI | Win / Loss / Tie | Sig? |",
                "|---|---:|---:|---:|---:|---:|:---:|",
            ]
        )
        for col in diag_cols:
            lines.append(_fmt_row(col, metrics[col]))

    if diff.get("facets"):
        lines.extend(["", "## Stratified Slices", ""])
        for dim, slices in diff["facets"].items():
            lines.append(f"### `{dim}`")
            lines.append("")
            lines.append("| Slice | N | pass_rate Δ | title_soft Δ | authors Δ | refs Δ |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for val, sdata in slices.items():
                sm = sdata["metrics"]

                def _d(k: str, _sm: dict[str, Any] = sm) -> str:
                    blk = _sm.get(k)
                    if not blk or blk.get("delta") is None:
                        return "—"
                    star = "*" if blk.get("significant") else ""
                    return f"{blk['delta']:+.4f}{star}"

                lines.append(
                    f"| `{val}` | {sdata['n']} | {_d('pass_rate')} | {_d('title_soft')} "
                    f"| {_d('authors_fullname_f1')} | {_d('ref_matching_f1')} |"
                )
            lines.append("")

    if failures is not None:
        lines.append("")
        if failures:
            lines.append("## Gate Result: FAIL")
            lines.append("")
            for reason in failures:
                lines.append(f"- {reason}")
        else:
            lines.append("## Gate Result: PASS")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare two bibr evaluate.py JSON artifacts on paired papers."
    )
    parser.add_argument("baseline", type=Path, help="Baseline evaluate.py JSON artifact")
    parser.add_argument("candidate", type=Path, help="Candidate evaluate.py JSON artifact")
    parser.add_argument(
        "--facets",
        type=Path,
        help="Optional CSV or JSONL mapping paper_id -> slice attributes (language, domain, ...)",
    )
    parser.add_argument("--output", type=Path, help="Write structured JSON comparison here")
    parser.add_argument("--markdown", type=Path, help="Write Markdown report here")
    parser.add_argument(
        "--allow-version-mismatch",
        action="store_true",
        help="Compare artifacts produced by different metrics_version values (not recommended)",
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit 1 if any primary metric, pass_rate, or subgroup slice significantly regresses",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.0,
        help="Maximum tolerated primary metric regression before failing (default 0.0)",
    )
    parser.add_argument(
        "--slice-tolerance",
        type=float,
        default=0.02,
        help="Maximum tolerated subgroup slice regression before failing (default 0.02)",
    )
    parser.add_argument(
        "--min-slice-n",
        type=int,
        default=5,
        help="Minimum paired papers in a facet slice to gate it (default 5)",
    )
    parser.add_argument(
        "--n-boot", type=int, default=2000, help="Bootstrap resamples (default 2000)"
    )
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed (default 42)")
    args = parser.parse_args(argv)

    base = json.loads(args.baseline.read_text(encoding="utf-8"))
    cand = json.loads(args.candidate.read_text(encoding="utf-8"))
    facets = load_facets(args.facets) if args.facets else None
    diff = compare_eval_artifacts(
        base,
        cand,
        facets=facets,
        allow_version_mismatch=args.allow_version_mismatch,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    failures = (
        evaluate_regression_gate(
            diff,
            tolerance=args.tolerance,
            min_slice_n=args.min_slice_n,
            slice_tolerance=args.slice_tolerance,
        )
        if args.fail_on_regression
        else None
    )
    if failures is not None:
        diff["gate"] = {"passed": not failures, "failures": failures}

    md = render_markdown_report(diff, failures=failures)
    print(md)

    if args.output:
        args.output.write_text(json.dumps(diff, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.markdown:
        args.markdown.write_text(md, encoding="utf-8")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
