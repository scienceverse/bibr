"""Statistical uncertainty and paired-comparison helpers for bibr validation.

Pure standard-library implementation (no scipy/numpy required):
- Exact Clopper-Pearson binomial confidence intervals (proper open-side bounds
  when ``k == 0`` or ``k == n``, never degenerate ``[1.0, 1.0]``).
- Wilson score confidence intervals.
- Document-clustered percentile bootstrap confidence intervals.
- Paired bootstrap delta CIs + simple win/loss/tie counts.
- Exact two-sided McNemar's test for paired binary outcomes.

Always pairs simple explanatory summaries (``k``, ``n``, wins/losses/ties)
with statistically rigorous interval and hypothesis estimates.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Sequence
from typing import Any

# ---------------------------------------------------------------------------
# Exact binomial / Clopper-Pearson & Wilson intervals
# ---------------------------------------------------------------------------


def _binom_pmf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    log_p = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    log_p += k * math.log(p) + (n - k) * math.log1p(-p)
    return math.exp(log_p)


def _binom_cdf_lower(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return sum(_binom_pmf(i, n, p) for i in range(k + 1))


def _binom_cdf_upper(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return sum(_binom_pmf(i, n, p) for i in range(k, n + 1))


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson binomial confidence interval.

    Uses monotone bisection on the exact binomial tail probability, giving
    exact open-side bounds at ``k == 0`` (``(0.0, 1 - (alpha/2)^(1/n))``) and
    ``k == n`` (``((alpha/2)^(1/n), 1.0)``).
    """
    if n <= 0:
        return (0.0, 1.0)
    k = max(0, min(k, n))
    half = alpha / 2.0

    if k == 0:
        lo = 0.0
    elif k == n:
        lo = half ** (1.0 / n)
    else:
        a, b = 0.0, k / n
        for _ in range(60):
            mid = (a + b) / 2.0
            if _binom_cdf_upper(k, n, mid) > half:
                b = mid
            else:
                a = mid
        lo = (a + b) / 2.0

    if k == n:
        hi = 1.0
    elif k == 0:
        hi = 1.0 - (half ** (1.0 / n))
    else:
        a, b = k / n, 1.0
        for _ in range(60):
            mid = (a + b) / 2.0
            if _binom_cdf_lower(k, n, mid) > half:
                a = mid
            else:
                b = mid
        hi = (a + b) / 2.0

    return (round(max(0.0, lo), 6), round(min(1.0, hi), 6))


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score confidence interval for ``k / n``."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 6), round(min(1.0, center + half), 6))


# ---------------------------------------------------------------------------
# Percentile helper & bootstrap CIs
# ---------------------------------------------------------------------------


def percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile on a non-empty sorted sequence."""
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _is_binary(values: Sequence[float]) -> bool:
    return bool(values) and all(v in (0.0, 1.0) for v in values)


def cluster_bootstrap_ci(
    values: Sequence[float],
    cluster_ids: Sequence[str] | None = None,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    binary: bool | None = None,
) -> tuple[float, float] | None:
    """Document-clustered percentile bootstrap confidence interval for the mean.

    When ``cluster_ids`` is provided, observations sharing a cluster ID (e.g.
    multiple tables or references from the same paper) are resampled together
    so correlated items never produce falsely narrow intervals.

    If observations are binary (``{0.0, 1.0}``) and degenerate (all 0 or all 1)
    with one observation per cluster, falls back to exact Clopper-Pearson
    bounds so ``k == n`` or ``k == 0`` does not report a misleading zero-width
    interval.
    """
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return None

    if cluster_ids is None:
        clusters: list[list[float]] = [[v] for v in vals]
    else:
        if len(cluster_ids) != n:
            raise ValueError("cluster_ids length must match values length")
        grouped: dict[str, list[float]] = {}
        for cid, v in zip(cluster_ids, vals, strict=True):
            grouped.setdefault(str(cid), []).append(v)
        clusters = list(grouped.values())

    n_clusters = len(clusters)
    if n_clusters < 2:
        # Fewer than two independent clusters cannot identify a population CI
        # (for both continuous and binary observations).
        return None

    is_bin = _is_binary(vals) if binary is None else binary

    # Exact Clopper-Pearson when all observations are identical binary outcomes
    # with at least two independent clusters (avoids degenerate [1.0, 1.0]).
    if is_bin and len(set(vals)) == 1:
        if n_clusters == n:
            k = sum(1 for v in vals if v >= 0.5)
            return clopper_pearson_ci(k, n, alpha=alpha)
        cluster_means = [sum(c) / len(c) for c in clusters]
        k_c = sum(1 for m in cluster_means if m >= 0.5)
        return clopper_pearson_ci(k_c, n_clusters, alpha=alpha)

    rng = random.Random(seed)  # noqa: S311 — deterministic statistical resampling
    cluster_sums = [sum(c) for c in clusters]
    cluster_lens = [len(c) for c in clusters]
    boot_means: list[float] = []
    for _ in range(n_boot):
        total = 0.0
        count = 0
        for _ in range(n_clusters):
            idx = rng.randrange(n_clusters)
            total += cluster_sums[idx]
            count += cluster_lens[idx]
        boot_means.append(total / count)
    boot_means.sort()
    lo = percentile(boot_means, alpha / 2.0)
    hi = percentile(boot_means, 1.0 - alpha / 2.0)
    return (round(lo, 6), round(hi, 6))


# ---------------------------------------------------------------------------
# Paired comparison tests
# ---------------------------------------------------------------------------


def mcnemar_exact_pvalue(b_only: int, c_only: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant paired outcomes.

    ``b_only`` is the number of items where baseline passed and candidate failed
    (regressions); ``c_only`` is the number where baseline failed and candidate
    passed (improvements).
    """
    n_disc = b_only + c_only
    if n_disc == 0:
        return 1.0
    k = min(b_only, c_only)
    tail = _binom_cdf_lower(k, n_disc, 0.5)
    return round(min(1.0, 2.0 * tail), 6)


def paired_bootstrap_delta_ci(
    a_values: Sequence[float],
    b_values: Sequence[float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    tie_eps: float = 1e-9,
) -> dict[str, Any]:
    """Paired bootstrap CI on ``mean(B) - mean(A)`` plus simple win/loss/tie counts.

    Always reports both intuitive counts (``improved``, ``regressed``,
    ``unchanged``) and formal uncertainty (``ci_lo``, ``ci_hi``,
    ``significant``, and ``mcnemar_p`` for binary inputs).
    """
    if len(a_values) != len(b_values):
        raise ValueError("a_values and b_values must have the same length")
    a = [float(v) for v in a_values]
    b = [float(v) for v in b_values]
    n = len(a)
    if n == 0:
        return {
            "n": 0,
            "mean_a": None,
            "mean_b": None,
            "delta": None,
            "ci_lo": None,
            "ci_hi": None,
            "significant": False,
            "insufficient_clusters": True,
            "improved": 0,
            "regressed": 0,
            "unchanged": 0,
            "mcnemar_p": None,
        }

    diffs = [bv - av for av, bv in zip(a, b, strict=True)]
    mean_a = statistics.fmean(a)
    mean_b = statistics.fmean(b)
    delta = mean_b - mean_a
    improved = sum(1 for d in diffs if d > tie_eps)
    regressed = sum(1 for d in diffs if d < -tie_eps)
    unchanged = n - improved - regressed

    is_bin = _is_binary(a) and _is_binary(b)
    mcnemar_p = mcnemar_exact_pvalue(regressed, improved) if is_bin else None

    if n < 2:
        return {
            "n": n,
            "mean_a": round(mean_a, 4),
            "mean_b": round(mean_b, 4),
            "delta": round(delta, 4),
            "ci_lo": None,
            "ci_hi": None,
            "significant": False,
            "insufficient_clusters": True,
            "improved": improved,
            "regressed": regressed,
            "unchanged": unchanged,
            "mcnemar_p": mcnemar_p,
        }

    if all(abs(d - diffs[0]) <= tie_eps for d in diffs):
        ci_lo = ci_hi = diffs[0]
    else:
        rng = random.Random(seed)  # noqa: S311 — deterministic statistical resampling
        boot: list[float] = []
        for _ in range(n_boot):
            boot.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
        boot.sort()
        ci_lo = percentile(boot, alpha / 2.0)
        ci_hi = percentile(boot, 1.0 - alpha / 2.0)

    if is_bin:
        # For binary metrics, require both non-zero discordant signal and
        # exact McNemar significance (or bootstrap CI excluding 0 when large).
        significant = (mcnemar_p is not None and mcnemar_p < alpha) or (ci_lo > 0.0 or ci_hi < 0.0)
    else:
        significant = ci_lo > 0.0 or ci_hi < 0.0

    return {
        "n": n,
        "mean_a": round(mean_a, 4),
        "mean_b": round(mean_b, 4),
        "delta": round(delta, 4),
        "ci_lo": round(ci_lo, 4),
        "ci_hi": round(ci_hi, 4),
        "significant": bool(significant),
        "insufficient_clusters": False,
        "improved": improved,
        "regressed": regressed,
        "unchanged": unchanged,
        "mcnemar_p": mcnemar_p,
    }


def summarize_metric(
    values: Sequence[float],
    *,
    cluster_ids: Sequence[str] | None = None,
    binary: bool | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Summarize a metric with both simple counts/rates and advanced distribution + 95% CI."""
    vals = sorted(float(v) for v in values)
    n = len(vals)
    if n == 0:
        return {
            "mean": None,
            "ci_95": None,
            "ci_status": "empty",
            "insufficient_clusters": False,
            "n_clusters": 0,
            "p10": None,
            "median": None,
            "min": None,
            "max": None,
            "n": 0,
        }
    n_clusters = len({str(cid) for cid in cluster_ids}) if cluster_ids is not None else n
    is_bin = _is_binary(vals) if binary is None else binary
    ci = cluster_bootstrap_ci(values, cluster_ids=cluster_ids, binary=is_bin, seed=seed)
    insufficient = ci is None
    out: dict[str, Any] = {
        "mean": round(statistics.fmean(vals), 4),
        "ci_95": [round(ci[0], 4), round(ci[1], 4)] if ci is not None else None,
        "ci_status": "insufficient_clusters" if insufficient else "ok",
        "insufficient_clusters": insufficient,
        "n_clusters": n_clusters,
        "p10": round(percentile(vals, 0.10), 4),
        "median": round(statistics.median(vals), 4),
        "min": round(vals[0], 4),
        "max": round(vals[-1], 4),
        "n": n,
    }
    if is_bin:
        out["k"] = sum(1 for v in vals if v >= 0.5)
    return out
