"""Zero-dependency paired statistical validation for ChainRsum vs. baseline.

Uses only Python stdlib (`math`, `random`) — no scipy dependency required.
  - Paired t-test: t = mean(d) / (std(d, ddof=1) / sqrt(n)), two-sided exact
    p-value via Student's t CDF (regularized incomplete beta function using
    Lentz's continued fraction).
  - 95% t confidence interval for the mean difference (t_crit via bisection).
  - Paired percentile bootstrap 95% CI (deterministic seeded RNG).
  - Relative improvement: RI = (mean_candidate - mean_baseline) / mean_baseline * 100
    (returns None when baseline mean is 0 to avoid division by zero).
"""
from __future__ import annotations

import math
import random
from typing import Mapping, Sequence


# ------------------------------------ Student's t CDF (regularized beta)
def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for incomplete beta I_x(a, b) (Numerical Recipes)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) for 0 <= x <= 1."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_pvalue(t_abs: float, df: int) -> float:
    """Exact two-sided p-value P(|T_df| >= t_abs)."""
    if df <= 0:
        raise ValueError(f"df must be positive, got {df}")
    if t_abs == 0.0:
        return 1.0
    if math.isinf(t_abs):
        return 0.0
    x = df / (df + t_abs * t_abs)
    return max(0.0, min(1.0, _betainc(0.5 * df, 0.5, x)))


def student_t_critical(df: int, alpha: float = 0.05) -> float:
    """Two-sided critical value t_{1 - alpha/2, df} via bisection."""
    if df <= 0:
        raise ValueError(f"df must be positive, got {df}")
    lo, hi = 0.0, 1.0
    while student_t_two_sided_pvalue(hi, df) > alpha:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_pvalue(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------- paired bootstrap & t-test
def paired_bootstrap_ci(
    diffs: Sequence[float],
    *,
    alpha: float = 0.05,
    n_boot: int = 10_000,
    seed: int = 42,
) -> tuple[float, float] | None:
    """Percentile bootstrap (1 - alpha) CI for mean(diffs)."""
    n = len(diffs)
    if n < 2 or n_boot <= 0:
        return None
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_boot))
    lo_idx = int(math.floor((alpha / 2.0) * (n_boot - 1)))
    hi_idx = int(math.ceil((1.0 - alpha / 2.0) * (n_boot - 1)))
    return (means[lo_idx], means[hi_idx])


def bootstrap_ci(
    groups: Mapping[str, Sequence[float]],
    *,
    alpha: float = 0.05,
    n_boot: int = 2_000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Dialogue-cluster bootstrap (mean, lo, hi) where groups map dialog_id -> scores."""
    vals = [list(v) for v in groups.values() if v]
    if not vals:
        return (0.0, 0.0, 0.0)
    flat = [x for g in vals for x in g]
    mean = sum(flat) / len(flat)
    if len(vals) < 2 or n_boot <= 0:
        return (mean, mean, mean)
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_boot):
        picked = rng.choices(vals, k=len(vals))
        pts = [x for g in picked for x in g]
        boot_means.append(sum(pts) / len(pts))
    boot_means.sort()
    lo_idx = int(math.floor((alpha / 2.0) * (len(boot_means) - 1)))
    hi_idx = int(math.ceil((1.0 - alpha / 2.0) * (len(boot_means) - 1)))
    return (mean, boot_means[lo_idx], boot_means[hi_idx])


def paired_t_test(
    candidate: Sequence[float],
    baseline: Sequence[float],
    *,
    alpha: float = 0.05,
    lower_is_better: bool = False,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict:
    """Compare aligned per-sample scores: candidate (e.g. ChainRsum) vs. baseline (Rsum).

    Returns JSON-safe dict (no NaN/Inf) with means, mean_diff, relative_improvement_pct,
    t_stat, df, p_value, ci_95_t, ci_95_bootstrap, direction, and significant flag.
    """
    if len(candidate) != len(baseline):
        raise ValueError(f"paired sequences differ in length ({len(candidate)} vs {len(baseline)})")
    n = len(candidate)
    if n == 0:
        return {
            "n": 0, "status": "no_paired_samples", "lower_is_better": lower_is_better,
            "baseline_mean": None, "candidate_mean": None, "mean_diff": None,
            "relative_improvement_pct": None, "t_stat": None, "df": None, "p_value": None,
            "ci_95_t": None, "ci_95_bootstrap": None, "direction": "unavailable",
            "significant": None,
        }

    mean_cand = sum(candidate) / n
    mean_base = sum(baseline) / n
    diffs = [c - b for c, b in zip(candidate, baseline)]
    mean_diff = sum(diffs) / n
    rel_imp = ((mean_cand - mean_base) / mean_base * 100.0) if mean_base != 0.0 else None

    if abs(mean_diff) == 0.0:
        direction = "unchanged"
    elif (mean_diff < 0.0) if lower_is_better else (mean_diff > 0.0):
        direction = "improved"
    else:
        direction = "worsened"

    if n < 2:
        return {
            "n": n, "status": "insufficient_samples", "lower_is_better": lower_is_better,
            "baseline_mean": mean_base, "candidate_mean": mean_cand, "mean_diff": mean_diff,
            "relative_improvement_pct": rel_imp, "t_stat": None, "df": 0, "p_value": None,
            "ci_95_t": None, "ci_95_bootstrap": None, "direction": direction,
            "significant": None,
        }

    df = n - 1
    var = sum((d - mean_diff) ** 2 for d in diffs) / df
    sd = math.sqrt(var)
    boot_ci = paired_bootstrap_ci(diffs, alpha=alpha, n_boot=n_boot, seed=seed)

    if sd == 0.0:
        if mean_diff == 0.0:
            return {
                "n": n, "status": "ok", "note": "zero variance (all differences equal 0)",
                "lower_is_better": lower_is_better,
                "baseline_mean": mean_base, "candidate_mean": mean_cand, "mean_diff": 0.0,
                "relative_improvement_pct": rel_imp, "t_stat": 0.0, "df": df, "p_value": 1.0,
                "ci_95_t": [0.0, 0.0], "ci_95_bootstrap": [0.0, 0.0],
                "direction": "unchanged", "significant": False,
            }
        return {
            "n": n, "status": "ok", "note": "zero variance (constant non-zero difference)",
            "lower_is_better": lower_is_better,
            "baseline_mean": mean_base, "candidate_mean": mean_cand, "mean_diff": mean_diff,
            "relative_improvement_pct": rel_imp, "t_stat": None, "df": df, "p_value": 0.0,
            "ci_95_t": [mean_diff, mean_diff],
            "ci_95_bootstrap": list(boot_ci) if boot_ci else [mean_diff, mean_diff],
            "direction": direction, "significant": True,
        }

    se = sd / math.sqrt(n)
    t_stat = mean_diff / se
    p_val = student_t_two_sided_pvalue(abs(t_stat), df)
    t_crit = student_t_critical(df, alpha=alpha)
    ci_t = [mean_diff - t_crit * se, mean_diff + t_crit * se]

    return {
        "n": n, "status": "ok", "lower_is_better": lower_is_better,
        "baseline_mean": mean_base, "candidate_mean": mean_cand, "mean_diff": mean_diff,
        "relative_improvement_pct": rel_imp, "t_stat": t_stat, "df": df, "p_value": p_val,
        "ci_95_t": ci_t, "ci_95_bootstrap": list(boot_ci) if boot_ci else None,
        "direction": direction, "significant": p_val < alpha,
    }

