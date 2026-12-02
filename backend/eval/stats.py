"""Bootstrap confidence intervals, resampling whole dialogues (items in a dialogue are
correlated, so resampling single replies would make intervals too narrow)."""
from __future__ import annotations

import random


def bootstrap_ci(groups: dict[str, list[float]], b: int = 2000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float, float]:
    """(mean, low, high) of the per-item mean, resampling groups (dialogues) with replacement."""
    ids = [g for g, v in groups.items() if v]
    vals = [x for g in ids for x in groups[g]]
    if not vals:
        return float("nan"), float("nan"), float("nan")
    mean = sum(vals) / len(vals)
    if len(ids) < 2:
        return mean, mean, mean
    rng = random.Random(seed)
    means = []
    for _ in range(b):
        pick = [x for g in (rng.choice(ids) for _ in ids) for x in groups[g]]
        means.append(sum(pick) / len(pick))
    means.sort()
    return mean, means[int(alpha / 2 * b)], means[int((1 - alpha / 2) * b) - 1]


def paired_diff(a: dict[str, dict[str, float]], b: dict[str, dict[str, float]], **kw):
    """Paired difference A - B over items both engines answered.
    a, b: {dialogue_id: {item_id: score}}. Returns (mean, low, high, n_items)."""
    diffs: dict[str, list[float]] = {}
    for g in a.keys() & b.keys():
        common = a[g].keys() & b[g].keys()
        if common:
            diffs[g] = [a[g][i] - b[g][i] for i in sorted(common)]
    mean, lo, hi = bootstrap_ci(diffs, **kw)
    return mean, lo, hi, sum(len(v) for v in diffs.values())


def significant(lo: float, hi: float) -> bool:
    """True if the interval excludes zero."""
    return lo > 0 or hi < 0
