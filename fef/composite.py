"""fef/composite.py -- the composite faithfulness index.

Design note (this is a deliberate departure from the usual practice of min-max
normalising each metric *across the methods being compared*).  Cross-method
min-max is degenerate for a leaderboard: whichever method wins every metric is
mapped to exactly 1.0 and whichever loses every metric to exactly 0.0, so the
printed magnitudes carry no information beyond the ranking, and they change if a
single method is added to or removed from the comparison.

FEF therefore reports the composite on a *fixed, method-independent* scale: each
metric is first mapped to a common "higher = more faithful" [0,1] range using
bounds intrinsic to the metric, then equally weighted.

    AOPC            in [-1, 1]  ->  (AOPC + 1) / 2
    Deletion AUC    in [ 0, 1]  ->  1 - Deletion AUC
    Insertion AUC   in [ 0, 1]  ->  Insertion AUC
    Sensitivity-n   in [-1, 1]  ->  (r + 1) / 2
    CFS             in [ 0, 1]  ->  CFS

Consequences: the magnitudes are reproducible from the per-image score files,
comparable across datasets and backbones, and unchanged by the composition of
the method pool.  Rank-based and z-score aggregations are also provided so that
the robustness of the ordering to the aggregation choice can be reported.
"""
from __future__ import annotations
import numpy as np
from scipy import stats
from .metrics import METRICS


def to_unit(metric: str, value):
    v = np.asarray(value, dtype=float)
    if metric in ("AOPC", "Sensitivity-n"):
        return np.clip((v + 1.0) / 2.0, 0.0, 1.0)
    if metric == "Deletion AUC":
        return np.clip(1.0 - v, 0.0, 1.0)
    return np.clip(v, 0.0, 1.0)                       # Insertion AUC, CFS


def composite_from_metrics(per_metric: dict, metrics=METRICS) -> float:
    """Equal-weight mean of the unit-scaled metrics (NaN metrics are skipped)."""
    vals = [to_unit(m, per_metric[m]) for m in metrics
            if m in per_metric and np.isfinite(per_metric[m])]
    return float(np.mean(vals)) if vals else float("nan")


def composite_per_image(rows: list[dict], metrics=METRICS) -> np.ndarray:
    return np.array([composite_from_metrics(r, metrics) for r in rows])


# ----------------------------------------------------------- robustness checks
def aggregate_zscore(table: dict) -> dict:
    """``table``: metric -> {method: mean}. Z-score each metric across methods."""
    methods = list(next(iter(table.values())))
    out = {m: [] for m in methods}
    for metric, row in table.items():
        v = np.array([row[m] for m in methods], float)
        v = to_unit(metric, v)
        z = (v - v.mean()) / (v.std() + 1e-12)
        for m, zz in zip(methods, z):
            out[m].append(zz)
    return {m: float(np.mean(v)) for m, v in out.items()}


def aggregate_rank(table: dict) -> dict:
    """Mean rank across metrics (1 = most faithful)."""
    methods = list(next(iter(table.values())))
    out = {m: [] for m in methods}
    for metric, row in table.items():
        v = to_unit(metric, np.array([row[m] for m in methods], float))
        r = stats.rankdata(-v)
        for m, rr in zip(methods, r):
            out[m].append(rr)
    return {m: float(np.mean(v)) for m, v in out.items()}


def aggregate_minmax(table: dict) -> dict:
    """Legacy cross-method min-max aggregation, kept for the robustness table."""
    methods = list(next(iter(table.values())))
    out = {m: [] for m in methods}
    for metric, row in table.items():
        v = to_unit(metric, np.array([row[m] for m in methods], float))
        lo, hi = v.min(), v.max()
        v = np.zeros_like(v) if hi - lo < 1e-12 else (v - lo) / (hi - lo)
        for m, vv in zip(methods, v):
            out[m].append(vv)
    return {m: float(np.mean(v)) for m, v in out.items()}
