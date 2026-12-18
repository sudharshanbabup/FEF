"""fef/stats.py -- paired significance testing, effect sizes and bootstrap CIs."""
from __future__ import annotations
import itertools
import numpy as np
from scipy import stats


def bca_ci(x, n_boot=5000, ci=0.95, rng=None):
    """Bias-corrected and accelerated bootstrap CI for the mean."""
    rng = rng or np.random.default_rng(42)
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        m = float(np.mean(x)) if n else float("nan")
        return m, m, m
    theta = x.mean()
    boot = rng.choice(x, size=(n_boot, n), replace=True).mean(axis=1)
    prop = np.clip((boot < theta).mean(), 1e-6, 1 - 1e-6)
    z0 = stats.norm.ppf(prop)
    tot = x.sum()
    jack = (tot - x) / (n - 1)                        # leave-one-out means
    jm = jack.mean()
    num = ((jm - jack) ** 3).sum()
    den = 6.0 * (((jm - jack) ** 2).sum() ** 1.5)
    a = num / den if den > 0 else 0.0
    zl, zu = stats.norm.ppf((1 - ci) / 2), stats.norm.ppf((1 + ci) / 2)

    def adj(z):
        return float(np.clip(stats.norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z))), 0, 1))

    lo, hi = np.quantile(boot, [adj(zl), adj(zu)])
    return float(theta), float(lo), float(hi)


def cliffs_delta(a, b) -> float:
    """Non-parametric effect size in [-1, 1]; |d| >= 0.474 is conventionally large."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (len(a) * len(b)))


def pairwise_wilcoxon(per_method: dict, alpha=0.05, correction="holm"):
    """Paired Wilcoxon signed-rank tests over all method pairs.

    Returns a list of dicts with the raw p, the corrected p, the corrected
    threshold, the median paired difference and Cliff's delta.
    """
    methods = list(per_method)
    pairs = list(itertools.combinations(methods, 2))
    raw = []
    for a, b in pairs:
        u, v = np.asarray(per_method[a], float), np.asarray(per_method[b], float)
        ok = np.isfinite(u) & np.isfinite(v)
        u, v = u[ok], v[ok]
        try:
            p = float(stats.wilcoxon(u, v, zero_method="wilcox").pvalue)
        except ValueError:
            p = 1.0
        raw.append(dict(a=a, b=b, n=int(ok.sum()), p_raw=p,
                        median_diff=float(np.median(u - v)),
                        cliffs_delta=cliffs_delta(u, v)))
    m = len(pairs)
    if correction == "holm":
        order = np.argsort([r["p_raw"] for r in raw])
        running = 0.0
        for rank, i in enumerate(order):
            adj = min(1.0, max(running, (m - rank) * raw[i]["p_raw"]))
            running = adj
            raw[i]["p_adj"] = adj
        thresh = alpha
    else:                                              # Bonferroni
        thresh = alpha / m
        for r in raw:
            r["p_adj"] = min(1.0, r["p_raw"] * m)
    for r in raw:
        r["significant"] = bool(r["p_adj"] < alpha)
    return raw, thresh, m


def benjamini_hochberg(pvals, q=0.05):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    thresh = q * (np.arange(1, n + 1) / n)
    passed = p[order] <= thresh
    k = np.max(np.where(passed)[0]) + 1 if passed.any() else 0
    out = np.zeros(n, bool)
    out[order[:k]] = True
    return out
