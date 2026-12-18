#!/usr/bin/env python3
"""scripts/run_revision_analyses.py -- version_8 reviewer-driven analyses.

Everything here is computed from the released score files; no model is run.

A. Image-clustered inference.  Both backbones are scored on the same images and
   a radiograph can carry several findings, so score rows are not independent.
   The resampling unit is the *image*: a bootstrap replicate draws image ids
   with replacement and keeps every row of each drawn image (all findings, both
   backbones, all maps).  Paired tests are run on image-level means of the
   paired differences.
B. Composite weighting.  FEF_alpha = alpha * F_pred + (1 - alpha) * CFS, with
   F_pred the mean of the four fixed-scale prediction-fidelity terms; alpha = 0.8
   is the equal-weight composite of the paper.
C. Per-finding comparisons against the centre prior with all six methods,
   Holm correction over every (finding, method) pair, and a split-half check of
   the optimism of picking the best method per finding.
D. Seed robustness of the central claim, using the two independently seeded
   full-data ResNet-18 models of the quality ladder (CFS only).

Output: <results>/revision_summary.json
"""
from __future__ import annotations
import argparse
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

METHODS = ["Grad-CAM", "HiResCAM", "Grad-CAM++", "Score-CAM",
           "Integrated Gradients", "GradientSHAP"]
CONTROLS = ["Random", "Centre bias", "Sobel edge"]
MAPS = METHODS + CONTROLS
N_BOOT = 5000
SEED = 42


# ----------------------------------------------------------------- helpers
def load_main(results):
    fs = [f for f in glob.glob(os.path.join(results, "*_per_instance.csv"))
          if os.path.basename(f).count("_") >= 3]
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d = d[d["map"].isin(MAPS)].copy()
    d["F_pred"] = ((d["AOPC"] + 1) / 2 + (1 - d["Deletion AUC"]) + d["Insertion AUC"]
                   + (d["Sensitivity-n"] + 1) / 2) / 4
    d["FEF"] = (4 * d["F_pred"] + d["CFS"]) / 5
    d["cluster"] = d["dataset"] + "/" + d["image_id"].astype(str)
    return d


def wide(d, col):
    """rows = (backbone, instance), columns = map; plus the cluster id."""
    w = d.pivot_table(index=["backbone", "instance"], columns="map", values=col)
    cl = d.drop_duplicates(["backbone", "instance"]).set_index(["backbone", "instance"])["cluster"]
    w["cluster"] = cl.reindex(w.index).values
    return w


def cluster_index(clusters):
    u, inv = np.unique(clusters, return_inverse=True)
    return u, [np.where(inv == k)[0] for k in range(len(u))]


def cluster_boot_mean(values, groups, rng, n=N_BOOT):
    """Percentile CI of the row mean under image-level resampling."""
    values = np.asarray(values, float)
    sums = np.array([values[g].sum() for g in groups])
    cnts = np.array([len(g) for g in groups])
    pick = rng.integers(0, len(groups), size=(n, len(groups)))
    boot = sums[pick].sum(1) / cnts[pick].sum(1)
    return float(values.mean()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def iid_boot_width(values, rng, n=N_BOOT):
    values = np.asarray(values, float)
    b = rng.choice(values, size=(n, len(values)), replace=True).mean(1)
    return float(np.quantile(b, 0.975) - np.quantile(b, 0.025))


def image_level(diff, groups):
    return np.array([np.mean(diff[g]) for g in groups])


def rank_biserial(x):
    """Matched-pairs rank-biserial correlation of a set of paired differences."""
    x = np.asarray(x, float)
    x = x[x != 0]
    if len(x) == 0:
        return 0.0
    r = stats.rankdata(np.abs(x))
    return float((r[x > 0].sum() - r[x < 0].sum()) / r.sum())


def wilcoxon_p(x):
    x = np.asarray(x, float)
    if np.all(x == 0):
        return 1.0
    try:
        return float(stats.wilcoxon(x, zero_method="wilcox").pvalue)
    except ValueError:
        return 1.0


def holm(ps):
    ps = np.asarray(ps, float)
    m = len(ps)
    order = np.argsort(ps)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj


# ------------------------------------------------------------ A. clustering
def clustered_inference(d, rng):
    out = {}
    for ds in ["cxr", "isic"]:
        s = d[d.dataset == ds]
        W = wide(s, "FEF")
        C = wide(s, "CFS")
        _, groups = cluster_index(W["cluster"].values)
        res = {"n_rows": int(len(W)), "n_images": len(groups), "maps": {}, "pairs": [],
               "cfs_margin": {}, "fef_margin": {}}
        ratios = []
        for mp in MAPS:
            m, lo, hi = cluster_boot_mean(W[mp].values, groups, rng)
            iw = iid_boot_width(W[mp].values, rng)
            ratios.append((hi - lo) / iw)
            res["maps"][mp] = dict(mean=m, lo=lo, hi=hi, width_ratio=(hi - lo) / iw)
        res["ci_width_ratio_mean"] = float(np.mean(ratios))
        # pairwise method comparisons on the composite
        raw = []
        for a, b in itertools.combinations(METHODS, 2):
            diff = W[a].values - W[b].values
            il = image_level(diff, groups)
            m, lo, hi = cluster_boot_mean(diff, groups, rng)
            raw.append(dict(a=a, b=b, mean=m, median=float(np.median(diff)), lo=lo, hi=hi,
                            p=wilcoxon_p(il), r_rb=rank_biserial(il)))
        adj = holm([r["p"] for r in raw])
        for r, p in zip(raw, adj):
            r["p_holm"] = float(p)
            r["sig"] = bool(p < 0.05)
        res["pairs"] = raw
        res["n_sig_pairs"] = int(sum(r["sig"] for r in raw))
        # margins over the centre prior: annotation alignment and composite
        for key, M in [("cfs_margin", C), ("fef_margin", W)]:
            raw = []
            for mp in METHODS:
                diff = M[mp].values - M["Centre bias"].values
                il = image_level(diff, groups)
                m, lo, hi = cluster_boot_mean(diff, groups, rng)
                raw.append(dict(map=mp, mean=m, median=float(np.median(diff)), lo=lo, hi=hi,
                                p=wilcoxon_p(il), r_rb=rank_biserial(il)))
            adj = holm([r["p"] for r in raw])
            for r, p in zip(raw, adj):
                r["p_holm"] = float(p)
                res[key][r["map"]] = r
        out[ds] = res
    return out


# ------------------------------------------------------------ B. weighting
def weighting(d, rng):
    alphas = [0.0, 0.25, 0.5, 0.75, 0.8, 1.0]
    out = {}
    for ds in ["cxr", "isic"]:
        s = d[d.dataset == ds]
        Fp, C = wide(s, "F_pred"), wide(s, "CFS")
        _, groups = cluster_index(Fp["cluster"].values)
        ref = None
        res = {}
        for a in alphas:
            M = {mp: a * Fp[mp].values + (1 - a) * C[mp].values for mp in MAPS}
            means = {mp: float(M[mp].mean()) for mp in MAPS}
            order = sorted(MAPS, key=lambda k: -means[k])
            beats = []
            for mp in METHODS:
                _, lo, _ = cluster_boot_mean(M[mp] - M["Centre bias"], groups, rng, n=2000)
                if lo > 0:
                    beats.append(mp)
            meth_rank = [m for m in order if m in METHODS]
            res[str(a)] = dict(means=means, order=order, top=order[0],
                               centre_rank=order.index("Centre bias") + 1,
                               n_methods_above_centre_mean=int(sum(means[m] > means["Centre bias"] for m in METHODS)),
                               n_methods_sig_above_centre=len(beats), sig_above=beats,
                               method_order=meth_rank)
            if a == 0.8:
                ref = meth_rank
        for a in alphas:
            r = res[str(a)]["method_order"]
            tau = stats.kendalltau([ref.index(m) for m in METHODS],
                                   [r.index(m) for m in METHODS]).statistic
            res[str(a)]["kendall_vs_equal"] = float(tau)
        out[ds] = res
    return out


# ------------------------------------------------------ C. per-finding tests
def per_finding(d, rng):
    s = d[d.dataset == "cxr"]
    C = s.pivot_table(index=["backbone", "instance"], columns="map", values="CFS")
    meta = s.drop_duplicates(["backbone", "instance"]).set_index(["backbone", "instance"])
    C["cluster"] = meta["cluster"].reindex(C.index).values
    C["cls"] = meta["class_name"].reindex(C.index).values
    rows = []
    for cls in sorted(C["cls"].unique()):
        sub = C[C["cls"] == cls]
        _, groups = cluster_index(sub["cluster"].values)
        for mp in METHODS:
            diff = sub[mp].values - sub["Centre bias"].values
            il = image_level(diff, groups)
            m, lo, hi = cluster_boot_mean(diff, groups, rng, n=2000)
            rows.append(dict(cls=cls, map=mp, n_images=len(groups), mean=m, lo=lo, hi=hi,
                             p=wilcoxon_p(il)))
    adj = holm([r["p"] for r in rows])
    for r, p in zip(rows, adj):
        r["p_holm"] = float(p)
    # selection optimism: pick the best method on one half of the images,
    # measure its margin on the other half
    held, insample, pos = [], [], []
    for cls in sorted(C["cls"].unique()):
        sub = C[C["cls"] == cls]
        u, groups = cluster_index(sub["cluster"].values)
        if len(u) < 4:
            continue
        D = {mp: image_level(sub[mp].values - sub["Centre bias"].values, groups) for mp in METHODS}
        h_c, i_c, p_c = [], [], []
        for _ in range(2000):
            perm = rng.permutation(len(u))
            A, B = perm[: len(u) // 2], perm[len(u) // 2:]
            best = max(METHODS, key=lambda mp: D[mp][A].mean())
            i_c.append(D[best][A].mean())
            h_c.append(D[best][B].mean())
            p_c.append(D[best][B].mean() > 0)
        held.append(np.mean(h_c)); insample.append(np.mean(i_c)); pos.append(np.mean(p_c))
    n_best_pos = 0
    for cls in sorted(C["cls"].unique()):
        r = [x for x in rows if x["cls"] == cls]
        if max(x["mean"] for x in r) > 0:
            n_best_pos += 1
    return dict(rows=rows, n_tests=len(rows),
                n_sig_holm_pos=int(sum(r["p_holm"] < 0.05 and r["mean"] > 0 for r in rows)),
                n_sig_holm_neg=int(sum(r["p_holm"] < 0.05 and r["mean"] < 0 for r in rows)),
                n_ci_above_zero=int(sum(r["lo"] > 0 for r in rows)),
                n_classes=int(C["cls"].nunique()),
                n_classes_best_mean_pos=n_best_pos,
                split_half=dict(insample_margin=float(np.mean(insample)),
                                heldout_margin=float(np.mean(held)),
                                frac_heldout_positive=float(np.mean(pos))))


# --------------------------------------------------------------- D. seeds
def seeds(results, d, rng):
    out = {}
    for ds in ["cxr", "isic"]:
        per_seed = {}
        main = d[(d.dataset == ds) & (d.backbone == "resnet18")]
        C = main.pivot_table(index="instance", columns="map", values="CFS")
        cl = main.drop_duplicates("instance").set_index("instance")["cluster"].reindex(C.index).values
        per_seed["seed 42 (main)"] = (C, cl)
        q = pd.read_csv(os.path.join(results, f"{ds}_resnet18_quality_independent_sweep.csv"))
        for ck in ["100% data / seed 104", "100% data / seed 105"]:
            s = q[q.checkpoint == ck]
            Cq = s.pivot_table(index="instance", columns="method", values="cfs")
            clq = (ds + "/" + s.drop_duplicates("instance").set_index("instance")["image_id"].astype(str)
                   ).reindex(Cq.index).values
            per_seed[ck.replace("100% data / ", "")] = (Cq, clq)
        res = {}
        for name, (Cm, clu) in per_seed.items():
            _, groups = cluster_index(clu)
            mm = {}
            for mp in METHODS:
                diff = Cm[mp].values - Cm["Centre bias"].values
                m, lo, hi = cluster_boot_mean(diff, groups, rng, n=2000)
                mm[mp] = dict(mean=m, lo=lo, hi=hi)
            best = max(METHODS, key=lambda k: mm[k]["mean"])
            res[name] = dict(n=int(len(Cm)), margins=mm, best=best,
                             n_sig_above=int(sum(v["lo"] > 0 for v in mm.values())),
                             cfs_order=sorted(METHODS, key=lambda k: -float(Cm[k].mean())))
        names = list(res)
        taus = []
        for a, b in itertools.combinations(names, 2):
            ra, rb = res[a]["cfs_order"], res[b]["cfs_order"]
            taus.append(float(stats.kendalltau([ra.index(m) for m in METHODS],
                                               [rb.index(m) for m in METHODS]).statistic))
        out[ds] = dict(seeds=res, kendall_between_seeds=taus)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    d = load_main(a.results)
    out = dict(clustered=clustered_inference(d, rng), weighting=weighting(d, rng),
               per_finding=per_finding(d, rng), seeds=seeds(a.results, d, rng))
    json.dump(out, open(os.path.join(a.results, "revision_summary.json"), "w"), indent=1)
    c = out["clustered"]
    for ds in ["cxr", "isic"]:
        print(ds, "images", c[ds]["n_images"], "sig pairs", c[ds]["n_sig_pairs"],
              "CI width ratio", round(c[ds]["ci_width_ratio_mean"], 2))
        for mp, r in c[ds]["cfs_margin"].items():
            print(f"   CFS margin {mp:22s} {r['mean']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] p_holm={r['p_holm']:.3g}")
    for ds in ["cxr", "isic"]:
        for al, r in out["weighting"][ds].items():
            print(ds, al, r["top"], "centre rank", r["centre_rank"], "tau", round(r["kendall_vs_equal"], 2),
                  "sig>centre", r["sig_above"])
    pf = out["per_finding"]
    print("per finding:", {k: v for k, v in pf.items() if k != "rows"})
    for ds in ["cxr", "isic"]:
        for k, v in out["seeds"][ds]["seeds"].items():
            print(ds, k, v["n"], v["best"], round(v["margins"][v["best"]]["mean"], 3),
                  [round(v["margins"][v["best"]][q], 3) for q in ("lo", "hi")], "n_sig", v["n_sig_above"])
        print("  tau between seeds", out["seeds"][ds]["kendall_between_seeds"])


if __name__ == "__main__":
    main()
