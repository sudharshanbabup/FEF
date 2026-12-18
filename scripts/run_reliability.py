"""scripts/run_reliability.py -- per-case explanation reliability audit.

Question
--------
At deployment no expert annotation exists, so the annotation-aligned score
(CFS) cannot be computed for a new case. Can the quantities that *can* be
computed without an annotation -- the prediction-fidelity metrics of the map
(AOPC, deletion, insertion, Sensitivity-n), their margin over the
attribution-free random control on the same image, the agreement of the six
methods with each other, and the identity of the method -- tell us, case by
case, whether an explanation will fail to localise the finding better than a
fixed centre-biased Gaussian?

Unit of analysis : one (corpus, backbone, instance, method) row, six methods.
Failure label    : CFS(method) <= CFS(centre-bias control) on the same instance
                   (primary, --label not_better); --label strictly_worse counts
                   ties (both maps with zero overlap) as successes.
Learner          : L2-regularised logistic regression on standardised features.
Validation       : (a) within corpus, 5-fold GroupKFold with the *image* as the
                   group, so no image (and therefore no backbone twin of the
                   same image) is ever in both training and test folds;
                   (b) across corpora -- fit on one corpus, test on the other,
                   which is the external-transfer test of the gate.
Uncertainty      : cluster (image-level) bootstrap, 2,000 resamples.
Outputs          : results/reliability_summary.json, results/reliability_curves.json,
                   results/reliability_predictions.csv

No number in this file is tuned on the test folds: the regularisation strength
is fixed (C = 1.0) and all features are standardised inside each training fold.

Usage: python scripts/run_reliability.py --results results
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FID = ["AOPC", "Deletion AUC", "Insertion AUC", "Sensitivity-n"]
METHODS = ["Grad-CAM", "HiResCAM", "Grad-CAM++", "Score-CAM",
           "Integrated Gradients", "GradientSHAP"]
KEYS = ["dataset", "backbone", "instance"]
SEED = 42
N_BOOT = 2000


def load(results_dir: str, label: str = "not_better") -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(results_dir, "*_per_instance.csv")))
    files = [f for f in files if os.path.basename(f).count("_") >= 3]
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    m = d[d["map"].isin(METHODS)].copy()
    ctrl = d[d["map"] == "Centre bias"][KEYS + ["CFS"]].rename(columns={"CFS": "ctrl_CFS"})
    rnd = d[d["map"] == "Random"][KEYS + FID].rename(columns={f: "rnd_" + f for f in FID})
    x = m.merge(ctrl, on=KEYS).merge(rnd, on=KEYS)
    # margin over the random control (annotation-free)
    for f in FID:
        x["dr_" + f] = x[f] - x["rnd_" + f]
    # cross-method agreement on the same instance (annotation-free)
    for f in FID:
        g = x.groupby(KEYS)[f]
        x["cons_mean_" + f] = g.transform("mean")
        x["cons_dev_" + f] = x[f] - x["cons_mean_" + f]
    for meth in METHODS:
        x["is_" + meth] = (x["map"] == meth).astype(float)
    if label == "not_better":          # primary: no better than the centre prior
        x["y_fail"] = (x["CFS"] <= x["ctrl_CFS"]).astype(int)
    elif label == "strictly_worse":    # sensitivity: ties (both zero) count as success
        x["y_fail"] = (x["CFS"] < x["ctrl_CFS"]).astype(int)
    else:
        raise ValueError(label)
    x["group"] = x["dataset"] + "/" + x["image_id"].astype(str)
    return x


FEATURE_SETS = {
    "Fidelity": FID,
    "Fidelity + margins": FID + ["dr_" + f for f in FID],
    "Fidelity + margins + agreement": FID + ["dr_" + f for f in FID]
                                      + ["cons_dev_" + f for f in FID],
    "Method identity": ["is_" + m for m in METHODS],
    "Fidelity + method identity": FID + ["is_" + m for m in METHODS],
    "Single map (no agreement)": FID + ["dr_" + f for f in FID]
                                 + ["is_" + m for m in METHODS],
    "All annotation-free": FID + ["dr_" + f for f in FID]
                           + ["cons_dev_" + f for f in FID]
                           + ["is_" + m for m in METHODS],
}


def model():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=1.0, max_iter=2000))


def risk_coverage(y_fail, score_fail, grid):
    """Failure rate among the cases the gate *accepts*, accepting the lowest
    predicted failure probability first."""
    order = np.argsort(score_fail, kind="mergesort")
    yf = np.asarray(y_fail)[order]
    n = len(yf)
    out = []
    for c in grid:
        k = max(1, int(round(c * n)))
        out.append(float(yf[:k].mean()))
    return np.array(out)


def aurc(y_fail, score_fail):
    order = np.argsort(score_fail, kind="mergesort")
    yf = np.asarray(y_fail)[order]
    return float(np.mean(np.cumsum(yf) / np.arange(1, len(yf) + 1)))


def cluster_boot(df, pcol, rng, fn, n=N_BOOT):
    groups = df["group"].unique()
    idx = {g: np.where(df["group"].values == g)[0] for g in groups}
    vals = []
    for _ in range(n):
        pick = rng.choice(groups, size=len(groups), replace=True)
        ii = np.concatenate([idx[g] for g in pick])
        y = df["y_fail"].values[ii]
        if y.min() == y.max():
            continue
        vals.append(fn(y, df[pcol].values[ii]))
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def within_corpus(x, feats, return_thr=False):
    p = np.full(len(x), np.nan)
    thr = np.full(len(x), np.nan)
    for tr, te in GroupKFold(n_splits=5).split(x, x["y_fail"], x["group"]):
        mdl = model().fit(x.iloc[tr][feats].values, x.iloc[tr]["y_fail"].values)
        p[te] = mdl.predict_proba(x.iloc[te][feats].values)[:, 1]
        thr[te] = x.iloc[tr]["y_fail"].mean()     # prespecified: training prevalence
    return (p, thr) if return_thr else p


def calib(y, p, thr, n_bins=10):
    """Brier score, its reference (constant training prevalence), expected
    calibration error, calibration slope and calibration-in-the-large, and
    sensitivity / specificity for flagging a failure when p >= thr."""
    y, p, thr = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6), np.asarray(thr, float)
    brier = float(np.mean((p - y) ** 2))
    brier_ref = float(np.mean((thr - y) ** 2))
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece, diag = 0.0, []
    for b in range(n_bins):
        k = bins == b
        if k.any():
            ece += k.mean() * abs(p[k].mean() - y[k].mean())
            diag.append([float(p[k].mean()), float(y[k].mean()), int(k.sum())])
    lg = np.log(p / (1 - p))
    slope = float(LogisticRegression(C=1e6, max_iter=1000).fit(lg[:, None], y).coef_[0, 0])
    flag = p >= thr
    sens = float(flag[y == 1].mean()) if (y == 1).any() else float("nan")
    spec = float((~flag[y == 0]).mean()) if (y == 0).any() else float("nan")
    return dict(brier=brier, brier_ref=brier_ref, ece=float(ece), cal_slope=slope,
                cal_in_large=float(p.mean() - y.mean()), sens=sens, spec=spec,
                diagram=diag)


def main(results_dir: str, label: str = "not_better"):
    rng = np.random.default_rng(SEED)
    x = load(results_dir, label)
    sfx = "" if label == "not_better" else "_" + label
    grid = np.round(np.linspace(0.1, 1.0, 19), 3)
    summary = {"label": label, "n_rows": int(len(x)),
               "tie_rate": {ds: float((x[x.dataset == ds]["CFS"] == x[x.dataset == ds]["ctrl_CFS"]).mean()) for ds in ["cxr", "isic"]},
               "base_fail": {ds: float(x[x.dataset == ds]["y_fail"].mean())
                             for ds in ["cxr", "isic"]},
               "base_fail_by_method": {
                   ds: {m: float(x[(x.dataset == ds) & (x["map"] == m)]["y_fail"].mean())
                        for m in METHODS} for ds in ["cxr", "isic"]},
               "within": {}, "transfer": {}}
    curves = {"coverage": grid.tolist()}
    preds = []
    for name, feats in FEATURE_SETS.items():
        summary["within"][name] = {}
        for ds in ["cxr", "isic"]:
            s = x[x.dataset == ds].reset_index(drop=True).copy()
            s["p"], thr = within_corpus(s, feats, return_thr=True)
            auc = float(roc_auc_score(s.y_fail, s.p))
            ap = float(average_precision_score(s.y_fail, s.p))
            summary["within"][name][ds] = dict(
                auroc=auc, auroc_ci=cluster_boot(s, "p", rng, roc_auc_score),
                auprc=ap, base=float(s.y_fail.mean()),
                aurc=aurc(s.y_fail, s.p),
                aurc_oracle=aurc(s.y_fail, s.y_fail + 1e-9 * rng.random(len(s))),
                risk_at_50=float(risk_coverage(s.y_fail, s.p, [0.5])[0]),
                **calib(s.y_fail, s.p, thr))
            if name == "All annotation-free":
                curves[f"{ds}_gate"] = risk_coverage(s.y_fail, s.p, grid).tolist()
                curves[f"{ds}_oracle"] = risk_coverage(
                    s.y_fail, s.y_fail + 1e-9 * rng.random(len(s)), grid).tolist()
                curves[f"{ds}_random"] = [float(s.y_fail.mean())] * len(grid)
                gc = s[s["map"] == "Grad-CAM"]
                curves[f"{ds}_gradcam_only"] = float(gc.y_fail.mean())
                curves[f"{ds}_gradcam_coverage"] = float(1 / 6)
                preds.append(s[KEYS + ["image_id", "map", "CFS", "ctrl_CFS", "y_fail", "p"]])
        summary["transfer"][name] = {}
        for a, b in [("cxr", "isic"), ("isic", "cxr")]:
            tr = x[x.dataset == a]
            te = x[x.dataset == b].reset_index(drop=True).copy()
            mdl = model().fit(tr[feats].values, tr["y_fail"].values)
            te["p"] = mdl.predict_proba(te[feats].values)[:, 1]
            au = float(roc_auc_score(te.y_fail, te.p))
            summary["transfer"][name][f"{a}->{b}"] = dict(
                auroc=au, auroc_reversed=1.0 - au,
                auroc_ci=cluster_boot(te, "p", rng, roc_auc_score),
                auprc=float(average_precision_score(te.y_fail, te.p)),
                base=float(te.y_fail.mean()),
                **calib(te.y_fail, te.p, np.full(len(te), tr["y_fail"].mean())))
    # majority-class baseline: always predict the training prevalence
    summary["majority"] = {}
    for ds in ["cxr", "isic"]:
        s = x[x.dataset == ds].reset_index(drop=True)
        _, thr = within_corpus(s, FID, return_thr=True)
        c = calib(s.y_fail, thr, thr)
        summary["majority"][ds] = dict(auroc=0.5, brier=c["brier"],
                                       accuracy=float(max(s.y_fail.mean(), 1 - s.y_fail.mean())))
    # standardised coefficients of the full model, fitted on each corpus
    coefs = {}
    for ds in ["cxr", "isic"]:
        s = x[x.dataset == ds]
        f = FEATURE_SETS["Fidelity + margins + agreement"]
        mdl = model().fit(s[f].values, s["y_fail"].values)
        coefs[ds] = dict(zip(f, mdl[-1].coef_[0].round(4).tolist()))
    summary["coefficients_fail"] = coefs
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, f"reliability_summary{sfx}.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    with open(os.path.join(results_dir, f"reliability_curves{sfx}.json"), "w") as fh:
        json.dump(curves, fh, indent=1)
    pd.concat(preds).to_csv(os.path.join(results_dir, f"reliability_predictions{sfx}.csv"), index=False)
    for name in FEATURE_SETS:
        w = summary["within"][name]; t = summary["transfer"][name]
        print(f"{name:34s} CXR {w['cxr']['auroc']:.3f} {w['cxr']['auroc_ci']}  "
              f"ISIC {w['isic']['auroc']:.3f} {w['isic']['auroc_ci']}  "
              f"c->i {t['cxr->isic']['auroc']:.3f}  i->c {t['isic->cxr']['auroc']:.3f}")
    print("base", summary["base_fail"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--label", default="not_better", choices=["not_better", "strictly_worse"])
    a = ap.parse_args()
    main(a.results, a.label)
