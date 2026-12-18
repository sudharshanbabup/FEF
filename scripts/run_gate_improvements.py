#!/usr/bin/env python3
"""scripts/run_gate_improvements.py -- prespecified attempts to improve the gate.

The version_8 gate (run_reliability.py, "All annotation-free") reached a
within-dataset AUROC of 0.66 / 0.73 and fell below chance across datasets.
This script tests four changes, fixed before any result was seen, and reports
every one of them, whether it helps or not:

  V1 center margins  : add the margin of each fidelity metric over the
                       center prior on the same image (annotation free).
  V2 domain scaling  : standardize every feature within each
                       (dataset, backbone, method) cell using that cell's own
                       unlabeled rows, so a gate trained on one dataset sees
                       features on the same scale in the other.  Needs no
                       target labels, only target maps.
  V3 boosting        : histogram gradient boosting with library defaults
                       instead of logistic regression.
  V4 = V1 + V2       : both changes together.

Same label (CFS <= center prior CFS), same GroupKFold by image, same image
clustered bootstrap (2000) as run_reliability.py.

Usage: python scripts/run_gate_improvements.py --results results
Output: results/gate_improvements.json
"""
from __future__ import annotations

import argparse, json, os, sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_reliability import (FID, METHODS, KEYS, FEATURE_SETS, load, model,  # noqa: E402
                             cluster_boot, calib)

BASE = FEATURE_SETS["All annotation-free"]
CELL = ["dataset", "backbone", "map"]


def add_center_margins(results_dir, x):
    import glob
    files = [f for f in sorted(glob.glob(os.path.join(results_dir, "*_per_instance.csv")))
             if os.path.basename(f).count("_") >= 3]
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    c = d[d["map"] == "Centre bias"][KEYS + FID].rename(columns={f: "cen_" + f for f in FID})
    x = x.merge(c, on=KEYS)
    for f in FID:
        x["dc_" + f] = x[f] - x["cen_" + f]
    return x


def domain_scale(x, feats):
    """z-score each continuous feature inside its (dataset, backbone, method) cell."""
    x = x.copy()
    cont = [f for f in feats if not f.startswith("is_")]
    g = x.groupby(CELL)[cont]
    x[cont] = (x[cont] - g.transform("mean")) / g.transform("std").replace(0, 1)
    return x


def boost():
    return HistGradientBoostingClassifier(random_state=0)


def evaluate(x, feats, mk, rng):
    out = {"within": {}, "transfer": {}}
    for ds in ["cxr", "isic"]:
        s = x[x.dataset == ds].reset_index(drop=True).copy()
        p = np.full(len(s), np.nan); thr = np.full(len(s), np.nan)
        for tr, te in GroupKFold(n_splits=5).split(s, s["y_fail"], s["group"]):
            m = mk().fit(s.iloc[tr][feats].values, s.iloc[tr]["y_fail"].values)
            p[te] = m.predict_proba(s.iloc[te][feats].values)[:, 1]
            thr[te] = s.iloc[tr]["y_fail"].mean()
        s["p"] = p
        c = calib(s.y_fail, p, thr)
        out["within"][ds] = dict(auroc=float(roc_auc_score(s.y_fail, p)),
                                 auroc_ci=cluster_boot(s, "p", rng, roc_auc_score),
                                 brier=c["brier"], brier_ref=c["brier_ref"],
                                 ece=c["ece"], cal_slope=c["cal_slope"])
    for a, b in [("cxr", "isic"), ("isic", "cxr")]:
        tr = x[x.dataset == a]; te = x[x.dataset == b].reset_index(drop=True).copy()
        m = mk().fit(tr[feats].values, tr["y_fail"].values)
        te["p"] = m.predict_proba(te[feats].values)[:, 1]
        c = calib(te.y_fail, te.p, np.full(len(te), tr["y_fail"].mean()))
        out["transfer"][f"{a}->{b}"] = dict(
            auroc=float(roc_auc_score(te.y_fail, te.p)),
            auroc_ci=cluster_boot(te, "p", rng, roc_auc_score),
            brier=c["brier"], brier_ref=c["brier_ref"], cal_slope=c["cal_slope"])
    return out


def main(results_dir):
    x = load(results_dir)
    x = add_center_margins(results_dir, x)
    v1 = BASE + ["dc_" + f for f in FID]
    variants = {
        "V0 version_8 gate": (x, BASE, model),
        "V1 center margins": (x, v1, model),
        "V2 domain scaling": (domain_scale(x, BASE), BASE, model),
        "V3 boosting": (x, BASE, boost),
        "V4 center margins + domain scaling": (domain_scale(x, v1), v1, model),
    }
    res = {}
    for name, (xx, feats, mk) in variants.items():
        rng = np.random.default_rng(42)
        res[name] = evaluate(xx, feats, mk, rng)
        w, t = res[name]["within"], res[name]["transfer"]
        print(f"{name:36s} within CXR {w['cxr']['auroc']:.3f} ISIC {w['isic']['auroc']:.3f} | "
              f"c->i {t['cxr->isic']['auroc']:.3f} {np.round(t['cxr->isic']['auroc_ci'],3)} "
              f"i->c {t['isic->cxr']['auroc']:.3f} {np.round(t['isic->cxr']['auroc_ci'],3)} | "
              f"slope c->i {t['cxr->isic']['cal_slope']:.2f} i->c {t['isic->cxr']['cal_slope']:.2f}")
    json.dump(res, open(os.path.join(results_dir, "gate_improvements.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results")
    main(ap.parse_args().results)
