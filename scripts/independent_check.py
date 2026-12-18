"""Independent re-derivation of the manuscript's headline numbers.

Deliberately does NOT import fef.*: the composite, the unit scaling and the
means are re-implemented from the paper's equations so that an error in the
toolkit would show up as a disagreement rather than propagate silently.
"""
import glob, re, sys
import numpy as np, pandas as pd

M = ["AOPC", "Deletion AUC", "Insertion AUC", "Sensitivity-n", "CFS"]

def unit(name, v):                      # Eq. (8)
    if name in ("AOPC", "Sensitivity-n"): return np.clip((v + 1) / 2, 0, 1)
    if name == "Deletion AUC":           return np.clip(1 - v, 0, 1)
    return np.clip(v, 0, 1)

df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("results/*_per_instance.csv"))],
               ignore_index=True).rename(columns={"map": "attribution"})
df["comp"] = np.mean([unit(m, df[m].to_numpy()) for m in M], axis=0)

macros = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}",
                         open("paper_3/numbers.tex").read()))
KEY = {"Grad-CAM": "GradCAM", "HiResCAM": "HiResCAM", "Grad-CAM++": "GradCAMpp",
       "Score-CAM": "ScoreCAM", "Integrated Gradients": "IG",
       "GradientSHAP": "GradSHAP", "Random": "Random", "Centre bias": "Centre",
       "Sobel edge": "Sobel"}
bad = 0
for ds, dk in (("cxr", "Cxr"), ("isic", "Isic")):
    g = df[df.dataset == ds]
    for name, k in KEY.items():
        mine = g[g.attribution == name]["comp"].mean()
        claimed = float(macros[f"C{k}{dk}"])
        ok = abs(mine - claimed) < 5e-4
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {ds:5s} {name:22s} independent={mine:.4f} "
              f"manuscript={claimed:.4f}")

# classifier metrics straight from the checkpoint summary
import json
C = json.load(open("checkpoints/classification_metrics.json"))
for tag, key in (("cxr_resnet18", "AurocCxrRn"), ("cxr_efficientnet_b0", "AurocCxrEb"),
                 ("isic_resnet18", "AurocIsicRn"), ("isic_efficientnet_b0", "AurocIsicEb")):
    mine, claimed = C[tag]["macro_auroc"], float(macros[key])
    ok = abs(mine - claimed) < 5e-4
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} AUROC {tag:22s} independent={mine:.4f} manuscript={claimed:.4f}")

# instance and row counts
n_rows, n_inst = len(df), df.groupby(["dataset", "backbone"]).instance.nunique().sum()
for got, key in ((n_rows, "NRows"), (n_inst, "NInstances")):
    ok = str(got) == macros[key]
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} count {key:12s} independent={got} manuscript={macros[key]}")

# quality sweep: methods must respond to classifier quality, controls must not
import glob as _g
from scipy import stats as _st
q = pd.concat([pd.read_csv(f) for f in sorted(_g.glob("results/*_quality_sweep.csv"))],
              ignore_index=True)
qa = (q.groupby(["dataset", "backbone", "checkpoint", "method", "is_control"],
                as_index=False).agg(cfs=("cfs", "mean"), auroc=("test_auroc", "first")))
npos = ntot = nconst = nctot = 0
for (ds, bb, m), gm in qa.groupby(["dataset", "backbone", "method"]):
    gm = gm.sort_values("auroc")
    if gm["cfs"].std() < 1e-12:
        nconst += 1; nctot += 1
    elif bool(gm["is_control"].iloc[0]):
        nctot += 1
    else:
        ntot += 1
        npos += _st.pearsonr(gm["auroc"], gm["cfs"]).statistic > 0
for got, key in ((npos, "QualNPos"), (ntot, "QualNTotal"),
                 (nconst, "QualNCtrlConstant"), (nctot, "QualNCtrlTotal")):
    ok = str(got) == macros[key]
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} quality {key:18s} independent={got} manuscript={macros[key]}")

# independent-ladder quality test: unanimity across separate models
qi = pd.concat([pd.read_csv(f) for f in
                sorted(_g.glob("results/*_quality_independent_sweep.csv"))],
               ignore_index=True)
qia = (qi.groupby(["dataset", "backbone", "checkpoint", "method", "is_control"],
                  as_index=False).agg(cfs=("cfs", "mean"), auroc=("test_auroc", "first")))
ipos = itot = iconst = ictot = 0
for (ds, bb, m), gm in qia.groupby(["dataset", "backbone", "method"]):
    gm = gm.sort_values("auroc")
    if gm["cfs"].std() < 1e-12:
        iconst += 1; ictot += 1
    elif bool(gm["is_control"].iloc[0]):
        ictot += 1
    else:
        itot += 1
        ipos += _st.pearsonr(gm["auroc"], gm["cfs"]).statistic > 0
for got, key in ((ipos, "IndNPos"), (itot, "IndNTotal"),
                 (iconst, "IndNCtrlConstant"), (ictot, "IndNCtrlTotal")):
    ok = str(got) == macros[key]
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} ladder  {key:18s} independent={got} manuscript={macros[key]}")

# control crossings
for ds, dk in (("cxr", "Cxr"), ("isic", "Isic")):
    g = df[df.dataset == ds]
    ctrl = max(["Random", "Centre bias", "Sobel edge"],
               key=lambda m: g[g.attribution == m]["comp"].mean())
    thr = g[g.attribution == ctrl]["comp"].mean()
    n_below = sum(g[g.attribution == m]["comp"].mean() <= thr for m in KEY
                  if m not in ("Random", "Centre bias", "Sobel edge"))
    ok = str(n_below) == macros[f"NBelowCtrl{dk}"] and ctrl == macros[f"BestCtrl{dk}"].replace("Centre bias", "Centre bias")
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} controls {ds:5s} strongest={ctrl!r} n_below={n_below} "
          f"manuscript={macros[f'BestCtrl{dk}']!r}/{macros[f'NBelowCtrl{dk}']}")

print("\n" + ("INDEPENDENT CHECK PASSED" if bad == 0 else f"{bad} DISAGREEMENTS"))
sys.exit(1 if bad else 0)
