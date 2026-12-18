#!/usr/bin/env python3
"""scripts/run_size_replication.py -- does the small finding result replicate?

Prespecified after the size split (results/size_split.csv) and before looking at
any other classifier: on ChestX-Det, take the small half (annotation area at or
below the median of the main analysis) and test the two methods that beat the
center prior there (HiResCAM, Score-CAM) against the center prior in every
other classifier scored on the same 150 instances: ResNet-18 seeds 43 and 44,
the rerun of seed 42, ResNet-18 at 224 x 224, and ViT-Tiny. EfficientNet-B0 and
ResNet-18 seed 42 are reported separately (they formed the pooled discovery).
Image clustered bootstrap (5000, rng 2027), Wilcoxon on image means, Holm over
the 2 methods x 5 replication classifiers.
Output: results/size_replication.csv
"""
import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_revision_analyses import (load_main, cluster_index, cluster_boot_mean,  # noqa: E402
                                   image_level, wilcoxon_p, holm)

R = sys.argv[1] if len(sys.argv) > 1 else "results"
RUN = os.path.join(R, "v8_runs")
METHODS = ["HiResCAM", "Score-CAM"]
rng = np.random.default_rng(2027)

d = load_main(R)
cxr = d[d.dataset == "cxr"]
# the median is the one used in the discovery split (pooled backbones)
med = float(pd.read_csv(os.path.join(R, "size_split.csv")).query("dataset == 'cxr'").median_area.iloc[0])

runs = {"ResNet-18, seed 42": ("discovery", cxr[cxr.backbone == "resnet18"]),
        "EfficientNet-B0, seed 42": ("discovery", cxr[cxr.backbone == "efficientnet_b0"])}
for tag, f in [("ResNet-18, seed 43", "cxr_resnet18_s43"), ("ResNet-18, seed 44", "cxr_resnet18_s44"),
               ("ResNet-18, seed 42 rerun", "cxr_resnet18_rerun"),
               ("ResNet-18, 224 x 224", "cxr_resnet18_224"), ("ViT-Tiny, seed 42", "cxr_vit_tiny")]:
    p = os.path.join(RUN, f + "_per_instance.csv")
    if os.path.exists(p):
        r = pd.read_csv(p)
        r["cluster"] = "cxr/" + r["image_id"].astype(str)
        runs[tag] = ("replication", r)

rows = []
for tag, (role, r) in runs.items():
    w = r.pivot_table(index="instance", columns="map", values="CFS")
    meta = r.drop_duplicates("instance").set_index("instance")
    small = meta["cfs_tau"].reindex(w.index) <= med
    h = w[small.values]
    cl = meta["cluster"].reindex(h.index).values
    _, g = cluster_index(cl)
    for m in METHODS:
        diff = (h[m] - h["Centre bias"]).values
        mean, lo, hi = cluster_boot_mean(diff, g, rng, n=5000)
        rows.append(dict(classifier=tag, role=role, method=m, n=int(len(h)), median_area=med,
                         cfs=float(h[m].mean()), center=float(h["Centre bias"].mean()),
                         margin=mean, lo=lo, hi=hi, p=wilcoxon_p(image_level(diff, g))))
o = pd.DataFrame(rows)
rep = o.role == "replication"
o["p_holm"] = np.nan
o.loc[rep, "p_holm"] = holm(o.loc[rep, "p"].values)
o.to_csv(os.path.join(R, "size_replication.csv"), index=False)
print(o.round(4).to_string())
