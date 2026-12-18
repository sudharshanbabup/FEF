#!/usr/bin/env python3
"""scripts/run_size_split.py -- CFS margins split at the median annotation area.

Prespecified: one split per dataset at the median annotation fraction
(cfs_tau, identical for every map of an instance), margins of every method
over the center prior and over the class training prior, image clustered
bootstrap (5000), Holm over 2 datasets x 2 halves x 6 methods x 2 priors.
Output: results/size_split.csv
"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_revision_analyses import (load_main, cluster_index, cluster_boot_mean,  # noqa: E402
                                   image_level, wilcoxon_p, holm)
METHODS = ["Grad-CAM", "HiResCAM", "Grad-CAM++", "Score-CAM", "Integrated Gradients", "GradientSHAP"]
R = sys.argv[1] if len(sys.argv) > 1 else "results"
d = load_main(R)
pr = pd.read_csv(os.path.join(R, "spatial_priors_per_instance.csv"))
rng = np.random.default_rng(2026)
rows = []
for ds in ["cxr", "isic"]:
    s = d[d.dataset == ds]
    w = s.pivot_table(index=["backbone", "instance"], columns="map", values="CFS")
    meta = s.drop_duplicates(["backbone", "instance"]).set_index(["backbone", "instance"])
    w["cluster"] = meta["cluster"].reindex(w.index).values
    w["area"] = meta["cfs_tau"].reindex(w.index).values
    pc = pr[(pr.dataset == ds) & (pr["prior"] == "Training prior, class")]
    w["class_prior"] = pc.set_index("instance")["CFS"].reindex(w.index.get_level_values("instance")).values
    med = float(np.median(w["area"]))
    for half, k in [("small", w["area"] <= med), ("large", w["area"] > med)]:
        h = w[k]
        _, g = cluster_index(h["cluster"].values)
        for ref, col in [("center", "Centre bias"), ("class", "class_prior")]:
            for m in METHODS:
                diff = (h[m] - h[col]).values
                mean, lo, hi = cluster_boot_mean(diff, g, rng, n=5000)
                rows.append(dict(dataset=ds, half=half, median_area=med, ref=ref, method=m,
                                 n=int(len(h)), ref_cfs=float(h[col].mean()), cfs=float(h[m].mean()),
                                 margin=mean, lo=lo, hi=hi, p=wilcoxon_p(image_level(diff, g))))
o = pd.DataFrame(rows); o["p_holm"] = holm(o.p.values)
o.to_csv(os.path.join(R, "size_split.csv"), index=False)
print(o.groupby(["dataset", "half", "ref"]).apply(lambda t: t.loc[t.margin.idxmax(), ["method", "n", "cfs", "ref_cfs", "margin", "lo", "hi", "p_holm"]]).round(3).to_string())
print(o.groupby(["dataset","half","ref"]).apply(lambda t: int(((t.lo>0)&(t.p_holm<0.05)).sum())).to_string())
