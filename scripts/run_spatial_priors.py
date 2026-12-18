#!/usr/bin/env python3
"""scripts/run_spatial_priors.py -- a family of attribution-free spatial priors.

The centre-biased Gaussian of the main protocol is one prior.  This script asks
whether the "no method beats the prior" result depends on that particular
choice, by scoring, on exactly the instances of the leaderboard, a family of
maps that never query the classifier:

  * isotropic centre Gaussians with sigma = 0.125, 0.25 (protocol) and 0.5 of
    the image side (pixels at equal radius tie; the rank order breaks ties by
    index, so the three can differ by a few boundary pixels);
  * a horizontal and a vertical anisotropic Gaussian (sigma 0.5 by 0.125);
  * the mean training annotation (pooled over classes), and the mean training
    annotation of the explained class -- both estimated from the *training*
    split only, never from test annotations;
  * an area-matched random rectangle (area = mean training annotation area of
    the class, uniform position);
  * two image-conditioned maps that still use no attribution: grey-level
    intensity, its inverse (dark regions first) and Sobel edge magnitude (the
    last is the stored control).

CFS uses area-matched binarisation exactly as in the main protocol, so the same
test masks are reconstructed from the prepared arrays (checked against the
stored centre-bias CFS to 1e-12 before anything is computed).

Output: <results>/spatial_priors_per_instance.csv, spatial_priors_summary.json
"""
from __future__ import annotations
import argparse, io, json, os, sys, zipfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from fef import SEED
from fef.data import ArrayImages, MaskStore, CLASSES
from fef.baselines import baseline_map
from fef import metrics as MT

S_PREP, S = 224, 176
METHODS = ["Grad-CAM", "HiResCAM", "Grad-CAM++", "Score-CAM",
           "Integrated Gradients", "GradientSHAP"]


def mm(a):
    a = torch.as_tensor(a, dtype=torch.float32)
    lo, hi = a.min(), a.max()
    return (a - lo) / (hi - lo) if hi - lo > 1e-12 else torch.zeros_like(a)


def gauss(sx, sy):
    yy, xx = torch.meshgrid(torch.arange(S, dtype=torch.float32),
                            torch.arange(S, dtype=torch.float32), indexing="ij")
    c = (S - 1) / 2
    return mm(torch.exp(-((xx - c) ** 2) / (2 * (sx * S) ** 2) - ((yy - c) ** 2) / (2 * (sy * S) ** 2)))


def to176(m224: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(m224.astype(np.float32))[None, None]
    return F.interpolate(t, size=(S, S), mode="nearest")[0, 0] > 0.5


def cxr_training_masks(raw):
    """Rasterise the training polygons exactly as prepare_data does for test."""
    ann = json.load(open(os.path.join(raw, "cxr", "ChestX_Det_train.json")))
    per_cls = {c: [] for c in range(len(CLASSES["cxr"]))}
    for rec in ann:
        path = os.path.join(raw, "cxr", "train", rec["file_name"])
        with Image.open(path) as im:
            W, H = im.size
        masks = {}
        for s_, poly in zip(rec["syms"], rec["polygons"] or []):
            if s_ not in CLASSES["cxr"] or not poly:
                continue
            m = masks.setdefault(s_, Image.new("1", (S_PREP, S_PREP), 0))
            pts = [(x * S_PREP / W, y * S_PREP / H) for x, y in poly]
            if len(pts) >= 3:
                ImageDraw.Draw(m).polygon(pts, fill=1)
        for s_, m in masks.items():
            per_cls[CLASSES["cxr"].index(s_)].append(to176(np.asarray(m, bool)))
    return per_cls


def isic_training_masks(raw):
    import csv
    lab = {}
    with open(os.path.join(raw, "ISIC-2017_Training_Part3_GroundTruth.csv")) as f:
        for r in csv.DictReader(f):
            lab[r["image_id"]] = 1 if float(r["melanoma"]) > .5 else 2 if float(r["seborrheic_keratosis"]) > .5 else 0
    per_cls = {0: [], 1: [], 2: []}
    with zipfile.ZipFile(os.path.join(raw, "ISIC-2017_Training_Part1_GroundTruth.zip")) as zf:
        for n in zf.namelist():
            b = os.path.basename(n)
            if not b.endswith("_segmentation.png") or b.startswith("."):
                continue
            iid = b[: -len("_segmentation.png")]
            if iid not in lab:
                continue
            with Image.open(io.BytesIO(zf.read(n))) as m:
                arr = np.asarray(m.convert("L").resize((S_PREP, S_PREP), Image.NEAREST)) > 127
            per_cls[lab[iid]].append(to176(arr))
    return per_cls


def select(prep, ds):
    from scripts.run_evaluation import select_instances
    ids = np.load(f"{prep}/{ds}_test_ids.npy")
    masks = MaskStore(prep, ds, "test", S)
    rng = np.random.default_rng(SEED)
    rng.choice(64, size=8, replace=False)            # consumed by run_evaluation first
    return select_instances(masks, ids, 150, len(CLASSES[ds]), rng), masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    rows, summary = [], {}
    for ds in ["cxr", "isic"]:
        inst, masks = select(a.prepared, ds)
        test = ArrayImages(a.prepared, ds, "test", S)
        tr = cxr_training_masks(a.raw) if ds == "cxr" else isic_training_masks(a.raw)
        cls_prior = {c: mm(torch.stack(v).float().mean(0)) for c, v in tr.items() if v}
        pooled = mm(torch.cat([torch.stack(v).float() for v in tr.values() if v]).mean(0))
        cls_area = {c: float(torch.stack(v).float().mean()) for c, v in tr.items() if v}
        fixed = {"Centre, sigma 0.125": gauss(0.125, 0.125),
                 "Centre, sigma 0.25 (protocol)": baseline_map("Centre bias", torch.zeros(3, S, S)),
                 "Centre, sigma 0.5": gauss(0.5, 0.5),
                 "Horizontal band": gauss(0.5, 0.125),
                 "Vertical band": gauss(0.125, 0.5),
                 "Training prior, pooled": pooled}
        stored = pd.read_csv(os.path.join(a.results, f"{ds}_resnet18_per_instance.csv"))
        stored_c = stored[stored["map"] == "Centre bias"].set_index("instance")["CFS"]
        for j, (i_img, cls, img) in enumerate(inst):
            gt = masks.get(img, cls)
            x, _ = test[i_img]
            maps = dict(fixed)
            maps["Training prior, class"] = cls_prior[cls]
            rng = np.random.default_rng(SEED + j)
            side = max(1, int(round((cls_area[cls] * S * S) ** 0.5)))
            r0, c0 = (int(rng.integers(0, S - side + 1)) for _ in range(2))
            rect = torch.as_tensor(rng.random((S, S)) * 1e-3, dtype=torch.float32)
            rect[r0:r0 + side, c0:c0 + side] += 1.0
            maps["Random rectangle, area matched"] = mm(rect)
            maps["Image intensity"] = mm(x.mean(0))
            maps["Inverted intensity"] = mm(-x.mean(0))
            maps["Sobel edge"] = baseline_map("Sobel edge", x)
            for name, mp in maps.items():
                v, _ = MT.cfs(mp, gt, tau=None)
                rows.append(dict(dataset=ds, instance=j, image_id=img, class_index=cls,
                                 prior=name, CFS=v))
            v, _ = MT.cfs(fixed["Centre, sigma 0.25 (protocol)"], gt, tau=None)
            assert abs(v - stored_c.loc[j]) < 1e-9, (ds, j, v, stored_c.loc[j])
        print(ds, "masks verified against stored centre-bias CFS", flush=True)
    P = pd.DataFrame(rows)
    P.to_csv(os.path.join(a.results, "spatial_priors_per_instance.csv"), index=False)

    # margins of every method over the strongest prior, image-clustered
    from scripts.run_revision_analyses import cluster_index, cluster_boot_mean, image_level, wilcoxon_p, holm
    rng = np.random.default_rng(SEED)
    for ds in ["cxr", "isic"]:
        p = P[P.dataset == ds]
        means = p.groupby("prior")["CFS"].mean().sort_values(ascending=False)
        best_prior = means.index[0]
        res = {"prior_means": means.round(6).to_dict(), "strongest": best_prior}
        bp = p[p.prior == best_prior].set_index("instance")["CFS"]
        stored = pd.concat([pd.read_csv(os.path.join(a.results, f"{ds}_{bb}_per_instance.csv"))
                            for bb in ["resnet18", "efficientnet_b0"]])
        stored = stored[stored["map"].isin(METHODS)]
        stored["prior"] = stored["instance"].map(bp)
        stored["cluster"] = ds + "/" + stored["image_id"].astype(str)
        marg = []
        for mth in METHODS:
            s = stored[stored["map"] == mth]
            _, groups = cluster_index(s["cluster"].values)
            diff = (s["CFS"] - s["prior"]).values
            m, lo, hi = cluster_boot_mean(diff, groups, rng)
            marg.append(dict(map=mth, mean=m, lo=lo, hi=hi, p=wilcoxon_p(image_level(diff, groups))))
        for r, q in zip(marg, holm([r["p"] for r in marg])):
            r["p_holm"] = float(q)
        res["margins_vs_strongest"] = marg
        # identity of isotropic priors under area matching
        w = p.pivot_table(index="instance", columns="prior", values="CFS")
        res["isotropic_max_abs_diff"] = float(max(
            (w["Centre, sigma 0.125"] - w["Centre, sigma 0.25 (protocol)"]).abs().max(),
            (w["Centre, sigma 0.5"] - w["Centre, sigma 0.25 (protocol)"]).abs().max()))
        summary[ds] = res
        print(ds, means.round(3).to_dict())
        print("  strongest:", best_prior, [(r["map"], round(r["mean"], 3), round(r["lo"], 3), round(r["hi"], 3)) for r in marg])
        print("  isotropic max diff", res["isotropic_max_abs_diff"])
    json.dump(summary, open(os.path.join(a.results, "spatial_priors_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
