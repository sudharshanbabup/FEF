#!/usr/bin/env python3
"""Qualitative panel: the first scored instance of each dataset (the fixed
seed 42 sample), shown with the protocol center prior, the class prior from
training annotations and the six attribution methods of one ResNet-18.

Each tile overlays the map on the image, outlines the expert annotation
(green) and outlines the area matched region that CFS scores (white), so the
printed CFS can be checked by eye."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fef import SEED
from fef.data import ArrayImages, MaskStore, CLASSES, perturbation_baseline
from fef.models import build_model
from fef.attributions import Attributor, METHODS
from fef.baselines import baseline_map
from fef.metrics import cfs
from scripts.run_spatial_priors import (select, mm, cxr_training_masks,
                                        isic_training_masks)

SHORT = {"Grad-CAM": "Grad-CAM", "HiResCAM": "HiResCAM", "Grad-CAM++": "Grad-CAM++",
         "Score-CAM": "Score-CAM", "Integrated Gradients": "Integr. Gradients",
         "GradientSHAP": "GradientSHAP"}
S = 176


def top_region(attr: torch.Tensor, gt: torch.Tensor) -> np.ndarray:
    """Area matched binarisation used by CFS: the |G| highest pixels."""
    k = int(gt.bool().sum())
    flat = attr.flatten()
    idx = torch.argsort(flat, descending=True, stable=True)[:k]
    m = torch.zeros_like(flat, dtype=torch.bool)
    m[idx] = True
    return m.view_as(attr).numpy()


def tile(ax, img_u8, attr, gt, title):
    ax.imshow(img_u8)
    if attr is not None:
        ax.imshow(attr.numpy(), cmap="inferno", alpha=0.5, vmin=0, vmax=1)
        reg = top_region(attr, gt).astype(float)
        ax.contourf(reg, levels=[0.5, 1.5], colors="white", alpha=0.42)
    ax.contour(gt.numpy().astype(float), levels=[0.5], colors="#00E070", linewidths=0.9)
    ax.set_title(title, fontsize=6.5, pad=2, linespacing=1.05)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="resnet18_s43")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(2)
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Nimbus Roman", "TeX Gyre Termes", "Times New Roman"],
                         "mathtext.fontset": "stix"})
    cols = 3 + len(METHODS)
    fig, axes = plt.subplots(2, cols, figsize=(7.16, 1.95))
    for r, ds in enumerate(["cxr", "isic"]):
        inst, masks = select(a.prepared, ds)
        i_img, cls, img_id = inst[0]
        test = ArrayImages(a.prepared, ds, "test", S)
        tr = cxr_training_masks(a.raw) if ds == "cxr" else isic_training_masks(a.raw)
        cls_prior = mm(torch.stack(tr[cls]).float().mean(0))
        center = baseline_map("Centre bias", torch.zeros(3, S, S))
        model, fin, pen = build_model("resnet18", len(CLASSES[ds]), pretrained=False)
        model.load_state_dict(torch.load(f"{a.ckpt}/{ds}_{a.tag}.pt", map_location="cpu"))
        model.eval()
        rng = np.random.default_rng(SEED)
        base = perturbation_baseline(test).expand(3, S, S).contiguous()
        train = ArrayImages(a.prepared, ds, "train", S, limit=64)
        shap_bl = torch.stack([train.normalise(train.x[i])
                               for i in rng.choice(len(train), 8, replace=False)])
        att = Attributor(model, fin, pen, baseline_image=base, shap_baselines=shap_bl,
                         ig_steps=24, shap_samples=24, scorecam_topk=64)
        x, _ = test[i_img]
        gt = masks.get(img_id, cls)
        name = CLASSES[ds][cls].replace("_", " ")
        tile(axes[r, 0], test.x[i_img], None, gt,
             f"{'ChestX-Det' if ds == 'cxr' else 'ISIC 2017'}\n{name}")
        for c, (lab, mp) in enumerate([("Center prior", center), ("Class prior", cls_prior)], 1):
            tile(axes[r, c], test.x[i_img], mp, gt, f"{lab}\nCFS {cfs(mp, gt)[0]:.2f}")
        for c, m in enumerate(METHODS, start=3):
            attr = att(x, cls, m)
            v = cfs(attr, gt)[0]
            tile(axes[r, c], test.x[i_img], attr, gt, f"{SHORT[m]}\nCFS {v:.2f}")
            print(ds, m, round(v, 4), flush=True)
    fig.subplots_adjust(left=0.004, right=0.996, top=0.86, bottom=0.01, wspace=0.04, hspace=0.42)
    fig.savefig(f"{a.out}/fig_qualitative.pdf", dpi=300)
    print("wrote fig_qualitative.pdf")


if __name__ == "__main__":
    main()
