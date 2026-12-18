"""fef/runner.py -- per-instance evaluation of every method against every metric.

An *instance* is an (image, explained class) pair for which a ground-truth
spatial annotation exists.  For chest radiographs the annotation is the
radiologist polygon for that same finding, so the attribution and the reference
region answer the same question; for dermoscopy it is the expert lesion contour.
"""
from __future__ import annotations
import numpy as np
import torch

import time
from .attributions import Attributor, METHODS
from .baselines import baseline_map, BASELINES
from . import metrics as MT


def make_forward(model, task: str, target: int):
    """Return ``[B,C,H,W] -> [B]`` probability of the explained class."""
    @torch.no_grad()
    def fwd(xb):
        logit = model(xb)
        p = torch.sigmoid(logit) if task == "multilabel" else torch.softmax(logit, 1)
        return p[:, target]
    return fwd


def _control_masks(gt: torch.Tensor, rng) -> dict:
    """Degraded references for the CFS mask-robustness ablation.

    ``random``  -- a rectangle of the same area placed uniformly at random;
    ``shifted`` -- the true mask translated by a quarter of the image;
    ``dilated`` -- the true mask grown by ~15 % of the image width.
    A metric that scores the true mask no higher than these is not measuring
    spatial agreement.
    """
    H, W = gt.shape
    area = int(gt.sum())
    side = max(1, int(round(area ** 0.5)))
    r0 = int(rng.integers(0, max(1, H - side)))
    c0 = int(rng.integers(0, max(1, W - side)))
    rand = torch.zeros_like(gt)
    rand[r0:r0 + side, c0:c0 + side] = True
    shifted = torch.roll(gt, shifts=(H // 4, W // 4), dims=(0, 1))
    k = max(3, int(0.15 * W) // 2 * 2 + 1)
    dil = torch.nn.functional.max_pool2d(gt.float()[None, None], k, 1, k // 2)[0, 0] > 0.5
    return {"random": rand, "shifted": shifted, "dilated": dil}


def evaluate_instance(model, attributor, task, x, target, gt_mask, base,
                      rng, n_frac=0.15, draws=60, cfs_taus=(0.05, 0.10, 0.20, 0.30),
                      methods=METHODS, baselines=BASELINES, keep_maps=True,
                      patch=MT.PATCH, removal="mean"):
    """Score every method and control on one instance.

    The Sensitivity-n subsets are drawn once and shared by every map, since they
    depend only on the model.  Attribution maps are returned so that the CFS
    threshold and mask-robustness ablations, and the qualitative figures, need no
    further forward passes.
    """
    fwd = make_forward(model, task, target)
    if removal == "blur":
        base = MT.blur_reference(x)          # per-image blurred reference
    ind, delta = MT.sensitivity_n_draws(x, fwd, base, n_frac=n_frac, draws=draws,
                                        rng=rng, patch=patch)

    ctrl = _control_masks(gt_mask, rng)
    maps, rows, curves = {}, [], {}
    for name in list(methods) + list(baselines):
        t0 = time.perf_counter()
        attr = (attributor(x, target, name) if name in methods
                else baseline_map(name, x, rng))
        attr_ms = (time.perf_counter() - t0) * 1e3
        row = MT.perturbation_metrics(x, attr, fwd, base, return_curves=True, patch=patch)
        curves[name] = row.pop("_curves")
        row["attr_ms"] = attr_ms
        row["Sensitivity-n"] = MT.sensitivity_n(attr, ind, delta, patch=patch)
        row["CFS"], comp = MT.cfs(attr, gt_mask, tau=None)
        row.update({f"cfs_{k}": v for k, v in comp.items()})
        for t in cfs_taus:
            row[f"CFS@tau={t}"] = MT.cfs(attr, gt_mask, tau=t)[0]
        for cname, cmask in ctrl.items():
            row[f"CFS_{cname}_mask"] = MT.cfs(attr, cmask, tau=None)[0]
        row["map"] = name
        row["is_baseline"] = name in baselines
        rows.append(row)
        if keep_maps:
            maps[name] = attr.to(torch.float16).numpy()
    return rows, maps, curves
