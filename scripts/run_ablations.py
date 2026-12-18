#!/usr/bin/env python3
"""Two ablations that need extra forward passes.

1. Sensitivity-n sweep: the metric is defined for a subset size n; we sweep
   n/HW over four decades of the image area to test whether the ranking is an
   artefact of the single n used in the leaderboard.
2. CAM target layer: all four CAM methods are re-run at the penultimate stage,
   where HiResCAM is no longer degenerate, so its genuine behaviour can be
   compared like for like.
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import torch

from fef import SEED
from fef.data import ArrayImages, MaskStore, CLASSES, TASK, perturbation_baseline
from fef.models import build_model
from fef.attributions import Attributor, METHODS, CAM_METHODS
from fef import metrics as MT
from fef.runner import make_forward
from scripts.run_evaluation import select_instances


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ds", required=True)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--size", type=int, default=176)
    ap.add_argument("--n-instances", type=int, default=40)
    ap.add_argument("--draws", type=int, default=60)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.ds}_{a.backbone}"
    classes, task = CLASSES[a.ds], TASK[a.ds]

    test = ArrayImages(a.prepared, a.ds, "test", a.size)
    masks = MaskStore(a.prepared, a.ds, "test", a.size)
    model, final, penult = build_model(a.backbone, len(classes), pretrained=False)
    model.load_state_dict(torch.load(f"{a.ckpt}/{tag}.pt", map_location="cpu"))
    model.eval()
    base_vec = perturbation_baseline(test)
    base_img = base_vec.expand(3, a.size, a.size).contiguous()
    train = ArrayImages(a.prepared, a.ds, "train", a.size, limit=64)
    shap_bl = torch.stack([train.normalise(train.x[i])
                           for i in rng.choice(len(train), 8, replace=False)])
    att = Attributor(model, final, penult, baseline_image=base_img,
                     shap_baselines=shap_bl, ig_steps=24, shap_samples=24,
                     scorecam_topk=64)

    inst = select_instances(masks, test.ids, a.n_instances, len(classes), rng)
    fracs = [0.05, 0.15, 0.30, 0.50]
    rows, layer_rows, t0 = [], [], time.time()
    for j, (i_img, cls, img_id) in enumerate(inst):
        x, _ = test[i_img]
        gt = masks.get(img_id, cls)
        fwd = make_forward(model, task, cls)
        maps = {m: att(x, cls, m) for m in METHODS}
        for f in fracs:
            ind, delta = MT.sensitivity_n_draws(
                x, fwd, base_vec, n_frac=f, draws=a.draws,
                rng=np.random.default_rng(SEED + j))
            for m, mp in maps.items():
                rows.append(dict(instance=j, method=m, n_frac=f,
                                 sensitivity_n=MT.sensitivity_n(mp, ind, delta)))
        # CAM target-layer ablation
        for m in CAM_METHODS:
            if m == "HiResCAM":
                fin = att(x, cls, "HiResCAM (final layer)")
                pen = maps["HiResCAM"]
            else:
                fin = maps[m]
                pen = _cam_at(att, x, cls, m, penult)
            layer_rows.append(dict(instance=j, method=m,
                                   cfs_final=MT.cfs(fin, gt)[0],
                                   cfs_penultimate=MT.cfs(pen, gt)[0],
                                   corr_final_vs_penult=float(np.corrcoef(
                                       fin.flatten().numpy(), pen.flatten().numpy())[0, 1])))
        if (j + 1) % 5 == 0:
            print(f"  {j+1}/{len(inst)}  {(time.time()-t0)/(j+1):.1f}s/inst", flush=True)
            pd.DataFrame(rows).to_csv(f"{a.out}/{tag}_sensn_sweep.csv", index=False)
            pd.DataFrame(layer_rows).to_csv(f"{a.out}/{tag}_cam_layer.csv", index=False)
    pd.DataFrame(rows).to_csv(f"{a.out}/{tag}_sensn_sweep.csv", index=False)
    pd.DataFrame(layer_rows).to_csv(f"{a.out}/{tag}_cam_layer.csv", index=False)
    print(f"[{tag}] ablations done in {(time.time()-t0)/60:.1f} min", flush=True)


def _cam_at(att, x, cls, method, layer):
    """Recompute a CAM with the target layer temporarily swapped."""
    saved = att.layer
    att.layer = layer
    try:
        return att(x, cls, method)
    finally:
        att.layer = saved


if __name__ == "__main__":
    main()
