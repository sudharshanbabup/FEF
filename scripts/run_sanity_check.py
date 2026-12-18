#!/usr/bin/env python3
"""Cascading model-parameter randomisation (Adebayo et al., 2018).

An attribution that survives destroying the weights it claims to explain is not
explaining the model.  For each randomisation depth we report

  * the rank correlation between the intact and randomised maps (the original
    test -- an explanation should decorrelate), and
  * CFS against the expert annotation (a *faithfulness* score should collapse),

so the same instances answer both "does the map change?" and "does the metric
notice?".
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import torch
from scipy import stats

from fef import SEED
from fef.data import ArrayImages, MaskStore, CLASSES, TASK, perturbation_baseline
from fef.models import build_model
from fef.attributions import Attributor, METHODS
from fef import metrics as MT
from fef.runner import evaluate_instance
from scripts.run_evaluation import select_instances

DEPTHS = {"resnet18": ["layer4", "layer3", "layer1", None],
          "efficientnet_b0": ["features.8", "features.5", "features.1", None]}
DEPTH_LABEL = {"layer4": "logits+stage4", "layer3": "…+stage3", "layer1": "…+stage1",
               "features.8": "logits+stage8", "features.5": "…+stage5",
               "features.1": "…+stage1", None: "all layers"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ds", required=True)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--size", type=int, default=176)
    ap.add_argument("--n-instances", type=int, default=30)
    ap.add_argument("--full-metrics-n", type=int, default=30)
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

    def make_att(m):
        return Attributor(m, *(_layers(m, a.backbone)), baseline_image=base_img,
                          shap_baselines=shap_bl, ig_steps=24, shap_samples=24,
                          scorecam_topk=64)

    inst = select_instances(masks, test.ids, a.n_instances, len(classes), rng)
    att0 = make_att(model)
    rows = []
    from fef.models import cascading_randomisation
    t0 = time.time()
    for j, (i_img, cls, img_id) in enumerate(inst):
        x, _ = test[i_img]
        gt = masks.get(img_id, cls)
        intact = {m: att0(x, cls, m) for m in METHODS}
        for m in METHODS:
            rows.append(dict(depth="intact", method=m, instance=j,
                             spearman=1.0, cfs=MT.cfs(intact[m], gt)[0]))
        for depth in DEPTHS[a.backbone]:
            rnd = cascading_randomisation(model, a.backbone, upto=depth, seed=SEED)
            att = make_att(rnd)
            for m in METHODS:
                mp = att(x, cls, m)
                r = stats.spearmanr(intact[m].flatten().numpy(),
                                    mp.flatten().numpy()).statistic
                rows.append(dict(depth=DEPTH_LABEL[depth], method=m, instance=j,
                                 spearman=float(r) if np.isfinite(r) else 0.0,
                                 cfs=MT.cfs(mp, gt)[0]))
        if (j + 1) % 5 == 0:
            print(f"  maps {j+1}/{len(inst)}  {(time.time()-t0)/(j+1):.1f}s/inst", flush=True)
            pd.DataFrame(rows).to_csv(f"{a.out}/{tag}_sanity_maps.csv", index=False)
    pd.DataFrame(rows).to_csv(f"{a.out}/{tag}_sanity_maps.csv", index=False)

    # Full FEF composite on the fully-randomised network.
    full = cascading_randomisation(model, a.backbone, upto=None, seed=SEED)
    att_r = make_att(full)
    frows = []
    for j, (i_img, cls, img_id) in enumerate(inst[:a.full_metrics_n]):
        x, _ = test[i_img]
        gt = masks.get(img_id, cls)
        r, _, _ = evaluate_instance(full, att_r, task, x, cls, gt, base_vec,
                                    np.random.default_rng(SEED + j), draws=60,
                                    baselines=(), keep_maps=False)
        for row in r:
            row.update(instance=j, model="randomised")
            frows.append(row)
        if (j + 1) % 5 == 0:
            print(f"  metrics {j+1}/{min(a.full_metrics_n, len(inst))}", flush=True)
            pd.DataFrame(frows).to_csv(f"{a.out}/{tag}_sanity_metrics.csv", index=False)
    pd.DataFrame(frows).to_csv(f"{a.out}/{tag}_sanity_metrics.csv", index=False)
    print(f"[{tag}] sanity done in {(time.time()-t0)/60:.1f} min", flush=True)


def _layers(m, backbone):
    if backbone == "resnet18":
        return m.layer4, m.layer3
    return m.features[-1], m.features[5]


if __name__ == "__main__":
    main()
