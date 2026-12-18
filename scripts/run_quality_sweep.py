#!/usr/bin/env python3
"""Faithfulness as a function of classifier quality.

The question this answers is whether a low annotation-aligned score means the
*explanation* is poor or the *model* is. We take fixed-epoch snapshots of each
backbone, measure each snapshot's test AUROC, and measure CFS for every
attribution method and every attribution-free control on the same instances.

A metric that measures model-dependent structure must rise with classifier
quality for the real methods and stay flat for the controls, which never query
the network. That is a falsifiable prediction, and it is the cheapest strong
test of CFS available: it needs attributions only, no perturbation sweeps.
"""
import argparse, glob, json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from fef import SEED
from fef.data import ArrayImages, MaskStore, CLASSES, TASK, perturbation_baseline
from fef.models import build_model
from fef.attributions import Attributor, METHODS
from fef.baselines import baseline_map, BASELINES
from fef.metrics import cfs
from fef.train import evaluate_classifier
from scripts.run_evaluation import select_instances


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--snapshots", default=None,
                    help="directory of within-run training snapshots")
    ap.add_argument("--ladder", default=None,
                    help="directory of INDEPENDENT models (train_capacity_ladder.py)")
    ap.add_argument("--ckpt", default=None, help="directory holding the selected checkpoints")
    ap.add_argument("--mode", default="snapshot", choices=["snapshot", "independent"],
                    help="snapshot: checkpoints of one run; independent: separate models")
    ap.add_argument("--ds", required=True, choices=["cxr", "isic"])
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--size", type=int, default=176)
    ap.add_argument("--n-instances", type=int, default=60)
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
    base_img = perturbation_baseline(test).expand(3, a.size, a.size).contiguous()
    train = ArrayImages(a.prepared, a.ds, "train", a.size, limit=64)
    shap_bl = torch.stack([train.normalise(train.x[i])
                           for i in rng.choice(len(train), 8, replace=False)])
    inst = select_instances(masks, test.ids, a.n_instances, len(classes), rng)

    if a.mode == "independent":
        ckpts = sorted(glob.glob(f"{a.ladder}/{tag}_f*_s*.pt"))
        if not ckpts:
            raise SystemExit(f"no ladder checkpoints for {tag} in {a.ladder}")
    else:
        ckpts = sorted(glob.glob(f"{a.snapshots}/{tag}_ep*.pt"))
        ckpts.append(f"{a.ckpt}/{tag}.pt")                   # the selected checkpoint
    rows, t0 = [], time.time()
    for ck in ckpts:
        mi = re.search(r"_f(\d+)_s(\d+)\.pt$", ck)
        me = re.search(r"_ep(\d+)\.pt$", ck)
        if mi:
            label = f"{int(mi.group(1))}% data / seed {mi.group(2)}"
        elif me:
            label = f"epoch {int(me.group(1))}"
        else:
            label = "selected"
        model, fin, pen = build_model(a.backbone, len(classes), pretrained=False)
        model.load_state_dict(torch.load(ck, map_location="cpu"))
        model.eval()
        auroc = evaluate_classifier(model, DataLoader(test, batch_size=64),
                                    task)["macro_auroc"]
        att = Attributor(model, fin, pen, baseline_image=base_img,
                         shap_baselines=shap_bl, ig_steps=24, shap_samples=24,
                         scorecam_topk=64)
        for j, (i_img, cls, img_id) in enumerate(inst):
            x, _ = test[i_img]
            gt = masks.get(img_id, cls)
            for name in list(METHODS) + list(BASELINES):
                attr = (att(x, cls, name) if name in METHODS
                        else baseline_map(name, x, np.random.default_rng(SEED + j)))
                rows.append(dict(dataset=a.ds, backbone=a.backbone, checkpoint=label,
                                 mode=a.mode,
                                 test_auroc=auroc, instance=j, image_id=img_id,
                                 class_index=cls, method=name,
                                 is_control=name in BASELINES,
                                 cfs=cfs(attr, gt)[0]))
        suffix = "_independent" if a.mode == "independent" else ""
        pd.DataFrame(rows).to_csv(f"{a.out}/{tag}_quality{suffix}_sweep.csv", index=False)
        print(f"  [{tag}] {label}: test AUROC {auroc:.4f}  "
              f"({(time.time() - t0) / 60:.1f} min elapsed)", flush=True)
    print(f"[{tag}] quality sweep done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
