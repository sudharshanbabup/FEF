#!/usr/bin/env python3
"""
scripts/run_evaluation.py -- the full FEF protocol for one (corpus, backbone).

Writes one row per (instance, map) to ``<out>/<tag>_per_instance.csv``.  Every
number in the paper is an aggregate of these rows; nothing is entered by hand.

    python scripts/run_evaluation.py --prepared ../prepared --ckpt ../checkpoints \
        --ds cxr --backbone resnet18 --n-instances 120 --out ../results
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import torch

from fef import SEED
from fef.data import ArrayImages, MaskStore, CLASSES, TASK, perturbation_baseline
from fef.models import build_model
from fef.attributions import Attributor, METHODS, SIGN_VARIANTS
from fef.baselines import BASELINES
from fef.runner import evaluate_instance


def select_instances(masks: MaskStore, ids: np.ndarray, n: int, n_classes: int,
                     rng) -> list[tuple[int, int, str]]:
    """Class-balanced sample of annotated (image, class) instances."""
    index = {str(v): i for i, v in enumerate(ids)}
    by_class: dict[int, list] = {}
    for k in sorted(masks.keys()):
        img, cls = k.rsplit("|", 1)
        if img in index:
            by_class.setdefault(int(cls), []).append((index[img], int(cls), img))
    for c in by_class:
        rng.shuffle(by_class[c])
    picked, c_order = [], sorted(by_class)
    while len(picked) < n and any(by_class.values()):
        for c in c_order:
            if by_class[c] and len(picked) < n:
                picked.append(by_class[c].pop())
    return picked[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ds", required=True, choices=["cxr", "isic"])
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--size", type=int, default=176)
    ap.add_argument("--n-instances", type=int, default=120)
    ap.add_argument("--draws", type=int, default=60)
    ap.add_argument("--n-frac", type=float, default=0.15)
    ap.add_argument("--patch", type=int, default=16,
                    help="perturbation unit side in pixels; 1 = single-pixel")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--removal", default="mean", choices=["mean", "blur"],
                    help="what a perturbed region is replaced with")
    ap.add_argument("--ig-steps", type=int, default=24)
    ap.add_argument("--shap-samples", type=int, default=24)
    ap.add_argument("--scorecam-topk", type=int, default=64)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt-name", default=None,
                    help="checkpoint file stem if not <ds>_<backbone>")
    ap.add_argument("--resume", action="store_true",
                    help="skip instances already written to the per-instance file")
    ap.add_argument("--sign-variants", action="store_true",
                    help="also score positive-only IG / GradientSHAP maps")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.ds}_{a.backbone}{a.suffix}"

    classes = CLASSES[a.ds]
    task = TASK[a.ds]
    test = ArrayImages(a.prepared, a.ds, "test", a.size)
    masks = MaskStore(a.prepared, a.ds, "test", a.size)
    model, final, penult = build_model(a.backbone, len(classes), pretrained=False,
                                       img_size=a.size)
    stem = a.ckpt_name or f"{a.ds}_{a.backbone}"
    model.load_state_dict(torch.load(f"{a.ckpt}/{stem}.pt", map_location="cpu"))
    model.eval()

    base_vec = perturbation_baseline(test)
    base_img = base_vec.expand(3, a.size, a.size).contiguous()
    train = ArrayImages(a.prepared, a.ds, "train", a.size, limit=64)
    bl_idx = rng.choice(len(train), size=8, replace=False)
    shap_baselines = torch.stack([train.normalise(train.x[i]) for i in bl_idx])

    att = Attributor(model, final, penult, baseline_image=base_img,
                     shap_baselines=shap_baselines, ig_steps=a.ig_steps,
                     shap_samples=a.shap_samples, scorecam_topk=a.scorecam_topk)

    inst = select_instances(masks, test.ids, a.n_instances, len(classes), rng)
    print(f"[{tag}] {len(inst)} instances, size={a.size}", flush=True)

    rows, curve_acc, t_start = [], {}, time.time()
    done = set()
    out_csv = f"{a.out}/{tag}_per_instance.csv"
    if a.resume and os.path.exists(out_csv):
        prev = pd.read_csv(out_csv)
        rows = prev.to_dict("records")
        done = set(prev["instance"].unique())
        print(f"  resuming: {len(done)} instances already scored", flush=True)
    for j, (i_img, cls, img_id) in enumerate(inst):
        if j in done:
            continue
        x, _ = test[i_img]
        gt = masks.get(img_id, cls)
        r, _, cv = evaluate_instance(model, att, task, x, cls, gt, base_vec,
                                     np.random.default_rng(SEED + j),
                                     methods=METHODS + (SIGN_VARIANTS if a.sign_variants else ()),
                                     n_frac=a.n_frac, draws=a.draws, keep_maps=False,
                                     patch=a.patch, removal=a.removal)
        for name, c in cv.items():
            acc = curve_acc.setdefault(name, {k: [] for k in c})
            for k, v in c.items():
                acc[k].append(v)
        for row in r:
            row.update(dataset=a.ds, backbone=a.backbone, patch=a.patch,
                       removal=a.removal, image_id=img_id,
                       class_index=cls, class_name=classes[cls], instance=j)
            rows.append(row)
        if (j + 1) % 5 == 0 or j == len(inst) - 1:
            el = time.time() - t_start
            print(f"  {j + 1}/{len(inst)}  {el / (j + 1):.1f}s/instance  "
                  f"eta {(len(inst) - j - 1) * el / (j + 1) / 60:.1f} min", flush=True)
            pd.DataFrame(rows).to_csv(f"{a.out}/{tag}_per_instance.csv", index=False)
    pd.DataFrame(rows).to_csv(f"{a.out}/{tag}_per_instance.csv", index=False)
    np.savez_compressed(f"{a.out}/{tag}_curves.npz",
                        **{f"{n}|{k}": np.mean(np.stack(v), axis=0)
                           for n, acc in curve_acc.items() for k, v in acc.items()})
    json.dump({"tag": tag, "n_instances": len(inst), "size": a.size,
               "draws": a.draws, "n_frac": a.n_frac, "ig_steps": a.ig_steps,
               "shap_samples": a.shap_samples, "scorecam_topk": a.scorecam_topk,
               "patch": a.patch, "removal": a.removal,
               "seed": SEED, "wall_seconds": round(time.time() - t_start, 1),
               "torch": torch.__version__},
              open(f"{a.out}/{tag}_config.json", "w"), indent=2)
    print(f"[{tag}] done in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
