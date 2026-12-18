#!/usr/bin/env python3
"""Independent classifiers spanning a quality range.

The snapshot sweep in `run_quality_sweep.py` samples one training trajectory, so
its points are correlated by construction. This script instead trains
*independent* models -- each with its own seed and its own training subset --
so that the CFS-versus-quality relationship can be estimated across genuinely
separate classifiers rather than across checkpoints of one.

Quality is varied by training-set size, holding architecture, schedule and
epoch count fixed, so the only thing that differs between rungs is how much the
model could learn. Two rungs at full data with different seeds give the
between-seed variation the single-seed protocol cannot.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

from fef.data import ArrayImages, CLASSES
from fef.models import build_model
from fef.train import train_model

# (training-set fraction, seed) -- the last two rungs are seed replicates.
LADDER = [(0.05, 100), (0.10, 101), (0.25, 102), (0.50, 103),
          (1.00, 104), (1.00, 105)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--size", type=int, default=176)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    summary_path = f"{a.out}/ladder_metrics.json"
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}

    for ds in ("cxr", "isic"):
        for frac, seed in LADDER:
            tag = f"{ds}_{a.backbone}_f{int(frac * 100):03d}_s{seed}"
            ck = f"{a.out}/{tag}.pt"
            if os.path.exists(ck):
                print(f"[skip] {tag}", flush=True)
                continue
            print(f"[train] {tag}  (fraction {frac}, seed {seed})", flush=True)
            t0 = time.time()
            # Subsample the training corpus reproducibly, then hand the reduced
            # corpus to the standard trainer so nothing else differs.
            full = ArrayImages(a.prepared, ds, "train", a.size)
            rng = np.random.default_rng(seed)
            idx = rng.permutation(len(full.x))[:max(32, int(frac * len(full.x)))]
            sub_dir = f"{a.out}/_sub_{tag}"
            os.makedirs(sub_dir, exist_ok=True)
            for split in (["train"] if ds == "cxr" else ["train", "val"]):
                if split == "train":
                    np.save(f"{sub_dir}/{ds}_train_x.npy", full.x[idx])
                    np.save(f"{sub_dir}/{ds}_train_y.npy", full.y[idx].astype(np.uint8))
                    np.save(f"{sub_dir}/{ds}_train_ids.npy", full.ids[idx])
                else:
                    for suf in ("x", "y", "ids"):
                        src = np.load(f"{a.prepared}/{ds}_val_{suf}.npy")
                        np.save(f"{sub_dir}/{ds}_val_{suf}.npy", src)
            for suf in ("x", "y", "ids"):
                np.save(f"{sub_dir}/{ds}_test_{suf}.npy",
                        np.load(f"{a.prepared}/{ds}_test_{suf}.npy"))

            model, _, _ = build_model(a.backbone, len(CLASSES[ds]))
            model, met = train_model(model, a.backbone, sub_dir, ds, a.size,
                                     epochs=a.epochs, seed=seed,
                                     log=lambda s: print(s, flush=True))
            torch.save(model.state_dict(), ck)
            met.update(fraction=frac, seed=seed, n_train=int(len(idx)),
                       train_seconds=round(time.time() - t0, 1))
            summary[tag] = {k: v for k, v in met.items()
                            if k not in ("per_class_auroc", "history")}
            json.dump(summary, open(summary_path, "w"), indent=2)
            print(f"[done] {tag}: AUROC {met['macro_auroc']:.4f} "
                  f"(n_train={len(idx)}, {(time.time() - t0) / 60:.1f} min)", flush=True)
            import shutil
            shutil.rmtree(sub_dir, ignore_errors=True)
    print("LADDER DONE")


if __name__ == "__main__":
    main()
