#!/usr/bin/env python3
"""Fine-tune every (corpus, backbone) pair and write checkpoints + test metrics."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from fef.data import CLASSES
from fef.models import build_model, BACKBONES
from fef.train import train_model

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=176)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--snapshots", default=None,
                    help="directory for fixed-epoch snapshots (quality sweep)")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    summary = {}
    for ds in ("cxr", "isic"):
        for bb in BACKBONES:
            tag = f"{ds}_{bb}"
            ck = f"{a.out}/{tag}.pt"
            if os.path.exists(ck):
                print(f"[skip] {tag}"); continue
            print(f"[train] {tag}", flush=True)
            t0 = time.time()
            model, _, _ = build_model(bb, len(CLASSES[ds]))
            if a.snapshots:
                os.makedirs(a.snapshots, exist_ok=True)
            model, met = train_model(model, bb, a.prepared, ds, a.size,
                                     epochs=a.epochs,
                                     log=lambda s: print(s, flush=True),
                                     snapshot_dir=a.snapshots, tag=tag)
            torch.save(model.state_dict(), ck)
            met["train_seconds"] = round(time.time() - t0, 1)
            summary[tag] = met
            brief = {k: v for k, v in met.items()
                     if k not in ("per_class_auroc", "history")}
            print(f"[done] {tag}: {json.dumps(brief)}", flush=True)
            json.dump(summary, open(f"{a.out}/classification_metrics.json", "w"), indent=2)
    print("ALL TRAINING DONE")
