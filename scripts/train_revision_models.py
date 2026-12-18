#!/usr/bin/env python3
"""Train the version_8 revision models (one run per call).

    python scripts/train_revision_models.py --prepared P --out CK --ds cxr \
        --backbone resnet18 --size 176 --seed 42 --tag cxr_resnet18_s42

Same schedule as scripts/train_models.py (14 epochs, AdamW, one-cycle,
validation-selected checkpoint).  The only deviation is the learning rate of
the transformer (1e-4 instead of 4e-4), the usual setting for fine-tuning a
pretrained ViT; it is recorded in the metrics file.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from fef.data import CLASSES
from fef.models import build_model
from fef.train import train_model

ap = argparse.ArgumentParser()
ap.add_argument("--prepared", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--ds", required=True); ap.add_argument("--backbone", required=True)
ap.add_argument("--size", type=int, default=176); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--epochs", type=int, default=14); ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--tag", required=True)
a = ap.parse_args()
torch.set_num_threads(a.threads)
os.makedirs(a.out, exist_ok=True)
lr = 1e-4 if a.backbone.startswith("vit") else 4e-4
t0 = time.time()
model, _, _ = build_model(a.backbone, len(CLASSES[a.ds]), pretrained=True, img_size=a.size)
model, met = train_model(model, a.backbone, a.prepared, a.ds, a.size, epochs=a.epochs,
                         lr=lr, seed=a.seed, log=lambda s: print(s, flush=True),
                         snapshot_dir=a.out, tag=a.tag, resume=True)
torch.save(model.state_dict(), f"{a.out}/{a.tag}.pt")
met.update(train_seconds=round(time.time() - t0, 1), lr=lr, seed=a.seed, size=a.size,
           backbone=a.backbone, torch=torch.__version__)
f = f"{a.out}/revision_metrics.json"
allm = json.load(open(f)) if os.path.exists(f) else {}
allm[a.tag] = met
json.dump(allm, open(f, "w"), indent=2)
print(f"[done] {a.tag} test macro AUROC {met['macro_auroc']:.4f} in {met['train_seconds']/60:.1f} min")
