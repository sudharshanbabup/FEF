"""fef/train.py -- backbone fine-tuning with proper model selection.

Changes from the first-pass protocol, all of which are methodological
improvements rather than tuning:

* the whole backbone is fine-tuned (previously the stem was frozen to save CPU);
* a held-out validation split selects the checkpoint by macro AUROC, so the
  reported test numbers are not the best epoch on the test set;
* ISIC's official validation split is used for that selection instead of being
  folded into training;
* stronger geometric augmentation, which longer training needs;
* snapshots are written at fixed epochs so faithfulness can be measured as a
  function of classifier quality (scripts/run_quality_sweep.py).
"""
from __future__ import annotations
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.utils.data import DataLoader

from .data import ArrayImages, TASK

SNAPSHOT_EPOCHS = (1, 2, 4, 8, 14)


def _augment(img: np.ndarray, ds: str, rng: np.random.Generator) -> np.ndarray:
    """Flip, small rotation and random-resized crop, applied on uint8 arrays."""
    if rng.random() < 0.5:
        img = img[:, ::-1]
    if ds == "isic" and rng.random() < 0.5:
        img = img[::-1, :]
    S = img.shape[0]
    if rng.random() < 0.8:                       # random resized crop
        scale = rng.uniform(0.80, 1.0)
        side = max(8, int(S * scale ** 0.5))
        r0 = int(rng.integers(0, S - side + 1))
        c0 = int(rng.integers(0, S - side + 1))
        crop = img[r0:r0 + side, c0:c0 + side]
        t = torch.from_numpy(np.ascontiguousarray(crop)).permute(2, 0, 1)[None].float()
        t = torch.nn.functional.interpolate(t, size=(S, S), mode="bilinear",
                                            align_corners=False, antialias=True)
        img = t[0].permute(1, 2, 0).clamp(0, 255).to(torch.uint8).numpy()
    return np.ascontiguousarray(img)


class _AugmentedView(ArrayImages):
    """ArrayImages with the augmentation above; shares the parent's arrays."""

    def __init__(self, base: ArrayImages, ds: str, seed: int = 0):
        self.x, self.y, self.ids = base.x, base.y, base.ids
        self.mean, self.std, self.size = base.mean, base.std, base.size
        self.ds, self.train = ds, True
        self.rng = np.random.default_rng(seed)

    def __getitem__(self, i):
        return self.normalise(_augment(self.x[i], self.ds, self.rng)), \
            torch.from_numpy(self.y[i])


@torch.no_grad()
def evaluate_classifier(model, loader, task):
    model.eval()
    P, Y = [], []
    for x, y in loader:
        logit = model(x)
        p = torch.sigmoid(logit) if task == "multilabel" else torch.softmax(logit, 1)
        P.append(p.numpy())
        Y.append(y.numpy())
    P, Y = np.concatenate(P), np.concatenate(Y)
    out, aucs = {}, []
    for c in range(Y.shape[1]):
        if 0 < Y[:, c].sum() < len(Y):
            aucs.append(roc_auc_score(Y[:, c], P[:, c]))
    out["macro_auroc"] = float(np.mean(aucs)) if aucs else float("nan")
    out["per_class_auroc"] = [float(a) for a in aucs]
    if task == "multilabel":
        out["macro_ap"] = float(np.mean([average_precision_score(Y[:, c], P[:, c])
                                         for c in range(Y.shape[1]) if Y[:, c].sum() > 0]))
    else:
        pred, true = P.argmax(1), Y.argmax(1)
        out["accuracy"] = float((pred == true).mean())
        out["balanced_accuracy"] = float(np.mean(
            [(pred[true == c] == c).mean() for c in range(Y.shape[1])]))
    return out


def _split_validation(tr: ArrayImages, frac: float, seed: int):
    """Carve a validation split out of the training corpus (ChestX-Det has none)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(tr.x))
    n_val = int(round(frac * len(idx)))
    return idx[n_val:], idx[:n_val]


def train_model(model, name, root, ds, size, epochs=14, batch=32, lr=4e-4,
                seed=42, log=print, snapshot_dir=None, tag="", resume=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    task = TASK[ds]
    tr = ArrayImages(root, ds, "train", size)
    te = ArrayImages(root, ds, "test", size)

    if ds == "isic":                       # official validation split, kept separate
        va = ArrayImages(root, ds, "val", size)
        tr_view, va_view = _AugmentedView(tr, ds, seed), va
    else:                                  # ChestX-Det ships no validation split
        keep, hold = _split_validation(tr, 0.10, seed)
        va = ArrayImages(root, ds, "train", size)
        va.x, va.y, va.ids = tr.x[hold], tr.y[hold], tr.ids[hold]
        sub = ArrayImages(root, ds, "train", size)
        sub.x, sub.y, sub.ids = tr.x[keep], tr.y[keep], tr.ids[keep]
        tr_view, va_view = _AugmentedView(sub, ds, seed), va
    log(f"  train {len(tr_view)} / val {len(va_view)} / test {len(te)}")

    if task == "multilabel":
        pos = torch.tensor(tr_view.y.sum(0))
        neg = torch.tensor(len(tr_view.y) - tr_view.y.sum(0))
        crit = nn.BCEWithLogitsLoss(pos_weight=(neg / pos.clamp(min=1)).clamp(1, 10))
    else:
        w = torch.tensor(len(tr_view.y) / (tr_view.y.sum(0) * tr_view.y.shape[1]),
                         dtype=torch.float32)
        crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    dl = DataLoader(tr_view, batch_size=batch, shuffle=True, drop_last=True)
    vdl = DataLoader(va_view, batch_size=64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs,
                                                steps_per_epoch=len(dl), pct_start=0.25)
    best_auc, best_state, history = -1.0, None, []
    start = 1
    resume_path = f"{snapshot_dir or '.'}/_resume_{tag or name}_{ds}.pt" if resume else None
    if resume_path and __import__("os").path.exists(resume_path):
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); best_auc, best_state = st["best_auc"], st["best_state"]
        history, start = st["history"], st["epoch"] + 1
        np.random.set_state(st["np"]); torch.set_rng_state(st["torch"])
        tr_view.rng = st["aug_rng"]
        log(f"  resumed after epoch {st['epoch']}")
    for ep in range(start, epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y in dl:
            opt.zero_grad(set_to_none=True)
            out = model(x)
            loss = crit(out, y) if task == "multilabel" else crit(out, y.argmax(1))
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(x)
        vm = evaluate_classifier(model, vdl, task)
        history.append(dict(epoch=ep, loss=tot / len(tr_view),
                            val_macro_auroc=vm["macro_auroc"],
                            seconds=round(time.time() - t0, 1)))
        star = ""
        if vm["macro_auroc"] > best_auc:
            best_auc = vm["macro_auroc"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            star = "  *best"
        if snapshot_dir and ep in SNAPSHOT_EPOCHS:
            torch.save(model.state_dict(), f"{snapshot_dir}/{tag}_ep{ep:02d}.pt")
        log(f"  epoch {ep}/{epochs}  loss {tot / len(tr_view):.4f}  "
            f"val AUROC {vm['macro_auroc']:.4f}  ({time.time() - t0:.0f}s){star}")
        if resume_path:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            best_auc=best_auc, best_state=best_state, history=history, epoch=ep,
                            np=np.random.get_state(), torch=torch.get_rng_state(),
                            aug_rng=tr_view.rng), resume_path)

    model.load_state_dict(best_state)
    metrics = evaluate_classifier(model, DataLoader(te, batch_size=64), task)
    metrics["val_macro_auroc"] = float(best_auc)
    metrics["history"] = history
    metrics["selected_epoch"] = int(max(history, key=lambda h: h["val_macro_auroc"])["epoch"])
    return model, metrics
