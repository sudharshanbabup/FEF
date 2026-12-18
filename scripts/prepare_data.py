#!/usr/bin/env python3
"""
prepare_data.py -- build the two FEF evaluation corpora from their public sources.

ChestX-Det  (Liu et al.): 3,578 NIH ChestX-ray14 frontal radiographs re-annotated by
            three board-certified radiologists with polygon segmentations for 13
            thoracic findings.  Images: resource.deepwise.com/ChestX-Det/
            Annotations: github.com/Deepwise-AILab/ChestX-Det-Dataset

ISIC 2017 (Codella et al.): 2,000 train / 150 val / 600 test dermoscopic images with
            expert lesion segmentation masks (Part 1) and 3-class diagnosis labels
            (Part 3).  isic-challenge-data.s3.amazonaws.com/2017/

Outputs (uint8 / bool .npy) into --out:
    <ds>_<split>_x.npy      [N,S,S,3] uint8 images
    <ds>_<split>_y.npy      [N,C]     uint8 multi-hot / one-hot labels
    <ds>_<split>_ids.npy    [N]       image identifiers
    <ds>_test_masks.npz     per-image, per-class ground-truth masks (packed bool)
"""
from __future__ import annotations
import argparse, json, os, sys, zipfile, io
import numpy as np
from PIL import Image, ImageDraw

CXR_CLASSES = ["Atelectasis", "Calcification", "Cardiomegaly", "Consolidation",
               "Diffuse Nodule", "Effusion", "Emphysema", "Fibrosis", "Fracture",
               "Mass", "Nodule", "Pleural Thickening", "Pneumothorax"]
ISIC_CLASSES = ["Nevus/Other", "Melanoma", "Seborrheic Keratosis"]


def _resize(img: Image.Image, S: int) -> np.ndarray:
    return np.asarray(img.convert("RGB").resize((S, S), Image.BILINEAR), dtype=np.uint8)


# ----------------------------------------------------------------- ChestX-Det
def prepare_cxr(root: str, out: str, S: int) -> None:
    for split, sub in (("train", "train"), ("test", "test")):
        ann = json.load(open(os.path.join(root, f"ChestX_Det_{split}.json")))
        imgs, ys, ids, masks = [], [], [], {}
        for rec in ann:
            path = os.path.join(root, sub, rec["file_name"])
            if not os.path.exists(path):
                continue
            with Image.open(path) as im:
                W, H = im.size
                imgs.append(_resize(im, S))
            y = np.zeros(len(CXR_CLASSES), np.uint8)
            for s in rec["syms"]:
                if s in CXR_CLASSES:
                    y[CXR_CLASSES.index(s)] = 1
            ys.append(y)
            ids.append(rec["file_name"])
            if split == "test":                       # rasterise polygons per class
                per_cls = {}
                for s, poly in zip(rec["syms"], rec["polygons"] or []):
                    if s not in CXR_CLASSES or not poly:
                        continue
                    m = per_cls.setdefault(s, Image.new("1", (S, S), 0))
                    pts = [(x * S / W, y_ * S / H) for x, y_ in poly]
                    if len(pts) >= 3:
                        ImageDraw.Draw(m).polygon(pts, fill=1)
                for s, m in per_cls.items():
                    masks[f"{rec['file_name']}|{CXR_CLASSES.index(s)}"] = np.asarray(m, bool)
        _save(out, "cxr", split, imgs, ys, ids, masks)


# ------------------------------------------------------------------ ISIC 2017
def _isic_labels(csv_path: str) -> dict[str, np.ndarray]:
    import csv
    lab = {}
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            mel = float(row["melanoma"]) > 0.5
            sk = float(row["seborrheic_keratosis"]) > 0.5
            y = np.zeros(3, np.uint8)
            y[1 if mel else 2 if sk else 0] = 1
            lab[row["image_id"]] = y
    return lab


def _zip_members(zf: zipfile.ZipFile, suffix: str) -> dict[str, str]:
    out = {}
    for n in zf.namelist():
        base = os.path.basename(n)
        if base.endswith(suffix) and not base.startswith("."):
            out[base[: -len(suffix)]] = n
    return out


def prepare_isic(root: str, out: str, S: int) -> None:
    spec = {
        "train": ("ISIC-2017_Training_Data.zip", "ISIC-2017_Training_Part3_GroundTruth.csv",
                  "ISIC-2017_Training_Part1_GroundTruth.zip"),
        "val":   ("ISIC-2017_Validation_Data.zip", "ISIC-2017_Validation_Part3_GroundTruth.csv",
                  "ISIC-2017_Validation_Part1_GroundTruth.zip"),
        "test":  ("ISIC-2017_Test_v2_Data.zip", "ISIC-2017_Test_v2_Part3_GroundTruth.csv",
                  "ISIC-2017_Test_v2_Part1_GroundTruth.zip"),
    }
    for split, (dz, csvf, mz) in spec.items():
        lab = _isic_labels(os.path.join(root, csvf))
        imgs, ys, ids, masks = [], [], [], {}
        with zipfile.ZipFile(os.path.join(root, dz)) as zf:
            members = _zip_members(zf, ".jpg")
            for iid in sorted(lab):
                if iid not in members:
                    continue
                with Image.open(io.BytesIO(zf.read(members[iid]))) as im:
                    imgs.append(_resize(im, S))
                ys.append(lab[iid])
                ids.append(iid)
        if split == "test":
            with zipfile.ZipFile(os.path.join(root, mz)) as zf:
                members = _zip_members(zf, "_segmentation.png")
                for iid in ids:
                    if iid not in members:
                        continue
                    with Image.open(io.BytesIO(zf.read(members[iid]))) as m:
                        arr = np.asarray(m.convert("L").resize((S, S), Image.NEAREST)) > 127
                    # lesion mask is class-agnostic -> store under the image's own class
                    masks[f"{iid}|{int(np.argmax(lab[iid]))}"] = arr
        _save(out, "isic", split, imgs, ys, ids, masks)


# ---------------------------------------------------------------------- io
def _save(out, ds, split, imgs, ys, ids, masks):
    os.makedirs(out, exist_ok=True)
    np.save(f"{out}/{ds}_{split}_x.npy", np.stack(imgs))
    np.save(f"{out}/{ds}_{split}_y.npy", np.stack(ys))
    np.save(f"{out}/{ds}_{split}_ids.npy", np.array(ids))
    if masks:
        np.savez_compressed(f"{out}/{ds}_{split}_masks.npz", **masks)
    print(f"{ds}/{split}: {len(imgs)} images, {len(masks)} annotated (image,class) pairs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--which", default="both", choices=["cxr", "isic", "both"])
    a = ap.parse_args()
    if a.which in ("cxr", "both"):
        prepare_cxr(a.raw, a.out, a.size)
    if a.which in ("isic", "both"):
        prepare_isic(a.raw, a.out, a.size)
