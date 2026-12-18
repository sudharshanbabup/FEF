"""fef/data.py -- corpora prepared by scripts/prepare_data.py.

Two evaluation corpora, both public and redistributable by their owners:

* **CXR** -- ChestX-Det: 3,578 NIH ChestX-ray14 frontal radiographs re-annotated
  by three board-certified radiologists with *polygon* segmentations for 13
  thoracic findings.  Multi-label classification; CFS uses the polygon of the
  same class the attribution explains.
* **ISIC** -- ISIC 2017 (Tasks 1 & 3): 2,000/150/600 dermoscopic images with
  expert lesion segmentations and 3-class diagnosis labels.
"""
from __future__ import annotations
import os
import numpy as np
import torch
from torch.utils.data import Dataset

CXR_CLASSES = ["Atelectasis", "Calcification", "Cardiomegaly", "Consolidation",
               "Diffuse Nodule", "Effusion", "Emphysema", "Fibrosis", "Fracture",
               "Mass", "Nodule", "Pleural Thickening", "Pneumothorax"]
ISIC_CLASSES = ["Nevus/Other", "Melanoma", "Seborrheic Keratosis"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

TASK = {"cxr": "multilabel", "isic": "multiclass"}
CLASSES = {"cxr": CXR_CLASSES, "isic": ISIC_CLASSES}


def _resize_u8(x: np.ndarray, size: int, chunk: int = 128) -> np.ndarray:
    """[N,S,S,3] uint8 -> [N,size,size,3] uint8 (bilinear, antialiased).

    Chunked: converting a whole corpus to float at once needs several GB and is
    the difference between this pipeline running on a laptop and not.
    """
    if x.shape[1] == size:
        return x
    out = np.empty((len(x), size, size, 3), dtype=np.uint8)
    for i in range(0, len(x), chunk):
        t = torch.from_numpy(x[i:i + chunk]).permute(0, 3, 1, 2).float()
        t = torch.nn.functional.interpolate(t, size=(size, size), mode="bilinear",
                                            align_corners=False, antialias=True)
        out[i:i + chunk] = t.clamp(0, 255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
    return out


class ArrayImages(Dataset):
    """uint8 array corpus + ImageNet normalisation (+ optional light augmentation)."""

    def __init__(self, root: str, ds: str, split: str, size: int = 176,
                 train: bool = False, limit: int | None = None):
        raw = np.load(f"{root}/{ds}_{split}_x.npy", mmap_mode="r")
        raw = np.asarray(raw[:limit] if limit else raw)
        self.x = _resize_u8(raw, size)
        del raw
        self.y = np.load(f"{root}/{ds}_{split}_y.npy").astype(np.float32)[:len(self.x)]
        self.ids = np.load(f"{root}/{ds}_{split}_ids.npy")[:len(self.x)]
        self.train, self.size, self.ds = train, size, ds
        self.mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    def __len__(self):
        return len(self.x)

    def normalise(self, img_u8: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(img_u8)).permute(2, 0, 1).float() / 255.0
        return (t - self.mean) / self.std

    def __getitem__(self, i):
        img = self.x[i]
        if self.train:
            if np.random.rand() < 0.5:
                img = img[:, ::-1]
            if self.ds == "isic" and np.random.rand() < 0.5:   # dermoscopy has no
                img = img[::-1, :]                             # canonical orientation
        return self.normalise(img), torch.from_numpy(self.y[i])


class MaskStore:
    """Ground-truth spatial annotations, keyed '<image_id>|<class_index>'."""

    def __init__(self, root: str, ds: str, split: str = "test", size: int = 176):
        p = f"{root}/{ds}_{split}_masks.npz"
        self.z = np.load(p) if os.path.exists(p) else None
        self.size = size

    def keys(self):
        return list(self.z.keys()) if self.z is not None else []

    def get(self, image_id: str, class_idx: int) -> torch.Tensor | None:
        k = f"{image_id}|{class_idx}"
        if self.z is None or k not in self.z:
            return None
        m = torch.from_numpy(self.z[k].astype(np.float32))[None, None]
        if m.shape[-1] != self.size:
            m = torch.nn.functional.interpolate(m, size=(self.size, self.size),
                                                mode="nearest")
        return (m[0, 0] > 0.5)


def perturbation_baseline(ds: ArrayImages, n: int = 256) -> torch.Tensor:
    """Per-channel corpus mean in *normalised* space (Samek et al. convention).

    Replacing a pixel by this value removes its information content without
    injecting out-of-distribution intensities.
    """
    idx = np.linspace(0, len(ds) - 1, min(n, len(ds))).astype(int)
    acc = torch.zeros(3)
    for i in idx:
        acc += ds.normalise(ds.x[i]).mean(dim=(1, 2))
    return (acc / len(idx)).view(3, 1, 1)
