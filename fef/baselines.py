"""fef/baselines.py -- attribution-free control maps (the faithfulness floor).

A faithfulness metric that a content-blind map can saturate is measuring
something other than the model.  Every reported metric is therefore also
computed for three controls that never query the network:

  random  -- i.i.d. uniform noise (no structure at all)
  centre  -- an isotropic Gaussian at the image centre (exploits centre bias)
  sobel   -- Sobel gradient magnitude of the image (exploits edge/contrast bias)
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F

BASELINES = ("Random", "Centre bias", "Sobel edge")


def _mm(a: torch.Tensor) -> torch.Tensor:
    lo, hi = a.min(), a.max()
    return (a - lo) / (hi - lo) if (hi - lo) > 1e-12 else torch.zeros_like(a)


def baseline_map(kind: str, image: torch.Tensor, rng=None) -> torch.Tensor:
    """``image``: [C,H,W] normalised tensor.  Returns [H,W] in [0,1]."""
    H, W = image.shape[-2:]
    if kind == "Random":
        rng = rng or np.random.default_rng(0)
        return torch.as_tensor(rng.random((H, W)), dtype=torch.float32)
    if kind == "Centre bias":
        yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32),
                                torch.arange(W, dtype=torch.float32), indexing="ij")
        cy, cx, s = (H - 1) / 2, (W - 1) / 2, 0.25 * min(H, W)
        return _mm(torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s ** 2)))
    if kind == "Sobel edge":
        gray = image.mean(0)[None, None]
        kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
        gx = F.conv2d(gray, kx, padding=1)
        gy = F.conv2d(gray, kx.transpose(2, 3), padding=1)
        return _mm(torch.sqrt(gx ** 2 + gy ** 2)[0, 0])
    raise ValueError(kind)
