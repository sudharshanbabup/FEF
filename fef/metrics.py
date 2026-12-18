"""fef/metrics.py -- the five FEF faithfulness metrics.

Conventions
-----------
``x``      [C,H,W] normalised image
``attr``   [H,W] non-negative attribution, higher = more important
``fwd``    callable [B,C,H,W] -> [B] probability of the explained class
``base``   [C,1,1] perturbation baseline (corpus channel mean)

Four metrics probe *prediction fidelity* by perturbing the input; the fifth,
CFS, probes *spatial fidelity* against expert annotation.  Perturbation metrics
are evaluated in a single batched forward sweep per image, which is what makes
the full protocol affordable without a GPU.
"""
from __future__ import annotations
import numpy as np
import torch

METRICS = ("AOPC", "Deletion AUC", "Insertion AUC", "Sensitivity-n", "CFS")
HIGHER_IS_BETTER = {"AOPC": True, "Deletion AUC": False, "Insertion AUC": True,
                    "Sensitivity-n": True, "CFS": True}


# --------------------------------------------------------------------------- #
# perturbation helpers
# --------------------------------------------------------------------------- #
PATCH = 16          # side of the perturbation unit, in pixels


def blur_reference(x: torch.Tensor, sigma: float = 8.0) -> torch.Tensor:
    """A heavily blurred copy of the image, used as an alternative removal target.

    Replacing a region with the corpus mean deletes its content but also injects
    a flat patch the network never sees in training. Replacing it with a blurred
    version of the *same* image destroys the local evidence while preserving
    global statistics, so it stays closer to the data manifold. Whether the two
    operators agree is a property of the benchmark, not of the methods, and is
    reported as an ablation.
    """
    C = x.shape[0]
    k = int(2 * round(3 * sigma) + 1)
    coords = torch.arange(k, dtype=torch.float32) - k // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    y = x[None]
    y = torch.nn.functional.conv2d(y, g.view(1, 1, 1, k).expand(C, 1, 1, k),
                                   padding=(0, k // 2), groups=C)
    y = torch.nn.functional.conv2d(y, g.view(1, 1, k, 1).expand(C, 1, k, 1),
                                   padding=(k // 2, 0), groups=C)
    return y[0]


def _pool(attr: torch.Tensor, patch: int) -> torch.Tensor:
    """Mean attribution per patch x patch cell -> [gh, gw]."""
    if patch <= 1:
        return attr
    return torch.nn.functional.avg_pool2d(attr[None, None], patch,
                                          ceil_mode=True)[0, 0]


def _cells_to_pixels(sel, hw, patch):
    """[S, gh, gw] selection -> [S, 1, H, W] pixel mask."""
    H, W = hw
    if patch <= 1:
        return sel.view(sel.shape[0], 1, H, W).float()
    m = torch.nn.functional.interpolate(sel[:, None].float(), scale_factor=patch,
                                        mode="nearest")
    return m[:, :, :H, :W]


def _perturbed_batch(x, order, ks, base, keep, patch, cell_shape):
    """Build [len(ks),C,H,W]: ``keep=False`` deletes the top-k units, ``True`` inserts them.

    The perturbation unit is a ``patch`` x ``patch`` cell, not a single pixel.
    Scattered single-pixel replacement injects high-frequency structure the
    network has never seen, so the output change is driven by *how many* pixels
    were replaced rather than *which*; every metric built on it then scores an
    attribution-free control as highly as a real explanation.  Patch units keep
    the perturbed image far closer to the data manifold.  Section
    "perturbation granularity" reports both.
    """
    C, H, W = x.shape
    gh, gw = cell_shape
    Nc = gh * gw
    rank = torch.empty(Nc, dtype=torch.long)
    rank[order] = torch.arange(Nc)
    ks_t = torch.as_tensor(np.asarray(ks)).view(-1, 1)
    sel = (rank[None, :] < ks_t).view(-1, gh, gw)
    m = _cells_to_pixels(sel, (H, W), patch)
    xb = x[None]
    bb = (base if base.shape[-1] == W else base.expand(C, H, W))[None]
    return (bb * m + xb * (1 - m)) if not keep else (xb * m + bb * (1 - m))


# --------------------------------------------------------------------------- #
# 1-3. AOPC and Deletion / Insertion AUC
# --------------------------------------------------------------------------- #
@torch.no_grad()
def perturbation_metrics(x, attr, fwd, base, aopc_frac=0.30, aopc_steps=10,
                         curve_steps=20, batch=32, return_curves=False,
                         patch=PATCH):
    """AOPC, Deletion AUC and Insertion AUC from one shared pixel ordering.

    AOPC   = mean over k of [ f(x) - f(x with top-k most-attributed pixels removed) ],
             k spanning (0, aopc_frac*HW]  (MoRF order; higher = more faithful).
    Del AUC = area under f(x) as pixels are removed most-important-first
             (lower = more faithful).
    Ins AUC = area under f(x) as pixels are restored onto the baseline
             most-important-first (higher = more faithful).
    """
    C, H, W = x.shape
    cells = _pool(attr, patch)
    gh, gw = cells.shape
    N = gh * gw
    order = torch.argsort(cells.flatten(), descending=True, stable=True)
    p0 = float(fwd(x[None])[0])

    aopc_ks = np.unique(np.linspace(0, aopc_frac * N, aopc_steps + 1).astype(int)[1:])
    curve_ks = np.unique(np.linspace(0, N, curve_steps + 1).astype(int))

    del_batch = _perturbed_batch(x, order, np.concatenate([aopc_ks, curve_ks]), base,
                                 False, patch, (gh, gw))
    ins_batch = _perturbed_batch(x, order, curve_ks, base, True, patch, (gh, gw))
    probs = []
    for b in (del_batch, ins_batch):
        for i in range(0, len(b), batch):
            probs.append(fwd(b[i:i + batch]))
    probs = torch.cat(probs).cpu().numpy()

    n_a, n_c = len(aopc_ks), len(curve_ks)
    p_aopc = probs[:n_a]
    p_del = probs[n_a:n_a + n_c]
    p_ins = probs[n_a + n_c:]
    grid = curve_ks / N
    out = {"AOPC": float(np.mean(p0 - p_aopc)),
           "Deletion AUC": float(np.trapezoid(p_del, grid)),
           "Insertion AUC": float(np.trapezoid(p_ins, grid))}
    if return_curves:
        out["_curves"] = {"grid": grid, "deletion": p_del, "insertion": p_ins,
                          "aopc_frac": aopc_ks / N, "aopc_drop": p0 - p_aopc}
    return out


# --------------------------------------------------------------------------- #
# 4. Sensitivity-n  (Ancona et al., ICLR 2018)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def sensitivity_n_draws(x, fwd, base, n_frac=0.10, draws=40, rng=None, batch=32,
                        patch=PATCH):
    """Draw the random subsets *once* and return ``(indicator [D,N], delta [D])``.

    The subsets and the resulting output changes depend only on the model, not on
    the attribution being scored, so they are shared across every method and
    control evaluated on this image -- a ~9x saving over per-method sampling.
    """
    C, H, W = x.shape
    gh = int(np.ceil(H / patch)) if patch > 1 else H
    gw = int(np.ceil(W / patch)) if patch > 1 else W
    N = gh * gw
    rng = rng or np.random.default_rng(0)
    n = max(1, int(round(n_frac * N)))
    p0 = float(fwd(x[None])[0])
    S = np.stack([rng.choice(N, size=n, replace=False) for _ in range(draws)])
    ind = np.zeros((draws, N), dtype=bool)
    np.put_along_axis(ind, S, True, axis=1)
    m = _cells_to_pixels(torch.from_numpy(ind).view(draws, gh, gw), (H, W), patch)
    ref = (base if base.shape[-1] == W else base.expand(C, H, W))[None]
    xb = ref * m + x[None] * (1 - m)
    out = torch.cat([fwd(xb[i:i + batch]) for i in range(0, len(xb), batch)])
    return ind, p0 - out.cpu().numpy()


def sensitivity_n(attr: torch.Tensor, ind: np.ndarray, delta: np.ndarray,
                  patch: int = PATCH) -> float:
    """Pearson r between summed attribution over each subset and the output drop."""
    s = ind.astype(np.float32) @ _pool(attr, patch).flatten().cpu().numpy()
    if s.std() < 1e-12 or delta.std() < 1e-12:
        return 0.0
    r = float(np.corrcoef(s, delta)[0, 1])
    return 0.0 if not np.isfinite(r) else r


# --------------------------------------------------------------------------- #
# 5. Concept Faithfulness Score (CFS)
# --------------------------------------------------------------------------- #
def binarise(attr: torch.Tensor, tau: float) -> torch.Tensor:
    """Keep exactly the ``tau`` fraction of pixels with the highest attribution.

    Selection is by rank, not by a value threshold: thresholding at the k-th
    largest value silently returns far more than k pixels whenever the map has a
    flat region (a constant-zero background is the common case), which would
    break the area-matched form of CFS.
    """
    flat = attr.flatten()
    k = max(1, min(flat.numel(), int(round(tau * flat.numel()))))
    idx = torch.argsort(flat, descending=True, stable=True)[:k]
    out = torch.zeros_like(flat, dtype=torch.bool)
    out[idx] = True
    return out.view_as(attr)


def cfs(attr: torch.Tensor, gt: torch.Tensor, tau: float | None = None):
    """CFS = F1 x IoU between the top-tau attribution mask and the annotation.

    ``tau=None`` selects *area-matched* binarisation, tau = |G| / HW, so the
    predicted and annotated regions have equal area and CFS isolates spatial
    agreement from any area mismatch between an attribution's natural spread and
    the size of the finding.  A fixed tau is used for the threshold ablation.

    Closed form (verified in ``tests/test_metrics.py``):
        CFS = 2 O^2 / [ (A + G)(A + G - O) ],   A=|pred|, G=|ann|, O=|overlap|
    with the convention F1 := 0 when precision = recall = 0.
    """
    gt = gt.bool()
    G = float(gt.sum())
    if G == 0:
        return float("nan"), {}
    if tau is None:
        tau = G / gt.numel()
    pred = binarise(attr, tau)
    A, O = float(pred.sum()), float((pred & gt).sum())
    if A == 0 or O == 0:
        return 0.0, dict(precision=0.0, recall=0.0, f1=0.0, iou=0.0, tau=tau)
    prec, rec = O / A, O / G
    f1 = 2 * prec * rec / (prec + rec)
    iou = O / (A + G - O)
    return float(f1 * iou), dict(precision=prec, recall=rec, f1=f1, iou=iou, tau=tau)


def cfs_closed_form(A: float, G: float, O: float) -> float:
    if A + G == 0 or A + G - O == 0:
        return 0.0
    return 2.0 * O ** 2 / ((A + G) * (A + G - O))
