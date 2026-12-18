"""fef/attributions.py -- the six attribution methods under evaluation.

Every attributor maps ``(image, target class) -> [H, W]`` non-negative map,
min-max normalised to [0, 1].  The CAM family is implemented directly from the
defining equations rather than through a shared wrapper, because the standard
short-cut of routing Grad-CAM++/HiResCAM through a Grad-CAM implementation makes
the three methods numerically identical (see ``tests/test_attributions.py``,
which asserts that they are *not*).

  Grad-CAM      w_k = GAP(dY/dA_k);            L = ReLU(sum_k w_k A_k)
  HiResCAM      L = ReLU(sum_k (dY/dA_k) * A_k)      (element-wise, no pooling)
  Grad-CAM++    alpha = g^2 / (2 g^2 + sum(A) g^3);
                w_k = sum_ij alpha_k^ij ReLU(g_k^ij);  L = ReLU(sum_k w_k A_k)
  Score-CAM     w_k = softmax_k[ f(x * norm(A_k)) - f(x_base) ]; L = ReLU(sum_k w_k A_k)
  IG            path integral of gradients from a corpus-mean baseline
  SHAP          GradientSHAP (expected gradients) over a training-image baseline set
"""
from __future__ import annotations
import torch
import torch.nn.functional as F
from captum.attr import IntegratedGradients, GradientShap

METHODS = ("Grad-CAM", "HiResCAM", "Grad-CAM++", "Score-CAM",
           "Integrated Gradients", "GradientSHAP")
# version_8: the default IG / GradientSHAP maps sum the *absolute* attribution
# over colour channels.  These variants keep only positive evidence
# (ReLU of the signed channel sum), for the signed-versus-magnitude audit.
SIGN_VARIANTS = ("Integrated Gradients (positive)", "GradientSHAP (positive)")
CAM_METHODS = ("Grad-CAM", "HiResCAM", "Grad-CAM++", "Score-CAM")


def _normalise(a: torch.Tensor, hw) -> torch.Tensor:
    """ReLU, bilinear-upsample to ``hw``, then min-max to [0, 1]."""
    a = a.clamp(min=0)
    if a.shape != torch.Size(hw):
        a = F.interpolate(a[None, None], size=hw, mode="bilinear",
                          align_corners=False)[0, 0]
    lo, hi = a.min(), a.max()
    return (a - lo) / (hi - lo) if (hi - lo) > 1e-12 else torch.zeros_like(a)


class _ActGrad:
    """Capture the target layer's activations and their gradients."""

    def __init__(self, layer):
        self.layer, self.a, self.g = layer, None, None

    def __enter__(self):
        self._h1 = self.layer.register_forward_hook(self._fwd)
        return self

    def _fwd(self, _m, _i, out):
        self.a = out
        out.register_hook(self._bwd)

    def _bwd(self, grad):
        self.g = grad

    def __exit__(self, *exc):
        self._h1.remove()


class Attributor:
    """Unified interface over the six methods.

    Parameters
    ----------
    score_fn : callable ``(logits, target) -> scalar``
        The quantity being explained.  Multi-label heads are explained through
        the target logit; multi-class heads through the target logit as well
        (softmax is applied only when *measuring*, never when differentiating,
        to avoid the well-known gradient saturation of post-softmax scores).
    """

    def __init__(self, model, target_layer, penultimate_layer=None,
                 baseline_image=None,
                 shap_baselines=None, ig_steps=24, shap_samples=24,
                 scorecam_topk=64):
        self.model = model
        self.layer = target_layer
        self.penult = penultimate_layer if penultimate_layer is not None else target_layer
        self.baseline_image = baseline_image
        self.shap_baselines = shap_baselines
        self.ig_steps = ig_steps
        self.shap_samples = shap_samples
        self.scorecam_topk = scorecam_topk

    # ------------------------------------------------------------------ CAMs
    def _act_grad(self, x, target, layer=None):
        self.model.zero_grad(set_to_none=True)
        with _ActGrad(layer if layer is not None else self.layer) as ag:
            logits = self.model(x)
            logits[0, target].backward()
            return ag.a[0].detach(), ag.g[0].detach()      # [K,h,w] each

    def _grad_cam(self, x, target, hw):
        A, g = self._act_grad(x, target)
        w = g.mean(dim=(1, 2))                             # GAP over space
        return _normalise((w[:, None, None] * A).sum(0), hw)

    def _hires_cam(self, x, target, hw, layer=None):
        """HiResCAM at ``layer`` (default: the penultimate stage -- see build_model)."""
        A, g = self._act_grad(x, target, layer if layer is not None else self.penult)
        return _normalise((g * A).sum(0), hw)              # element-wise product

    def _hires_cam_final(self, x, target, hw):
        return self._hires_cam(x, target, hw, layer=self.layer)

    def _grad_cam_pp(self, x, target, hw):
        A, g = self._act_grad(x, target)
        g2, g3 = g ** 2, g ** 3
        denom = 2.0 * g2 + (A.sum(dim=(1, 2))[:, None, None] * g3)
        alpha = torch.where(denom.abs() > 1e-12, g2 / denom, torch.zeros_like(denom))
        w = (alpha * g.clamp(min=0)).sum(dim=(1, 2))
        return _normalise((w[:, None, None] * A).sum(0), hw)

    @torch.no_grad()
    def _score_cam(self, x, target, hw, batch=32):
        acts = {}
        h = self.layer.register_forward_hook(lambda _m, _i, o: acts.__setitem__("a", o))
        self.model(x)
        h.remove()
        A = acts["a"][0]                                   # [K,h,w]
        # Restrict to the top-k channels by mean activation: channels that are
        # inactive contribute a constant zero mask and only add forward passes.
        k = min(self.scorecam_topk, A.shape[0])
        keep = torch.topk(A.mean(dim=(1, 2)), k).indices
        A = A[keep]
        M = F.interpolate(A[None], size=hw, mode="bilinear", align_corners=False)[0]
        lo = M.amin(dim=(1, 2), keepdim=True)
        hi = M.amax(dim=(1, 2), keepdim=True)
        M = (M - lo) / (hi - lo + 1e-12)
        base_img = (self.baseline_image if self.baseline_image is not None
                    else torch.zeros_like(x[0]))
        base = self.model(base_img[None].expand_as(x))[0, target]
        scores = []
        for i in range(0, k, batch):
            chunk = M[i:i + batch]                         # [b,H,W]
            xb = x * chunk[:, None] + base_img[None] * (1 - chunk[:, None])
            scores.append(self.model(xb)[:, target])
        w = torch.softmax(torch.cat(scores) - base, dim=0)
        return _normalise((w[:, None, None] * A).sum(0), hw)

    # -------------------------------------------------------- gradient family
    def _ig(self, x, target, hw):
        base = (self.baseline_image[None] if self.baseline_image is not None
                else torch.zeros_like(x))
        a = IntegratedGradients(self.model).attribute(
            x, baselines=base, target=target, n_steps=self.ig_steps,
            internal_batch_size=8)
        return _normalise(a[0].abs().sum(0), hw)

    def _gradient_shap(self, x, target, hw):
        gs = GradientShap(self.model)
        a = gs.attribute(x, baselines=self.shap_baselines, target=target,
                         n_samples=self.shap_samples, stdevs=0.09)
        return _normalise(a[0].abs().sum(0), hw)

    def _ig_pos(self, x, target, hw):
        base = (self.baseline_image[None] if self.baseline_image is not None
                else torch.zeros_like(x))
        a = IntegratedGradients(self.model).attribute(
            x, baselines=base, target=target, n_steps=self.ig_steps,
            internal_batch_size=8)
        return _normalise(a[0].sum(0), hw)          # signed sum, ReLU in _normalise

    def _gradient_shap_pos(self, x, target, hw):
        gs = GradientShap(self.model)
        a = gs.attribute(x, baselines=self.shap_baselines, target=target,
                         n_samples=self.shap_samples, stdevs=0.09)
        return _normalise(a[0].sum(0), hw)

    # -------------------------------------------------------------- dispatch
    def __call__(self, x_chw: torch.Tensor, target: int, method: str) -> torch.Tensor:
        x = x_chw[None].clone().requires_grad_(True)
        hw = tuple(x.shape[-2:])
        fn = {"Grad-CAM": self._grad_cam, "HiResCAM": self._hires_cam,
              "Grad-CAM++": self._grad_cam_pp, "Score-CAM": self._score_cam,
              "Integrated Gradients": self._ig, "GradientSHAP": self._gradient_shap,
              "HiResCAM (final layer)": self._hires_cam_final,
              "Integrated Gradients (positive)": self._ig_pos,
              "GradientSHAP (positive)": self._gradient_shap_pos}[method]
        out = fn(x, target, hw)
        self.model.zero_grad(set_to_none=True)
        return out.detach()
