"""Tests that the six attribution methods are genuinely distinct implementations.

The bug this guards against is real and common: routing Grad-CAM++ and HiResCAM
through a Grad-CAM implementation makes all three numerically identical while the
surrounding paper reports significant differences between them.
"""
import os, sys, itertools
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fef.models import build_model, cascading_randomisation
from fef.attributions import Attributor, METHODS


def _setup(size=96, seed=0):
    torch.manual_seed(seed)
    model, final, penult = build_model("resnet18", 3, pretrained=False)
    model.eval()
    x = torch.randn(3, size, size)
    base = torch.zeros(3, size, size)
    shap_bl = torch.randn(4, 3, size, size)
    att = Attributor(model, final, penult, baseline_image=base,
                     shap_baselines=shap_bl, ig_steps=8, shap_samples=8,
                     scorecam_topk=16)
    return model, att, x


def test_methods_are_distinct():
    _, att, x = _setup()
    maps = {m: att(x, 1, m).numpy().ravel() for m in METHODS}
    bad = []
    for a, b in itertools.combinations(METHODS, 2):
        r = np.corrcoef(maps[a], maps[b])[0, 1]
        if np.isfinite(r) and r > 0.999:
            bad.append((a, b, r))
    assert not bad, f"methods are numerically identical: {bad}"
    print("PASS all six methods produce distinct maps "
          f"(max pairwise r = {max(np.corrcoef(maps[a], maps[b])[0,1] for a,b in itertools.combinations(METHODS,2)):.3f})")


def test_hirescam_equals_gradcam_at_the_final_layer():
    """Draelos & Carin's equivalence: with a GAP + linear head the gradient of the
    logit w.r.t. the terminal feature map is spatially constant, so HiResCAM's
    element-wise product collapses to Grad-CAM's pooled weighting."""
    _, att, x = _setup()
    g = att(x, 1, "Grad-CAM")
    h = att(x, 1, "HiResCAM (final layer)")
    d = float((g - h).abs().max())
    assert d < 1e-5, d
    p = att(x, 1, "HiResCAM")
    assert float((g - p).abs().max()) > 1e-3, "penultimate-stage HiResCAM should differ"
    print(f"PASS HiResCAM == Grad-CAM at the final layer (max|diff| = {d:.2e}); "
          "distinct at the penultimate stage")


def test_maps_are_normalised_and_finite():
    _, att, x = _setup()
    for m in METHODS:
        a = att(x, 1, m)
        assert torch.isfinite(a).all(), m
        assert a.min() >= -1e-6 and a.max() <= 1 + 1e-6, (m, a.min(), a.max())
        assert a.shape == x.shape[-2:], m
    print("PASS every map is finite, non-negative and min-max normalised")


def test_cascading_randomisation_changes_the_model():
    model, att, x = _setup()
    with torch.no_grad():
        y0 = model(x[None])
    rnd = cascading_randomisation(model, "resnet18", upto="layer4", seed=0)
    with torch.no_grad():
        y1 = rnd(x[None])
        y2 = model(x[None])
    assert not torch.allclose(y0, y1), "randomisation had no effect"
    assert torch.allclose(y0, y2), "randomisation mutated the original model"
    deeper = cascading_randomisation(model, "resnet18", upto=None, seed=0)
    with torch.no_grad():
        assert not torch.allclose(rnd(x[None]), deeper(x[None]))
    print("PASS cascading randomisation is progressive and non-destructive")


if __name__ == "__main__":
    test_methods_are_distinct()
    test_hirescam_equals_gradcam_at_the_final_layer()
    test_maps_are_normalised_and_finite()
    test_cascading_randomisation_changes_the_model()
    print("\nAll attribution tests passed.")
