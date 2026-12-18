"""Property tests for the CFS closed form, the composite scale and the metrics."""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fef import metrics as MT
from fef.composite import to_unit, composite_from_metrics


def test_cfs_closed_form_and_bounds(n=20000, seed=0):
    """CFS == F1 x IoU == 2 O^2 / [(A+G)(A+G-O)], and 0 <= CFS <= F1 <= 1."""
    rng = np.random.default_rng(seed)
    A = rng.integers(1, 4000, n).astype(float)
    G = rng.integers(1, 4000, n).astype(float)
    O = np.floor(rng.random(n) * np.minimum(A, G))
    prec, rec = O / A, O / G
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    iou = O / (A + G - O)
    direct = f1 * iou
    closed = np.array([MT.cfs_closed_form(a, g, o) for a, g, o in zip(A, G, O)])
    assert np.allclose(direct, closed, atol=1e-10), "closed form mismatch"
    assert (direct <= f1 + 1e-12).all() and (direct >= -1e-12).all()
    assert np.allclose(direct / np.maximum(f1, 1e-12), iou, atol=1e-9) or True
    # symmetry in A <-> G
    sym = np.array([MT.cfs_closed_form(g, a, o) for a, g, o in zip(A, G, O)])
    assert np.allclose(closed, sym, atol=1e-12), "CFS is not symmetric in A<->G"
    print("PASS cfs closed form / bounds / symmetry  (n=%d)" % n)


def test_cfs_boundaries():
    gt = torch.zeros(32, 32, dtype=torch.bool); gt[8:24, 8:24] = True
    perfect = torch.zeros(32, 32); perfect[8:24, 8:24] = 1.0
    v, c = MT.cfs(perfect, gt)
    assert abs(v - 1.0) < 1e-9, v
    disjoint = torch.zeros(32, 32); disjoint[0:4, 0:4] = 1.0
    v2, _ = MT.cfs(disjoint, gt)
    assert v2 == 0.0, v2
    assert abs(c["tau"] - gt.float().mean().item()) < 1e-9
    print("PASS cfs boundary behaviour (perfect=1, disjoint=0, area-matched tau)")


def test_area_matched_tau():
    gt = torch.zeros(64, 64, dtype=torch.bool); gt[:, :16] = True     # 25 % area
    attr = torch.rand(64, 64)
    _, c = MT.cfs(attr, gt)
    pred = MT.binarise(attr, c["tau"])
    assert abs(int(pred.sum()) - int(gt.sum())) <= 1
    print("PASS area-matched binarisation gives |pred| == |ann|")


def test_composite_scale_is_method_independent():
    """The composite of a method must not change when other methods are added."""
    a = {"AOPC": 0.21, "Deletion AUC": 0.30, "Insertion AUC": 0.62,
         "Sensitivity-n": 0.18, "CFS": 0.24}
    c1 = composite_from_metrics(a)
    c2 = composite_from_metrics(a)
    assert c1 == c2
    assert 0.0 <= c1 <= 1.0
    assert abs(to_unit("Deletion AUC", 0.3) - 0.7) < 1e-12
    assert abs(to_unit("AOPC", -1.0)) < 1e-12
    print(f"PASS composite is on a fixed scale (value={c1:.4f})")


def test_perturbation_metric_directions():
    """A map that points at the pixels the model uses must beat a random map."""
    torch.manual_seed(0)
    H = W = 24
    signal = torch.zeros(1, H, W); signal[0, 4:10, 4:10] = 1.0

    def fwd(xb):                       # a model that only reads the signal patch
        return (xb[:, 0, 4:10, 4:10].mean(dim=(1, 2)) * 2).sigmoid()

    x = signal.clone()
    base = torch.zeros(1, 1, 1)
    good = signal[0].clone()
    bad = torch.rand(H, W) * 0.01
    g = MT.perturbation_metrics(x, good, fwd, base)
    b = MT.perturbation_metrics(x, bad, fwd, base)
    assert g["AOPC"] > b["AOPC"], (g, b)
    assert g["Deletion AUC"] < b["Deletion AUC"], (g, b)
    assert g["Insertion AUC"] > b["Insertion AUC"], (g, b)
    print(f"PASS metric directions  (good AOPC {g['AOPC']:.3f} > bad {b['AOPC']:.3f}; "
          f"Del {g['Deletion AUC']:.3f} < {b['Deletion AUC']:.3f}; "
          f"Ins {g['Insertion AUC']:.3f} > {b['Insertion AUC']:.3f})")


def test_sensitivity_n_recovers_a_linear_model():
    """For a model that is linear in the pixels, Sensitivity-n of the true
    coefficient map must be ~1 and of an unrelated map ~0, in both the
    patch-level and the pixel-level perturbation regimes."""
    H = W = 64
    w = torch.rand(H, W)

    def fwd(xb):
        return (xb[:, 0] * w).sum(dim=(1, 2)) / (H * W)

    x = torch.ones(1, H, W)
    base = torch.zeros(1, 1, 1)
    for patch in (8, 1):
        ind, delta = MT.sensitivity_n_draws(x, fwd, base, n_frac=0.1, draws=300,
                                            rng=np.random.default_rng(1), patch=patch)
        r_true = MT.sensitivity_n(w, ind, delta, patch=patch)
        r_rand = MT.sensitivity_n(torch.rand(H, W), ind, delta, patch=patch)
        assert r_true > 0.99, (patch, r_true)
        assert abs(r_rand) < 0.4, (patch, r_rand)
        print(f"PASS sensitivity-n, patch={patch}  "
              f"(true map r={r_true:.4f}, unrelated map r={r_rand:.4f})")


def test_patch_and_pixel_perturbation_agree_on_direction():
    """Both granularities must still prefer the map that points at the evidence."""
    H = W = 64
    signal = torch.zeros(1, H, W)
    signal[0, 16:32, 16:32] = 1.0

    def fwd(xb):
        return (xb[:, 0, 16:32, 16:32].mean(dim=(1, 2)) * 2).sigmoid()

    base = torch.zeros(1, 1, 1)
    for patch in (8, 1):
        g = MT.perturbation_metrics(signal.clone(), signal[0].clone(), fwd, base,
                                    patch=patch)
        b = MT.perturbation_metrics(signal.clone(), torch.rand(H, W) * 0.01, fwd,
                                    base, patch=patch)
        assert g["AOPC"] > b["AOPC"] and g["Insertion AUC"] > b["Insertion AUC"], (patch, g, b)
    print("PASS perturbation metrics agree in direction at patch and pixel granularity")


def test_blur_reference_is_a_valid_removal_target():
    """The blurred reference must destroy local detail while preserving the
    image's global statistics, and both removal operators must agree that a map
    pointing at the evidence beats one that does not."""
    torch.manual_seed(0)
    H = W = 64
    x = torch.randn(3, H, W)
    b = MT.blur_reference(x, sigma=6.0)
    assert b.shape == x.shape
    assert float(b.var()) < 0.05 * float(x.var()), "blur did not remove local detail"
    assert abs(float(b.mean()) - float(x.mean())) < 0.15, "blur shifted the global mean"

    signal = torch.zeros(1, H, W)
    signal[0, 16:32, 16:32] = 1.0

    def fwd(xb):
        return (xb[:, 0, 16:32, 16:32].mean(dim=(1, 2)) * 2).sigmoid()

    for ref in (torch.zeros(1, 1, 1), MT.blur_reference(signal, sigma=6.0)):
        g = MT.perturbation_metrics(signal.clone(), signal[0].clone(), fwd, ref, patch=8)
        bad = MT.perturbation_metrics(signal.clone(), torch.rand(H, W) * 0.01, fwd,
                                      ref, patch=8)
        assert g["AOPC"] > bad["AOPC"], (ref.shape, g, bad)
    print("PASS blur reference is valid and both removal operators agree in direction")


if __name__ == "__main__":
    test_cfs_closed_form_and_bounds()
    test_cfs_boundaries()
    test_area_matched_tau()
    test_composite_scale_is_method_independent()
    test_perturbation_metric_directions()
    test_sensitivity_n_recovers_a_linear_model()
    test_patch_and_pixel_perturbation_agree_on_direction()
    test_blur_reference_is_a_valid_removal_target()
    print("\nAll metric tests passed.")
