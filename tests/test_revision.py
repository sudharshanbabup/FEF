"""version_8 additions: transformer CAM tap, positive-only maps, clustered statistics."""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fef.models import GridTap
from scripts.run_revision_analyses import cluster_boot_mean, cluster_index, holm, rank_biserial


def test_gridtap_is_identity_and_exposes_a_grid():
    tap = GridTap(torch.nn.Identity(), hw=3)
    seen = {}
    tap.grid.register_forward_hook(lambda m, i, o: seen.__setitem__("g", o))
    x = torch.randn(2, 1 + 9, 5)
    y = tap(x)
    assert torch.equal(x, y)
    assert seen["g"].shape == (2, 5, 3, 3)


def test_cluster_bootstrap_contains_mean_and_widens_with_duplication():
    rng = np.random.default_rng(0)
    v = rng.normal(size=50)
    groups = [np.array([i]) for i in range(50)]
    m, lo, hi = cluster_boot_mean(v, groups, rng)
    assert lo < m < hi
    # duplicating every row inside its own cluster must not shrink the interval
    v2 = np.repeat(v, 2)
    _, g2 = cluster_index(np.repeat(np.arange(50), 2))
    _, lo2, hi2 = cluster_boot_mean(v2, g2, np.random.default_rng(0))
    assert (hi2 - lo2) > 0.8 * (hi - lo)


def test_holm_and_rank_biserial():
    p = holm([0.01, 0.04, 0.03])
    assert np.allclose(p, [0.03, 0.06, 0.06])
    assert rank_biserial([1, 2, 3]) == 1.0 and rank_biserial([-1, -2]) == -1.0
