"""lab_autonomy.deformable_read: the fold GT kind (pure numpy; no Isaac)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab_autonomy.deformable_read import fold  # noqa: E402


def _towel(n=30, side=0.30, c=(0.45, -0.05, 0.787)):
    xs = np.linspace(-side / 2, side / 2, n + 1)
    X, Y = np.meshgrid(xs, xs)
    return np.stack([X.ravel() + c[0], Y.ravel() + c[1], np.full(X.size, c[2])], 1)


def test_fold_perfect_half_fold_and_flat():
    R = _towel()
    P = R.copy()
    m = R[:, 1] < -0.05
    P[m, 1] = -0.05 - (R[m, 1] + 0.05)          # the y- half laid exactly onto the y+ half, 4 mm higher
    P[m, 2] += 0.004
    f = fold(P, R)
    assert f["corner_dist_mm"] == [4.0, 4.0] and f["mirror_err_mm_mean"] == 0.0 and f["overlap_frac"] == 1.0
    assert f["n_moved"] == 15 * 31
    g = fold(R, R)                                  # not folded: corners a towel's length away from their targets
    assert g["corner_dist_mm"] == [300.0, 300.0] and g["overlap_frac"] == 0.0


def test_fold_direction_and_irregular_mesh():
    rng = np.random.default_rng(3)
    R = _towel() + np.r_[0, 0, 0] * 0
    R[:, :2] += rng.normal(0, 0.0005, (len(R), 2))   # a jittered (non-grid) mesh: mirror = nearest reflected vertex
    P = R.copy()
    m = R[:, 0] > 0.45                               # fold the x+ half onto the x- half: direction (-1, 0)
    P[m, 0] = 0.45 - (R[m, 0] - 0.45)
    f = fold(P, R, direction=(-1.0, 0.0))
    assert max(f["corner_dist_mm"]) < 3.0 and f["mirror_err_mm_mean"] < 2.0


def test_cable_seated_box():
    from lab_autonomy.deformable_read import cable_seated

    P = np.array([[0.48, -0.05, 0.79], [0.495, -0.05, 0.786], [0.505, -0.0501, 0.786], [0.52, -0.05, 0.79]])
    r = cable_seated(P, (0.489, -0.0533, 0.765), (0.511, -0.0467, 0.801))
    assert r == {"links_in_slot": 2, "seated": True, "idx": [1, 2]}
    assert cable_seated(P, (0.489, -0.0533, 0.765), (0.511, -0.0467, 0.801), min_links=3)["seated"] is False
