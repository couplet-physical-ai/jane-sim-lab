"""lab_autonomy.wipe_cover: the contact patch, the grid and the coverage (pure geometry; no Isaac). The USD gate test
skips without pxr."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab_autonomy import wipe_cover as WC  # noqa: E402


def _rect(cx, cy, hx, hy):
    return np.array([[cx - hx, cy - hy], [cx + hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy]])


def test_hull_and_area():
    P = np.r_[_rect(0, 0, 0.03, 0.02), [[0.0, 0.0], [0.01, 0.005]]]
    h = WC.hull2d(P)
    assert len(h) == 4 and WC.poly_area(h) == pytest.approx(0.06 * 0.04)


def test_patch_flat_tilted_and_lifted():
    P = _rect(0, 0, 0.04, 0.03)
    # pressed flat (every corner touching): the whole face
    assert WC.poly_area(WC.patch_of(P, [-0.001] * 4)) == pytest.approx(0.08 * 0.06)
    # tilted about y: separation -1 mm at x=-0.04 rising to +1 mm at x=+0.04 -> the half with x <= ~0 touches
    sep = np.array([-0.001, 0.001, 0.001, -0.001])
    a = WC.poly_area(WC.patch_of(P, sep, tol=0.0))
    assert a == pytest.approx(0.04 * 0.06, rel=1e-6)
    # no point touching: no patch
    assert len(WC.patch_of(P, [0.002] * 4)) == 0


def test_grid_coverage_of_a_known_stroke():
    # region 200 x 100 mm, 5 mm cells; a 60 x 90 mm pad (x 60) slid along x from -0.07 to +0.07 at y = 0 with 6 N
    g = WC.Grid([0, 0], [0.1, 0.05], 0.005)
    assert (g.nx, g.ny) == (40, 20)
    for k, x in enumerate(np.linspace(-0.07, 0.07, 120)):
        g.add(_rect(x, 0.0, 0.03, 0.045), 6.0, k / 240)
    # geometric swept area inside the region: x in [-0.1, 0.1], y in [-0.045, 0.045] -> 0.2 x 0.09 of 0.2 x 0.1
    cov = g.coverage(min_force_n=1.0, min_steps=2)
    assert cov == pytest.approx(0.9 * 0.2 / 0.2 * 1.0, abs=0.06)
    # above the force: nothing
    assert g.coverage(min_force_n=6.5) == 0.0
    # exactly at a level and between levels (rounds up, conservative)
    assert g.coverage(min_force_n=6.0) == pytest.approx(cov)
    assert g.coverage(min_force_n=5.9) == pytest.approx(cov)


def test_single_step_spike_does_not_wipe():
    g = WC.Grid([0, 0], [0.05, 0.05], 0.005)
    g.add(_rect(0, 0, 0.02, 0.02), 30.0, 0.0)
    assert g.coverage(min_force_n=1.0, min_steps=2) == 0.0
    assert g.coverage(min_force_n=1.0, min_steps=1) > 0.0


def test_line_and_point_patch():
    g = WC.Grid([0, 0], [0.05, 0.05], 0.005)
    n = g.add(np.array([[-0.05, 0.0025], [0.05, 0.0025]]), 5.0, 0.0)   # an edge contact along x
    assert n == 20   # one row of 20 cells
    n = g.add(np.array([[0.0025, 0.0025]]), 5.0, 0.1)                 # a point
    assert n == 1


def test_gt_kind():
    r = {"surfaces": {"bench_top": {"regions": {"spill": {"coverage": 0.93}}}}}
    assert WC.wiped(r, "bench_top", "spill", 0.9) and not WC.wiped(r, "bench_top", "spill", 0.95)


def test_gate_marks():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom
    st = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(st, "/World")
    c = UsdGeom.Cube.Define(st, "/World/Props/sponge").GetPrim()
    assert not WC.is_wipe_scene(WC.scene_marks(st))
    c.SetCustomDataByKey(WC.KEY, {"role": "wiper"})
    b = UsdGeom.Cube.Define(st, "/World/Setting/bench_top").GetPrim()
    b.SetCustomDataByKey(WC.KEY, {"role": "surface", "cell": 0.005,
                                  "regions": {"spill": {"center": [0.1, 0.0], "half": [0.05, 0.04]}}})
    m = WC.scene_marks(st)
    assert WC.is_wipe_scene(m)
    assert m["wipers"] == {"sponge": "/World/Props/sponge"}
    assert m["surfaces"]["bench_top"]["regions"]["spill"]["half"] == pytest.approx([0.05, 0.04])


def test_plugin_inert_without_a_wipe_scene():
    """A stage without wipe marks: the backend has no _wipe_world, on_tick does nothing, the op answers wipe_scene False."""
    import asyncio
    import types

    be = types.SimpleNamespace(_wipe_world=None, now=lambda: 1.5)
    server = types.SimpleNamespace(backend=be, extra_ops={})
    p = WC.WipeCoverPlugin()
    p.start(server)
    assert WC.OP in server.extra_ops
    p.on_tick(server, None, {})        # nothing to do, nothing raised

    class Net:
        async def _call(self, fn):
            return fn()

    r = asyncio.run(server.extra_ops[WC.OP](Net(), None))
    assert r == {"t": 1.5, "wipe_scene": False, "surfaces": {}}
