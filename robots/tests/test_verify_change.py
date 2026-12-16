"""Transfer.verify's change test (pole-camera height maps of the place fixture, before vs after the placement) on
synthetic maps shaped like the T1 boat seen from the pole camera (dev seed 1's dump, LAB_VERIFY_DUMP): a 100 mm boat
with 27 mm walls, the scan's ~18 mm cord band (visual only) running diagonally through it and out over the bench.
CPU only, no simulator."""
from types import SimpleNamespace

import numpy as np

from lab_autonomy import perception as P
from lab_autonomy.transfer import Scene, Transfer

RES, N, FLOOR, R = 0.002, 91, 0.026, 0.014
ORIGIN = np.array([0.16, -0.22])
BOAT_C = np.array([0.25, -0.125])


def _maps(boat_shift=(0.0, 0.0)):
    ii, jj = np.indices((N, N))
    x, y = ORIGIN[0] + ii * RES, ORIGIN[1] + jj * RES
    z = np.full((N, N), FLOOR - 0.003)  # bench top round the boat
    bx, by = x - BOAT_C[0] - boat_shift[0], y - BOAT_C[1] - boat_shift[1]
    outer = (np.abs(bx) <= 0.050) & (np.abs(by) <= 0.050)
    inner = (np.abs(bx) < 0.046) & (np.abs(by) < 0.046)
    z[outer] = FLOOR + 0.027
    z[inner] = FLOOR
    band = np.abs((y - BOAT_C[1]) + 0.25 * (x - BOAT_C[0])) < 0.009  # the cord band, fixed to the lab, not the boat
    z[band & (inner | ~outer)] = FLOOR + 0.018
    return z, (x, y), inner, band


def _with_ball(z, xy, c):
    x, y = xy
    d2 = (x - c[0]) ** 2 + (y - c[1]) ** 2
    zc = c[2]
    cap = np.where(d2 < R * R, zc + np.sqrt(np.clip(R * R - d2, 0, None)), -np.inf)
    return np.fmax(z, cap)


def _verify(before, after, rise=None):
    t = object.__new__(Transfer)
    t.r, t.cfg, t.ex, t.bench = R, {"place": {}}, None, SimpleNamespace(simulated=False)
    t.place_before, t.events = [], []
    t.place_hmap_before = P.HeightMap(before, ORIGIN.copy(), RES)
    t.observe_top = lambda: Scene(hmaps={"place": P.HeightMap(after, ORIGIN.copy(), RES)})
    t.note = lambda what, **kw: t.events.append({"event": what, **kw})
    if rise is not None:
        t.CHANGE_RISE = rise
    ok, b = t.verify({"xy": BOAT_C + [0.02, 0.02]}, FLOOR)
    return ok, b


def test_ball_on_the_cord_band_inside_the_boat_is_verified():
    z, xy, inner, band = _maps()
    c = (BOAT_C[0] + 0.004, BOAT_C[1] - 0.001, FLOOR + R)  # on the floor, on the (visual-only) band's axis
    i, j = np.round((np.array(c[:2]) - ORIGIN) / RES).astype(int)
    assert band[i, j] and inner[i, j]
    ok, b = _verify(z, _with_ball(z, xy, c))
    assert ok and np.linalg.norm(b.center[:2] - c[:2]) < 0.006
    ok_old, _ = _verify(z, _with_ball(z, xy, c), rise=R)  # the old rise test (> r) missed it
    assert not ok_old


def test_ball_on_the_boat_floor_is_verified():
    z, xy, *_ = _maps()
    for c in [(BOAT_C[0] - 0.025, BOAT_C[1] + 0.025), (BOAT_C[0] + 0.030, BOAT_C[1] - 0.030), (BOAT_C[0] - 0.031, BOAT_C[1] - 0.031)]:
        ok, b = _verify(z, _with_ball(z, xy, (*c, FLOOR + R)))
        assert ok and np.linalg.norm(b.center[:2] - np.array(c)) < 0.006, c


def test_no_ball_fails():
    z, *_ = _maps()
    assert not _verify(z, z.copy())[0]
    for s in [(0.002, 0.0), (0.0, -0.003), (0.004, 0.004)]:  # the boat nudged a few mm, no ball: wall strips only
        assert not _verify(z, _maps(boat_shift=s)[0])[0], s


def test_ball_beside_the_boat_fails():
    z, xy, inner, band = _maps()
    # on the bench just outside a wall, and on the bench under the cord band outside the boat (the band has no
    # collider: the ball rests on the bench, top 25 mm above the boat floor = in the ball-top band)
    for c in [(BOAT_C[0] - 0.068, BOAT_C[1] + 0.045), (BOAT_C[0] + 0.066, BOAT_C[1] - 0.060), (BOAT_C[0] + 0.010, BOAT_C[1] - 0.068)]:
        cz = FLOOR - 0.003 + R
        i, j = np.round((np.array(c) - ORIGIN) / RES).astype(int)
        assert not inner[i, j]
        ok, _ = _verify(z, _with_ball(z, xy, (*c, cz)))
        assert not ok, c
    ib = np.argwhere(band & ~inner & (np.abs(xy[0] - BOAT_C[0]) > 0.066))
    i, j = ib[len(ib) // 2]
    c = (xy[0][i, j], xy[1][i, j], FLOOR - 0.003 + R)
    assert not _verify(z, _with_ball(z, xy, c))[0]
