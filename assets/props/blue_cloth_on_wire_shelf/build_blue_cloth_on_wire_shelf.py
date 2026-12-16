#!/usr/bin/env python3
"""Blue cloth hanging below the lab coat at the north end of the wire shelf (split out of fid-east's
lab_coat_on_wire_shelf when lab-equip's functional lab_coat asset replaced the coat): lofted drapery,
colour sampled from the scan. Static, visual only (soft cloth against the shelf post).

Review A002/A013/A015 (cleanup east): the cloth is a real, separate blue garment (the scan shows it below the
white coat's hem, z 0.65-1.15, and as a blue edge behind the coat), so it stays; but the old loft ran up to z 1.31
THROUGH the lab_coat shell (82 mm, poking out of the coat front as a blue blade), down to z 0.41 (the scan's blue
ends at ~0.65) and back into the s1 deck's front truss (x 2.551, z 0.70). Reshaped to the part that is really
visible: from just under the coat's hem (lab z 1.028; top ring 3 mm below it and inside the coat's footprint,
so the cloth reads as continuing up behind the coat) down to the scan's hem at ~0.66, kept in front of the shelf
front plane (x <= 2.543, truss at 2.551). Scan blue (face colours): x 2.43-2.67, y 1.35-1.61 per 5 cm slice."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from propkit import *  # noqa: E402,F401,F403


def loft(rings, n=48, cap=True):
    """Loft closed rings: each ring = (z, cx, cy, a, b, yaw_deg, folds) with semi-axes a (along the ring's local x) and b,
    folds = list of (amplitude_m, count, phase_rad) radial ripples (drapery). Returns a watertight trimesh."""
    import numpy as _np
    import trimesh as _tm
    t = _np.linspace(0, 2 * _np.pi, n, endpoint=False)
    V = []
    for z, cx, cy, a, b, yaw, folds in rings:
        r = _np.ones_like(t)
        x, y = a * _np.cos(t), b * _np.sin(t)
        rad = _np.hypot(x, y)
        for amp, cnt, ph in folds:
            rad = rad + amp * _np.sin(cnt * t + ph)
        ang = _np.arctan2(y, x)
        x, y = rad * _np.cos(ang), rad * _np.sin(ang)
        c, s = _np.cos(_np.radians(yaw)), _np.sin(_np.radians(yaw))
        V.append(_np.c_[cx + c * x - s * y, cy + s * x + c * y, _np.full(n, z)])
    V = _np.vstack(V)
    F = []
    for i in range(len(rings) - 1):
        for j in range(n):
            a0, a1 = i * n + j, i * n + (j + 1) % n
            b0, b1 = a0 + n, a1 + n
            F += [[a0, a1, b1], [a0, b1, b0]]
    if cap:
        V = _np.vstack([V, V[:n].mean(0), V[-n:].mean(0)])
        c0, c1 = len(V) - 2, len(V) - 1
        k = (len(rings) - 1) * n
        for j in range(n):
            F.append([c0, (j + 1) % n, j])
            F.append([c1, k + j, k + (j + 1) % n])
    m = _tm.Trimesh(V, _np.asarray(F), process=True)
    m.fix_normals()
    return m

p = Prop("blue_cloth_on_wire_shelf")
PX, PY, PZ = 2.47, 1.435, 0.41


def lab(x, y, z):
    return (x - PX, y - PY, z - PZ)


def ring(z, cx, cy, a, b, yaw, folds=()):
    lx, ly, lz = lab(cx, cy, z)
    return (lz, lx, ly, a, b, yaw, list(folds))


F = lambda amp, n, ph=0.0: (amp, n, ph)  # noqa: E731
COAT_HEM_Z = 1.028          # lab_coat shell bottom (lab_coat/README: shell z 1.028-2.09, x 2.381-2.551, y 1.245-1.635)
SHELF_FRONT_X = 2.543       # keep the cloth (incl. folds) in front of the wire_shelf front truss wires (x 2.551)
# y 1.352-1.532: inside the inventory envelope and south of worktable_east's top (y >= 1.540, z 0.90-0.94; the
# scan's blue reaches 1.61 there, the table's placement and the scan disagree by ~2 cm)
blue = loft([
    ring(COAT_HEM_Z - 0.003, 2.486, 1.442, 0.083, 0.042, 90, [F(0.005, 5, 0.0), F(0.002, 9, 1.0)]),
    ring(0.990, 2.486, 1.442, 0.083, 0.043, 90, [F(0.006, 5, 0.3), F(0.002, 9, 1.0)]),
    ring(0.900, 2.486, 1.440, 0.082, 0.043, 88, [F(0.007, 4, 0.7)]),
    ring(0.800, 2.486, 1.440, 0.082, 0.044, 86, [F(0.007, 4, 1.1)]),
    ring(0.720, 2.486, 1.442, 0.083, 0.044, 84, [F(0.006, 5, 1.4), F(0.002, 11, 0.2)]),
    ring(0.675, 2.486, 1.442, 0.084, 0.042, 84, [F(0.005, 5, 1.6), F(0.002, 11, 0.4)]),
    ring(0.660, 2.485, 1.442, 0.076, 0.030, 84, [F(0.004, 5, 1.6)]),
], n=48)
TABLE_Y0 = 1.540
assert blue.vertices[:, 1].max() + PY <= TABLE_Y0 - 0.005, "cloth into worktable_east's top"
_xmax = blue.vertices[:, 0].max() + PX
assert _xmax <= SHELF_FRONT_X + 1e-4, f"cloth back x {_xmax:.4f} into the shelf truss"
assert blue.vertices[:, 2].max() + PZ <= COAT_HEM_Z - 0.002, "cloth top into the lab coat"
p.add("blue_cloth", blue, "fabric", color="#3a46b4")
p.write(source="parametric", px_per_m=400, collide=False,
        notes="hung cloth below the lab coat: lofted drapery, colour sampled from the scan; static, visual only")
