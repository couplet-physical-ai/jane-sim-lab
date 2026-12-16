#!/usr/bin/env python3
"""Big brown RSC carton on the lower stack (scan body x 1.85-2.40, y 2.86-3.29, top z 0.94): top flaps folded over
loosely, the east major flap draped over the stack_east top, a clear plastic disc and blue tape on the lid."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import propkit  # noqa: E402
from propkit import *  # noqa: E402,F401,F403

# east-zone clutter/patch records (scan clutter list) are visible to Prop()/preview before they are merged into
# the scan inventory (propkit.inventory() only reads the merged inventory)
_inv0, _pp0 = propkit.inventory, propkit.placed_pose
_CL = propkit.REPO / "docs/equipment/clutter/east.json"


def _inv():
    d = _inv0()
    cl = json.loads(_CL.read_text()) if _CL.exists() else {}
    for r in cl.get("items", []):
        d[r["id"]] = {**d.get(r["id"], {}), **r}
    for k, pt in (cl.get("patch") or {}).items():
        if k in d:
            d[k] = dict(d[k])
            for a, b in pt.items():
                d[k][a] = {**(d[k].get(a) or {}), **b} if isinstance(b, dict) else b
    return d


def _pp(item):
    p = dict(_pp0(item))
    cl = json.loads(_CL.read_text()) if _CL.exists() else {}
    pt = (cl.get("patch") or {}).get(item["id"], {}).get("pose")
    if pt:
        p.update({k: v for k, v in pt.items() if k != "z"})
    return p


propkit.inventory, propkit.placed_pose = _inv, _pp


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
import math  # noqa: E402

# Review (cleanup east, A021): lab-world moved the box stack +25 mm north (to clear worktable_east's top) after the
# scan, so the bake sampled the scan 25 mm off (floor/table smears on the south face). The bake (and the preview)
# sample the scan where the box really stands; the item pose is unchanged.
SCAN_SHIFT = (0.0, -0.025, 0.0)          # lab-frame offset from the placed pose back to the scanned box
_item_to_lab0 = propkit.item_to_lab


def _item_to_lab_scan(item):
    T = _item_to_lab0(item).copy()
    if item.get("id") == "cardboard_box_upper":
        T[:3, 3] += SCAN_SHIFT
    return T


propkit.item_to_lab = _item_to_lab_scan

p = Prop("cardboard_box_upper")
sx, sy, sz = p.size
BX = 0.55                                   # body depth (x); the extra x of the envelope is the draped east flap
bx0 = -sx / 2                                # body from item x -0.325 .. +0.225
H = 0.462
c = carton((BX, sy, H), flaps="closed", tape=False)
body = move(c["box"], dx=bx0 + BX / 2)
lid = move(c["flaps"], dx=bx0 + BX / 2)
# east (+x) flap: hinged on the top east edge, folded out and resting on the stack_east top (z 0.76 lab => 0.288 local)
t = 0.004
fl = box((0.10, sy - 0.01, t), (0.05, 0, 0), z0=-t / 2)
fl.apply_transform(trimesh.transformations.rotation_matrix(math.radians(12), [0, 1, 0]))
fl = move(fl, dx=bx0 + BX, dz=H + t)
# Review (cleanup east, A021): the clear plastic disc and the blue tape were modelled at made-up spots (disc
# centre lab (2.095, 3.12), tape (1.92, 2.955)) while the bake also carries both from the scan at their real
# spots (disc centre (2.16, 3.01), r ~0.15; tape (2.20, 3.19) at the north edge: tools/scanview.py top ortho):
# a second, ghost disc 0.13 m away, and the modelled disc rendered as an opaque grey plate (OmniPBR cutout
# opacity is binary in RTX real-time). The 3 mm clear disc is now carried by the bake alone (it reads as the
# scan does: cardboard seen through clear plastic with its printed outline); the tape sits on its scan spot.
PX_LAB, PY_LAB = 2.175, 3.1
blue = box((0.04, 0.03, 0.001), (2.200 - PX_LAB, 3.190 - SCAN_SHIFT[1] - PY_LAB, 0), z0=H + t)  # scan spot, box-relative   # on the closed flaps (top H + t)
p.add("box", body, "cardboard", bake=True)
p.add("flaps", combine(lid, fl), "cardboard", bake=True)
p.add("blue_tape", blue, "tape", color="#2c63d6")
p.collide_box((BX, sy, H + 2 * t), centre=(bx0 + BX / 2, 0, None))
p.write(source="parametric", px_per_m=400, notes="RSC carton with loose top flaps, one draped east; colours baked from the scan")
