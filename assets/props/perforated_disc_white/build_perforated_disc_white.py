#!/usr/bin/env python3
"""Perforated refractory disc leaning on the south wall (~0.82 m cast face, 0.95 m back flange, 8.9 deg lean).

The scan shows a cast (castable/insulating-refractory) plug: a flat grey front face with 8 large and 16 small blind
holes, a conical side band faced with small white bricks, a steel band with lugs around the back, leaning back
against the south wall (front-face plane fit: normal (0.087, 0.984, 0.154)). Geometry is authored in the LAB frame
(it leans on the wall) and moved into the item frame with the inventory pose (patched in
docs/equipment/clutter/centre_south.json); `--pose` prints the pose/size that envelope implies.
"""
import math
import sys
from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import Point

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import propkit  # noqa: E402
from propkit import Prop, box, combine, extrude, lathe, move, rotate, tube_path  # noqa: E402

propkit.PLACED = Path("/nonexistent")       # patched pose: use the inventory pose, not a stale placed pose

TILT, YAW_N = 8.9, 85.0                    # lean back from vertical; horizontal azimuth of the face normal
RF, RB, T, SLAB = 0.372, 0.425, 0.110, 0.050   # front radius, back radius, thickness, holed front slab depth
F = np.array([0.384, -0.740, 0.0])         # front-face centre (x, y); z set so the lowest rim touches the floor


def local_parts():
    """Disc in its own frame: axis +Z = front normal, back face at z = 0, front face at z = T."""
    cone = lathe([(0.0, 0.0), (RB, 0.0), (RF + 0.004, T - SLAB), (0.0, T - SLAB)], sections=96)
    face = Point(0, 0).buffer(RF, quad_segs=24)
    holes = []
    for k in range(8):                     # measured: 8 big holes on r = 0.232 (r 0.040, top one 0.045)
        a = math.radians(45 * k)
        holes.append(Point(0.232 * math.cos(a), 0.232 * math.sin(a)).buffer(0.045 if k == 2 else 0.040, quad_segs=8))
    for k in range(16):                    # 16 small holes on r = 0.318 (r 0.019), one outside each big hole too
        a = math.radians(22.5 * k)
        holes.append(Point(0.318 * math.cos(a), 0.318 * math.sin(a)).buffer(0.019, quad_segs=6))
    for h in holes:
        face = face.difference(h)
    slab = extrude(face, SLAB - 0.001, z0=T - SLAB + 0.001)
    band = lathe([(RB - 0.006, -0.001), (RB + 0.008, -0.001), (RB + 0.008, 0.032), (RB - 0.006, 0.032)],
                 sections=96)
    lugs = []
    for k in range(6):                     # lifting lugs / band tabs
        a = math.radians(30 + 60 * k)
        lug = box((0.035, 0.012, 0.03), centre=(RB + 0.022, 0, 0.016))
        lugs.append(rotate(lug, math.degrees(a)))
    return cone, slab, band, combine(*lugs)


def frame():
    t, yn = math.radians(TILT), math.radians(YAW_N)
    n = np.array([math.cos(yn) * math.cos(t), math.sin(yn) * math.cos(t), math.sin(t)])
    ex = np.cross([0, 0, 1.0], n)
    ex /= np.linalg.norm(ex)
    ey = np.cross(n, ex)
    R = np.eye(4)
    R[:3, :3] = np.c_[ex, ey, n]
    return R, n


def lab_parts():
    R, n = frame()
    parts = []
    for m in local_parts():
        m = m.copy()
        m.apply_translation([0, 0, -T])      # front face at local z = 0
        m.apply_transform(R)
        m.apply_translation(F)
        parts.append(m)
    zmin = min(m.vertices[:, 2].min() for m in parts)
    for m in parts:
        m.apply_translation([0, 0, -zmin + 0.0005])
    return parts


def to_item(meshes, pose):
    return [rotate(move(m, -pose["x"], -pose["y"], -pose["z"]), -pose["yaw_deg"]) for m in meshes]


if __name__ == "__main__" and "--pose" in sys.argv:
    parts = lab_parts()
    yaw = 90.0
    loc = to_item(parts, {"x": 0, "y": 0, "z": 0, "yaw_deg": yaw})
    v = np.vstack([m.vertices for m in loc])
    lo, hi = v.min(0), v.max(0)
    c = (lo + hi) / 2
    w = np.array([c[0], c[1], 0, 1.0])
    Rz = trimesh.transformations.rotation_matrix(math.radians(yaw), [0, 0, 1])
    pw = (Rz @ w)[:3]
    allv = np.vstack([m.vertices for m in parts])
    print({"pose": {"x": round(pw[0], 4), "y": round(pw[1], 4), "z": 0.0, "yaw_deg": yaw},
           "size": [round(x, 3) for x in (hi - lo)], "wall_gap": round(allv[:, 1].min() + 0.928, 4)})
    sys.exit(0)

p = Prop("perforated_disc_white")
cone, slab, band, lugs = to_item(lab_parts(), p.item["pose"])
p.add("cast_face", slab, "ceramic", bake=True)
p.add("brick_band", cone, "ceramic", bake=True)
p.add("steel_band", band, "steel_painted", color="#6f7376", rough=0.5)
p.add("lugs", lugs, "steel_bare", color="#8a8d90")
p.collide_hull(["cast_face", "brick_band", "steel_band"])
p.write(source="parametric", px_per_m=400, region_margin=0.02,
        notes="cast refractory plug: holed front face, brick-faced conical band, steel band + lugs; leaning 8.9 deg "
              "on the south wall; colours baked from the scan")
