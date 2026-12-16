#!/usr/bin/env python3
"""Orange 5 gal hardware-store bucket (open, no lid) on bench_mobile_2.

The body carries a cylindrical-UV texture: plain orange. The retailer's printed logo on the real bucket is not
reproduced (public twin: no third-party marks)."""
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
from propkit import Prop, box, combine, cylinder, item_to_lab, lathe, move, rotate, torus_arc, tube_path  # noqa

ORANGE = np.array([226, 82, 30])        # Homer orange (scan median of the unprinted body, lit side)
p = Prop("bucket_home_depot_orange")
H = 0.348
rb, rt, t = 0.128, 0.143, 0.0025
prof = [(0.0, 0.006), (rb - 0.008, 0.006), (rb - 0.002, 0.0), (rb, 0.004), (rt, H - 0.045),
        (rt + 0.004, H - 0.043), (rt + 0.004, H - 0.040), (rt + 0.006, H - 0.038), (rt + 0.006, H - 0.006),
        (rt + 0.002, H), (rt - t, H), (rt - t - 0.004, H - 0.03), (rb - t, t + 0.006), (0.0, t + 0.006)]


def lathe_uv(profile, sections=128):
    """Revolve (r, z) about Z with per-vertex UVs: u = angle / 2pi (seam duplicated), v = arc length along profile."""
    pr = np.asarray(profile, float)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))]
    vv = seg / seg[-1]
    th = np.linspace(0, 2 * np.pi, sections + 1)
    V, UV = [], []
    for k, a in enumerate(th):
        for (r, z), v in zip(pr, vv):
            V.append([r * np.cos(a), r * np.sin(a), z])
            UV.append([k / sections, v])
    n = len(pr)
    F = []
    for k in range(sections):
        for j in range(n - 1):
            a, b, c, d = k * n + j, k * n + j + 1, (k + 1) * n + j, (k + 1) * n + j + 1
            F += [[a, c, b], [b, c, d]]
    m = trimesh.Trimesh(np.array(V), np.array(F), process=False)
    m.visual = trimesh.visual.TextureVisuals(uv=np.array(UV))
    return m, pr, vv


outer_prof = prof[2:10]                     # outside wall: bottom chamfer -> top of the rim band
body, pr, vv = lathe_uv(outer_prof)
if body.volume < 0:
    body.invert()
inner = lathe([(rt + 0.002, H), (rt - t, H), (rt - t - 0.004, H - 0.03), (rb - t, t + 0.006), (0.0, t + 0.006),
               (0.0, 0.006), (rb - 0.008, 0.006), (rb - 0.002, 0.0)], sections=96)

# --- texture: plain orange with a faint moulding noise (the printed retailer logo is not reproduced)
from scipy import ndimage  # noqa: E402


TW, TH = 2048, 1024
tex = np.broadcast_to(ORANGE.astype(float), (TH, TW, 3))
rng = np.random.default_rng(3)
noise = ndimage.gaussian_filter(rng.normal(0, 1, (TH, TW)), 6) * 40
tex = np.clip(tex * (1 + noise[..., None] * 0.004), 0, 255).astype(np.uint8)
p.add("body", body, "hdpe", texture=tex, rough=0.5)
p.add("inner", inner, "hdpe", color="#b8441a", rough=0.5)

ribs = combine(*[lathe([(rt - 0.004, zz), (rt + 0.0055, zz), (rt + 0.0055, zz + 0.004), (rt - 0.004, zz + 0.004)],
                       sections=96) for zz in (H - 0.032, H - 0.018)])
gus = [rotate(box((0.012, 0.004, 0.03), (rt + 0.002, 0, 0), z0=H - 0.075), 22.5 + 45 * k, "z") for k in range(8)]
p.add("ribs", combine(ribs, *gus), "hdpe", color="#e2521e", rough=0.5)
ear_z = H - 0.025
ears = combine(*[move(rotate(cylinder(0.012, 0.012, z0=-0.006), 90, "x"), dy=s_ * (rt + 0.011), dz=ear_z)
                 for s_ in (-1, 1)])
p.add("ears", ears, "hdpe", color="#d8461e")
# bail laid down against the side. Room-cleanup review: the grip used to be a straight 22 mm tube across the bail's
# middle that ran 9.9 mm into the wall (a black oval showed inside the bucket); now the grip is a 9 mm sleeve on the
# bail arc itself (+-20 deg about its middle, like the real moulded grip) and the bail lies 105 deg over (was 115),
# which keeps the sleeve >= 3 mm off the wall
BAIL_R, BAIL_TILT = rt + 0.016, 105
bail = move(rotate(torus_arc(BAIL_R, 0.0022, 180.0, plane="yz"), BAIL_TILT, "y"), dz=ear_z)
p.add("bail", bail, "steel_bare", color="#9a9c9e")
grip = rotate(torus_arc(BAIL_R, 0.0045, 40.0, plane="yz", sections=12), 70, "x")
p.add("grip", move(rotate(grip, BAIL_TILT, "y"), dz=ear_z), "plastic_matte", color="#1c1c1c")
p.collide_mesh(lathe(prof, sections=48), approximation="convexDecomposition")
p.write(source="parametric", references=["catalogue part: 5 gal HDPE bucket, orange"],
        notes="5 gal orange bucket (open). Cylindrical-UV texture: plain orange (the retailer logo on the "
              "real bucket is not reproduced). Bail/grip fixed colours.")
