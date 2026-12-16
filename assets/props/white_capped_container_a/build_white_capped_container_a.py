#!/usr/bin/env python3
"""White HDPE 20 L jerrycan with a black screw cap on the front shoulder and a carry handle along the top
(south wall, west of the pair). Shared by white_capped_container_b (`jerrycan(pid)`).

Scan: body ~0.27 x 0.28 x 0.37 m, top rising ~3 cm towards the back (wall), cap flush in a chamfered front-top
shoulder, handle ridge on the centreline behind the cap, printed label + barcode on the top/back."""
import math
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import propkit  # noqa: E402
from propkit import Prop, combine, cylinder, move, rotate, tube_path  # noqa: E402

propkit.PLACED = Path("/nonexistent")       # patched pose: use the inventory pose, not a stale placed pose


def body_mesh(D, W, H, r=0.03, rt=0.06):
    """Convex jerrycan body: rounded vertical corners (r), a well-rounded 'helmet' top edge (rt), flat top at H."""
    pts = []
    sph = trimesh.creation.icosphere(subdivisions=2, radius=r).vertices
    spt = trimesh.creation.icosphere(subdivisions=2, radius=rt).vertices
    for x in (-D / 2, D / 2):
        for y in (-W / 2, W / 2):
            pts.append(sph + [x - np.sign(x) * r, y - np.sign(y) * r, r])
            pts.append(spt + [x - np.sign(x) * rt, y - np.sign(y) * rt, H - rt])
    return trimesh.convex.convex_hull(np.vstack(pts))


def jerrycan(pid, notes):
    p = Prop(pid)
    D, W, H = p.size
    Hb = H - 0.018                          # body height; the handle ridge reaches H
    body = body_mesh(D, W, Hb)
    # cap: on the top near the front edge, tilted 15 deg forward, barely proud of the top (scan: flush black disc)
    cxp = D / 2 - 0.065
    neck = cylinder(0.022, 0.012, z0=-0.006, sections=32)
    cap = combine(cylinder(0.030, 0.012, z0=0.004, sections=40), cylinder(0.026, 0.003, z0=0.016, sections=40))
    for m in (neck, cap):
        m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(15), [0, 1, 0]))
        m.apply_translation([cxp, 0, Hb - 0.008])
    # carry handle: a ridge along the centreline from behind the cap towards the back
    x0, x1 = cxp - 0.05, -D / 2 + 0.045
    hp = [(x0, 0, Hb - 0.01), (x0 - 0.015, 0, Hb + 0.007)]
    hp += [(x, 0, Hb + 0.009) for x in np.linspace(x0 - 0.035, x1 + 0.025, 5)]
    hp += [(x1, 0, Hb - 0.01)]
    handle = tube_path(hp, 0.009, sections=12)
    p.add("body", body, "hdpe", bake=True)
    p.add("handle", handle, "hdpe", color="#d6d8d5")
    p.add("neck", neck, "hdpe", color="#d6d8d5")
    p.add("cap", cap, "plastic", color="#141516", rough=0.45)
    p.collide_hull(["body", "cap"], name="body")
    p.write(source="parametric", px_per_m=500, region_margin=0.015, gain=1.06, notes=notes)


if __name__ == "__main__":
    jerrycan("white_capped_container_a", "20 L class HDPE jerrycan, black cap; body/label colours baked from the scan")
