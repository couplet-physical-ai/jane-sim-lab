#!/usr/bin/env python3
"""Pale soft object slumped against the south wall east of white container B (the survey's 'yellow object'; the
scan shows a white/pale blob x 1.475..1.62, y -0.925..-0.71, up to z 0.46: a bag/sack or folded sheet).
Modelled as a soft bevelled bag leaning back on the wall (convex hull of a tapered, rounded profile); flat colour."""
import math
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from propkit import Prop  # noqa: E402

p = Prop("yellow_object_behind_containers")
sx, sy, sz = p.size                      # item +X = north (away from the wall): depth sx, width sy (along x lab)
pts = []
sph = trimesh.creation.icosphere(subdivisions=2, radius=0.03).vertices
for z, d, w in [(0.03, sx - 0.06, sy - 0.06), (sz * 0.45, sx * 0.62, sy - 0.07), (sz - 0.035, sx * 0.30, sy - 0.10)]:
    x_back = -sx / 2 + 0.03
    for xx in (x_back, x_back + d):
        for yy in (-w / 2, w / 2):
            pts.append(sph + [xx, yy, z])
bag = trimesh.convex.convex_hull(np.vstack(pts))
lo, hi = bag.bounds
bag.apply_translation([0, 0, -lo[2]])
# flat colour = the median of its former scan bake: the scan has no surface of its own here (it sits in the shadowed
# gap behind container B against the pillar/wall), so the bake was 97 % fill from > 6 cm away (review A014)
p.add("bag", bag, "fabric", color="#bebfb7")
p.collide_hull()
p.write(source="parametric",
        notes="unidentified pale soft bag/sheet slumped on the wall; flat pale colour (scan-sampled)")
