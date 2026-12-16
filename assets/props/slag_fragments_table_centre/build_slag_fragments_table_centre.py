#!/usr/bin/env python3
"""Grey stone/slag/refractory fragments on the north half of the centre table (one on the white card). Irregular
convex lumps (seeded noise on icospheres), colours baked from the scan. Static scatter."""
import importlib.util
from pathlib import Path

import numpy as np
import trimesh

_s = importlib.util.spec_from_file_location("ck", Path(__file__).resolve().parents[1] / "blue_bag_on_table/clutterkit.py")
ck = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ck)
from propkit import Prop  # noqa: E402

p = Prop("slag_fragments_table_centre")
P = p.item["pose"]
rng = np.random.default_rng(7)
ROCKS = [(-0.109, 1.985, 0.050, 0.072, 0.028, 0.004), (0.058, 1.960, 0.056, 0.030, 0.020, 0.0),
         (0.010, 2.012, 0.022, 0.026, 0.012, 0.0035), (0.170, 2.035, 0.040, 0.030, 0.010, 0.0)]
names = []
for i, (x, y, sx, sy, sz, z0) in enumerate(ROCKS):
    s = trimesh.creation.icosphere(subdivisions=2)
    v = s.vertices * (1 + 0.22 * rng.standard_normal((len(s.vertices), 1)))
    m = trimesh.convex.convex_hull(v)
    lo, hi = m.bounds
    m.apply_translation(-(lo + hi) / 2)
    m.apply_scale(np.array([sx, sy, sz]) / (hi - lo))
    m.apply_translation([0, 0, sz / 2])
    m = trimesh.Trimesh(m.vertices, m.faces)
    q = ck.lab_xy_to_item([(x, y)], P)[0]
    m.apply_translation([q[0], q[1], z0])
    p.add(f"rock{i}", m, "concrete", bake=True, rough=0.85)
    names.append(f"rock{i}")
for n in names:
    p.collide_hull([n], name=n)
p.write(source="parametric", px_per_m=900, region_margin=0.008, notes="slag/stone lumps; colours baked from the scan")
