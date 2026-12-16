#!/usr/bin/env python3
"""Tall upright corrugated shipping carton (Amazon smile tape running down the north face) on the floor against the
east end of the centre table. Scan: x 0.988..1.318, y 1.60..1.896, top 1.035; item +X = north."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from propkit import Prop, box, carton, combine  # noqa: E402

p = Prop("cardboard_box_tall_upright")
sx, sy, sz = p.size
c = carton((sx - 0.002, sy - 0.002, sz - 0.006), flaps="closed", tape=False)
tw, H = 0.065, sz - 0.002
tape = combine(box((sx - 0.002, tw, 0.0008), (0, 0.02, 0), z0=H - 0.0008),          # across the top
               box((0.0008, tw, H), (sx / 2 - 0.0005, 0.02, 0), z0=0.0),            # full height down the +X face
               box((0.0008, tw, 0.12), (-sx / 2 + 0.0005, 0.02, 0), z0=H - 0.12))   # over the back edge
label = box((0.0008, 0.10, 0.15), (-sx / 2 + 0.0004, -0.08, 0), z0=0.42)          # white shipping label (south)
p.add("box", c["box"], "cardboard", bake=True)
p.add("flaps", c["flaps"], "cardboard", bake=True)
p.add("tape", tape, "tape", bake=True, rough=0.35)
p.add("label", label, "paper", color="#e9e9e4")
p.collide_box((sx, sy, sz))
p.write(source="parametric", px_per_m=300, region_margin=0.02,
        notes="RSC carton standing on end; Amazon tape strip and print baked from the scan (south face hidden by "
              "the rig's foil in the scan: label colour fixed)")
