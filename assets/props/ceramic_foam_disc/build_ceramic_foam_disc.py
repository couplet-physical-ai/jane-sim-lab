#!/usr/bin/env python3
"""Grey reticulated ceramic-foam disc lying flat on the centre table (west end), ~0.17 x 0.21 m, ~2.5 cm thick.
Top follows the scan height field (softkit.draped); the reticulated texture is baked from the scan."""
import importlib.util
import sys
from pathlib import Path

from shapely.geometry import Point

R = Path(__file__).resolve().parents[1]
_s = importlib.util.spec_from_file_location("softkit", R / "blue_bag_on_table/softkit.py")
sk = importlib.util.module_from_spec(_s)
_s.loader.exec_module(sk)
from propkit import Prop, inventory  # noqa: E402

p = Prop("ceramic_foam_disc")
P = p.item["pose"]
poly = sk.ellipse(-0.372 - P["x"], 1.700 - P["y"], 0.082, 0.104, rot_deg=-8)
inv = inventory()
for k, it in inv.items():                     # keep clear of lab-equip's loose Denstone balls
    if k.startswith("densetone_0"):
        q = it["pose"]
        poly = poly.difference(Point(q["x"] - P["x"], q["y"] - P["y"]).buffer(0.017))
if poly.geom_type != "Polygon":
    poly = max(poly.geoms, key=lambda g: g.area)
disc = sk.draped(p.item, poly, res=0.005, h_min=0.012, h_max=0.03, taper=0.012, floor_h=0.018, smooth=2)
p.add("foam", disc, "ceramic", bake=True, rough=0.9)
sk.cell_colliders(p, disc, poly.buffer(-0.003), cell=0.025)
p.write(source="parametric (scan-draped)", px_per_m=900, region_margin=0.008,
        notes="reticulated ceramic foam filter disc; cellular texture baked from the scan")
