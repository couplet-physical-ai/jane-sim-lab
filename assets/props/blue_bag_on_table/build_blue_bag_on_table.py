#!/usr/bin/env python3
"""Blue plastic bag lying diagonally on the NE part of the centre table, thermocouple leads spilling out of it.
Soft shape: the top follows the scan's height field over the bag's outline (softkit.draped); colour baked."""
import importlib.util
import sys
from pathlib import Path

from shapely.geometry import Polygon

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("softkit", HERE / "softkit.py")
sk = importlib.util.module_from_spec(_s)
_s.loader.exec_module(sk)
from propkit import Prop  # noqa: E402

p = Prop("blue_bag_on_table")
P = p.item["pose"]
lab = [(0.300, 2.098), (0.360, 2.128), (0.470, 2.068), (0.582, 1.955), (0.582, 1.845), (0.505, 1.858), (0.405, 1.925),
       (0.322, 1.995)]
poly = Polygon([(x - P["x"], y - P["y"]) for x, y in lab])
bag = sk.draped(p.item, poly, res=0.007, h_min=0.012, h_max=0.128, taper=0.025)
p.add("bag", bag, "plastic", bake=True, rough=0.35)
sk.cell_colliders(p, bag, poly.buffer(-0.002))
p.write(source="parametric (scan-draped soft bag)", px_per_m=500, region_margin=0.01,
        notes="blue PE bag/soft case; top surface follows the scan height field, colour baked from the scan")
