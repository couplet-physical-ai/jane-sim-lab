#!/usr/bin/env python3
"""Ziploc sample bag with white paper labels and grey/white samples on the centre table (clutter). Soft shape: the top follows the scan's height field over the bag outline
(softkit.draped, outline traced from the 1400 px/m top view); colours/labels baked from the scan."""
import importlib.util
from pathlib import Path

from shapely.geometry import Polygon

_s = importlib.util.spec_from_file_location("softkit", Path(__file__).resolve().parents[1] / "blue_bag_on_table/softkit.py")
sk = importlib.util.module_from_spec(_s)
_s.loader.exec_module(sk)
from propkit import Prop  # noqa: E402

LAB = [(0.31, 1.712), (0.505, 1.712), (0.53, 1.79), (0.495, 1.85), (0.4, 1.912), (0.33, 1.9), (0.31, 1.81)]
p = Prop("sample_bag_labelled_table_centre")
P = p.item["pose"]
poly = Polygon([(x - P["x"], y - P["y"]) for x, y in LAB]).buffer(-0.026).buffer(0.024)
bag = sk.draped(p.item, poly, res=0.006, h_min=0.004, h_max=0.098, taper=0.04, floor_h=0.01)
p.add("bag", bag, "plastic_glossy", bake=True, rough=0.3)
sk.cell_colliders(p, bag, poly.buffer(-0.003), cell=0.03)
p.write(source="parametric (scan-draped soft bag)", px_per_m=700, region_margin=0.01,
        notes="Ziploc sample bag with white paper labels and grey/white samples; top surface from the scan height field, colours baked")
