#!/usr/bin/env python3
"""two overlapping Ziploc bags of tan stone/slag pieces with pink zippers on the centre table (clutter). Soft shape: the top follows the scan's height field over the bag outline
(softkit.draped, outline traced from the 1400 px/m top view); colours/labels baked from the scan."""
import importlib.util
from pathlib import Path

from shapely.geometry import Polygon

_s = importlib.util.spec_from_file_location("softkit", Path(__file__).resolve().parents[1] / "blue_bag_on_table/softkit.py")
sk = importlib.util.module_from_spec(_s)
_s.loader.exec_module(sk)
from propkit import Prop  # noqa: E402

LAB = [(-0.02, 1.562), (0.43, 1.562), (0.43, 1.7), (0.3, 1.7), (0.3, 1.8), (0.152, 1.8), (0.152, 1.718), (-0.02, 1.718)]
p = Prop("sample_bag_tan_stones_table_centre")
P = p.item["pose"]
poly = Polygon([(x - P["x"], y - P["y"]) for x, y in LAB]).buffer(-0.026).buffer(0.024)
bag = sk.draped(p.item, poly, res=0.006, h_min=0.004, h_max=0.098, taper=0.04, floor_h=0.01)
p.add("bag", bag, "plastic_glossy", bake=True, rough=0.3)
sk.cell_colliders(p, bag, poly.buffer(-0.003), cell=0.03)
p.write(source="parametric (scan-draped soft bag)", px_per_m=700, region_margin=0.01,
        notes="two overlapping Ziploc bags of tan stone/slag pieces with pink zippers; top surface from the scan height field, colours baked")
