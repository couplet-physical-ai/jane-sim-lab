#!/usr/bin/env python3
"""White card / paper sheet on the north half of the centre table (a slag lump rests on it)."""
import importlib.util
from pathlib import Path

from shapely.geometry import Polygon

_s = importlib.util.spec_from_file_location("ck", Path(__file__).resolve().parents[1] / "blue_bag_on_table/clutterkit.py")
ck = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ck)
from propkit import Prop, extrude  # noqa: E402

p = Prop("paper_card_table_centre")
P = p.item["pose"]
lab = [(-0.122, 2.09), (-0.06, 2.10), (0.03, 1.962), (-0.03, 1.957), (-0.085, 1.958)]
card = extrude(Polygon(ck.lab_xy_to_item(lab, P)), 0.0025, z0=0.0015)   # clears the Denstone bag film pad
p.add("card", card, "paper", bake=True)
p.collide_hull()
p.write(source="parametric", px_per_m=800, region_margin=0.006, notes="card sheet; colours baked from the scan")
