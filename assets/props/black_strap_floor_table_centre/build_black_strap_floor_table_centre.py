#!/usr/bin/env python3
"""Black L-shaped strap / flat bar lying on the floor under the east end of the centre table (static)."""
import importlib.util
from pathlib import Path

_s = importlib.util.spec_from_file_location("ck", Path(__file__).resolve().parents[1] / "blue_bag_on_table/clutterkit.py")
ck = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ck)
from propkit import Prop, combine, extrude  # noqa: E402
from shapely.geometry import LineString  # noqa: E402

p = Prop("black_strap_floor_table_centre")
P = p.item["pose"]
segs = [[(0.51, 1.985), (0.805, 2.075)], [(0.805, 2.075), (0.795, 1.60)]]
parts = []
for i, s in enumerate(segs):
    poly = LineString(ck.lab_xy_to_item(s, P)).buffer(0.014, cap_style=2, join_style=2)
    m = extrude(poly, 0.006)
    parts.append(m)
    p.add(f"strap{i}", m, "rubber", color="#1e1f21", rough=0.6)
    p.collide_hull([f"strap{i}"], name=f"strap{i}")
p.write(source="parametric", notes="flat black strap on the floor, fixed colour (scan: near-black)")
