#!/usr/bin/env python3
"""Three small white weigh trays with samples (dark metal chips, orange powder, dark chips) in a row along the
south-east front edge of the centre table. Trays white (fixed), contents baked from the scan."""
import importlib.util
from pathlib import Path

from shapely.geometry import box as sbox

_s = importlib.util.spec_from_file_location("ck", Path(__file__).resolve().parents[1] / "blue_bag_on_table/clutterkit.py")
ck = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ck)
from propkit import Prop, combine, extrude  # noqa: E402

p = Prop("sample_trays_table_centre")
P = p.item["pose"]
H, T = 0.032, 0.0025
walls, fills = [], []
for i in range(3):
    x0 = 0.572 + i * 0.118
    lab = (x0, 1.546, x0 + 0.112, 1.616)
    c = ck.lab_xy_to_item([(lab[0], lab[1]), (lab[2], lab[3])], P)
    ox0, oy0 = c.min(0)
    ox1, oy1 = c.max(0)
    outer = sbox(ox0, oy0, ox1, oy1).buffer(0.004, join_style=1).buffer(-0.004)
    inner = sbox(ox0 + T, oy0 + T, ox1 - T, oy1 - T)
    walls.append(combine(extrude(outer.difference(inner), H - T, z0=T), extrude(outer, T)))
    fills.append(extrude(inner.buffer(-0.0005), 0.016, z0=T))
    p.collide_box((ox1 - ox0, oy1 - oy0, H), centre=((ox0 + ox1) / 2, (oy0 + oy1) / 2, H / 2), name=f"tray{i}")
p.add("trays", combine(*walls), "plastic", color="#ebe8e1", rough=0.45)
p.add("samples", combine(*fills), "ceramic", bake=True, rough=0.8)
p.write(source="parametric", px_per_m=900, region_margin=0.006,
        notes="PP weigh trays (fixed white) with sample contents baked from the scan")
