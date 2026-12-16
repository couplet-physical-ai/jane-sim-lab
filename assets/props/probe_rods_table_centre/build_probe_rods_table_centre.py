#!/usr/bin/env python3
"""Three thin green/grey rods (thermocouple probes / filler rods) lying N-S on the centre table between the bags."""
import importlib.util
from pathlib import Path

_s = importlib.util.spec_from_file_location("ck", Path(__file__).resolve().parents[1] / "blue_bag_on_table/clutterkit.py")
ck = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ck)
from propkit import Prop, combine, tube_path  # noqa: E402

p = Prop("probe_rods_table_centre")
P = p.item["pose"]
rods = []
for (x0, y0, x1, y1, r) in [(0.168, 1.81, 0.178, 1.95, 0.0035), (0.19, 1.808, 0.203, 1.952, 0.0035),
                            (0.212, 1.812, 0.228, 1.948, 0.004)]:
    q = ck.lab_xy_to_item([(x0, y0), (x1, y1)], P)
    rods.append(tube_path([(q[0][0], q[0][1], r), (q[1][0], q[1][1], r)], r, sections=10))
p.add("rods", combine(*rods), "steel_painted", bake=True)
p.collide_hull()
p.write(source="parametric", px_per_m=900, region_margin=0.008, notes="thin rods; colours baked from the scan")
