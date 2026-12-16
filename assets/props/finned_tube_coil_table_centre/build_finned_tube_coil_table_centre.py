#!/usr/bin/env python3
"""Spiral-fin (helically finned) metal tube bent into a C-arc lying on the centre table, with a dark fitting and a
plain tube running east (the heater/exchanger ring sample). Lab-frame layout from the 1400 px/m top view."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import trimesh

_s = importlib.util.spec_from_file_location("ck", Path(__file__).resolve().parents[1] / "blue_bag_on_table/clutterkit.py")
ck = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ck)
from propkit import Prop, combine, cylinder, tube_path  # noqa: E402

p = Prop("finned_tube_coil_table_centre")
P = p.item["pose"]
Z0 = P["z"]
C, R, RT, RF = np.array([-0.155, 1.71]), 0.065, 0.009, 0.020
zc = RF                                              # tube centre height above the table (fins touch it)
ang = np.radians(np.linspace(60, 250, 60))
arc = np.c_[C[0] + R * np.cos(ang), C[1] + R * np.sin(ang), np.full(len(ang), zc)]
tube = tube_path(arc, RT, sections=12)
fins = []
for a in np.radians(np.arange(62, 249, 3.2)):       # helical fin approximated by thin discs normal to the path
    pt = np.array([C[0] + R * math.cos(a), C[1] + R * math.sin(a), zc])
    tang = np.array([-math.sin(a), math.cos(a), 0.0])
    f = trimesh.creation.cylinder(radius=RF, height=0.0012, sections=20)
    f.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], tang))
    f.apply_translation(pt)
    fins.append(f)
end = arc[-1]
fit = cylinder(0.014, 0.045, sections=24)
fit.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]))
fit.apply_translation([end[0] - 0.01, end[1], 0.014])
pipe = tube_path([(end[0] + 0.012, end[1], 0.009), (end[0] + 0.06, end[1] - 0.002, 0.009), (-0.035, 1.648, 0.009)],
                 0.008)
stub = tube_path([(end[0] - 0.032, end[1], 0.012), (-0.27, 1.648, 0.010)], 0.009)
# Flat scan-sampled colours, not a bake: the scan's coil is a flattened smear, so the thin fins (normals along the
# tube) found no agreeing scan face and the bake filled them with table-tan / black patches (review A016). Scan: light
# galvanised-grey fins, a darker core tube.
p.add("finned_tube", ck.to_item(combine(*fins), P, 0), "steel_bare", color="#8e9295", rough=0.45, metal=0.6)
p.add("core_tube", ck.to_item(tube, P, 0), "steel_bare", color="#55595c", rough=0.5, metal=0.5)
p.add("fitting", ck.to_item(combine(fit, stub), P, 0), "rubber", color="#2f3a36")
p.add("pipe", ck.to_item(pipe, P, 0), "steel_painted", color="#30353a")
item_arc = np.c_[ck.lab_xy_to_item(arc[:, :2], P), arc[:, 2]]
ck.path_hulls(p, item_arc, RF - 0.009, n_per=3, name="coil")
lin = np.c_[ck.lab_xy_to_item([(-0.27, 1.648), (end[0], end[1]), (-0.035, 1.648)], P), [0.012, 0.012, 0.009]]
ck.path_hulls(p, lin, 0.011, n_per=1, name="pipe")
p.write(source="parametric",
        notes="helically finned tube arc (fins as discs), fitting and plain tube; flat colours sampled from the scan")
