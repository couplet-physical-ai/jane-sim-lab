#!/usr/bin/env python3
"""Type-K thermocouple leads (brown/orange insulated pairs) ending in a cluster of yellow miniature connectors at the
front edge of bench_mobile_3, a few hanging just over the edge (scan: plug cluster x -2.28..-2.18, y 0.02..0.16 on
the bench top; leads run west towards the black power unit). Static (thin, flexible)."""
import json
import math
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
import propkit  # noqa: E402
from propkit import (Prop, box, combine, cylinder, extrude, lathe, move, rotate, rounded_box,  # noqa: E402,F401
                     torus_arc, tube_path)

# west clutter file: new clutter records + envelope patches (used until lab-world merges them into the inventory)
_CL = json.loads((REPO / "docs/equipment/clutter/west.json").read_text())
_inv0 = propkit.inventory


def _inv():
    d = _inv0()
    for r in _CL.get("items", []):
        d[r["id"]] = {**d.get(r["id"], {}), **r}
    for k, pt in (_CL.get("patch") or {}).items():
        if k in d:
            d[k] = {**d[k], **{f: v for f, v in pt.items() if f != "notes"}}
    return d


propkit.inventory = _inv
_placed0 = propkit.placed_pose
_MINE = {r["id"] for r in _CL.get("items", [])} | set(_CL.get("patch") or {})


def _placed(item):
    """my clutter/patched items: the clutter-file pose (build_lab re-snaps z later; snapping only moves z)"""
    if item["id"] in _MINE:
        pp = _placed0(item)
        out = dict(item["pose"])
        if abs(pp.get("x", 1e9) - out["x"]) < 1e-4 and abs(pp.get("y", 1e9) - out["y"]) < 1e-4:
            out["z"] = pp["z"]
        return out
    return _placed0(item)


propkit.placed_pose = _placed

p = Prop("thermocouple_bundle_on_bench_mobile_3")
c = p.item["pose"]
ZB = 0.866 - c["z"]          # bench top in the item frame
XF = -2.172 - c["x"]         # bench front edge (lab x)
rng = np.random.default_rng(7)
wires, plugs = [], []
for k in range(10):
    yl = 0.03 + 0.012 * k + rng.normal(0, 0.003)          # lab y where the lead reaches its plug
    xp = -2.25 + 0.006 * (k % 4) + rng.normal(0, 0.006)    # lab x of the plug
    hang = k in (2, 5, 8)
    lab = [(-2.42, 0.035 + 0.002 * k), (-2.36, 0.04 + 0.004 * k), (-2.30, yl - 0.01), (xp - 0.012, yl)]
    pts = [(x - c["x"], y - c["y"], ZB + 0.0018) for x, y in lab]
    if hang:     # over the front edge, a short drop with the plug hanging
        pts += [(XF - c["x"] * 0 - 0.002, yl - c["y"], ZB + 0.003), (XF + 0.008, yl - c["y"], ZB - 0.02),
                (XF + 0.009, yl - c["y"], ZB - 0.05)]
        e = pts[-1]
        plugs.append(rounded_box((0.010, 0.016, 0.026), 0.002, centre=(e[0], e[1], 0), z0=e[2] - 0.026))
    else:
        e = pts[-1]
        ang = rng.normal(0, 20)
        pl = rounded_box((0.026, 0.016, 0.010), 0.002, centre=(0.013, 0, 0), z0=0.0)
        pl = move(rotate(pl, ang), e[0], e[1], ZB + 0.0005)
        plugs.append(pl)
    wires.append(tube_path(pts, 0.0015, sections=6))
p.add("wires", combine(*wires), "plastic_matte", color="#8a4a23", rough=0.6)
p.add("plugs", combine(*plugs), "plastic", color="#e2bb18", rough=0.45)
p.collide_box((0.09, 0.14, 0.010), centre=(-2.225 - c["x"], 0.09 - c["y"], ZB + 0.0055))
p.write(notes="parametric TC lead bundle with yellow K-type mini plugs; fixed colours (thin parts); static")
