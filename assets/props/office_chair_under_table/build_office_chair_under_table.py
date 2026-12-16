#!/usr/bin/env python3
"""Black task chair tucked under worktable_east: 5-star nylon base on twin-wheel casters, gas lift, upholstered seat,
low upholstered back on a steel spine (scan shows only the base legs; dims of a generic 24 in-base task chair)."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import propkit  # noqa: E402
from propkit import *  # noqa: E402,F401,F403

# east-zone clutter/patch records (scan clutter list) are visible to Prop()/preview before they are merged into
# the scan inventory (propkit.inventory() only reads the merged inventory)
_inv0, _pp0 = propkit.inventory, propkit.placed_pose
_CL = propkit.REPO / "docs/equipment/clutter/east.json"


def _inv():
    d = _inv0()
    cl = json.loads(_CL.read_text()) if _CL.exists() else {}
    for r in cl.get("items", []):
        d[r["id"]] = {**d.get(r["id"], {}), **r}
    for k, pt in (cl.get("patch") or {}).items():
        if k in d:
            d[k] = dict(d[k])
            for a, b in pt.items():
                d[k][a] = {**(d[k].get(a) or {}), **b} if isinstance(b, dict) else b
    return d


def _pp(item):
    p = dict(_pp0(item))
    cl = json.loads(_CL.read_text()) if _CL.exists() else {}
    pt = (cl.get("patch") or {}).get(item["id"], {}).get("pose")
    if pt:
        p.update({k: v for k, v in pt.items() if k != "z"})
    return p


propkit.inventory, propkit.placed_pose = _inv, _pp
import math  # noqa: E402

import numpy as np  # noqa: E402

p = Prop("office_chair_under_table")
R_LEG, Z_HUB = 0.245, 0.075
legs, casters, forks = [], [], []
for k in range(5):
    a = math.radians(18 + 72 * k)
    ca, sa = math.cos(a), math.sin(a)
    # tapered leg: hub (r 0.03) -> tip (r R_LEG), sloping down slightly, rounded top
    sec = [(0.0, -0.024), (0.0, 0.024), (R_LEG - 0.03, 0.016), (R_LEG, 0.014), (R_LEG, -0.014), (R_LEG - 0.03, -0.016)]
    from shapely.geometry import Polygon
    leg = extrude(Polygon(sec), 0.032, z0=0.0)
    # tilt: the leg drops 15 mm towards the tip
    v = leg.vertices
    v[:, 2] += Z_HUB - 0.016 - 0.015 * (v[:, 0] / R_LEG)
    leg.vertices = v
    legs.append(rotate(leg, math.degrees(a)))
    # caster at the tip: twin wheels + hood + swivel stem
    tip = np.array([R_LEG * ca, R_LEG * sa])
    wheel_dir = -45 + math.degrees(a)  # wheels trailing at an angle
    for side in (-1, 1):
        w = cylinder(0.024, 0.016, z0=-0.008, sections=24)
        w = rotate(w, 90, "x")
        w = move(w, dy=side * 0.012, dz=0.025)
        w = rotate(move(w, dx=-0.018), wheel_dir)
        casters.append(move(w, tip[0], tip[1]))
    hood = rotate(move(rounded_box((0.05, 0.03, 0.03), 0.008, z0=0.032), dx=-0.012), wheel_dir)
    forks.append(move(hood, tip[0], tip[1]))
    forks.append(cylinder(0.006, 0.02, z0=0.058, centre_xy=tip, sections=12))
hub = lathe([(0.0, Z_HUB - 0.03), (0.038, Z_HUB - 0.03), (0.042, Z_HUB + 0.01), (0.03, Z_HUB + 0.03), (0.0, Z_HUB + 0.03)])
sleeve = lathe([(0.0, Z_HUB + 0.02), (0.03, Z_HUB + 0.02), (0.028, 0.29), (0.0, 0.29)], sections=40)
piston = cylinder(0.014, 0.10, z0=0.28, sections=24)
mech = rounded_box((0.24, 0.20, 0.045), 0.01, centre=(0.01, 0, 0), z0=0.37)
lever = tube_path([(0.0, -0.09, 0.39), (0.03, -0.17, 0.385), (0.06, -0.19, 0.385)], 0.005)
# seat: upholstered cushion over a shell, waterfall front
seat_shell = rounded_box((0.44, 0.46, 0.025), 0.01, centre=(0.0, 0, 0), z0=0.412)
seat = rounded_box((0.46, 0.48, 0.065), 0.03, centre=(0.0, 0, 0), z0=0.43)
# back: steel spine from the mechanism rear, upholstered back pad
spine = combine(tube_path([(-0.08, 0.0, 0.40), (-0.22, 0.0, 0.405), (-0.255, 0.0, 0.44), (-0.265, 0.0, 0.56)], 0.012),
                box((0.012, 0.06, 0.10), (-0.265, 0, 0), z0=0.52))
back = rounded_box((0.055, 0.42, 0.25), 0.025, centre=(-0.245, 0, 0), z0=0.535)
back = rotate(back, -8, "y", about=(-0.245, 0, 0.535))
p.add("base", combine(hub, *legs), "plastic_matte", color="#1c1c1e")
p.add("casters", combine(*casters), "plastic", color="#141416", rough=0.4)
p.add("caster_hoods", combine(*forks), "plastic_matte", color="#1f1f21")
p.add("gas_lift_sleeve", sleeve, "plastic_glossy", color="#222224")
p.add("gas_lift_piston", piston, "chrome", color="#b9bcc0")
p.add("mechanism", combine(mech, lever), "steel_painted", color="#262628")
p.add("seat_shell", seat_shell, "plastic_matte", color="#1a1a1b")
p.add("seat", seat, "fabric", color="#2a2a2d")
p.add("spine", spine, "steel_painted", color="#232325")
p.add("back", back, "fabric", color="#2a2a2d")
p.collide_hull(["base", "casters", "caster_hoods"], name="base")
p.collide_cylinder(0.03, 0.30, z0=0.08, name="column")
p.collide_hull(["mechanism", "seat_shell", "seat"], name="seat")
p.collide_hull(["spine", "back"], name="back")
p.write(source="parametric", notes="generic black task chair (24 in 5-star base, twin-wheel casters, gas lift, low back) "
        "sized to fit under the worktable frame band; colours fixed (the scan shows only black base legs under the table)")
