#!/usr/bin/env python3
"""White countertop electric deep fryer on worktable_east (scan: body x 1.90-2.33, y 1.69-2.09, top z 1.111; dark control
head with a blue diamond badge on the north half to z 1.133; wire basket well under a grey cloth on the south half;
black dial on the west (front) face)."""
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

p = Prop("deep_fryer_white")
CX, CY = 2.115, 1.892           # scan footprint centre (lab); yaw -180 => item (u, v) = -(lab offset)


def L(x, y):
    """lab (x, y) -> item-frame (u, v) for this prop's yaw -180 pose at (CX, CY)."""
    return (-(x - CX), -(y - CY))


H = 0.166                        # body top above the table (z 1.111)
body = rounded_box((0.425, 0.398, H - 0.008), 0.022, centre=(0, 0, 0), z0=0.008)
feet = combine(*[cylinder(0.012, 0.009, z0=0.0, centre_xy=(sx * 0.17, sy * 0.15)) for sx in (-1, 1) for sy in (-1, 1)])
# control head on the north half (lab x 2.08-2.33, y 1.90-2.08), its west face sloped, badge on it
hx0, hx1, hy0, hy1 = 2.075, 2.322, 1.905, 2.083
u0, v0 = L(hx1, hy1)
u1, v1 = L(hx0, hy0)
from shapely.geometry import Polygon  # noqa: E402
# section in the item (u, z) plane: the item front (+u) is lab west; slope down towards the front
sec = Polygon([(u0, H - 0.01), (u1, H - 0.01), (u1, H + 0.008), (u1 - 0.035, H + 0.022), (u0 + 0.01, H + 0.022),
               (u0, H + 0.014)])
head = extrude_profile(sec, v1 - v0, axis="y", start=0.0)
head.apply_translation([0, v0, 0])
# wire basket well on the south half: a grille panel flush with the top + the basket handle folded over the front
bx0, bx1, by0, by1 = 1.945, 2.315, 1.715, 1.895
bu0, bv0 = L(bx1, by1)
bu1, bv1 = L(bx0, by0)
grille = box((bu1 - bu0, bv1 - bv0, 0.004), ((bu0 + bu1) / 2, (bv0 + bv1) / 2, 0), z0=H - 0.002)
rim = combine(*[box((bu1 - bu0 + 0.012, 0.006, 0.006), ((bu0 + bu1) / 2, v, 0), z0=H - 0.002) for v in (bv0 - 0.003, bv1 + 0.003)],
              *[box((0.006, bv1 - bv0, 0.006), (u, (bv0 + bv1) / 2, 0), z0=H - 0.002) for u in (bu0 - 0.003, bu1 + 0.003)])
hu, hv = L(1.93, 1.80)
handle = tube_path([(bu1 - 0.02, hv - 0.03, H + 0.002), (hu, hv - 0.03, H + 0.012), (hu, hv + 0.03, H + 0.012),
                    (bu1 - 0.02, hv + 0.03, H + 0.002)], 0.006)
du, dv = L(1.900, 2.010)
dial = rotate(cylinder(0.022, 0.016, z0=0.0, sections=32), 90, "y")
dial = move(dial, dx=du - 0.001, dy=dv, dz=0.118)
pointer = move(box((0.006, 0.004, 0.018)), dx=du + 0.016, dy=dv, dz=0.123)
lamp = move(rotate(cylinder(0.005, 0.004, sections=16), 90, "y"), dx=du + 0.001, dy=dv - 0.05, dz=0.123)
p.add("body", combine(body, head), "steel_painted", bake=True)
p.add("basket_grille", combine(grille, rim), "stainless", bake=True, rough=0.5, metal=0.6)
p.add("feet", feet, "rubber", color="#1b1b1b")
p.add("basket_handle", handle, "plastic", color="#18181a")
p.add("dial", dial, "plastic_glossy", color="#151517")
p.add("dial_pointer", pointer, "plastic", color="#e8e8e8")
p.add("lamp", lamp, "plastic_glossy", color="#d23b2a")
p.collide_hull(["body", "feet"])
p.write(source="parametric", px_per_m=700, notes="countertop deep fryer modelled from the scan; body/head/basket colours "
        "(white enamel, dark head, blue diamond badge, grey basket + cloth) baked from the scan")
