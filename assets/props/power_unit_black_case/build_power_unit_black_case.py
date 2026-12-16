#!/usr/bin/env python3
"""Black soft-cased portable power/instrument unit on bench_mobile_3 (scan: ~0.25 x 0.33 x 0.18 m, front = display +
keypad facing south). Envelope patched in docs/equipment/clutter/west.json to clear lab-equip's furnace_tray/sample_dish."""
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

p = Prop("power_unit_black_case")
sx, sy, sz = p.size
body = rounded_box((sx - 0.012, sy, sz - 0.01), 0.035, z0=0.01, segments=3)
base = rounded_box((sx - 0.02, sy - 0.01, 0.014), 0.006, z0=0.0)
bezel = rounded_box((0.012, sy - 0.03, 0.10), 0.005, centre=(sx / 2 - 0.009, 0, 0.0), z0=0.065)
rear = rounded_box((0.010, sy - 0.04, 0.09), 0.004, centre=(-sx / 2 + 0.006, 0, 0), z0=0.04)
strap = tube_path([(-0.10, -sy / 2 + 0.03, sz - 0.004), (-0.04, -sy / 2 + 0.03, sz + 0.0),
                   (0.04, -sy / 2 + 0.03, sz + 0.0), (0.10, -sy / 2 + 0.03, sz - 0.004)], 0.004)
# cleanup 2026-11-12 (review A036 + west review): the scan around this case is a tangle of the white braided cable,
# TC leads and the dish, so the bake painted a white cable swirl, smeared labels and grey streaks over a black case
# (re-baking with tighter region/min_dot gives the same mush: the scan surface itself carries the draped cable).
# Fixed colour = the scan's clean case faces (black ballistic-nylon soft case, matte) + the two labels redrawn.
p.add("case", combine(body, bezel, rear), "plastic_matte", color="#1d1e21", rough=0.8)


def label_quad(w, h, centre, axis_n, axis_u):
    """Flat label (w along axis_u, h along axis_n x axis_u) facing axis_n, with UVs (0..1)."""
    n, u = np.asarray(axis_n, float), np.asarray(axis_u, float)
    v = np.cross(n, u)
    c = np.asarray(centre, float)
    V = [c - u * w / 2 - v * h / 2, c + u * w / 2 - v * h / 2, c + u * w / 2 + v * h / 2, c - u * w / 2 + v * h / 2]
    m = trimesh.Trimesh(np.array(V), np.array([[0, 1, 2], [0, 2, 3]]), process=False)
    m.visual = trimesh.visual.TextureVisuals(uv=np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float))
    return m


def label_img(W, H, rows, barcode=False, seed=3):
    from PIL import Image, ImageDraw, ImageFilter
    im = Image.new("RGB", (W, H), (226, 228, 228))
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(seed)
    for k in range(rows):
        y = int(H * 0.12 + k * H * 0.76 / rows)
        d.rectangle((int(W * 0.06), y, int(W * rng.uniform(0.45, 0.62 if barcode else 0.92)), y + max(2, H // 40)),
                    fill=(40, 40, 44))
    if barcode:
        x = int(W * 0.68)
        while x < W * 0.94:
            bw = int(rng.integers(1, 4))
            d.rectangle((x, int(H * 0.2), x + bw, int(H * 0.8)), fill=(25, 25, 28))
            x += bw + int(rng.integers(1, 4))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(0.5)))


# top: white spec label on the case top (scan top view: centre, ~11 x 8 cm, text + barcode), 0.8 mm proud
p.add("label_top", label_quad(0.11, 0.08, (0.0, 0.0, sz + 0.0008), (0, 0, 1), (0, -1, 0)), "paper",
      texture=label_img(440, 320, 9, True))
def panel_img(W=760, H=360):
    """Front control face (scan preview, front view): dark grey panel, display with a green status LED on the left,
    a block of small keys in the middle, a round knob and a jack on the right (layout from the scan, detail drawn)."""
    from PIL import Image, ImageDraw, ImageFilter
    im = Image.new("RGB", (W, H), (46, 49, 55))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((40, 60, 300, 200), 10, fill=(28, 31, 34))          # display window
    d.rectangle((60, 85, 280, 175), fill=(54, 64, 62))
    for k in range(3):
        d.rectangle((80, 100 + k * 24, 80 + (170 if k != 1 else 120), 110 + k * 24), fill=(98, 120, 104))
    d.ellipse((330, 70, 352, 92), fill=(110, 200, 90))                       # status LED
    for i in range(4):                                                         # key block
        for j in range(3):
            d.rounded_rectangle((330 + j * 46, 110 + i * 52, 366 + j * 46, 146 + i * 52), 6, fill=(70, 74, 80))
    d.ellipse((520, 90, 620, 190), fill=(24, 25, 28))                          # knob
    d.ellipse((540, 110, 600, 170), fill=(52, 54, 58))
    d.ellipse((560, 240, 600, 280), fill=(18, 18, 20))                         # jack
    d.rectangle((40, 250, 300, 262), fill=(150, 152, 156))                    # printed model strip
    return np.asarray(im.filter(ImageFilter.GaussianBlur(0.8)))


# control face on the front bezel (bezel face x 0.157, z 0.065..0.165), 0.8 mm proud
p.add("panel_front", label_quad(0.19, 0.09, (sx / 2 - 0.003 + 0.0008, 0.0, 0.115), (1, 0, 0), (0, 1, 0)), "plastic",
      texture=panel_img(), rough=0.5)
p.add("feet", base, "rubber", color="#141516")
p.add("strap", strap, "fabric", color="#1b1c1f")
p.collide_box((sx - 0.006, sy, sz))
# bake at the unit's true scan pose (the placed pose is shifted 3 cm west to clear the furnace tray)
p.item = dict(p.item, pose={"x": -2.54, "y": -0.125, "z": 0.866, "yaw_deg": -99.0})
p.write(px_per_m=700, region_margin=0.01, notes="soft-cased black unit: fixed matte black (the scan bake was smeared "
        "with the draped white cable), top spec label + front text strip redrawn; colliders: one box")
