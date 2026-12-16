#!/usr/bin/env python3
"""Two 5 gal white HDPE pails stacked (the upper one standing on the lower one's white lid), black ribbed lid on top,
paper label on the lower pail facing the room (scan: centre (-2.549, -0.468), top z 0.72, rim r ~0.155)."""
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


def pail_parts(z0=0.0, H=0.335, rb=0.132, rt=0.150, t=0.0025, lid=True, lid_ribs=True):
    """5 gal HDPE pail: body (with stacking ribs + top hoop), lid (snap ring + radial top ribs), bail ears + bail."""
    body = lathe([(0.0, 0.004), (rb - 0.006, 0.004), (rb, 0.0), (rb + 0.001, 0.012), (rt - 0.004, H - 0.075),
                  (rt + 0.004, H - 0.072), (rt + 0.004, H - 0.058), (rt - 0.002, H - 0.055), (rt, H - 0.02),
                  (rt + 0.006, H - 0.018), (rt + 0.006, H - 0.004), (rt, H), (rt - t, H), (rt - t - 0.006, H - 0.02),
                  (rb - t, t + 0.004), (0.0, t + 0.004)], sections=72)
    body.apply_translation([0, 0, z0])
    ears = combine(*[box((0.03, 0.012, 0.035), (0, s * (rt + 0.002), 0), z0=z0 + H - 0.05) for s in (-1, 1)])
    bail = rotate(torus_arc(rt + 0.008, 0.0025, 180.0, centre=(0, 0, 0), plane="yz"), 100, "y")
    bail = move(bail, dz=z0 + H - 0.035)
    out = {"body": combine(body, ears), "bail": bail}
    if lid:
        L = lathe([(0.0, H), (rt + 0.008, H), (rt + 0.010, H - 0.014), (rt + 0.013, H - 0.014),
                   (rt + 0.013, H + 0.006), (rt + 0.002, H + 0.012), (rt - 0.004, H + 0.006), (0.05, H + 0.006),
                   (0.0, H + 0.008)], sections=72)
        L.apply_translation([0, 0, z0])
        parts = [L]
        if lid_ribs:   # radial stiffening ribs on the lid top, inside the raised outer ring
            for k in range(24):
                a = 360.0 / 24 * k
                r = box((0.03, 0.006, 0.005), (rt - 0.024, 0, 0), z0=z0 + H + 0.006)
                parts.append(rotate(r, a))
            for rr in (0.06, 0.09):
                # closed profile (back to the first point): without it the ring's inner wall was missing, an
                # open shell seen from its back (review A030)
                ring = lathe([(rr, z0 + H + 0.006), (rr + 0.004, z0 + H + 0.006), (rr + 0.004, z0 + H + 0.009),
                              (rr, z0 + H + 0.009), (rr, z0 + H + 0.006)], sections=72)
                parts.append(ring)
        out["lid"] = combine(*parts)
    return out


def curved_label(r, z0, h, ang_c_deg, ang_w_deg, img=None, n=24, off=0.0015):
    """A label wrapped on a cylinder of radius r (a thin curved quad strip with UVs), centred at angle ang_c."""
    a = np.radians(np.linspace(ang_c_deg - ang_w_deg / 2, ang_c_deg + ang_w_deg / 2, n + 1))
    rr = r + off
    v = []
    uv = []
    for i, ai in enumerate(a):
        for zz, vv in ((z0, 0.0), (z0 + h, 1.0)):
            v.append((rr * np.cos(ai), rr * np.sin(ai), zz))
            uv.append((i / n, vv))
    f = []
    for i in range(n):
        b = 2 * i
        f += [(b, b + 2, b + 3), (b, b + 3, b + 1)]
    m = trimesh.Trimesh(np.array(v), np.array(f), process=False)
    m.visual = trimesh.visual.TextureVisuals(uv=np.array(uv))
    return m


p = Prop("pails_stacked_white_black_lid_sw")
H, rb, rt = 0.345, 0.121, 0.136
lo = pail_parts(0.0, H, rb, rt, lid_ribs=False)
up = pail_parts(H + 0.008, H - 0.003, rb, rt)
p.add("bodies", combine(lo["body"], up["body"]), "hdpe", color="#e3e5e4", rough=0.55)
p.add("lower_lid", lo["lid"], "hdpe", color="#eceeed", rough=0.5)
# the paper product label on the lower pail faces the room (+x). Cleanup 2026-11-12 (review A047): the scan bake
# of it was a blurred grey patch (the scan cannot resolve the print); drawn instead in the scan's layout: off-white
# paper, a dark header line, product text block, small hazard diamond and barcode (lower right)


def label_image(w=512, h=640):
    from PIL import Image, ImageDraw, ImageFilter
    im = Image.new("RGB", (w, h), (232, 230, 222))
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(12)
    d.rectangle([28, 34, w - 28, 92], fill=(52, 54, 60))
    d.rectangle([48, 50, 300, 76], fill=(226, 226, 226))
    for i in range(14):
        y = 130 + i * 26
        d.rectangle([40, y, 40 + int(rng.uniform(220, 430)), y + 9], fill=(84, 84, 88))
    d.polygon([(110, 520), (160, 470), (210, 520), (160, 570)], outline=(190, 40, 36), fill=(240, 238, 232))
    d.polygon([(122, 520), (160, 482), (198, 520), (160, 558)], outline=(190, 40, 36))
    x = 300
    while x < 470:
        bw = int(rng.integers(2, 6))
        d.rectangle([x, 480, x + bw, 590], fill=(30, 30, 32))
        x += bw + int(rng.integers(2, 6))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(0.7)))


p.add("label", curved_label(0.125 + 0.0035, 0.12, 0.18, 0.0, 62.0), "paper", texture=label_image(), rough=0.7)
p.add("lid", up["lid"], "hdpe", bake=True, rough=0.45)
p.add("bails", combine(lo["bail"], up["bail"]), "steel_bare", color="#8a8d90")
p.collide_cylinder(rt + 0.013, 0.72)
p.write(px_per_m=450, region_margin=0.01, notes="two stacked generic 5 gal HDPE pails; upper lid baked from the scan, paper label drawn")
