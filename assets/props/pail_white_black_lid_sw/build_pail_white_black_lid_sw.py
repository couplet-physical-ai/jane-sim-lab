#!/usr/bin/env python3
"""5 gal white HDPE pail with a black ribbed snap lid on the floor by the SW corner (scan: r 0.155 incl. lid, top z 0.351).
Refined in the fidelity pass: the body is a fixed HDPE white (the old bake picked up the grey column/neighbour pail),
with a paper product label; the lid top is baked from the scan (ribs, barcode sticker)."""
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
        d.setdefault(r["id"], dict(r))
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


def label_image(w=512, h=256):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (w, h), (226, 222, 205))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w, 40], fill=(48, 52, 60))
    d.rectangle([20, 10, 200, 30], fill=(214, 214, 214))
    for i in range(7):
        y = 60 + i * 24
        d.rectangle([24, y, 24 + (380 if i % 3 else 260), y + 8], fill=(70, 70, 72))
    d.rectangle([w - 120, h - 70, w - 24, h - 24], fill=(30, 30, 30))
    for k in range(20):
        d.rectangle([w - 116 + k * 4, h - 66, w - 114 + k * 4, h - 28], fill=(235, 235, 235) if k % 3 else (30, 30, 30))
    return np.asarray(im)


p = Prop("pail_white_black_lid_sw")
H, rb, rt = 0.343, 0.128, 0.144
pp = pail_parts(0.0, H, rb, rt)
p.add("body", pp["body"], "hdpe", color="#e2e4e3", rough=0.55)
p.add("lid", pp["lid"], "hdpe", bake=True, rough=0.45)
p.add("bail", pp["bail"], "steel_bare", color="#8a8d90")
lab = curved_label(rb + 0.009, 0.06, 0.12, 0.0, 70.0)   # front (+x, towards the room)
p.add("label", lab, "paper", texture=label_image())
# collider = the committed one (r 0.162, h 0.349): the usda had gone stale against this script (review: black blotchy
# pail); the 2026-11-12 cleanup rebuild restores the scripted look and keeps the collider exactly as it was
p.collide_cylinder(0.162, 0.349)
p.write(px_per_m=500, notes="generic 5 gal HDPE pail (12 in top), fixed HDPE white body + paper label; lid top baked "
        "from the scan")
