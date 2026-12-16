#!/usr/bin/env python3
"""Build furnace_carbolite.usda: Carbolite Gero CWF 13/65 laboratory chamber furnace (65 L, 1300 C).

Asset frame (CONVENTIONS): origin = centre of the footprint on the furnace's bottom face (z = 0 is the
bench top it stands on, bench_mobile_3 at lab z 0.86), +X = front (door / control panel), +Z up.
Lab placement: translate (-2.540, 1.055, 0.865), yaw 0 (front faces the room, +x).

Bodies (sibling rigid links, plain USD joints with collisionEnabled, no limits):
  body          case + insulation + chamber cavity (hearth, walls, roof, back as collision boxes)
  door          vertical-lift door (outer panel, refractory plug, 2 lift handles, side arms)
  (door hold)   Coulomb stick-slip friction on door_lift, run by the behaviour (no pad bodies)
  rocker        instrument (mains control-circuit) switch, round rocker, two rest positions on stops
  key_page/key_timer/key_down/key_up    Carbolite 301 controller keys (spring-return push keys)

  uv run python assets/equipment/furnace_carbolite/build_furnace_carbolite.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Sdf, Usd, UsdShade

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_lib"))
import materials as M  # noqa: E402
from eqkit import Asset  # noqa: E402

# ---------------------------------------------------------------------------- sourced numbers
# Carbolite Gero CWF product data sheet (2024) and
# laboratory & industrial ovens & furnaces catalogue p.30: CWF 13/65 (12/65 and 13/65 share every dimension)
EXT_H, EXT_W, EXT_D = 0.885, 0.780, 0.945      # external H x W x D (m), official
EXT_H_DOOR_OPEN = 1.245                          # external height with door open (m), official
CH_H, CH_W, CH_D = 0.278, 0.388, 0.595           # chamber H x W x D (m), official
MASS_TOTAL = 165.0                               # kg, official (data sheet "Weight")
P_MAX_W = 14000.0                                # max power (W, 240 V), official
HEAT_UP_MIN = 55.0                               # to 1200 C (100 below max), empty, 240 V: data sheet (catalogue: 45)
T_MAX = 1300.0                                   # official
T_MAX_CONT = 1200.0                              # max continuous operating temperature, official
# scan (tools/scanmeasure.py / scanview, lab frame)
LAB_ORIGIN = (-2.540, 1.055, 0.865)       # back 7 mm off the west wall (x0 -3.019); front 2 cm proud of the scan
HEARTH_Z = 0.360                                 # door bottom / entrance lip top above bench (scan 1.216-0.86)
DOOR_W = 0.580                                   # scan door face y 0.758..1.34
DOOR_TOP = EXT_H
LIFT = EXT_H_DOOR_OPEN - EXT_H                   # 0.360 m net door rise (official dims)

X_BACK, X_FRONT = -EXT_D / 2, EXT_D / 2          # -0.4725 .. 0.4725 (front = entrance lip front)
X_CASE = 0.420                                   # case front plane behind the door
X_PANEL = 0.4175                                 # red control fascia (scan -2.145 vs lip -2.09)
X_DOOR0, X_DOOR1 = 0.4205, 0.4465                # door outer panel (scan door face -2.116)
X_COL = 0.440                                    # white side columns front
YW = EXT_W / 2                                   # 0.39
CH_Y = CH_W / 2
CH_X1 = X_CASE - 0.065                           # chamber front (door plug depth 65 mm, estimate)
CH_X0 = CH_X1 - CH_D
CH_Z0, CH_Z1 = HEARTH_Z, HEARTH_Z + CH_H
LIP_Z0 = 0.250

INCH = 0.0254


def bx(link, name, lo, hi, mat, **kw):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return link.box(name, size=hi - lo, center=(lo + hi) / 2, mat=mat, **kw)


def bxv(link, name, lo, hi, mat, vis_mat, **kw):
    """bx() whose collider keeps `mat` (physics + mass unchanged) and whose visual uses the look `vis_mat`."""
    bx(link, name, lo, hi, mat, visual=False, **kw)
    bx(link, name, lo, hi, vis_mat, collision=False, mass=False)


def prism_y(xz, y0, y1):
    """Closed flat-shaded prism: the (x, z) polygon `xz` (convex) extruded over y0..y1, faces wound outward."""
    P = np.asarray(xz, float)
    n = len(P)
    area = 0.5 * sum(P[i, 0] * P[(i + 1) % n, 1] - P[(i + 1) % n, 0] * P[i, 1] for i in range(n))
    if area < 0:                          # counter-clockwise in (x, z)
        P = P[::-1]
    V, F, N = [], [], []

    def face(pts, nrm):
        k = len(V)
        V.extend(pts)
        N.extend([nrm] * len(pts))
        F.extend([[k, k + i, k + i + 1] for i in range(1, len(pts) - 1)])
    # caps: +y cap seen from +y has (x, z) clockwise -> reverse the ccw order; -y cap keeps it
    face([(x, y1, z) for x, z in P[::-1]], (0, 1, 0))
    face([(x, y0, z) for x, z in P], (0, -1, 0))
    for i in range(n):
        (xa, za), (xb, zb) = P[i], P[(i + 1) % n]
        nrm = np.array([zb - za, 0.0, -(xb - xa)])
        nrm /= np.linalg.norm(nrm)
        face([(xa, y1, za), (xb, y1, zb), (xb, y0, zb), (xa, y0, za)], tuple(nrm))
    return np.asarray(V), np.asarray(F), np.asarray(N)


def crop_textures():
    """Door and control-fascia textures cropped from the scan's 8K texture (ortho render, 2000 px/m)."""
    src = Path("/tmp/furn/face2k.png")
    tex = HERE / "textures"
    tex.mkdir(exist_ok=True)
    if not src.exists():
        return all((tex / n).exists() for n in ("door.jpg", "panel.jpg"))

    def uv(y, z):
        return (y + 0.395) * 2000, (0.90 - z) * 2000
    im = Image.open(src).convert("RGB")
    for name, (y0, y1, z0, z1) in {"door": (-DOOR_W / 2, DOOR_W / 2, HEARTH_Z, DOOR_TOP),
                                   "panel": (-0.24, 0.29, 0.142, 0.237)}.items():
        u0, v1 = uv(y0, z0)
        u1, v0 = uv(y1, z1)
        c = im.crop((int(u0), int(v0), int(u1), int(v1)))
        s = 1024 / max(c.size)
        c.resize((max(1, int(c.size[0] * s)), max(1, int(c.size[1] * s)))).save(tex / f"{name}.jpg", quality=88)
    return True


def _bg_fit(a, keep):
    """Quadratic 2D fit (per channel) of the door's white background over the pixels where `keep`."""
    h, w = keep.shape
    vv, uu = np.mgrid[0:h, 0:w]
    x, y = uu / w, vv / h
    A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
    sel = keep[::4, ::4]
    As = A[::4, ::4][sel]
    out = np.zeros((h, w, 3))
    for c in range(3):
        coef, *_ = np.linalg.lstsq(As, a[::4, ::4, c][sel], rcond=None)
        out[..., c] = A @ coef
    return out


def clean_textures():
    """door_clean.jpg / panel_clean.jpg from the scan crops (cleanup pass 2026-11-12, review A009/A010 frames).

    door: the scan baked the case-column shading into the door's left edge (grey band), the two lift wedges into
    its bottom corners (the 3D handles sit in front of them) and a triangle seam that laid a sliver of door white
    across the CAUTION sign's left edge (vertical smear through the C and the prohibition icon). The edge, wedges
    and seam are refilled with a fit of the door white; the sign's left part (C, header band, prohibition ring
    and slash) is redrawn in the sign's own sampled colours (the right part and the logo stay the scan's).
    panel: the red fascia crop already carried the instrument switch, lamps and both controllers 1-2 cm off the
    3D parts (double image) plus a diagonal scan seam; it is reduced to the sampled red + the white Carbolite
    swoosh, the 3D switch / lamps / controllers / keys are the only controls (they are the robot affordances)."""
    from PIL import ImageDraw, ImageFilter
    tex = HERE / "textures"
    a = np.asarray(Image.open(tex / "door.jpg").convert("RGB")).astype(float)
    h, w, _ = a.shape
    L = a.mean(2)
    prot = np.zeros((h, w), bool)
    prot[0:100, 56:335] = True                  # CARBOLITE GERO logo
    prot[120:745, 230:775] = True               # caution sign + its clear tape
    fill = np.zeros((h, w), bool)
    fill[:, 0:78] = True                        # column shading on the left edge
    fill[0:100, 56:78] = False
    fill[755:, 66:165] = True                   # baked lift wedges
    fill[755:, 925:] = True
    fill[:, 1010:] = True                       # grey edge line on the right
    B = _bg_fit(a, ~(prot | fill) & (L > 200))
    fw = np.asarray(Image.fromarray(fill.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(3.0)))
    fw = fw.astype(float)[..., None] / 255
    out = a * (1 - fw) + B * fw
    # caution sign (pixel coordinates of this 1024 x 926 crop): outline u 242..735, v 232..566, header band
    # v 250..377; the seam sliver's right edge runs u = 293 + 0.205 (v - 262)
    S_U0, S_U1, S_V0, S_V1, BAND = 242, 735, 232, 566, (250, 377)
    seam = lambda v: 293 + 0.205 * (v - 262)    # noqa: E731
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).polygon([(S_U0 - 6, S_V0 - 6), (seam(S_V0 - 6) + 5, S_V0 - 6), (seam(S_V1 + 6) + 5, S_V1 + 6),
                               (S_U0 - 6, S_V1 + 6)], fill=255)
    Rw = np.asarray(m.filter(ImageFilter.GaussianBlur(2.0))).astype(float) / 255
    inside = np.zeros((h, w))
    inside[S_V0:S_V1, S_U0:S_U1] = 1.0
    Rw = (Rw * inside)[..., None]
    col = lambda arr: tuple(int(x) for x in arr)  # noqa: E731
    yel = np.median(a[548:560, 350:440].reshape(-1, 3), 0)
    marg = np.median(a[236:246, 450:700].reshape(-1, 3), 0)
    band = np.median(a[290:300, 420:720][L[290:300, 420:720] < 130].reshape(-1, 3), 0)
    redm = (a[..., 0] > 170) & (a[..., 0] - a[..., 1] > 60) & (a[..., 0] - a[..., 2] > 50)
    red = np.median(a[400:540, 360:430][redm[400:540, 360:430]], 0)
    dz = a[420:520, 350:415].reshape(-1, 3)
    disc = np.median(dz[dz.mean(1) > 200], 0)
    letter = np.median(a[262:355, 581:592].reshape(-1, 3), 0)     # stroke of the O
    SS = 4
    pad = Image.new("RGB", (w * SS, h * SS), col(yel))
    d = ImageDraw.Draw(pad)
    s = lambda *p: [q * SS for q in p]           # noqa: E731
    d.rectangle(s(S_U0, S_V0, S_U1, BAND[0]), fill=col(marg))
    d.rectangle(s(S_U0 + 8, BAND[0], S_U1 - 8, BAND[1]), fill=col(band))
    d.rectangle(s(S_U0, BAND[0], S_U0 + 8, BAND[1]), fill=col(marg))
    d.arc(s(262, 263, 330, 361), start=40, end=320, fill=col(letter), width=20 * SS)   # the C (O: 67 px, stroke 20)
    cu, cv, ro, t = 347, 466, 75, 15                                                     # prohibition ring + slash
    d.ellipse(s(cu - ro, cv - ro, cu + ro, cv + ro), fill=col(red))
    d.ellipse(s(cu - ro + t, cv - ro + t, cu + ro - t, cv + ro - t), fill=col(disc))
    k = (ro - t) / math.sqrt(2)
    d.line(s(cu - k, cv - k, cu + k, cv + k), fill=col(red), width=int(t * SS * 1.05))
    P = np.asarray(pad.resize((w, h), Image.LANCZOS).filter(ImageFilter.GaussianBlur(0.8))).astype(float)
    out = out * (1 - Rw) + P * Rw
    for v in range(S_V1, 745):                  # the sliver continues over the clear tape below the sign
        u0, u1 = 262, int(seam(v)) + 14
        tt = np.linspace(0, 1, u1 - u0)[:, None]
        out[v, u0:u1] = out[v, u0 - 1] * (1 - tt) + out[v, u1] * tt
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(tex / "door_clean.jpg", quality=92)

    a = np.asarray(Image.open(tex / "panel.jpg").convert("RGB")).astype(float)
    h, w, _ = a.shape
    redm = (a[..., 0] - a[..., 1] > 90) & (a[..., 0] - a[..., 2] > 80)
    out = np.empty_like(a)
    out[:] = np.median(a[60:170, 420:780][redm[60:170, 420:780]], 0)
    white = (a.min(2) > 175) & ((a.max(2) - a.min(2)) < 60)
    m = np.zeros((h, w))
    m[48:, 760:][white[48:, 760:]] = 1.0        # white swoosh (right end), below the seam
    m[:62, 860:] = 0.0
    m = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(2.5))
    m = np.asarray(m).astype(float)[..., None] / 255
    out = out * (1 - m) + a * m
    out[0:3] *= 0.8                             # top fold
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(tex / "panel_clean.jpg", quality=92)

    # rating / warning label on the south (-y) side near the front (scan ortho from the south, 2026-11-12: lab x
    # -2.235..-2.128, z 1.069..1.231, 107 x 162 mm; too blurred and seam-cut to crop): redrawn with its layout,
    # grey text block, red band, white field with text + QR code, red band
    W, H = 214, 324
    im = Image.new("RGB", (W, H), (236, 236, 232))
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(7)
    for k in range(12):                         # dense small text
        y = 18 + k * 9.5
        d.rectangle((12, y, 12 + int(rng.uniform(120, 190)), y + 4), fill=(92, 92, 94))
    d.rectangle((0, 136, W, 160), fill=(196, 52, 50))
    for k in range(7):
        y = 176 + k * 14
        d.rectangle((12, y, 12 + int(rng.uniform(60, 105)), y + 5), fill=(70, 70, 72))
    q0, qn, qs = 132, 21, 3                     # QR: 21 modules x 3 px
    bits = rng.random((qn, qn)) > 0.5
    for (fy, fx) in ((0, 0), (0, qn - 7), (qn - 7, 0)):
        bits[fy:fy + 7, fx:fx + 7] = False
        bits[fy, fx:fx + 7] = bits[fy + 6, fx:fx + 7] = bits[fy:fy + 7, fx] = bits[fy:fy + 7, fx + 6] = True
        bits[fy + 2:fy + 5, fx + 2:fx + 5] = True
    for i in range(qn):
        for j in range(qn):
            if bits[i, j]:
                d.rectangle((q0 + j * qs, 178 + i * qs, q0 + j * qs + qs - 1, 178 + i * qs + qs - 1), fill=(20, 20, 22))
    d.rectangle((0, 286, W, 304), fill=(196, 52, 50))
    im.filter(ImageFilter.GaussianBlur(0.6)).save(tex / "rating_label.jpg", quality=92)


# Tuned physics (Isaac Sim 6.1 scratch runs zzf3a..m, 2026-11-12, see README "Key / pad fix")
import os  # noqa: E402
XP_ID = os.environ.get("FC_ID", "furnace_carbolite")   # scratch experiments only (never committed)
XP_RK = [0.02, 0.017, 1.0]          # rocker damping (N m s/rad), snap spring k (N m/rad), switch-body collider on
XP_KEY = [20.0, 0.2, 10.0, 1, 0]    # key dome k (N/m), target (m), damping (N s/m), CCD, (unused)
XP_SNAP_OFF = 1.0                   # rad beyond the rocker stop the snap spring aims at
XP_MAXW = 1e7                       # physxRigidBody:maxAngularVelocity (deg/s) on the gram-scale links
XP_ITER = [32, 4]                   # solver position / velocity iterations on the gram-scale links
XP_OPEN = -0.0011                   # key affordance open_at (m)
CONTACT_OFFSET = 0.0005             # physxCollision:contactOffset on every collider (restOffset 0)
BRAKE_F = 20.0                      # friction-pad preload against the door's arm plate (N), estimate
DOOR_HOLD_N = 2 * BRAKE_F * 0.40     # door hold: 2 pads x 20 N x mu_s 0.40 (resin-bonded lining on steel), estimate
import json as _json  # noqa: E402
XP_KVAR = _json.loads(os.environ.get("FC_KVAR", "{}"))   # scratch experiments only: per-key overrides


def main():
    # elastomer keypad (the 301's keys are moulded silicone-rubber actuators over the switch domes): silicone
    # rubber 1.1-1.2 g/cm3 (ASM); restitution 0.05: the rubber dome is a highly damped elastomer, a key bottoming
    # on it does not bounce (estimate); friction kept at the plastic value (hard-coated cap top, estimate). Local
    # registration (not in _lib/materials.py).
    # door-hold friction pads: resin-bonded friction lining (brake-lining class, ~2.0 g/cm3, mu ~0.35-0.45 on
    # steel, a dead, non-bouncing composite): handbook class values, estimates. Local registration.
    M.MATERIALS["friction_lining"] = dict(density=2000.0, mu_s=0.40, mu_d=0.35, e=0.05, fcomb="average", rcomb="min",
        color=(0.20, 0.18, 0.16), rough=0.8, metal=0.0, src=["EST"],
        notes="resin-bonded friction lining (brake-pad class) on the door-hold plungers; density/mu/e estimates")
    M.MATERIALS["silicone_keypad"] = dict(density=1150.0, mu_s=0.40, mu_d=0.35, e=0.05, fcomb="average", rcomb="min",
        color=(0.25, 0.25, 0.26), rough=0.6, metal=0.0, src=["ASM", "EST"],
        notes="moulded silicone-rubber keypad actuator; e 0.05 = damped elastomer (estimate)")
    has_tex = crop_textures()
    if has_tex:
        clean_textures()
    a = Asset(XP_ID, name="Carbolite Gero CWF 13/65 laboratory chamber furnace",
              make="Carbolite Gero (Verder Scientific)", model="CWF 13/65 (65 L, 1300 C, vertical-lift door, "
              "Carbolite 301 controller + 132 over-temperature controller)", identified="confirmed",
              custom_or_off_the_shelf="off_the_shelf",
              sources=["Carbolite Gero CWF product data sheet (www.carbolite.com/files/450793/product-data-sheet-cwf.pdf): "
                       "CWF 13/65 1300 C (1200 C continuous), heat-up 55 min (catalogue: 45), internal 278x388x595, "
                       "external 885x780x945, door open 1245x780x945, 65 L, 14000 W, 165 kg",
                       "Carbolite Gero manual MEN-CWF1365-005 (CWF 13/65, 2022): instrument switch, heat light, door "
                       "safety switch isolates the element circuit when the door opens (4.6, 5.3), positive-break "
                       "door switch (8.0), OP.Hi power limit, door plug chamfered edge up (6.8)",
                       "Carbolite Gero '301 Controller' manual (MEN-301): keys Page, Timer, Up/Down (+ O/T key if "
                       "fitted), output / timer indicators; power-on controls to SP; Up+Down held 1.5 s = HOLd; "
                       "SP\"C / SPrr / timer t1-t5 home menu",
                       "Carbolite Gero 132 over-temperature controller manual: Up/Down set the trip, Menu/OK, hold "
                       "Return = reset the latched alarm",
                       "catalogue part: CWF 13/65 with 301 controller + 132 "
                       "over-temperature controller",
                       "lab equipment list: Carbolite TS1-1200 tube "
                       "furnace, Thermtest MP-1, Carbolite CWF 1300 box furnace, Keysight DAQ973A, diamond saw",
                       "the used 65 L Carbolite is "
                       "the general purpose furnace",
                       "Scaniverse scan 2026-11-11: case W 0.78 (y 0.665..1.445), H 0.888 (z 0.87..1.758), "
                       "door face x -2.116, fascia -2.145, entrance lip -2.09, CARBOLITE GERO logos, 'CWF 1?00' "
                       "badge, Eurotherm 1/16 DIN controller + 1/32 DIN over-temp controller, round switch"],
              notes="see README.md for the identification evidence and the behaviour (behavior_furnace_carbolite.py)")
    st = a.stage
    white = dict(color=(0.93, 0.92, 0.89), rough=0.45)
    a.material("steel_powdercoat", as_name="case_white", **white)
    a.material("steel_powdercoat", as_name="steel_grey", color=(0.45, 0.46, 0.47), rough=0.4)
    a.material("stainless_304", as_name="stainless")
    a.material("abs_plastic", as_name="black_plastic", color=(0.05, 0.05, 0.05))
    a.material("abs_plastic", as_name="key_grey", color=(0.25, 0.25, 0.26), rough=0.6)
    a.material("abs_plastic", as_name="display", color=(0.02, 0.03, 0.02), rough=0.15)
    a.material("ceramic_fibre_board", as_name="insulation", color=(0.92, 0.89, 0.82))
    a.material("alumina_99", as_name="hearth")
    a.material("steel_bare", as_name="element", color=(0.30, 0.28, 0.26), rough=0.6, metal=0.6)
    a.material("steel_powdercoat", as_name="fascia_red", color=(0.80, 0.08, 0.09), rough=0.4)
    # entrance lip: brushed stainless that reads grey (as the scan) instead of mirroring the white room
    a.material("stainless_304", as_name="lip_steel", color=(0.50, 0.50, 0.51), rough=0.45, metal=0.85)
    if has_tex:
        a.material("steel_powdercoat", as_name="door_tex", texture="textures/door_clean.jpg", rough=0.45)
        a.material("steel_powdercoat", as_name="panel_tex", texture="textures/panel_clean.jpg", rough=0.4)
        a.material("steel_powdercoat", as_name="rating_label", texture="textures/rating_label.jpg", rough=0.5)

    # ================================================================== body (case + chamber)
    body = a.link("body")
    C = dict(visual=False, mass=False)          # collision-only (mass from the catalogue weight below)
    FP = 0.005                                  # front frame plate thickness (collider)
    bx(body, "c_lower", (X_BACK, -YW, 0), (X_PANEL, YW, CH_Z0 - 0.010), "insulation", **C)
    bx(body, "c_hearth", (CH_X0, -CH_Y, CH_Z0 - 0.010), (X_CASE, CH_Y, CH_Z0), "alumina_99", **C)
    bx(body, "c_hearth_back", (X_BACK, -CH_Y, CH_Z0 - 0.010), (CH_X0, CH_Y, CH_Z0), "insulation", **C)
    for s in (-1, 1):
        y0, y1 = sorted((s * CH_Y, s * YW))
        bx(body, f"c_side_{'l' if s > 0 else 'r'}", (X_BACK, y0, CH_Z0 - 0.010), (X_CASE - FP, y1, CH_Z1), "insulation", **C)
        # front frame plate (jamb), ONE box over the full height: the door panel slides 0.5 mm in front of it, and a
        # horizontal box seam in this plane (old c_side top / c_roof bottom at the chamber top, z 0.638) snagged the
        # door's bottom edge at lift 0.277 m in Isaac 6.1 (internal-edge contact)
        bx(body, f"c_front_jamb_{'l' if s > 0 else 'r'}", (X_CASE - FP, y0, CH_Z0 - 0.010), (X_CASE, y1, EXT_H),
           "steel_powdercoat", **C)
        bx(body, f"c_col_{'l' if s > 0 else 'r'}", (X_CASE, *sorted((s * 0.295, s * YW))[:1], LIP_Z0),
           (X_COL, sorted((s * 0.295, s * YW))[1], EXT_H), "steel_powdercoat", **C)
    bx(body, "c_roof", (X_BACK, -YW, CH_Z1), (X_CASE - FP, YW, EXT_H), "insulation", **C)
    bx(body, "c_front_head", (X_CASE - FP, -CH_Y, CH_Z1), (X_CASE, CH_Y, EXT_H), "steel_powdercoat", **C)
    bx(body, "c_back", (X_BACK, -CH_Y, CH_Z0), (CH_X0, CH_Y, CH_Z1), "insulation", **C)
    bx(body, "c_lip", (X_PANEL, -0.29, LIP_Z0), (X_FRONT, 0.29, CH_Z0), "stainless_304", **C)
    bx(body, "c_base_strip", (X_PANEL, -YW, 0), (0.430, YW, 0.135), "steel_powdercoat", **C)
    # visuals: thin case skins (white), chamber liners, elements, fascia
    V = dict(collision=False, mass=False)
    t = 0.0012
    bx(body, "v_side_l", (X_BACK, YW - t, 0), (X_CASE, YW, EXT_H), "case_white", **V)
    bx(body, "v_side_r", (X_BACK, -YW, 0), (X_CASE, -YW + t, EXT_H), "case_white", **V)
    bx(body, "v_top", (X_BACK, -YW, EXT_H - t), (X_CASE, YW, EXT_H), "case_white", **V)
    bx(body, "v_back", (X_BACK, -YW, 0), (X_BACK + t, YW, EXT_H), "case_white", **V)
    if has_tex:     # rating / warning label on the south side, 1.2 mm off the side skin (scan, see clean_textures)
        body.quad("v_rating_label", center=(0.3588, -YW - 0.0012, 0.285), size=(0.107, 0.162), normal=(0, -1, 0),
                  mat="rating_label")
    for s in (-1, 1):
        bx(body, f"v_col_{'l' if s > 0 else 'r'}", (X_CASE, *sorted((s * 0.295, s * YW))[:1], LIP_Z0),
           (X_COL, sorted((s * 0.295, s * YW))[1], EXT_H), "case_white", **V)
    bx(body, "v_front_upper", (X_CASE - t, -0.295, CH_Z1), (X_CASE, 0.295, EXT_H), "case_white", **V)
    for s in (-1, 1):
        bx(body, f"v_front_jamb_{'l' if s > 0 else 'r'}", (X_CASE - t, *sorted((s * CH_Y, s * 0.295))[:1], CH_Z0),
           (X_CASE, sorted((s * CH_Y, s * 0.295))[1], CH_Z1), "insulation", **V)
    bx(body, "v_base_strip", (X_PANEL, -YW, 0), (0.430, YW, 0.135), "case_white", **V)
    bx(body, "v_lower_front", (X_PANEL - t, -YW, 0.135), (X_PANEL, YW, LIP_Z0), "case_white", **V)
    # entrance lip (visual): an angled stainless sill, not a 55 mm block over the fascia. Top at the hearth over
    # the full collider depth (the door rests on it), 12 mm front nose, underside sloping back to the fascia
    # plane at the collider bottom, so the fascia below is not hidden (inside the c_lip collider throughout)
    LV, LF, LN = prism_y([(X_PANEL, LIP_Z0), (X_PANEL + 0.006, LIP_Z0), (X_FRONT, CH_Z0 - 0.012), (X_FRONT, CH_Z0),
                          (X_PANEL, CH_Z0)], -0.29, 0.29)
    body.mesh("v_lip", LV, LF, "lip_steel", collision=False, mass=False, normals=LN)
    # chamber liners (ceramic fibre / vacuum-formed element carriers) and alumina hearth
    # hearth tiles (manual: "hearth tiles sit on the chamber floor"): two loose alumina tiles, 1 mm joint (tile
    # split and 10 mm thickness: estimates); one collision slab under them (c_hearth)
    TILE_X = (CH_X0, CH_X0 + (X_CASE - CH_X0) / 2 - 0.0005, CH_X0 + (X_CASE - CH_X0) / 2 + 0.0005, X_CASE)
    bx(body, "v_hearth_tile_back", (TILE_X[0], -CH_Y, CH_Z0 - 0.010), (TILE_X[1], CH_Y, CH_Z0), "hearth", **V)
    bx(body, "v_hearth_tile_front", (TILE_X[2], -CH_Y, CH_Z0 - 0.010), (TILE_X[3], CH_Y, CH_Z0), "hearth", **V)
    # chimney (manual 3.x: a tube through the roof vent hole; 25 mm gap if ducted). Position / size estimates: the
    # scan has no coverage of the furnace top; CWF product photos show it on the roof towards the rear. Visual only:
    # with a convex-prism collider here the door scenario regressed (door crept / did not close), cause not found
    body.cylinder("chimney_v", 0.025, 0.120, (-0.200, 0.0, EXT_H + 0.060), "stainless", axis="Z", collision=False,
                  mass=False)
    bx(body, "v_roof_in", (CH_X0, -CH_Y, CH_Z1), (X_CASE, CH_Y, CH_Z1 + 0.01), "insulation", **V)
    bx(body, "v_back_in", (CH_X0 - 0.01, -CH_Y, CH_Z0), (CH_X0, CH_Y, CH_Z1), "insulation", **V)
    for s in (-1, 1):
        y0, y1 = sorted((s * CH_Y, s * (CH_Y + 0.01)))
        bx(body, f"v_wall_{'l' if s > 0 else 'r'}", (CH_X0, y0, CH_Z0), (X_CASE, y1, CH_Z1), "insulation", **V)
        for k in range(6):     # manual 6.6: 3 hairpin elements = 6 coils per side wall, in channels
            z = CH_Z0 + 0.03 + k * (CH_H - 0.06) / 5
            body.cylinder(f"v_elem_{'l' if s > 0 else 'r'}{k}", 0.006, CH_D - 0.03, (CH_X0 + CH_D / 2, s * (CH_Y - 0.004), z),
                          "element", axis="X", **V)
    # control fascia (red, scan crop texture) + controllers
    fas = "panel_tex" if has_tex else "fascia_red"
    # 1.2 mm in front of v_lower_front (was 0.2 mm: z-fight, review A010)
    body.quad("v_fascia", center=(X_PANEL + 0.0012, 0.025, 0.1895), size=(0.53, 0.095), normal=(1, 0, 0), mat=fas)
    # Carbolite 301 (48x48 front, key row at the bottom) centre (scan): y -0.080, z 0.200; 132 OT (48x24): y -0.142, z 0.211
    C3216 = np.array([X_PANEL, -0.080, 0.200])
    bx(body, "ctrl3216_bezel", (X_PANEL, C3216[1] - 0.024, C3216[2] - 0.024), (X_PANEL + 0.010, C3216[1] + 0.024, C3216[2] + 0.024),
       "black_plastic", mass=False)
    bx(body, "ctrl3216_display", (X_PANEL + 0.010, C3216[1] - 0.019, C3216[2] - 0.004), (X_PANEL + 0.0105, C3216[1] + 0.019, C3216[2] + 0.020),
       "display", **V)
    bx(body, "ctrl132_bezel", (X_PANEL, -0.166, 0.199), (X_PANEL + 0.008, -0.118, 0.223), "black_plastic", mass=False)
    bx(body, "ctrl132_display", (X_PANEL + 0.008, -0.155, 0.202), (X_PANEL + 0.0085, -0.129, 0.220), "display", **V)
    for k, y in enumerate((-0.226, -0.199, -0.172)):   # 3 round lamps/switch bezels (scan), function not legible
        body.cylinder(f"lamp{k}", 0.010, 0.006, (X_PANEL + 0.003, y, 0.166), "black_plastic", axis="X", **V)

    # body mass: catalogue weight minus the moving parts (added below), CoM/inertia of a solid box
    # (estimate: insulation + steel case spread roughly uniformly, base heavier -> CoM 0.40 m)
    # filled in after the moving links are built (see end).

    # ================================================================== door (vertical lift)
    d = a.link("door", pos=(X_DOOR0, 0, HEARTH_Z))
    z_d0 = HEARTH_Z + 0.0005                                  # 0.5 mm above the lip (closed stop = lip)
    door_mat = "door_tex" if has_tex else "case_white"
    bx(d, "panel", (X_DOOR0, -DOOR_W / 2, z_d0), (X_DOOR1, DOOR_W / 2, DOOR_TOP), "steel_powdercoat", visual=False, mass=False)
    # visual door box stops 1.2 mm behind the textured face quad (was 0.3 mm: z-fight, review A009)
    bx(d, "panel_v", (X_DOOR0, -DOOR_W / 2, z_d0), (X_DOOR1 - 0.0009, DOOR_W / 2, DOOR_TOP), "case_white", collision=False,
       mass=False)
    d.quad("face", center=(X_DOOR1 + 0.0003, 0, (z_d0 + DOOR_TOP) / 2), size=(DOOR_W, DOOR_TOP - z_d0), normal=(1, 0, 0), mat=door_mat)
    # refractory door plug (bonded refractory, visual only: in the real door the parallelogram arms first
    # move it out of the opening; the prismatic stand-in must not drag it along the jambs)
    bx(d, "plug", (CH_X1, -CH_Y + 0.003, CH_Z0 + 0.003), (X_DOOR0, CH_Y - 0.003, CH_Z1 - 0.003), "insulation", collision=False, mass=False)
    # lift handles: black wedges at the lower door corners (scan y -0.239 / +0.254, z 0.375..0.457)
    HW, HD = 0.028, 0.030
    for s, nm in ((1, "l"), (-1, "r")):
        bx(d, f"handle_{nm}", (X_DOOR1, s * 0.245 - HW / 2, 0.378), (X_DOOR1 + HD, s * 0.245 + HW / 2, 0.458),
           "black_plastic", mass=False)
    # side arms (stand-in for the parallelogram lift arms): connector in front of the side columns +
    # plate along the case side with a stop tab; friction pads on the case ride on the plates
    # collision only: the real lift arms / struts sit under the case's side covers (scan: flat white sides with the
    # rating label, no plates), so the stand-in plates, connectors and tabs carry no visual (physics unchanged)
    for s, nm in ((1, "l"), (-1, "r")):
        bx(d, f"arm_conn_{nm}", (X_DOOR1, *sorted((s * 0.29, s * 0.411))[:1], 0.372),
           (X_DOOR1 + 0.006, sorted((s * 0.29, s * 0.411))[1], 0.450), "steel_grey", mass=False, visual=False)
        bx(d, f"arm_plate_{nm}", (0.330, *sorted((s * 0.405, s * 0.411))[:1], 0.260),
           (X_DOOR1 + 0.006, sorted((s * 0.405, s * 0.411))[1], 0.660), "steel_grey", mass=False, visual=False)
        bx(d, f"arm_tab_{nm}", (0.330, *sorted((s * 0.392, s * 0.405))[:1], 0.260),
           (0.380, sorted((s * 0.392, s * 0.405))[1], 0.270), "steel_grey", mass=False, visual=False)
    # door mass (estimates from part geometry; see README): skin 1.2 mm steel, inner frame, plug carrier,
    # bonded refractory plug ~500 kg/m3, 2 arms 3 mm steel, handles
    skin = 0.0012 * 7850 * (DOOR_W * (DOOR_TOP - z_d0) + 2 * 0.026 * (DOOR_W + DOOR_TOP - z_d0))
    plug = 500 * (X_DOOR0 - CH_X1) * (CH_W - 0.006) * (CH_H - 0.006)
    arm = 0.003 * 7850 * (0.1225 * 0.40 + 0.12 * 0.078 + 0.05 * 0.013)
    door_parts = dict(skin=(skin, (0.4335, 0, 0.62)), frame=(2.0, (0.430, 0, 0.62)), plug_carrier=(1.5, (0.415, 0, 0.50)),
                      plug=(plug, ((CH_X1 + X_DOOR0) / 2, 0, (CH_Z0 + CH_Z1) / 2)),
                      arm_l=(arm, (0.40, 0.408, 0.42)), arm_r=(arm, (0.40, -0.408, 0.42)),
                      handles=(0.12, (0.46, 0, 0.42)))
    for k, (m, c) in door_parts.items():
        d.mass_part(k, m, c, size=(0.03, 0.3, 0.3))
    m_door = sum(m for m, _ in door_parts.values())
    W_door = m_door * 9.81
    # counterbalance (gas struts/springs on the lift arms, inferred): nearly constant upward force,
    # leaving the door 6 N heavy closed and 13 N heavy fully open; friction pads hold it anywhere
    K_CB = 5.0     # long soft counterbalance: 6 N heavy closed, 7.8 N open (pads hold 2 x 20 N x ~0.35 = 14 N)
    F_CB0 = W_door - 6.0
    a.prismatic("door_lift", body, d, anchor=(X_DOOR0 + 0.013, 0, z_d0), axis="Z", stop=(-0.0005, LIFT),
                stiffness=K_CB, damping=40.0, target=F_CB0 / K_CB,
                notes=f"vertical lift {LIFT*1000:.0f} mm (catalogue: H 885 closed, 1245 door open). Closed stop: door "
                      "bottom on the entrance lip; open stop: arm tabs on the case-side stop blocks. Drive = "
                      f"counterbalance spring k {K_CB} N/m with target {F_CB0/K_CB:.2f} m -> {F_CB0:.0f} N up at closed "
                      f"(door weight {W_door:.0f} N). Damping 40 N s/m = arm pivot friction (estimate).",
                source="Carbolite CWF data sheet (dims); counterbalance + arms inferred from CWF 13/36 / 13/65 product "
                       "photos (diagonal lift arms + struts at the door sides); numbers estimates")
    for s, nm in ((1, "l"), (-1, "r")):
        bx(body, f"door_stop_{nm}", (0.335, *sorted((s * YW, s * 0.403))[:1], 0.270 + LIFT),
           (0.375, sorted((s * YW, s * 0.403))[1], 0.295 + LIFT), "steel_powdercoat", mass=False, visual=False)
    a.affordance(d, "handle_l", pos=(X_DOOR1 + HD / 2, 0.245, 0.418), approach=(-1, 0, 0), close=(0, 1, 0),
                 type="pull_handle", joint="door_lift", action_dir=(0, 0, 1), open_at=0.30,
                 grip_width_m=HW, grip_depth_m=HD,
                 notes="black lift wedge at the door's lower left corner (seen from the front). Pinch across its "
                       "28 mm width, lift straight up 360 mm; ~25 N to start (6 N residual weight + pad friction). "
                       "Push down to close (pads hold it at any height). Both handles: same joint.")
    a.affordance(d, "handle_r", pos=(X_DOOR1 + HD / 2, -0.245, 0.418), approach=(-1, 0, 0), close=(0, 1, 0),
                 type="pull_handle", joint="door_lift", action_dir=(0, 0, 1), open_at=0.30,
                 grip_width_m=HW, grip_depth_m=HD, notes="right lift wedge, see handle_l")
    a.affordance(d, "close_push", pos=(X_DOOR1, 0, 0.80), approach=(-1, 0, 0), close=(0, 1, 0),
                 type="push_button", action_dir=(0, 0, -1),
                 notes="close (joint door_lift -> 0): push the raised door down at its face, ~15 N; hot surface "
                       "when running. No joint key: the harness pull test starts from the closed door; the close "
                       "push is exercised in validation_scenario (door_closed_heating_resumes)")

    # ================================================================== door hold (friction)
    # The real door stays wherever it is let go (CWF photos; counterbalanced arms + friction). Modelled as Coulomb
    # stick-slip friction on door_lift, run by the behaviour on the joint's own drive: drive = counterbalance spring
    # + a friction spring to an anchor the behaviour drags along beyond 1 mm of presliding, so the hold force
    # never exceeds DOOR_HOLD_N (2 pads x 20 N x mu 0.40, estimate). Until 2026-11-13 these were two 9.6 g spring
    # plunger pads (bodies) pressing the door's arm plates: under GPU dynamics a robot pinching the lift wedge then
    # launched the whole 152 kg furnace 7-19 cm (lab-world bisection on lab-robots' stage: pads off or pad/door
    # contact filtered = clean, pad damping / friction irrelevant), the light pad between the door and the case.
    S_ = Sdf.ValueTypeNames
    for nm, v, doc in (("door_hold_force_n", DOOR_HOLD_N, "door hold: Coulomb friction force on door_lift (N), "
                        "2 x 20 N x mu 0.40 (estimate); the behaviour runs it on door_lift's drive"),
                       ("door_hold_presliding_m", 0.001, "door hold: stick zone (m); beyond it the door slides at "
                        "the hold force (anchor dragged). 1 mm: the friction spring (16 kN/m) is soft enough that "
                        "the behaviour's one-step look-ahead errs by at most k v dt (~20 N for one step at 0.3 m/s; "
                        "0.2 mm = 80 kN/m threw a released door 30 cm on GPU) and stiff enough that a let-go door "
                        "springs back <= 1 mm (3 mm let it sag 6.5 mm)")):
        a.state_attr(nm, S_.Double, float(v), doc)

    # ================================================================== instrument switch (rocker)
    # round illuminated rocker in a 25 mm bezel (scan: top-left of the fascia, y -0.210, z 0.222)
    SWC = np.array([X_PANEL, -0.210, 0.222])
    XBZ = X_PANEL + 0.003                       # bezel front face (the paddle's stop surface)
    PH, PT, G = 0.011, 0.006, 0.0053            # paddle half-height, thickness, pivot-to-bezel gap
    p = 0.2                                     # contact angle: PT/2 cos p + PH sin p = G (Newton)
    for _ in range(50):
        p -= (PT / 2 * math.cos(p) + PH * math.sin(p) - G) / (-PT / 2 * math.sin(p) + PH * math.cos(p))
    phc = p
    piv = SWC + np.array([XBZ - X_PANEL + G, 0, 0])
    body.cylinder("switch_bezel", 0.0125, 0.003, (X_PANEL + 0.0015, SWC[1], SWC[2]), "black_plastic", axis="X",
                  mass=False, collision=False)
    bx(body, "switch_body", (X_PANEL - 0.012, SWC[1] - 0.010, SWC[2] - 0.0125), (XBZ, SWC[1] + 0.010, SWC[2] + 0.0125),
       "abs_plastic", visual=False, mass=False, collision=bool(XP_RK[2]))
    if not XP_RK[2]:
        body.cylinder("switch_bezel_c", 0.0125, 0.003, (X_PANEL + 0.0015, SWC[1], SWC[2]), "abs_plastic", axis="X",
                      mass=False, visual=False)
    Ry = lambda th: np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])  # noqa: E731
    rk = a.link("rocker", pos=piv)
    # authored at the OFF stop: rotated +phc about +Y = bottom pressed in ('O'), top ('I') out
    rk.box("paddle", (PT, 0.016, 2 * PH), piv, "abs_plastic", rot_deg=(0, math.degrees(phc), 0), visual=False)
    rk.box("paddle", (PT, 0.016, 2 * PH), piv, "black_plastic", rot_deg=(0, math.degrees(phc), 0), collision=False,
           mass=False)          # black rocker (scan); was the library-default grey (review A050)
    rk.box("mark_I", (0.0004, 0.002, 0.006), piv + Ry(phc) @ np.array([PT / 2, 0, 0.0055]), "case_white",
           rot_deg=(0, math.degrees(phc), 0), collision=False, mass=False)
    SNAP_K, SNAP_OFF = XP_RK[1], XP_SNAP_OFF          # N m/rad, rad beyond the stop the snap spring aims at
    a.revolute("rocker_pivot", body, rk, anchor=piv, axis="Y", stop=(-2 * phc, 0.0), damping=XP_RK[0],
               stiffness=SNAP_K, target=SNAP_OFF,
               notes=f"instrument switch rocker, +-{math.degrees(phc):.1f} deg about its pivot: 0 = OFF (bottom "
                     f"pressed, 'O'), {-2*math.degrees(phc):.1f} deg = ON (top 'I' pressed). Both ends are physical "
                     "stops (rear paddle corner on the switch body). Over-centre snap spring = angular drive k "
                     f"{SNAP_K} N m/rad aimed {SNAP_OFF} rad beyond the stop on the paddle's current side; the behaviour "
                     f"flips the drive target when the paddle crosses the centre ({SNAP_K*SNAP_OFF*1000:.0f} mN m hold "
                     "at the stop, ~5 N at the paddle edge to flip: estimates). Damping 0.02 N m s/rad = contact wipe "
                     "friction (estimate). maxAngularVelocity raised on this 2 g paddle and the keys: PhysX's default "
                     "angular-velocity clamp (a solver default, not hardware) otherwise freezes a body this light under "
                     "any push.",
               source="manual MEN-CWF1365-005 1.1 / 4.1 (instrument switch energises the control circuit and "
                      "controller); geometry estimate (round rocker in a 25 mm bezel, scan)")
    a.affordance(rk, "on", pos=piv + Ry(phc) @ np.array([PT / 2, 0, 0.007]), approach=(-1, 0, 0), close=(0, 1, 0),
                 type="toggle", joint="rocker_pivot", action_dir=(-1, 0, 0), open_at=-2 * phc,
                 grip_width_m=0.016, grip_depth_m=0.0,
                 notes="press the TOP half ('I') of the round instrument switch inward: ON (controller boots)")
    a.affordance(rk, "off", pos=piv + Ry(phc) @ np.array([PT / 2, 0, -0.007]), approach=(-1, 0, 0), close=(0, 1, 0),
                 type="toggle", action_dir=(-1, 0, 0), grip_width_m=0.016,
                 notes="press the BOTTOM half ('O') inward: OFF (joint rocker_pivot -> 0). Frame shown in the OFF "
                       "pose; when ON the bottom half stands 2.7 mm proud. No joint key: the harness pull test starts "
                       "from OFF; exercised in validation_scenario (switch_off)")

    # ================================================================== Carbolite 301 keys
    # key row 17 mm below the bezel centre (scan: 4 keys in a row under the display); left->right page, timer,
    # down, up (301 manual figure: arrow keys E at the right end of the row; page/timer order estimate)
    XB = X_PANEL + 0.010                      # bezel front face
    KZ = C3216[2] - 0.017
    STROKE = 0.0015
    bx(body, "keybar_top", (XB + 0.0025, C3216[1] - 0.022, KZ + 0.0025), (XB + 0.0055, C3216[1] + 0.022, KZ + 0.0055),
       "black_plastic", mass=False)
    bx(body, "keybar_bot", (XB + 0.0025, C3216[1] - 0.022, KZ - 0.0055), (XB + 0.0055, C3216[1] + 0.022, KZ - 0.0025),
       "black_plastic", mass=False)
    K_KEY, PRE, C_KEY = XP_KEY[0], XP_KEY[1], XP_KEY[2]
    KEY_NOTES = {"page": "PAGE key: home (PV) -> SP\"C -> SPrr -> timer time -> home; hold 1.5 s = setup menu",
                 "timer": "TIMER key: press = start the timer (also leaves HOLd); hold 1.5 s = pause / reset",
                 "down": "DOWN: decrease the shown parameter (keep pressed = repeat); on the home display shows SP; DOWN+UP held 1.5 s = HOLd",
                 "up": "UP: increase the shown parameter (keep pressed = repeat); on the home display shows SP; DOWN+UP held 1.5 s = HOLd"}
    for k, nm in enumerate(("page", "timer", "down", "up")):
        ky = C3216[1] + (-0.015 + 0.010 * k)
        kl = a.link(f"key_{nm}", pos=(XB + 0.003, ky, KZ))
        KM = "silicone_keypad"
        bx(kl, "flange", (XB + STROKE, ky - 0.004, KZ - 0.0045), (XB + 0.0025, ky + 0.004, KZ + 0.0045), KM,
           visual=False)
        bx(kl, "cap", (XB + 0.0024, ky - 0.0035, KZ - 0.002), (XB + 0.0055, ky + 0.0035, KZ + 0.002), KM)
        kl.mass_part("plunger_dome", 0.0005 * XP_KVAR.get(nm, {}).get("mm", 1.0), (XB + 0.002, ky, KZ), size=(0.004, 0.007, 0.007))
        a.prismatic(f"key_{nm}", body, kl, anchor=(XB + 0.003, ky, KZ), axis="X", stop=(-STROKE, 0.0),
                    stiffness=K_KEY, damping=C_KEY, target=PRE,
                    notes=f"spring-return key: flange held against the bezel bars (outer stop, authored pose) by the "
                          f"elastomer dome = linear drive k {K_KEY:g} N/m aimed {PRE*1000:.0f} mm out "
                          f"({K_KEY*PRE:.1f} N at rest, {K_KEY*(PRE+STROKE):.2f} N bottomed: a nearly constant-force "
                          "dome; a stiff short spring on the 0.7 g key is below the 240 Hz step's stable range); "
                          f"damping {C_KEY:g} N s/m = the elastomer dome's viscous loss (return {K_KEY*PRE/C_KEY*1000:.0f} mm/s, "
                          "1.5 mm in ~4 ms: estimate) so the gram key is overdamped and "
                          "never flies into a stop; silicone keypad material e 0.05 (no bounce off the stops); "
                          f"bottoms on the bezel face {STROKE*1000:.1f} mm in (inner stop)",
                    source="Carbolite 301 controller manual (MEN-301 1.2: Page, Timer, Up/Down keys); stroke/force estimates "
                           "(typical elastomer keypad)")
        st.GetPrimAtPath(f"/{a.id}/joints/key_{nm}").SetCustomDataByKey("exowatt:tol", 0.0003)
        a.affordance(kl, nm, pos=(XB + 0.0055, ky, KZ), approach=(-1, 0, 0), close=(0, 0, 1), type="push_button",
                     joint=f"key_{nm}", action_dir=(-1, 0, 0), open_at=XP_OPEN, grip_width_m=0.007, grip_depth_m=0.0,
                     notes=KEY_NOTES[nm] + ". 7 x 4 mm cap, 1.5 mm stroke, ~4-6 N.")
    a.affordance(body, "hold_chord", pos=(XB + 0.0055, C3216[1] + 0.010, KZ), approach=(-1, 0, 0), close=(0, 0, 1),
                 type="push_button", action_dir=(-1, 0, 0), grip_width_m=0.017,
                 notes="HOLd chord (301 manual 1.2.5): press DOWN and UP together (two fingertips, or one 17 mm pad "
                       "spanning both caps) and hold 1.5 s = enter HOLd (output off); again = leave HOLd. Behaviour "
                       "reads the two key joints.")
    for ln in ("rocker", "key_page", "key_timer", "key_down", "key_up"):
        pr = a.links[ln].prim if hasattr(a.links[ln], "prim") else st.GetPrimAtPath(f"/{a.id}/{ln}")
        if XP_KEY[3]:
            pr.CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)
        if XP_MAXW:
            pr.CreateAttribute("physxRigidBody:maxAngularVelocity", Sdf.ValueTypeNames.Float).Set(XP_MAXW)
        pr.GetAttribute("physxRigidBody:solverPositionIterationCount").Set(XP_ITER[0])
        pr.GetAttribute("physxRigidBody:solverVelocityIterationCount").Set(XP_ITER[1])
        if ln.startswith("brake_"):     # key recipe: 64 position iterations, CCD off on the pads
            pr.GetAttribute("physxRigidBody:solverPositionIterationCount").Set(64)
            pr.GetAttribute("physxRigidBody:enableCCD").Set(False)
        if XP_KEY[4]:
            from pxr import Usd as _U, UsdPhysics as _P
            for c in _U.PrimRange(pr):
                if c.HasAPI(_P.CollisionAPI):
                    c.AddAppliedSchema("PhysxCollisionAPI")
                    c.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(XP_KEY[4])
                    c.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
    for nm, kv in XP_KVAR.items():          # scratch experiments only
        pr = st.GetPrimAtPath(f"/{a.id}/key_{nm}")
        if "ccd" in kv:
            pr.CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(bool(kv["ccd"]))
        if "piter" in kv:
            pr.GetAttribute("physxRigidBody:solverPositionIterationCount").Set(int(kv["piter"]))
        if "viter" in kv:
            pr.GetAttribute("physxRigidBody:solverVelocityIterationCount").Set(int(kv["viter"]))
        if "mdv" in kv:
            pr.CreateAttribute("physxRigidBody:maxDepenetrationVelocity", Sdf.ValueTypeNames.Float).Set(float(kv["mdv"]))
    XP_ALLCO = CONTACT_OFFSET
    if XP_ALLCO:
        from pxr import UsdPhysics as _P
        scope = [f"/{a.id}/{n}" for n in ("key_page", "key_timer", "key_down", "key_up")] + \
            [f"/{a.id}/body/collision/{n}" for n in ("ctrl3216_bezel", "keybar_top", "keybar_bot")]
        for c in st.Traverse():
            if c.HasAPI(_P.CollisionAPI) and any(str(c.GetPath()).startswith(sc) for sc in scope):
                c.AddAppliedSchema("PhysxCollisionAPI")
                c.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(XP_ALLCO)
                c.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
    for nm, kv in XP_KVAR.items():          # scratch experiments only: per-key contact offsets
        if "co" in kv:
            from pxr import Usd as _U, UsdPhysics as _P
            for c in _U.PrimRange(st.GetPrimAtPath(f"/{a.id}/key_{nm}")):
                if c.HasAPI(_P.CollisionAPI):
                    c.AddAppliedSchema("PhysxCollisionAPI")
                    c.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(float(kv["co"]))
                    c.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(float(kv.get("ro", 0.0)))
    # ================================================================== hearth / boat place sites
    a.affordance(body, "hearth_centre", pos=(CH_X0 + CH_D / 2, 0, CH_Z0), approach=(0, 0, -1), close=(0, 1, 0),
                 type="place_site", notes=f"alumina hearth, z {CH_Z0:.3f} (bench +{CH_Z0:.3f} m); chamber "
                 f"{CH_W*1000:.0f} W x {CH_H*1000:.0f} H x {CH_D*1000:.0f} D mm; enter through the door opening "
                 "(door raised >= 0.30 m): reach horizontally along -x")
    a.affordance(body, "hearth_front", pos=(CH_X1 - 0.12, 0, CH_Z0), approach=(0, 0, -1), close=(0, 1, 0),
                 type="place_site", notes="hearth place site 120 mm inside the chamber mouth on the centreline (a single "
                 "alumina_boat_crucible or a hearth plate centred here; for two boats use boat_front_l / _r); uniform "
                 "+-5 C zone is 178x288x455 mm around the chamber centre")

    # MSE PRO JA1200 alumina boat crucibles (100 x 100 x 30 mm, assets/equipment/alumina_boat_crucible): two fit
    # side by side on the hearth front (20 mm gap, 74 mm to each side wall)
    for nm, y in (("l", 0.060), ("r", -0.060)):
        a.affordance(body, f"boat_front_{nm}", pos=(CH_X1 - 0.120, y, CH_Z0), approach=(0, 0, -1), close=(0, 1, 0),
                     type="place_site",
                     notes=f"alumina_boat_crucible place site ({'left' if y > 0 else 'right'} seen from the front): the "
                           "boat's origin (bottom-face centre) goes here, yaw 0 (boat sides along the furnace x / y), boat "
                           f"spans x CH_X1-0.170..CH_X1-0.070 (70 mm behind the mouth), y {y-0.05:+.3f}..{y+0.05:+.3f}. "
                           "Door raised >= 0.30 m (opening 278 mm high; boat 30 mm + gripper above it)")
    # ================================================================== state (machine)
    S = Sdf.ValueTypeNames
    a.state_attr("power", S.Bool, False, "instrument switch ON (control circuit energised); behaviour output")
    a.state_attr("setpoint_c", S.Double, 25.0, "301 setpoint SP\"C (C). Page -> SP\"C then Up/Down change it; writing "
                 "the attribute is a simulation shortcut")
    a.state_attr("working_setpoint_c", S.Double, 25.0, "working setpoint after the SPrr ramp (C)")
    a.state_attr("ramp_rate_c_per_min", S.Double, 0.0, "301 SPrr (C/min), 0 = OFF (heat as fast as possible)")
    a.state_attr("timer_min", S.Double, 0.0, "301 timer time (min), 0 = OFF")
    a.state_attr("timer_type", S.String, "t1", "301 t.typ: t1 (wait for SP, count, then elements off) | t2 | t3 | t4 | t5 "
                 "(factory setting not known: t1 assumed)")
    a.state_attr("timer_state", S.String, "idle", "idle | wait | count | paused | end")
    a.state_attr("timer_left_min", S.Double, 0.0, "timer time remaining (min)")
    a.state_attr("chamber_temp_c", S.Double, 25.0, "chamber (type R thermocouple) temperature C")
    a.state_attr("output_pct", S.Double, 0.0, "controller output (% of max power)")
    a.state_attr("element_power_w", S.Double, 0.0, "electrical power into the elements (W)")
    a.state_attr("heating", S.Bool, False, "elements energised (heat light / 301 output indicator)")
    a.state_attr("door_open", S.Bool, False, "door lifted > 5 mm: safety switch open, elements isolated")
    a.state_attr("program_state", S.String, "off", "off | control | hold | end | ot_trip")
    a.state_attr("running", S.Bool, False, "controller is controlling (program_state == control)")
    a.state_attr("ot_setpoint_c", S.Double, 1315.0, "132 over-temperature trip (C); estimate: 15 C above the 1300 C max")
    a.state_attr("ot_tripped", S.Bool, False, "132 over-temperature latched (reset: command ot_reset once below the trip)")
    a.state_attr("ambient_c", S.Double, 25.0, "room temperature (C)")
    a.state_attr("time_scale", S.Double, 1.0, "thermal clock multiplier (validation / fast-forward); 1 = real time")
    a.state_attr("sample_temp_c", S.Double, 25.0, "hottest densetone in the chamber (C), lumped model")
    a.state_attr("sample_count", S.Int, 0, "densetones inside the chamber")
    a.state_attr("display", S.String, "", "301 display (PV on the home display, HOLd / End / Ott, or the menu item)")
    a.state_attr("command", S.String, "", "write hold | run | timer_start | timer_reset | ot_reset; cleared when handled")

    # body mass = catalogue weight - moving links
    movers = 0.0
    for lk in a.links.values():
        if lk.name != "body":
            movers += lk.mass_props()[0]
    m_body = MASS_TOTAL - movers - sum(p.mass for p in body.parts)
    body.mass_part("case_insulation_controls", m_body, (-0.02, 0, 0.40), size=(EXT_D, EXT_W, EXT_H))
    a.save(dims_m=(EXT_D, EXT_W, EXT_H), extra=dict(
        lab_pose=dict(translate=list(LAB_ORIGIN), yaw_deg=0.0, sits_on="bench_mobile_3"),
        chamber_m=dict(x=[CH_X0, CH_X1], y=[-CH_Y, CH_Y], z=[CH_Z0, CH_Z1]),
        datasheet=dict(max_temp_c=T_MAX, max_continuous_c=T_MAX_CONT, heat_up_min_to_1200=HEAT_UP_MIN, max_power_w=P_MAX_W,
                       volume_l=65, weight_kg=MASS_TOTAL, thermocouple="R"),
        behavior="behavior_furnace_carbolite.py"))
    print(f"door mass {m_door:.2f} kg, weight {W_door:.1f} N; rocker stop {math.degrees(phc):.2f} deg")


if __name__ == "__main__":
    main()
