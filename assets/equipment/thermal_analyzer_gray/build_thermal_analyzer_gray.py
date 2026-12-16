#!/usr/bin/env python3
"""thermal_analyzer_gray: Thermtest MP-1 thermal-conductivity meter (TPS method) + a two-sided TPS sample
holder for the cut-in-half densetone, as one placeable bench-top assembly.

Identification (see README): Thermtest logo + touchscreen on the grey instrument on the north bench
(scan), catalogue parts (STF-1000 + Advanced MP-1 with TPS, TPS slab module, powder cell), Thermtest lab testing
(Denstone hemisphere samples).

Asset frame: origin = centre of the MP-1 footprint on the bench top, +X = operating front (touchscreen;
lab -y in the scan -> lab-world yaw -90 deg), +Y = lab +x, +Z up.

Links (siblings, plain USD joints, collision end stops, no limits):
  body        MP-1 housing (free rigid body resting on the bench)
  holder      sample-holder frame (free rigid body standing on the MP-1 top, scan tray position)
  sensor_arm  TPS sensor on its clip arm, revolute about +X at the holder's right post (flip up to load)
  head        dead-weight pressure head, prismatic along +Z on the two posts (lift, load, lower)

  uv run python assets/equipment/thermal_analyzer_gray/build_thermal_analyzer_gray.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_lib"))
import materials as M  # noqa: E402
from eqkit import Asset  # noqa: E402
from pxr import Sdf  # noqa: E402

ID = "thermal_analyzer_gray"


def alias(name, base, **kw):
    """Local visual alias of a library material (same physics + sources, other colour)."""
    d = dict(M.get(base))
    d.update(kw)
    d["notes"] = (d.get("notes", "") + f" [alias of {base}: colour from the scan]").strip()
    M.MATERIALS[name] = d


# ----------------------------------------------------------------------------------- materials
alias("mp1_light", "steel_powdercoat", color=(0.70, 0.71, 0.72), rough=0.5)     # scan #b4b5b8-ish top/sides
# dark front panel: linear albedo from the scan (panel sRGB 80-125, violet-grey cast, mean ~#5f5c66 under the room
# lights vs the old 0.22 rendering ~157 in the same frame: room-cleanup review 2026-11-12)
alias("mp1_dark", "steel_powdercoat", color=(0.075, 0.072, 0.085), rough=0.45)
alias("screen_glass", "glass", color=(0.10, 0.16, 0.32), rough=0.1)             # touchscreen (blue UI)
alias("bezel_light", "abs_plastic", color=(0.52, 0.52, 0.51), rough=0.5)        # scan bezel sRGB ~183 (was 0.78: ~223)
alias("knob_black", "abs_plastic", color=(0.035, 0.035, 0.037), rough=0.5)      # head knob: black phenolic knob (review A051)
M.MATERIALS["kapton_sensor"] = dict(
    density=1420.0, mu_s=0.35, mu_d=0.3, e=0.3, fcomb="average", rcomb="min",
    color=(0.80, 0.45, 0.08), rough=0.3, metal=0.0, src=["ASM", "EST"],
    notes="Kapton (polyimide) film 1420 kg/m3 (DuPont Kapton HN data sheet); TPS sensor = nickel double "
          "spiral between Kapton layers (Thermtest MP-1 page). Friction: polymer film on ceramic, estimate")
M.MATERIALS["ptfe_pad"] = dict(
    density=2200.0, mu_s=0.10, mu_d=0.08, e=0.3, fcomb="average", rcomb="min",
    color=(0.93, 0.93, 0.92), rough=0.6, metal=0.0, src=["ASM", "ETB"],
    notes="PTFE 2150-2200 kg/m3 (ASM); PTFE-steel 0.04-0.2 (ETB)")

# ----------------------------------------------------------------------------------- dimensions
# MP-1 housing, measured from the scan (tools/scanmeasure.py + z-slices, see README):
#   lab x 0.065..0.47 (width 0.40), lab y 3.75..4.20 (depth 0.45), bench top ~0.873, top ~1.122 (0.25)
D, W, H = 0.45, 0.40, 0.25
BAND_H = 0.085            # light-grey lower front band (scan render gray_f)
SLOPE_X = 0.12            # x where the sloped dark front panel meets the top (set back ~0.105 m)
MP1_MASS = 9.0            # ESTIMATE (no Thermtest spec reachable): bench-top TPS meters 8-13 kg

# Sample holder (generic two-sided TPS holder, NOT visible in the scan: see README)
HB = (0.12, 0.13, 0.012)  # base plate x, y, t (aluminium)
HOLDER_POS = (-0.07, 0.08)  # on the MP-1 top, scan tray position (lab ~0.35, 4.05)
POST_Y = 0.058            # posts at y = +-POST_Y, x = 0: 106 mm clear between them, so a bulk-module sample up to
                          # 100 x 100 mm fits (TPS bulk module)
POST_R = 0.005
# POST_TOP / CROSS_Z: set below from the 50 mm sample height (two-sided stack of 2 x 50 mm)
SEAT_H = 0.020            # seat cylinder on the base plate
SEAT_R = 0.020
RING_RI, RING_RO, RING_H, RING_N = 0.009, 0.014, 0.005, 12
R_HEMI = 0.014            # densetone default d25 = 28.0 mm measured (scan 27-29 mm, measured) -> 14 mm hemisphere
SENS_T = 0.0012           # sensor collider thickness (real film ~0.1 mm; chamfered proxy, see README)
SENS_R = 0.011            # sensor disc radius (Kapton disc around a 6.4 mm-radius nickel spiral)
SENS_RB = 0.0075          # bottom-face radius of the chamfered collider (lead-in ramp onto the sample)
FLOAT_UP = 0.0034         # sensor float travel above its hanging (down) stop
HEAD_PLATE = (0.030, 0.060, 0.012)   # y +-0.030: clears the flipped-up sensor arm at y 0.036
PAD_H = 0.006
HEAD_EXTRA_KG = 0.45      # steel weight disc on the head (dead weight sets the clamp force)
# head rod bushing friction: Coulomb stick-slip on head_slide's own drive, run by the behaviour
# (assets/equipment/_lib/coulomb.py). 1.5 N (estimate: greased rod in the crossbar bushing), 1 mm presliding.
# GPU guide-friction fix (2026-11-13): until then 3 N s/m drive damping, which GPU PhysX ignores on this
# maximal-coordinate joint (frictionless rod on GPU).
HEAD_FRICTION_N = 1.5
HEAD_PRESLIDING_M = 0.001
# pre-sliding (stick) damping: 0 (c > 0: bodies never sleep, rest check fails; c 46 made the GPU head jump past its up
# stop in the composed lab; lab-world 2026-11-13). Kept as an attr for tuning
HEAD_STICK_DAMPING = 0.0

Z0 = H                    # holder base bottom = MP-1 top
z_seat_top = HB[2] + SEAT_H
z_ring_top = z_seat_top + RING_H
z_pole = z_ring_top - (R_HEMI - math.sqrt(R_HEMI**2 - RING_RI**2))     # lower hemisphere pole
z_flat = z_pole + R_HEMI                                                # lower flat face (up)
SENS_GAP = -0.0008      # hanging sensor bottom vs the nominal lower flat face (floats up onto it; 0.8 mm below so
                        # a faceted / sanded half that seats up to ~0.7 mm low still lifts the sensor)
z_sb = z_flat + SENS_GAP                                                # sensor bottom (hanging)
z_sens = z_sb + SENS_T / 2
z_upper_dome = z_flat + SENS_GAP + SENS_T + R_HEMI                                 # top of the upper hemisphere
COLLAR_TOP = z_sb + SENS_T + 0.005 + PAD_H   # head plate bottom at q=0 (rod collar on the crossbar, pad 5 mm over the hanging sensor)

SAMPLE_MAX_H = 0.050    # bulk module: samples up to 100 x 100 x 50 mm (two-sided: two pieces of up to 50 mm)
# crossbar low enough to be the head's up stop, high enough that the lifted pad clears a 2 x 50 mm stack on the
# seat (+ sensor + 2 mm): weight disc top (pad bottom + PAD_H + plate + 16 mm disc) meets the crossbar
_pad_need = z_seat_top + 2 * SAMPLE_MAX_H + SENS_T + 0.002
CROSS_Z = (round(_pad_need + PAD_H + HEAD_PLATE[2] + 0.016, 4), round(_pad_need + PAD_H + HEAD_PLATE[2] + 0.028, 4))
POST_TOP = CROSS_Z[0]


def H_(x, y, z):
    """holder frame -> asset frame"""
    return (HOLDER_POS[0] + x, HOLDER_POS[1] + y, Z0 + z)


def prism_mesh():
    """MP-1 housing side profile (x-z) extruded along y: lower band + sloped front + flat top."""
    P = [(-D / 2, 0), (D / 2, 0), (D / 2, BAND_H), (SLOPE_X, H), (-D / 2, H)]
    V = [(x, y, z) for (x, z) in P for y in (-W / 2, W / 2)]
    n = len(P)
    F = []
    for i in range(n):
        j = (i + 1) % n
        a, b, c, d = 2 * i, 2 * i + 1, 2 * j, 2 * j + 1
        F += [(a, c, d), (a, d, b)]
    # caps (convex polygon fan), outward normals -y (even idx) and +y (odd idx)
    for k in range(1, n - 1):
        F.append((0, 2 * (k + 1), 2 * k))
        F.append((1, 2 * k + 1, 2 * (k + 1) + 1))
    V, F = np.array(V, float), np.array(F, int)
    import trimesh
    tm = trimesh.Trimesh(V, F, process=False)
    if tm.volume < 0:
        F = F[:, ::-1]
    tm = trimesh.Trimesh(V, F, process=False)
    assert tm.is_watertight and tm.volume > 0
    return V, F


def main():
    a = Asset(ID, name="Thermtest MP-1 TPS thermal-conductivity meter with two-sided TPS sample holder",
              make="Thermtest Inc. (Hanwell NB, Canada)", model="MP-1 (Advanced) with TPS method",
              identified="confirmed", custom_or_off_the_shelf="mixed",
              sources=[
                  "Scaniverse scan 2026-11-11: Thermtest 'Th..' logo + 'M' on the front panel, colour touchscreen "
                  "in a light bezel on the sloped dark front, grey housing; bbox lab x 0.065..0.47, y 3.75..4.20, "
                  "z 0.873..1.122 (scanmeasure + z-slices, README)",
                  "catalogue parts: Thermtest STF 1000 Split Tube Furnace stage with the Advanced MP-1 with TPS "
                  "Method; TPS Module Slab incl. SS 304 verification materials; TPS Cell Small Particle Powder",
                  "Thermtest lab testing: TPS testing of 'thermal storage sphere ... 25 mm sphere, cut in "
                  "half, high points sanded so sample will sit flat and not roll' (the densetone hemispheres)",
                  "thermtest.com/mp-1 (archived copy 2024): TPS double-spiral nickel sensor between Kapton, two-sided "
                  "(sample above and below the sensor) or single-sided; measurement time 0.25-2560 s; ISO 22007-2",
                  "Thermtest MP-1 kit (catalogue part): MP-1 "
                  "controller (touch screen, 4-channel sensor switch); TPS BULK module: one 6.4 mm sensor, RT sensor "
                  "adaptor, sample holder for samples up to 100 x 100 x 50 mm, RT sample stand lid, SS316 verification "
                  "material, XPS insulation; 10 TPS-M-DS mica sensors (6.6 mm radius); Macor HT sensor adaptor (750 C)",
                  "Thermtest lab report: Denstone 57 Sphere C k = 1.09 W/m.K at 23 C, sensor 3336M "
                  "6.4 mm, 10 s at 0.127 W (measured)"],
              notes="MP-1 housing measured from the scan; mass and the sample holder are estimates (README)")

    # ---------------------------------------------------------------------------- MP-1 body
    body = a.link("body")
    V, F = prism_mesh()
    body.mesh("housing", V, F, "mp1_light", mass=False)
    body.mass_part("mp1_internal", MP1_MASS, (-0.03, 0, 0.09), size=(D * 0.8, W * 0.8, H * 0.6))
    # dark sloped front panel + touchscreen (visual quads on the slope)
    sl = np.array([SLOPE_X - D / 2, 0, H - BAND_H])
    L = float(np.linalg.norm(sl))
    n = np.array([(H - BAND_H), 0, (D / 2 - SLOPE_X)]) / L          # outward normal of the slope
    up = -sl / L * -1                                                # along the slope, upwards
    up = np.array([SLOPE_X - D / 2, 0, H - BAND_H]) / L
    mid = np.array([(D / 2 + SLOPE_X) / 2, 0, (BAND_H + H) / 2])
    body.quad("front_panel", tuple(mid + n * 0.0008), (W - 0.004, L - 0.004), tuple(n), "mp1_dark", up=tuple(up))
    scr_c = mid + n * 0.0016 + np.array([0, -0.10, 0])
    body.quad("screen_bezel", tuple(scr_c), (0.175, 0.115), tuple(n), "bezel_light", up=tuple(up))
    body.quad("screen", tuple(scr_c + n * 0.0008), (0.155, 0.090), tuple(n), "screen_glass", up=tuple(up))
    # sensor connector on the lower front band (cable in the scan at lab x ~0.36 -> asset y +0.09)
    body.cylinder("sensor_connector", 0.009, 0.02, (D / 2 + 0.01, 0.09, 0.045), "steel_bare", axis="X",
                  collision=False, mass=False)
    # ---------------------------------------------------------------------------- holder frame
    hold = a.link("holder", pos=H_(0, 0, 0))
    hold.box("base", HB, H_(0, 0, HB[2] / 2), "stainless_304")   # heavy steel base: stable stand
    hold.cylinder("seat", SEAT_R, SEAT_H, H_(0, 0, HB[2] + SEAT_H / 2), "aluminium_6063")
    # cup ring: 12 radial blocks (convex primitives) = conical-ish seat for the dome-down lower piece
    rc = (RING_RI + RING_RO) / 2
    tw = 2 * math.pi * rc / RING_N * 0.95
    for i in range(RING_N):
        ang = 2 * math.pi * i / RING_N
        hold.box(f"ring_{i:02d}", (RING_RO - RING_RI, tw, RING_H),
                 H_(rc * math.cos(ang), rc * math.sin(ang), z_seat_top + RING_H / 2), "ptfe_pad",
                 rot_deg=(0, 0, math.degrees(ang)))
    for sy in (-1, 1):
        hold.cylinder(f"post_{'l' if sy > 0 else 'r'}", POST_R, POST_TOP - HB[2],
                      H_(0, sy * POST_Y, HB[2] + (POST_TOP - HB[2]) / 2), "stainless_304")
    # crossbar (head up-stop), split around the head rod (12 mm slot)
    cz = (CROSS_Z[0] + CROSS_Z[1]) / 2
    for sy in (-1, 1):
        y0, y1 = 0.006, POST_Y + 0.01
        hold.box(f"cross_{'l' if sy > 0 else 'r'}", (0.03, y1 - y0, CROSS_Z[1] - CROSS_Z[0]),
                 H_(0, sy * (y0 + y1) / 2, cz), "aluminium_6063")
    for sx in (-1, 1):   # front/back bridges of the slot (rod passes between them)
        hold.box(f"cross_bridge_{'f' if sx > 0 else 'b'}", (0.0085, 0.012, CROSS_Z[1] - CROSS_Z[0]),
                 H_(sx * (0.015 - 0.0085 / 2), 0, cz), "aluminium_6063")
    # TPS sensor on a swing arm: a carrier swings about a vertical pin beside the +y post, from "in" (pointing
    # -y, sensor on the seat axis) to "out" (pointing -x, behind the sample) to load the lower piece. The sensor
    # (disc + lead strip + clamp block) floats vertically in the carrier's fork (prismatic Z, hanging on the
    # lower fork bar by its own weight): it lies on the lower flat face whatever its tilt and is pressed by the
    # upper piece + head. The disc collider is chamfered so that swinging in it rides up onto the flat face.
    PY = POST_Y - 0.009                                    # pivot (holder frame), 4 mm clear of the post
    YC = (PY - 0.016, PY - 0.010)                          # clamp block / fork span along y
    zc0, zc1 = z_sb + 0.0002, z_sb + 0.0022                # clamp block z (hanging)
    zl1 = zc0                                              # fork lower bar top (hanging stop)
    zu0 = zc1 + FLOAT_UP                                   # fork upper bar bottom (float-up stop)
    piv = H_(0.0, PY, (zl1 - 0.002 + zu0 + 0.002) / 2)
    car = a.link("sensor_arm", pos=piv)
    car.cylinder("hub", 0.0035, (zu0 + 0.002) - (zl1 - 0.002), H_(0, PY, (zl1 - 0.002 + zu0 + 0.002) / 2),
                 "aluminium_6063")
    fy0, fy1 = YC[0] - 0.001, PY
    car.box("fork_lower", (0.006, fy1 - fy0, 0.002), H_(0, (fy0 + fy1) / 2, zl1 - 0.001), "aluminium_6063")
    car.box("fork_upper", (0.006, fy1 - fy0, 0.002), H_(0, (fy0 + fy1) / 2, zu0 + 0.001), "aluminium_6063")
    # swing lever (2026-11-13, lab-robots P8 / overseer option A): the holder is generic and not photographed, and no
    # source shows the real holder's mechanism; RT TPS holders are typically swung by a small lever or knob on the arm,
    # so one is added for operability (not photographed). A 30 x 3.5 x 2 mm aluminium lever on a cap above the hub,
    # 20 deg off the front (+x) toward the +y post at 'in', 1.0 mm above the stop-pin tops (it passes over them) and
    # 2.1 mm under the resting head plate (it passes under the plate's edge near 'out'; a 3 mm lever 0.6 mm under it
    # dragged the swing), with an 8 mm knob (peg) hanging from its tip at fork height (an upward knob hit the resting
    # head plate at -80 deg); it stays 1.7 mm clear of post_l and 5.9 mm clear of the lower hemisphere over the travel
    LEV_A, LEV_L, LEV_W, LEV_T = math.radians(20.0), 0.030, 0.0035, 0.002
    zlv = zu0 + 0.0025                                     # lever bottom: 1.0 mm above the stop-pin tops (zu0 + 1.5 mm)
    car.cylinder("hub_cap", 0.0035, (zlv + LEV_T) - (zu0 + 0.002), H_(0, PY, (zu0 + 0.002 + zlv + LEV_T) / 2),
                 "aluminium_6063")
    ca, sa = math.cos(LEV_A), math.sin(LEV_A)
    car.box("lever", (LEV_L, LEV_W, LEV_T), H_(LEV_L / 2 * ca, PY + LEV_L / 2 * sa, zlv + LEV_T / 2), "aluminium_6063",
            rot_deg=(0, 0, math.degrees(LEV_A)))
    tip = (LEV_L * ca, PY + LEV_L * sa)
    car.cylinder("lever_knob", 0.003, 0.008, H_(tip[0], tip[1], zlv - 0.004), "abs_plastic")
    pin_h = (zl1 - 0.002) - 0.0005 - HB[2]
    hold.cylinder("pivot_pedestal", 0.004, pin_h, H_(0.0, PY, HB[2] + pin_h / 2), "stainless_304")

    sen = a.link("sensor", pos=H_(0, 0, z_sb))
    # chamfered disc: convex frustum, bottom radius SENS_RB, top radius SENS_R
    nseg = 32
    V = []
    for zz, rr in ((0.0, SENS_RB), (SENS_T, SENS_R)):
        for k in range(nseg):
            ang = 2 * math.pi * k / nseg
            V.append((rr * math.cos(ang), rr * math.sin(ang), zz))
    F = []
    for k in range(nseg):
        k2 = (k + 1) % nseg
        F += [(k, k2, nseg + k2), (k, nseg + k2, nseg + k)]
    for k in range(1, nseg - 1):
        F.append((0, k + 1, k))
        F.append((nseg, nseg + k, nseg + k + 1))
    sen.mesh("sensor_disc", np.array(V), np.array(F), "kapton_sensor", center=H_(0, 0, z_sb))
    sen.box("lead_strip", (0.006, YC[0] - 0.006, 0.0005), H_(0, (YC[0] + 0.006) / 2, z_sb + SENS_T - 0.00025),
            "kapton_sensor")
    sen.box("clamp_block", (0.006, YC[1] - YC[0], zc1 - zc0), H_(0, sum(YC) / 2, (zc0 + zc1) / 2), "stainless_304")
    a.prismatic("sensor_float", car, sen, anchor=H_(0, 0, z_sb), axis="Z", stop=(0.0, FLOAT_UP), damping=0.05,
                rest_free=False,
                notes="TPS sensor floating in the swing arm's fork (0 = hanging on the lower fork bar; + = lifted "
                      "by the lower sample's flat face). Physical stops: clamp block on the lower / upper fork bar. Damping "
                      "0.05 N s/m = bending of the sensor lead cable / Kapton strain relief (estimate)",
                source="generic two-sided TPS holder (README)")

    # stop pins (slim posts from the base plate up to the fork plane): "in" pin on the +x side of the fork,
    # "out" pin where the swung-out sensor disc lands; contact angles found numerically below
    PIN_R = 0.002
    # 'in' detent (spring ball plunger in the pedestal clicking into a V-notch of the hub at q = 0; generic holder,
    # estimate): centres the arm at its 'in' position (sensor on the seat axis) against jolts (the free 2 g arm turned
    # -0.95 deg in the 0.5 mm placement drop). Modelled as a centring spring k within +-DET_ZONE of the notch
    # (k x zone = 1.0 mN m to click out = ~0.17 N at the tab), zero outside (behaviour script)
    DET_K, DET_ZONE = 0.02, math.radians(3.0)
    pts = []
    for dx in np.linspace(-0.003, 0.003, 5):
        for yy in np.linspace(YC[0] - 0.001, PY, 20):
            pts.append((dx, yy - PY))
        for yy in np.linspace(0.0, YC[0], 20):
            pts.append((dx, yy - PY))
    for ang in np.linspace(0, 2 * math.pi, 96, endpoint=False):
        pts.append((SENS_R * math.cos(ang), SENS_R * math.sin(ang) - PY))
    for ang in np.linspace(0, 2 * math.pi, 24, endpoint=False):
        pts.append((0.0035 * math.cos(ang), 0.0035 * math.sin(ang)))
    pts = np.array(pts)

    def contact(pin, qs):
        for q in qs:
            c, s_ = math.cos(q), math.sin(q)
            x = pts[:, 0] * c - pts[:, 1] * s_
            y = pts[:, 0] * s_ + pts[:, 1] * c + PY
            if np.any(np.hypot(x - pin[0], y - pin[1]) < PIN_R):
                return q
        return None
    pins = {"in": (0.003 + PIN_R + 0.0001, PY - 0.010), "out": (-0.012, PY + 0.003 + PIN_R + 0.0001)}
    q_in = contact(pins["in"], np.arange(0.0, 0.5, 0.0005))
    q_out = contact(pins["out"], np.arange(0.0, -2.5, -0.0005))
    assert q_in is not None and q_out is not None and q_in < 0.03 and -1.75 < q_out < -1.5, (q_in, q_out)
    for k, (px, py) in pins.items():
        hgt = zu0 + 0.0015 - HB[2]
        hold.cylinder(f"stop_pin_{k}", PIN_R, hgt, H_(px, py, HB[2] + hgt / 2), "stainless_304")
    a.revolute("sensor_hinge", hold, car, anchor=piv, axis="Z", stop=(round(float(q_out), 4), round(float(q_in), 4)),
               damping=0.002, stiffness=DET_K, target=0.0,
               notes="TPS sensor swing arm about a vertical pin (negative = swing out to the back, -x). Physical "
                     f"stops: {q_in:.4f} rad = fork on the 'in' pin (sensor centred on the seat axis); {q_out:.3f} "
                     "rad = fork/disc on the 'out' pin. Damping = pin friction (estimate). Drive = the spring ball "
                     f"detent that centres the arm in its 'in' notch at q = 0: {DET_K} N m/rad toward 0, engaged only "
                     f"within {math.degrees(DET_ZONE):.0f} deg of it ({DET_K * DET_ZONE * 1000:.1f} mN m to click out; "
                     "behavior_thermal_analyzer_gray.py zeroes the stiffness outside that zone, so the arm stays where "
                     "it is swung out to). Estimates",
               source="generic two-sided TPS holder design (README); sensor geometry Thermtest MP-1 page")
    arm = car
    z_sens = z_sb + SENS_T / 2   # (hanging) for the affordances below

    # ---------------------------------------------------------------------------- dead-weight head
    head_z0 = COLLAR_TOP                     # head plate bottom when resting on the collars
    head = a.link("head", pos=H_(0, 0, head_z0))
    hp = HEAD_PLATE
    head.box("plate", hp, H_(0, 0, head_z0 + hp[2] / 2), "stainless_304")
    # pad under the plate centre: bottom of the PTFE pad meets the upper dome
    pad_h = PAD_H
    pad_bottom_rest = head_z0 - pad_h
    head.cylinder("pad", 0.010, pad_h, H_(0, 0, head_z0 - pad_h / 2), "ptfe_pad")
    rod_top = CROSS_Z[1] + 0.05
    head.cylinder("rod", 0.004, rod_top - (head_z0 + hp[2]), H_(0, 0, (head_z0 + hp[2] + rod_top) / 2),
                  "stainless_304")
    head.cylinder("weight", 0.020, 0.016, H_(0, 0, head_z0 + hp[2] + 0.008), "steel_bare", mass=False)
    head.mass_part("weight_disc", HEAD_EXTRA_KG, H_(0, 0, head_z0 + hp[2] + 0.008), size=(0.044, 0.044, 0.016))
    head.cylinder("knob", 0.0125, 0.020, H_(0, 0, rod_top + 0.010), "knob_black")
    # down stop: shaft collar on the rod resting on the crossbar top (no sample: pad 4 mm over the sensor)
    head.cylinder("rod_collar", 0.009, 0.008, H_(0, 0, CROSS_Z[1] + 0.004), "stainless_304")
    # pad bottom must sit 4 mm above the sensor top with no sample, and 12.7 mm (dome) with one
    head_up = CROSS_Z[0] - (head_z0 + hp[2] + 0.016)    # weight disc top meets the crossbar (up stop)
    jh = a.prismatic("head_slide", hold, head, anchor=H_(0, 0, head_z0), axis="Z", stop=(0.0, head_up),
                     damping=0.0,
                     notes="dead-weight pressure head, rod guided in the crossbar slot. Physical stops: down = rod "
                           "collar on the crossbar (no sample: pad 4 mm above the sensor), up = weight disc under the crossbar. "
                           "With a sample the head rests on the upper hemisphere's dome: clamp force = head weight "
                           f"(+- up to the {HEAD_FRICTION_N} N rod friction while it sticks). Greased rod in the crossbar "
                           f"bushing = Coulomb stick-slip {HEAD_FRICTION_N} N on this drive, run by the behaviour "
                           "(exowatt:head_slide_friction_n, estimate); was 3 N s/m damping, which GPU PhysX ignores. "
                           "exowatt.tol 4 mm: the head falling freely onto the collar (~1.1 m/s, 4.6 mm per step) "
                           "dips 3.3 mm into it for one contact transient, settling to 0 within 0.12 s",
                     source="generic holder (README)")
    # the (zero) drive the behaviour's CoulombJoint writes every physics step: authored, so no schema change in sim
    from pxr import UsdPhysics as _UP
    dh = _UP.DriveAPI.Apply(jh.GetPrim(), "linear")
    dh.CreateTypeAttr("force")
    dh.CreateStiffnessAttr(0.0)
    dh.CreateDampingAttr(0.0)
    dh.CreateTargetPositionAttr(0.0)
    dh.CreateTargetVelocityAttr(0.0)
    _cd = dict(jh.GetPrim().GetCustomDataByKey("exowatt") or {})
    _cd["coulomb_friction"] = HEAD_FRICTION_N           # the push the validation harness must beat (N)
    # travel tolerance 4 mm (default 2): in the harness 'lo' phase the governor stops pushing above 0.25 m/s and the
    # head falls the ~82 mm onto the rod collar under weight 7.0 N - friction 1.5 N, ~1.1 m/s = 4.6 mm per 240 Hz step;
    # the collar contact lets it in 3.2 / 3.3 mm (CPU / GPU) for one transient and it settles to 0.0 mm within 0.12 s
    # (2026-11-13; was 0.5 / 1.8 mm with the old 3 N s/m damping)
    _cd["tol"] = 0.004
    jh.GetPrim().SetCustomDataByKey("exowatt", _cd)

    # ---------------------------------------------------------------------------- affordances
    a.affordance(head, "knob", pos=H_(0, 0, rod_top + 0.010), approach=(0, 0, -1), close=(0, 1, 0),
                 type="grasp", joint="head_slide", action_dir=(0, 0, 1), open_at=0.06,
                 grip_width_m=0.025, grip_depth_m=0.018,
                 notes="lift the dead-weight head (weight ~%.2f kg) to load the upper hemisphere, lower it "
                       "gently onto the dome; release = clamp force (head weight)" % (HEAD_EXTRA_KG + 0.25))
    a.affordance(arm, "sensor_tab", pos=H_(0, PY - 0.006, zu0 + 0.002),
                 approach=(0, 0, -1), close=(1, 0, 0), type="lid_edge", joint="sensor_hinge",
                 action_dir=(-1, 0, 0), open_at=-1.4, grip_width_m=0.010, grip_depth_m=0.004,
                 notes="pinch the top fork bar (6 mm wide, 2 mm thick) and swing the sensor arm out to the "
                       "back (-x, about the vertical pin) to load/unload the lower piece; swing it in against the "
                       "stop to centre the sensor over it. Do not touch the sensor disc itself")
    a.affordance(arm, "sensor_lever", pos=H_(tip[0], tip[1], zlv - 0.004),
                 approach=(-1, 0, 0), close=(0, 1, 0), type="lever", joint="sensor_hinge",
                 action_dir=(math.sin(LEV_A), -math.cos(LEV_A), 0), open_at=-1.4, grip_width_m=0.006,
                 grip_depth_m=0.008,
                 notes="the swing lever's knob (6 mm dia, 8 mm tall, hanging from the lever tip 30 mm from the pivot, "
                       "at fork height; generic holder, lever added for operability, not photographed). Pinch the knob "
                       "(or push it) and swing the sensor arm: action_dir = swinging OUT (to the back) at 'in'; the "
                       "reverse swings it back IN against its stop pin. Arm 'out': the knob is ~10 mm in front of and "
                       "28 mm inboard of the pivot, 23 mm from the seat axis")
    a.affordance(hold, "lower_seat", pos=H_(0, 0, z_flat), approach=(-1, 0, 0), close=(0, 1, 0),
                 type="place_site", action_dir=(0, 0, -1), grip_width_m=2 * R_HEMI, grip_depth_m=R_HEMI,
                 notes="lower hemisphere goes DOME DOWN (flat cut face up) into the cup ring; this frame = where "
                       "its flat-face centre ends up (z_flat). Swing the sensor arm out first; approach from the front "
                       "(+X side) under the head, fingers closing along Y around the flat rim (<= 10 mm thick "
                       "fingers clear the 'in' stop pin at y 24-28 mm)")
    a.affordance(sen, "upper_site", pos=H_(0, 0, z_sb + SENS_T), approach=(-1, 0, 0), close=(0, 1, 0),
                 type="place_site", action_dir=(0, 0, -1), grip_width_m=2 * R_HEMI, grip_depth_m=R_HEMI,
                 notes="upper hemisphere goes FLAT FACE DOWN on the sensor (dome up), centred; approach from the "
                       "front (+X) between the posts with the head lifted (>= 45 mm clearance)")
    scr_pos = tuple(scr_c + n * 0.002)
    a.affordance(body, "screen_start", pos=scr_pos, approach=tuple(-n), close=(0, 1, 0), type="push_button",
                 joint="", action_dir=tuple(-n), grip_width_m=0.0, grip_depth_m=0.0,
                 notes="capacitive touchscreen 'Start' soft key (no mechanical travel): touch with a fingertip "
                       ">= 0.3 N, or set exowatt:cmd_start = true (MP-1 DAQ software start). See behavior")

    # ---------------------------------------------------------------------------- state API
    T = Sdf.ValueTypeNames
    a.state_attr("power", T.Bool, True, "MP-1 mains power (switch location not visible in the scan: not modelled)")
    a.state_attr("cmd_start", T.Bool, False, "write true to start a TPS test (= Start soft key / DAQ software); "
                 "the behaviour clears it")
    a.state_attr("state", T.String, "idle", "idle | ready | measuring | done | error")
    a.state_attr("error", T.String, "", "why a start was refused (no lower/upper sample, sensor not seated, "
                 "head not resting on the sample)")
    a.state_attr("test_time_s", T.Float, 10.0, "TPS measurement time (Thermtest's Denstone runs: 10 s; MP-1 range "
                 "0.25-2560 s)")
    a.state_attr("heating_power_w", T.Float, 0.127, "TPS heating power (Thermtest's Denstone runs: 0.127 W)")
    a.state_attr("sensor_type", T.String, "TPS 6.4 mm (RT, Kapton) in the RT sensor adaptor",
                 "sensor on the bench stand. The kit also has 10 TPS-M-DS mica sensors (6.6 mm radius) "
                 "for the Macor high-temperature adaptor (to 750 C), used in the STF-1000 tube furnace, not here")
    a.state_attr("progress", T.Float, 0.0, "0..1 during a test")
    a.state_attr("temp_rise_k", T.Float, 0.0, "current sensor mean temperature rise (K)")
    a.state_attr("clamp_force_n", T.Float, 0.0, "normal force on the sample stack (head weight when resting on it)")
    a.state_attr("sample_lower", T.String, "", "prim path of the lower hemisphere (dome down in the seat)")
    a.state_attr("sample_upper", T.String, "", "prim path of the upper hemisphere (flat face on the sensor)")
    a.state_attr("sensor_seated", T.Bool, False, "sensor arm down and resting on the lower flat face")
    a.state_attr("result_k_w_mk", T.Float, 0.0, "thermal conductivity result (W/m/K)")
    a.state_attr("result_alpha_mm2_s", T.Float, 0.0, "thermal diffusivity result (mm2/s)")
    a.state_attr("result_cp_mj_m3k", T.Float, 0.0, "volumetric specific heat result (MJ/m3/K)")
    a.state_attr("tests_completed", T.Int, 0, "count of completed tests")
    a.state_attr("head_slide_friction_n", T.Float, HEAD_FRICTION_N, "head rod bushing Coulomb friction (N, estimate); "
                 "behaviour law on head_slide's drive (assets/equipment/_lib/coulomb.py)")
    a.state_attr("head_slide_presliding_m", T.Float, HEAD_PRESLIDING_M, "head rod friction stick zone (m)")
    a.state_attr("head_slide_stick_damping_nsm", T.Float, HEAD_STICK_DAMPING, "head rod pre-sliding damping (N s/m, "
                 "only while sticking; 0 = off, see build notes)")
    a.root.CreateAttribute("exowatt:behavior", T.String).Set("behavior_thermal_analyzer_gray.py")

    # contact reporting on the screen body (touch detection when the harness exposes contact reports)
    p = body.prim
    p.AddAppliedSchema("PhysxContactReportAPI")
    p.CreateAttribute("physxContactReport:threshold", T.Float).Set(0.0)

    extra = dict(
        geometry=dict(detent_k_nm_per_rad=DET_K, detent_center_rad=0.0, detent_zone_rad=round(DET_ZONE, 5),
                      z_flat=Z0 + z_flat, z_sensor_bottom_hanging=Z0 + z_sb, sensor_t=SENS_T, z_upper_dome=Z0 + z_upper_dome,
                      holder_xy=list(HOLDER_POS), seat_ring_inner_r=RING_RI, head_rest_z=Z0 + COLLAR_TOP,
                      head_up_travel=head_up, mp1_dims=[D, W, H], hemisphere_r=R_HEMI,
                      post_clear_y=2 * (POST_Y - POST_R), sample_max_m=[0.100, 0.100, SAMPLE_MAX_H]),
        kit=dict(po="catalogue kit", bulk_module=["TPS sensor 6.4 mm (RT)", "RT sensor adaptor",
                 "sample holder, samples up to 100 x 100 x 50 mm", "RT sample stand lid", "SS316 verification material",
                 "XPS insulation"], ht=["10 x TPS-M-DS mica sensor, 6.6 mm radius", "Macor HT sensor adaptor (750 C)"],
                 add_ons=["powder test cell + training", "TPS Cell Small Particle Powder",
                          "Slab Tester"]),
        bench_top_z_lab=0.873, lab_pose=dict(x=0.268, y=3.975, yaw_deg=-90.0),
        behavior="behavior_thermal_analyzer_gray.py")
    a.save(dims_m=None, extra=extra)


if __name__ == "__main__":
    main()
