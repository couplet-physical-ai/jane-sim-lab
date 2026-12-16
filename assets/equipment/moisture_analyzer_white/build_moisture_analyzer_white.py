#!/usr/bin/env python3
"""moisture_analyzer_white: white halogen moisture analyzer (sloped colour screen at the front, hinged heating hood
with a round window over a 90 mm pan at the rear) on bench_mobile_1. Make/model UNCONFIRMED (class: Ohaus MB120 /
Mettler HC / Sartorius MA; white housing with red accents suggests Ohaus); modelled custom from the scan.

Scan (tools/scanmeasure z-slices 0.52,3.78,z0,0.95,4.22,z1): solid white top at z 1.04 (0.175 above the bench
top 0.867), top footprint 0.22 (lab x) x 0.27 (lab y); body y 3.81..4.17 (0.36 deep); front (screen) to lab -y.

Frame: origin = footprint centre on the bench, +X = front (screen) = lab -y (yaw -90).
Links: body, pan (weighing system), hood (heating lid, revolute about the rear hinge), key_onoff/key_tare/key_start.

  uv run python assets/equipment/moisture_analyzer_white/build_moisture_analyzer_white.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_lib"))
sys.path.insert(0, str(HERE))
from eqkit import Asset  # noqa: E402
from pxr import Sdf, Usd, UsdPhysics  # noqa: E402
import materials as M  # noqa: E402
import weighkit as WK  # noqa: E402

ID = "moisture_analyzer_white"
D, W, H = 0.36, 0.21, 0.175          # scan: depth (x), width (y), height (z)
BASE_TOP = 0.050                     # housing top under the drying chamber (estimate)
RIM_TOP = 0.096                      # chamber surround (draft ring) top the hood skirts rest on: level with the
                                     # control block top (0.095) so the hood skirts, which sweep forward up to
                                     # ~14 mm while opening, never pass beside the control block (estimate; the
                                     # earlier 0.062 rim let the front skirt hit the control block at 1.3 deg)
FLOOR_TOP = 0.066                    # chamber floor plate
X_SPLIT = 0.035                      # chamber (rear) / control section (front) boundary
M_KEYPAD = 0.02                      # membrane keypad module (plate, bezel, flex): estimate
HX, HZ = -0.176, 0.1725              # hood hinge axis (rear top edge)
K_PAN, C_PAN = 7000.0, 30.0
HW = 0.003
M_INT = 2.0                          # halogen heater + reflector, weighing cell, electronics, display (estimate)


def alias(name, base, **kw):
    d = dict(M.get(base))
    d.update(kw)
    d["notes"] = (d.get("notes", "") + f" [alias of {base}: colour from the scan]").strip()
    M.MATERIALS[name] = d


alias("ma_white", "abs_plastic", color=(0.90, 0.91, 0.90), rough=0.4)          # scan top #d6dfde
alias("ma_red", "abs_plastic", color=(0.72, 0.12, 0.14), rough=0.4)            # red trim line under the screen
alias("ma_screen", "glass", color=(0.20, 0.27, 0.30), rough=0.1)               # scan screen grey-blue
alias("ma_window", "glass", color=(0.35, 0.37, 0.38), rough=0.1)               # hood window (dark ring in scan)
# keypad (review A040, 2026-11-12: caps/flanges/bezels were the library-default abs_plastic): bezels = the white
# housing moulding, caps = charcoal membrane keys (key colour not resolved in the scan: estimate)
alias("ma_key", "abs_plastic", color=(0.06, 0.06, 0.065), rough=0.5)


def rot_y(v, th):
    c, s = math.cos(th), math.sin(th)
    x, y, z = v
    return np.array([x * c + z * s, y, -x * s + z * c])


BEZEL_CO = 0.00005    # contact offset (m) of the keypad's bezel boxes (solver numerics, not a limit; see below)


def bezel_contact_offset(path):
    """GPU partitions: GPU PhysX colours a body's constraints into at most gpuMaxNumPartitions (32) partitions. The
    keypad carried 3 keys x (4 flange + 4 cap pairs on the bezel boxes, cap + flange pairs on the plate, the key joint)
    + its mount = 34, so the constraints coloured last overflowed into the Jacobi pass, and key_tare (whatever its
    position, creation order, keypad mass or COM: A/B runs in the README) rested 0.14 mm over its top stop. The cap
    passes the bezel hole with 0.6 mm clearance, inside the 0.5 + 1.0 mm contact offsets, so each cap had 4 idle
    speculative pairs with the bezel. A 0.05 mm bezel contact offset (cap pairs: 0.5 + 0.05 = 0.55 mm < 0.6 mm clearance)
    drops them: 3 x 6 + 3 + 1 = 22 constraints. The flange still meets the bezel face-on at its top stop."""
    st = Usd.Stage.Open(str(path))
    n = 0
    for pr in st.Traverse():
        ps = str(pr.GetPath())
        if ps.startswith(f"/{ID}/keypad/collision/bezel_") and pr.HasAPI(UsdPhysics.CollisionAPI):
            pr.GetAttribute("physxCollision:contactOffset").Set(BEZEL_CO)
            n += 1
    assert n == 12, n
    st.GetRootLayer().Save()


def main():
    a = Asset(ID, name="Halogen moisture analyzer (white, colour touchscreen, hinged heating hood)",
              make="unconfirmed (Ohaus MB-series class, white + red accents)", model="unconfirmed",
              identified="generic", custom_or_off_the_shelf="custom",
              sources=["Scaniverse scan 2026-11-11: white housing, large sloped colour screen at the front, red trim "
                       "line under it, rear hood with a round dark window over a round pan; top z 1.042 on the bench "
                       "(0.867) -> 0.175 m; 0.21 x 0.36 m (scanmeasure z-slices; renders ma_p, ma_p2, ma_top)",
                       "the lab's equipment list: "
                       "'small balance or moisture analyzer (not sure which)'"],
              notes="identity unconfirmed; dims from the scan; internals, keys, heater numbers estimated")
    a.material("ma_window", opacity=0.6)
    body = a.link("body")
    body.box("base", (D, W, BASE_TOP), (0, 0, BASE_TOP / 2), "ma_white", hollow_wall=HW)
    body.mass_part("internals", M_INT - M_KEYPAD, (0.02, 0, 0.03), size=(0.25, 0.16, 0.05))
    # control section (front): block + sloped screen
    fx0, fx1 = X_SPLIT + 0.002, D / 2
    body.box("control_block", (fx1 - fx0, W, 0.095 - BASE_TOP), ((fx0 + fx1) / 2, 0, (0.095 + BASE_TOP) / 2), "ma_white",
             hollow_wall=HW)
    n = np.array([math.sin(math.radians(35)), 0, math.cos(math.radians(35))])
    up = np.array([-math.cos(math.radians(35)), 0, math.sin(math.radians(35))])
    sc = np.array([(fx0 + fx1) / 2 + 0.01, 0, 0.095 + 0.0008])
    body.quad("screen", tuple(sc + np.array([0, 0, 0.0])), (0.12, 0.08), (0, 0, 1), "ma_screen", up=(-1, 0, 0))
    body.quad("trim_red", (fx1 + 0.0006, 0, 0.060), (0.18, 0.004), (1, 0, 0), "ma_red")
    # chamber rim (hood skirts rest on it) + floor ring + posts
    cx0, cx1 = -D / 2 + 0.004, X_SPLIT
    hy = W / 2 - 0.002
    body.box("rim_xn", (0.010, 2 * hy, RIM_TOP - BASE_TOP), (cx0 + 0.005, 0, (RIM_TOP + BASE_TOP) / 2), "ma_white", hollow_wall=HW)
    body.box("rim_xp", (0.010, 2 * hy, RIM_TOP - BASE_TOP), (cx1 - 0.005, 0, (RIM_TOP + BASE_TOP) / 2), "ma_white", hollow_wall=HW)
    for s in (-1, 1):
        body.box(f"rim_{'yp' if s > 0 else 'yn'}", (cx1 - cx0 - 0.02, 0.010, RIM_TOP - BASE_TOP),
                 ((cx0 + cx1) / 2, s * (hy - 0.005), (RIM_TOP + BASE_TOP) / 2), "ma_white", hollow_wall=HW)
    pan_x = (cx0 + cx1) / 2 + 0.005
    hole = 0.014
    WK.floor_ring(body, center_xy=(pan_x, 0), half_x=(cx1 - cx0) / 2 - 0.011, half_y=hy - 0.011, top=FLOOR_TOP, t=0.004,
                  hole_r=hole, mat="ma_white")
    for i, (px, py) in enumerate(((cx0 + 0.016, -0.08), (cx0 + 0.016, 0.08), (cx1 - 0.016, -0.08), (cx1 - 0.016, 0.08))):
        body.box(f"post_{i}", (0.008, 0.008, FLOOR_TOP - 0.004 - BASE_TOP), (px, py, (BASE_TOP + FLOOR_TOP - 0.004) / 2),
                 "ma_white")
    # hinge block under the hinge axis: its top is the hood's open stop (the hood tail swings down onto it)
    hb = dict(x0=HX, x1=HX + 0.006, z0=BASE_TOP, z1=HZ - 0.006)
    body.box("hinge_block", (hb["x1"] - hb["x0"], 0.12, hb["z1"] - hb["z0"]),
             ((hb["x0"] + hb["x1"]) / 2, 0, (hb["z0"] + hb["z1"]) / 2), "ma_white", hollow_wall=HW)

    # hood: top plate + skirts + window
    hood = a.link("hood", pos=(HX, 0, HZ))
    hx0, hx1 = HX + 0.004, X_SPLIT - 0.001
    sk_bot = RIM_TOP + 0.0005
    parts = [("top", (hx1 - hx0, 2 * hy, 0.005), ((hx0 + hx1) / 2, 0, H - 0.0025)),
             ("skirt_xp", (0.003, 2 * hy, H - 0.005 - sk_bot), (hx1 - 0.0015, 0, (H - 0.005 + sk_bot) / 2))]
    parts.append(("tail", (0.011, 0.040, 0.0065), (HX - 0.0065, 0, HZ - 0.00075)))
    for s in (-1, 1):
        parts.append((f"skirt_{'yp' if s > 0 else 'yn'}", (hx1 - hx0, 0.003, H - 0.005 - sk_bot),
                      ((hx0 + hx1) / 2, s * (hy - 0.0015), (H - 0.005 + sk_bot) / 2)))
    for nm, size, c in parts:
        hood.box(nm, size, c, "ma_white", hollow_wall=None)
    hood.cylinder("window", 0.045, 0.002, (pan_x, 0, H + 0.001), "ma_window", collision=False, mass=True)
    hood.box("lip", (0.012, 0.06, 0.006), (hx1 + 0.006, 0, H - 0.012), "ma_white")
    hood.mass_part("halogen_lamp_reflector", 0.25, (pan_x, 0, H - 0.02), size=(0.10, 0.10, 0.02))

    # hood stops from geometry: closed = skirts on the rim (authored 0.5 mm above), open = top plate on the post
    # sample each hood collider box on a 9^3 grid (corners alone miss an edge sweeping into the block)
    g9 = np.linspace(-0.5, 0.5, 9)
    grid = np.array([[gx, gy, gz] for gx in g9 for gy in g9 for gz in g9])
    pts = np.concatenate([np.array(c) + grid * np.array(size) - np.array([HX, 0, HZ]) for nm, size, c in parts])
    th_open = None
    for th in np.arange(0, math.pi, 0.0005):
        cth, sth = math.cos(th), math.sin(th)
        qx = pts[:, 0] * cth - pts[:, 2] * sth + HX
        qz = pts[:, 0] * sth + pts[:, 2] * cth + HZ
        if np.any((hb["x0"] < qx) & (qx < hb["x1"]) & (hb["z0"] < qz) & (qz < hb["z1"]) & (np.abs(pts[:, 1]) < 0.06)):
            th_open = th
            break
    # flat open-stop pad on the body: its face lies flat under the hood tail's bottom face at th_open, so the stop is a
    # face-on-face patch (was only the hinge block's rear top edge on the tail face: an edge contact 1-12 mm from the
    # axis that let the lip pull carry the hood 4 deg past the stop under GPU dynamics, 2026-11-12)
    t_lo, t_hi, t_bot = -0.012, -0.001, -0.004          # tail bottom face, rel. hinge axis (x span, z)
    c_loc = np.array([(t_lo + t_hi) / 2, t_bot - 0.0015])
    cth, sth = math.cos(th_open), math.sin(th_open)
    c_w = (c_loc[0] * cth - c_loc[1] * sth + HX, c_loc[0] * sth + c_loc[1] * cth + HZ)
    body.box("open_stop_pad", (t_hi - t_lo, 0.040, 0.003), (c_w[0], 0, c_w[1]), "ma_white",
             rot_deg=(0, -math.degrees(th_open), 0), mass=False)
    th_closed = -0.0005 / (hx1 - HX)
    j = a.revolute("hood_hinge", body, hood, anchor=(HX, 0, HZ), axis=(0, -1, 0),
                   stop=(round(th_closed, 5), round(th_open, 4)), damping=0.02,
                   notes=f"heating hood hinge (+ = open, front edge up). Stops: skirts on the chamber rim (closed) / "
                         f"tail on the hinge block ({math.degrees(th_open):.1f} deg). Gravity keeps it closed; "
                         "damping 0.02 N m s/rad = hinge friction (estimate)", source="scan (hood) + estimate")
    a.affordance(hood, "hood_lip", pos=(hx1 + 0.012, 0, H - 0.012), approach=(-1, 0, 0), close=(0, 0, 1),
                 type="lid_edge", joint="hood_hinge", action_dir=(0, 0, 1), open_at=round(math.radians(45.0), 4),
                 grip_width_m=0.006, grip_depth_m=0.012,
                 notes="lift the hood by its front lip (or push up under it); it opens to the rear stop")
    pan, pj, geo = WK.weigh_pan(a, body, center_xy=(pan_x, 0), floor_top=FLOOR_TOP, floor_hole_r=hole, pan_r=0.045,
                                pan_t=0.0015, gap=0.006, k=K_PAN, c=C_PAN, over_stop=0.002, lift_stop=0.0015,
                                base_top=BASE_TOP, source="90 mm disposable-pan size of the class (estimate)")
    a.affordance(pan, "pan", pos=(pan_x, 0, geo["pan_top"]), approach=(0, 0, -1), close=(0, 1, 0), type="place_site",
                 grip_width_m=0.09, notes="open the hood, place the sample on the 90 mm pan, close the hood, Start")
    # keypad: a membrane keypad module of its own (plate + bezels, M_KEYPAD) on one FixedJoint to the case, so the gram
    # keys' drives and stop contacts sit on a body with few constraints (CONVENTIONS GPU addendum, fix 2: under GPU
    # dynamics key_tare sank 0.2 mm into its bottom stop on the case, 2026-11-12)
    kp = a.link("keypad", pos=(fx1 - 0.015, 0, 0.095))
    kp.box("plate", (0.028, 0.17, 0.001), (fx1 - 0.015, 0, 0.095 - 0.0005), "ma_white", visual=False, mass=False)
    kp.mass_part("membrane_keypad", M_KEYPAD, (fx1 - 0.015, 0, 0.0955), size=(0.028, 0.17, 0.002))
    for nm, ky in (("onoff", -0.07), ("tare", 0.0), ("start", 0.07)):
        WK.key(a, kp, nm, center=(fx1 - 0.015, ky), panel_top=0.095, mat="ma_key", mat_bezel="ma_white",
               source="key layout estimate")
    a.fixed("keypad_mount", body, kp)
    T = Sdf.ValueTypeNames
    a.state_attr("power", T.Bool, True, "on (key_onoff)")
    a.state_attr("reading_g", T.Double, 0.0, "displayed net mass (g), from the pan force restoration, minus drying loss")
    a.state_attr("gross_g", T.Double, 0.0, "physical gross load on the pan (g)")
    a.state_attr("tare_g", T.Double, 0.0, "tare (g)")
    a.state_attr("stable", T.Bool, False, "reading stable")
    a.state_attr("cmd_tare", T.Bool, False, "write true to tare")
    a.state_attr("cmd_start", T.Bool, False, "write true to start the drying program (= Start key)")
    a.state_attr("hood_closed", T.Bool, True, "hood closed (< 2 deg)")
    a.state_attr("state", T.String, "idle", "idle | drying | done | error")
    a.state_attr("error", T.String, "", "why a start was refused")
    a.state_attr("setpoint_c", T.Float, 105.0, "drying temperature (standard method 105 C)")
    a.state_attr("chamber_temp_c", T.Float, 25.0, "heater/chamber temperature (first-order, tau 40 s, estimate)")
    a.state_attr("program_time_s", T.Float, 600.0, "timed switch-off (s)")
    a.state_attr("elapsed_s", T.Float, 0.0, "drying time elapsed")
    a.state_attr("sample_moisture_frac", T.Float, 0.002,
                 "moisture of the sample on the pan (mass fraction lost on drying); Denstone 57 water absorption "
                 "<= 0.4 % (NorPro) -> 0.2 % default for a lab-air ball")
    a.state_attr("start_mass_g", T.Double, 0.0, "net mass at start")
    a.state_attr("moisture_pct", T.Float, 0.0, "result: (m0 - m) / m0 * 100")
    res = a.save(extra=dict(geometry=dict(pan_xy=[pan_x, 0.0], pan_top=geo["pan_top"], pan_k=K_PAN,
                                          pan_mass_kg=round(geo["m_pan"], 5), hood_open_rad=round(th_open, 4))))
    WK.finish_stage(a.path, key_links=("key_onoff", "key_tare", "key_start"))
    bezel_contact_offset(a.path)
    print(f"[{ID}] mass {res['mass']:.3f} kg, pan top {geo['pan_top']:.4f}, hood open stop {math.degrees(th_open):.1f} deg")


if __name__ == "__main__":
    main()
