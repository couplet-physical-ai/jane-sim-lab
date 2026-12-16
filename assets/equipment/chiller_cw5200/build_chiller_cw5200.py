#!/usr/bin/env python3
"""Build chiller_cw5200.usda: S&A (TEYU) CW-5200 industrial recirculating water chiller with the T-503 controller.

It supplies the chilled water (10-20 C) of the Thermtest STF-1000 insert in the Carbolite TS1 tube furnace
(catalogue part: "S&A CW-5200 chiller").

Frame: origin = centre of the footprint on the floor, +X = the FRONT (controller face: T-503 display + 2 keys,
ALARM / NORMAL lamps, I/O rocker power switch), +Y = the right-hand side seen from the front, +Z up. The left
side (-Y) carries the louvred condenser air inlet near the front; the back (-X) has the two fans, water inlet /
outlet barbs, alarm output, power socket, water-level gauge and drain (TEYU product photos).

Links: body (cabinet + internals + 6 L of water), rocker (power switch, revolute about Y, two physical stops,
over-centre snap spring flipped by the behaviour), key_up / key_down (T-503 membrane keys, prismatic along X,
flange-under-bezel outer stop, dome-base inner stop, spring return, exowatt.tol for the 0.5 mm stroke).

  uv run python assets/equipment/chiller_cw5200/build_chiller_cw5200.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_lib"))
from eqkit import Asset  # noqa: E402
from pxr import Sdf, Usd, UsdPhysics  # noqa: E402

import os  # noqa: E402
ID = os.environ.get("CH_ID", "chiller_cw5200")      # scratch experiments only (never committed)
XP = [float(v) for v in os.environ.get("CH_XP", "0,0,64").split(",")]   # key contactOffset (0 = default), CCD, iters
L, W = 0.580, 0.290            # TEYU CW-5200 datasheet 58 x 29 x 47 cm (L x W x H): official
H_TOP = 0.405                  # cabinet top above the floor: scan (scanmeasure top 0.405, 0.138 m2): measured
FOOT_H = 0.012                 # feet: estimate (photos: low black feet)
H_HANDLE = 0.045               # handle rise above the top: estimate from the front photo (41-45 mm)
SHEET = 0.0008                 # cabinet sheet steel 0.8 mm: estimate
M_NET = 23.0                   # CW-5200DHTY (AC 1P 110 V 60 Hz, the US variant) N.W. 23 kg: official
V_WATER = 0.006                # 6 L tank (TEYU CW-5200TI page; task brief): official, see README
X_F = L / 2                    # front face
# T-503 panel (front photo scaled by the 290 mm front width: 0.319 mm/px): 78 x 34 mm, centre y -0.053, z 0.074 below top
CTRL_C = np.array([X_F, -0.053, H_TOP - 0.071])
CTRL_W, CTRL_H, CTRL_T = 0.078, 0.034, 0.004
KEY_W, KEY_H = 0.011, 0.0065   # key caps 11 x 6.5 mm (photo)
KEY_Y = -0.027
KEY_Z = {"up": H_TOP - 0.066, "down": H_TOP - 0.076}
STROKE = 0.0005                # membrane/tactile key stroke: estimate
CLR = 0.0003                   # radial clearance cap-to-bezel hole (brief: >= 0.3 mm)
# Key spring: tactile dome ~1.6 N at rest, 1.7 N bottomed (estimate) as a SOFT long spring: k 200 N/m aimed 8 mm out.
# Isaac 6.1 experiments (2026-11-12, scratch zzch_a..f): with k 2000 N/m on the 1.2 g key (k dt^2 / m = 30 at 240 Hz)
# the implicit drive acts as a near-rigid constraint and the key never moves even at 84 N (also with contactOffset
# 0.2 / 1 mm and CCD); k 200 (k dt^2 / m = 3) travels 0 -> -0.5 mm cleanly. Recipe: k <= ~3 m / dt^2.
K_KEY, C_KEY, PRE = [float(v) for v in os.environ.get("CH_KEY", "200,0.5,0.008").split(",")]
SW_C = np.array([X_F, 0.097, H_TOP - 0.069])   # rocker switch centre (photo): 26 x 32 mm bezel
RK_W, RK_PH, RK_PT, RK_G = 0.020, 0.013, 0.006, 0.0056   # paddle width, half-height, thickness, pivot-to-bezel gap
LED_Z = H_TOP - 0.115
CAP_X = 0.05                   # fill cap: scan top view, 0.24 m behind the front face


def contact_offsets(prim, off=0.0002):
    for c in Usd.PrimRange(prim):
        if c.HasAPI(UsdPhysics.CollisionAPI):
            c.AddAppliedSchema("PhysxCollisionAPI")
            c.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(off)
            c.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)


def main():
    a = Asset(ID, name="S&A (TEYU) CW-5200 industrial water chiller, T-503 controller",
              make="S&A / TEYU (Guangzhou Teyu Electromechanical)", model="CW-5200DHTY (110 V 60 Hz) assumed",
              identified="confirmed", custom_or_off_the_shelf="off_the_shelf",
              sources=["TEYU CW-5200 product page (teyuchiller.com/water-chiller-cw5200-for-dc-and-rf-co2-lasers_p3.html, "
                       "fetched 2026-11-12): 58 x 29 x 47 cm, nominal cooling capacity 1.43 kW (4879 Btu/h), precision "
                       "+-0.3 C, control range 5-35 C; DHTY: 110 V 60 Hz, 0.57 kW, compressor 0.44 kW, N.W. 23 kg; pump "
                       "0.05 kW, max pressure 1.2 bar, rated flow 8 L/min (TH/DH column); refrigerant R-410A/R-32/R-513A",
                       "TEYU CW-5200TI page: tank capacity 6 L, OD 10 mm barbed inlet/outlet",
                       "TEYU product photos: T-503 controller (display + up/down keys), ALARM / NORMAL lamps, I/O rocker, "
                       "louvred side inlet near the front, rear fans + barbs + level gauge, two black top handles",
                       "catalogue part: 'S&A CW-5200 chiller'; STF-1000 needs chilled "
                       "water 10-20 C (Carbolite TS1 12/60/150 + Thermtest STF-1000 (public data sheets))",
                       "scan (tools/scanmeasure.py): white box x -1.155..-0.840, front face y 3.702, top 0.405; louvred "
                       "grille on the west face near the south end; T-503 + rocker on the south face"])
    # visual variants of library materials (same physics + sources, own colour): local registration (brief)
    import materials as M
    for nm, base, col, rough in (("cabinet_white", "steel_powdercoat", (0.90, 0.90, 0.89), 0.45),
                                 ("black_plastic", "abs_plastic", (0.03, 0.03, 0.03), 0.5),
                                 ("display_red", "abs_plastic", (0.25, 0.02, 0.02), 0.2),
                                 ("lamp_red", "abs_plastic", (0.85, 0.05, 0.05), 0.2),
                                 ("lamp_green", "abs_plastic", (0.05, 0.75, 0.15), 0.2),
                                 ("key_grey", "abs_plastic", (0.22, 0.22, 0.23), 0.5),
                                 ("blue_stripe", "abs_plastic", (0.05, 0.15, 0.55), 0.5),
                                 ("feet", "rubber_tread", (0.06, 0.06, 0.06), 0.85),
                                 ("grille_grey", "steel_powdercoat", (0.55, 0.56, 0.56), 0.5)):
        M.MATERIALS[nm] = dict(M.MATERIALS[base], color=col, rough=rough,
                               notes=f"= {base} (physics + sources), colour from the TEYU photos / scan")
        a.material(nm)

    body = a.link("body")
    cab_h = H_TOP - FOOT_H
    body.box("cabinet", (L, W, cab_h), (0, 0, FOOT_H + cab_h / 2), "cabinet_white", hollow_wall=SHEET)
    for sx in (-1, 1):
        for sy in (-1, 1):
            body.box(f"foot_{'f' if sx > 0 else 'b'}{'r' if sy > 0 else 'l'}", (0.04, 0.04, FOOT_H),
                     (sx * (L / 2 - 0.04), sy * (W / 2 - 0.035), FOOT_H / 2), "feet")
    # carry handles: two black U handles across the width at the front and back of the top
    for nm, hx in (("front", 0.21), ("back", -0.22)):
        for sy in (-1, 1):
            body.box(f"handle_{nm}_post_{'r' if sy > 0 else 'l'}", (0.025, 0.020, H_HANDLE),
                     (hx, sy * 0.092, H_TOP + H_HANDLE / 2), "black_plastic")
        body.box(f"handle_{nm}_bar", (0.025, 0.204, 0.020), (hx, 0, H_TOP + H_HANDLE - 0.010), "black_plastic")
    body.cylinder("fill_cap", 0.022, 0.015, (CAP_X, 0, H_TOP + 0.0075), "cabinet_white", collision=False)  # visual: GPU PhysX vs implicit Cylinder colliders
    # internals: what the 23 kg net weight is made of beyond the shell, as mass-only blocks (estimates)
    m_shell = sum(p.mass for p in body.parts)
    body.mass_part("compressor", 9.0, (-0.15, 0.05, 0.12), size=(0.15, 0.15, 0.20))
    body.mass_part("condenser_fans", 3.0, (-0.05, -0.10, 0.22), size=(0.30, 0.05, 0.30))
    body.mass_part("tank_pump_evaporator", 3.0, (0.08, 0.04, 0.22), size=(0.20, 0.18, 0.20))
    body.mass_part("electrics_piping", M_NET - m_shell - 15.0, (0.0, 0.0, 0.18), size=(0.45, 0.22, 0.30))
    body.mass_part("water_6L", V_WATER * 998.0, (0.08, 0.04, 0.23), size=(0.20, 0.18, 0.17))
    # front face: blue stripe, lamps (visual), grille on the -y side (visual)
    body.box("blue_stripe", (0.0005, 0.004, cab_h - 0.06), (X_F + 0.00025, 0.048, FOOT_H + cab_h / 2), "blue_stripe",
             collision=False, mass=False)
    body.cylinder("lamp_alarm", 0.0045, 0.003, (X_F + 0.0015, -0.084, LED_Z), "lamp_red", axis="X", collision=False,
                  mass=False)
    body.cylinder("lamp_normal", 0.0045, 0.003, (X_F + 0.0015, -0.022, LED_Z), "lamp_green", axis="X",
                  collision=False, mass=False)
    for k in range(22):
        body.box(f"louvre_{k}", (0.006, 0.0006, 0.30), (0.205 - k * 0.0100, -W / 2 - 0.0003, 0.21), "grille_grey",
                 collision=False, mass=False)
    # back face: barbs, level gauge (visual)
    for nm, yy in (("inlet", -0.09), ("outlet", -0.05)):
        body.cylinder(f"barb_{nm}", 0.005, 0.03, (-X_F - 0.015, yy, H_TOP - 0.04), "steel_bare", axis="X",
                      collision=False, mass=False)
    body.box("level_gauge", (0.002, 0.012, 0.09), (-X_F - 0.001, -0.10, 0.24), "lamp_green", collision=False, mass=False)

    # ------------------------------------------------------------------ T-503 controller + keys
    XB = X_F + CTRL_T                                  # controller bezel front face
    body.box("t503_case", (CTRL_T - 0.0015, CTRL_W, CTRL_H), (X_F + (CTRL_T - 0.0015) / 2, CTRL_C[1], CTRL_C[2]),
             "black_plastic", collision=False)
    body.box("t503_display", (0.0004, 0.049, 0.021), (XB + 0.0002, CTRL_C[1] - 0.010, CTRL_C[2]), "display_red",
             collision=False, mass=False)
    # bezel plate (1.5 mm, collider) with the two key holes cut out: boxes around the key column
    pz0, pz1 = CTRL_C[2] - CTRL_H / 2, CTRL_C[2] + CTRL_H / 2
    py0, py1 = KEY_Y - 0.009, KEY_Y + 0.009
    hy0, hy1 = KEY_Y - KEY_W / 2 - CLR, KEY_Y + KEY_W / 2 + CLR
    xp0, xp1 = XB - 0.0015, XB

    def bx(lk, name, lo, hi, mat, **kw):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        lk.box(name, hi - lo, (lo + hi) / 2, mat, **kw)

    zs = [pz0]
    for nm in ("down", "up"):
        zs += [KEY_Z[nm] - KEY_H / 2 - CLR, KEY_Z[nm] + KEY_H / 2 + CLR]
    zs.append(pz1)
    for k in range(0, len(zs), 2):
        bx(body, f"bezel_bar{k // 2}", (xp0, py0, zs[k]), (xp1, py1, zs[k + 1]), "black_plastic", mass=False)
    bx(body, "bezel_side_l", (xp0, py0 - 0.002, pz0), (xp1, hy0, pz1), "black_plastic", mass=False)
    bx(body, "bezel_side_r", (xp0, hy1, pz0), (xp1, py1 + 0.002, pz1), "black_plastic", mass=False)
    # dome base (inner stop) behind each key: flange bottoms on it after STROKE
    FL_T = 0.001
    for nm in ("up", "down"):
        z = KEY_Z[nm]
        x_fl0 = xp0 - FL_T                               # flange back face at rest
        bx(body, f"dome_base_{nm}", (x_fl0 - STROKE - 0.002, KEY_Y - 0.007, z - 0.0045),
           (x_fl0 - STROKE, KEY_Y + 0.007, z + 0.0045), "black_plastic", mass=False)
        kl = a.link(f"key_{nm}", pos=(xp0, KEY_Y, z))
        bx(kl, "cap", (xp0 - 0.0002, KEY_Y - KEY_W / 2, z - KEY_H / 2), (XB + 0.0015, KEY_Y + KEY_W / 2, z + KEY_H / 2),
           "key_grey")
        bx(kl, "flange", (x_fl0, KEY_Y - KEY_W / 2 - 0.0015, z - KEY_H / 2 - 0.0012), (xp0, KEY_Y + KEY_W / 2 + 0.0015,
           z + KEY_H / 2 + 0.0012), "key_grey", visual=False)
        kl.mass_part("plunger", 0.0008, (xp0 - 0.001, KEY_Y, z), size=(0.002, 0.006, 0.004))
        j = a.prismatic(f"key_{nm}", body, kl, anchor=(xp0, KEY_Y, z), axis="X", stop=(-STROKE, 0.0),
                        stiffness=K_KEY, damping=C_KEY, target=PRE,
                        notes=f"T-503 {nm.upper()} key: tactile dome = linear drive k {K_KEY:g} N/m aimed {PRE*1000:.1f} mm out "
                              f"({K_KEY*PRE:.1f} N preload with the flange on the bezel back = outer stop at 0; "
                              f"{K_KEY*(PRE+STROKE):.1f} N bottomed on the dome base = inner stop at -{STROKE*1000:.1f} mm). "
                              f"Cap-to-hole clearance {CLR*1000:.1f} mm. Soft long spring on purpose: k <= ~3 m/dt^2 for the 1.2 g key at 240 Hz "
                              "(a 2000 N/m dome locks the key in PhysX, see the README)",
                        source="TEYU photo (T-503 with 2 keys); stroke / force: estimates (tactile membrane key)")
        j.GetPrim().SetCustomDataByKey("exowatt:tol", 0.0002)
        a.affordance(kl, nm, pos=(XB + 0.0015, KEY_Y, z), approach=(-1, 0, 0), close=(0, 0, 1), type="push_button",
                     joint=f"key_{nm}", action_dir=(-1, 0, 0), open_at=-STROKE * 0.6, grip_width_m=KEY_H,
                     grip_depth_m=0.0,
                     notes=f"press with a fingertip (~{K_KEY*(PRE+STROKE):.1f} N bottomed). {'UP' if nm == 'up' else 'DOWN'}: "
                           f"{'+' if nm == 'up' else '-'}0.1 C on the setpoint per press (held 1 s: repeat 10 / s); the "
                           "display shows the setpoint for 3 s after a press. UP+DOWN held 5 s: toggle intelligent / "
                           "constant temperature mode (estimate of the T-503 key map)")
        a.links[f"key_{nm}"].prim.CreateAttribute("physxRigidBody:maxAngularVelocity", Sdf.ValueTypeNames.Float).Set(1e7)
        a.links[f"key_{nm}"].prim.GetAttribute("physxRigidBody:solverPositionIterationCount").Set(int(XP[2]))
        if XP[1]:
            a.links[f"key_{nm}"].prim.CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)

    # ------------------------------------------------------------------ I/O rocker power switch
    XBZ = X_F + 0.003                                  # switch bezel front face (paddle stop surface)
    p = 0.2
    for _ in range(50):                                 # contact angle: PT/2 cos p + PH sin p = G
        p -= (RK_PT / 2 * math.cos(p) + RK_PH * math.sin(p) - RK_G) / (-RK_PT / 2 * math.sin(p) + RK_PH * math.cos(p))
    phc = p
    piv = SW_C + np.array([XBZ - X_F + RK_G, 0, 0])
    bx(body, "switch_bezel", (X_F, SW_C[1] - 0.013, SW_C[2] - 0.016), (XBZ, SW_C[1] - 0.0105, SW_C[2] + 0.016),
       "black_plastic", mass=False)
    bx(body, "switch_bezel_r", (X_F, SW_C[1] + 0.0105, SW_C[2] - 0.016), (XBZ, SW_C[1] + 0.013, SW_C[2] + 0.016),
       "black_plastic", mass=False)
    bx(body, "switch_body", (X_F - 0.020, SW_C[1] - 0.0105, SW_C[2] - 0.016), (XBZ, SW_C[1] + 0.0105, SW_C[2] + 0.016),
       "black_plastic", visual=False, mass=False)
    Ry = lambda th: np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])  # noqa: E731
    rk = a.link("rocker", pos=piv)
    rk.box("paddle", (RK_PT, RK_W, 2 * RK_PH), piv, "black_plastic", rot_deg=(0, math.degrees(phc), 0))
    rk.box("mark_I", (0.0004, 0.002, 0.006), piv + Ry(phc) @ np.array([RK_PT / 2, 0, 0.006]), "cabinet_white",
           rot_deg=(0, math.degrees(phc), 0), collision=False, mass=False)
    SNAP_K, SNAP_OFF = 0.02, 1.0
    a.revolute("rocker_pivot", body, rk, anchor=piv, axis="Y", stop=(-2 * phc, 0.0), damping=0.02,
               stiffness=SNAP_K, target=SNAP_OFF,
               notes=f"I/O rocker, +-{math.degrees(phc):.1f} deg about its pivot: 0 = OFF (bottom 'O' pressed), "
                     f"{-2*math.degrees(phc):.1f} deg = ON (top 'I' pressed); both ends are physical stops (paddle corner "
                     f"on the switch body). Over-centre snap spring = angular drive k {SNAP_K} N m/rad aimed {SNAP_OFF} rad "
                     "beyond the stop on the paddle's side (behaviour flips it at the centre). Same mechanism as the "
                     "furnace_carbolite rocker (validated there); maxAngularVelocity raised (PhysX default clamp freezes "
                     "a 2 g body, solver default, not hardware)",
               source="TEYU front photo (black I/O rocker, 26 x 32 mm bezel, right of the stripe); geometry estimate")
    rk.prim.CreateAttribute("physxRigidBody:maxAngularVelocity", Sdf.ValueTypeNames.Float).Set(1e7)
    rk.prim.CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)
    a.affordance(rk, "on", pos=piv + Ry(phc) @ np.array([RK_PT / 2, 0, 0.008]), approach=(-1, 0, 0), close=(0, 1, 0),
                 type="toggle", joint="rocker_pivot", action_dir=(-1, 0, 0), open_at=-2 * phc,
                 grip_width_m=RK_W, grip_depth_m=0.0,
                 notes="press the TOP half ('I') inward: ON (compressor + pump + controller; NORMAL lamp)")
    a.affordance(rk, "off", pos=piv + Ry(phc) @ np.array([RK_PT / 2, 0, -0.008]), approach=(-1, 0, 0),
                 close=(0, 1, 0), type="toggle", action_dir=(-1, 0, 0), grip_width_m=RK_W,
                 notes="press the BOTTOM half ('O') inward: OFF. Frame shown in the OFF pose; when ON this half stands "
                       "proud. No joint key (the harness pull starts from OFF); exercised in validation_scenario")
    for nm, hx in (("front", 0.21), ("back", -0.22)):
        a.affordance(body, f"handle_{nm}", pos=(hx, 0, H_TOP + H_HANDLE - 0.010), approach=(0, 0, -1),
                     close=(1, 0, 0), type="grasp", grip_width_m=0.025, grip_depth_m=0.020,
                     notes="carry handle bar (25 mm wide, 20 mm tall, ~25 mm under it): 29 kg filled, two-handed / "
                           "two-arm lift only")

    # contact offsets on the small moving parts and what they touch
    st = a.stage
    if XP[0] > 0:
        for ln in ("key_up", "key_down", "rocker"):
            contact_offsets(a.links[ln].prim, XP[0])
        for nm in [c.GetName() for c in st.GetPrimAtPath(f"/{ID}/body/collision").GetChildren()]:
            if nm.startswith(("bezel", "dome_base", "switch")):
                contact_offsets(st.GetPrimAtPath(f"/{ID}/body/collision/{nm}"), XP[0])

    # ------------------------------------------------------------------ machine state
    Bo, Fl, Tk = Sdf.ValueTypeNames.Bool, Sdf.ValueTypeNames.Float, Sdf.ValueTypeNames.Token
    a.state_attr("power", Bo, False, "follows the I/O rocker (read-only)")
    a.state_attr("mode", Sdf.ValueTypeNames.String, "constant", "T-503 mode: 'constant' (water held at setpoint_c) | "
                 "'intelligent' (setpoint = room - 2 C, the factory default); writable")
    a.state_attr("setpoint_c", Fl, 15.0, "constant-mode water setpoint, 5-35 C (STF-1000 needs 10-20 C); writable / keys")
    a.state_attr("water_temp_c", Fl, 25.0, "tank / supply water temperature (C)")
    a.state_attr("ambient_c", Fl, 25.0, "room temperature (C); writable")
    a.state_attr("heat_load_w", Fl, 0.0, "heat returned by the load (tube furnace STF-1000 cooling jacket), W; writable input")
    a.state_attr("compressor_on", Bo, False, "refrigeration running")
    a.state_attr("cooling_w", Fl, 0.0, "refrigeration capacity being removed from the water (W)")
    a.state_attr("flow_lpm", Fl, 0.0, "pump flow (L/min); 8 L/min rated (CW-5200DH)")
    a.state_attr("flow_ok", Bo, False, "pump running, water level ok and the loop not blocked")
    a.state_attr("supply_ok", Bo, False, "flow_ok and water 10-20 C: the STF-1000 coolant condition (tube furnace input)")
    a.state_attr("flow_blocked", Bo, False, "fault injection: loop blocked / hose kinked; writable")
    a.state_attr("water_level_ok", Bo, True, "tank level in the green band; writable (fault injection)")
    a.state_attr("alarm", Bo, False, "ALARM lamp: any alarm active")
    a.state_attr("alarm_code", Sdf.ValueTypeNames.String, "", "'' | 'E1' room temp ultrahigh | 'E2' water temp ultrahigh | "
                 "'flow' flow alarm (T-503 alarm list)")
    a.state_attr("display", Sdf.ValueTypeNames.String, "", "T-503 display text")
    a.state_attr("time_scale", Fl, 1.0, "thermal time per physics second (validation / fast-forward); writable")
    r = a.save(dims_m=(L, W, H_TOP + H_HANDLE), extra=dict(
        cooling_capacity_w=1430.0, tank_l=6.0, rated_flow_lpm=8.0, net_weight_kg=M_NET,
        rocker_stop_on_rad=-2 * phc, key_stroke_m=STROKE))
    print(f"total {r['mass']:.2f} kg (net {M_NET} + water {V_WATER*998:.1f}); shell {m_shell:.2f} kg; rocker stop "
          f"{math.degrees(phc):.2f} deg")


if __name__ == "__main__":
    main()
