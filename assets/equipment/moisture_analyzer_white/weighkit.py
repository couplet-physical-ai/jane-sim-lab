"""weighkit: shared helpers for the weighing instruments of this worker (bench_scale_ne, moisture_analyzer_white).

A local helper (not _lib): identical copies live in each asset dir so an id never imports another id.

- weigh_pan(): round stainless pan on a stem, prismatic Z joint whose PD drive is the balance's force
  restoration (EMFC servo / load cell) with physical overload and lift-off stops (collision geometry).
  The reading is the drive force: F = k * (target - q), so reading_g = k * (q_zero - q) / g * 1000.
- key(): a keypad key = small cap on a prismatic joint (-Z press), dome return modelled as a soft preloaded spring
  (nearly constant force over the 0.5 mm stroke, like a tactile dome's plateau), flange-under-bezel top stop,
  cap-on-panel bottom stop, exowatt.tol for the sub-millimetre stroke.

  Why soft + preloaded (Isaac 6.1 diagnosis 2026-11-12, scratch runs on lab-sim): a stiff linear return spring on a
  0.9 g cap (1500 N/m: natural frequency 209 Hz, omega*dt = 5.5 at 240 Hz) is beyond what the PhysX joint drive
  integrates: with the key's collision OFF and 20 N pushing it down, the drive drove the cap UP +2.4 mm (+61 mm with
  zero damping) instead of 13 mm down, i.e. a spurious upward force pinned the flange against the bezel, which is
  the "+0.2 mm stall at 80 N" (no wedge, no contact problem: clearance, contact offset, CCD, iterations and the
  angular-velocity clamp changed nothing). k = 20 N/m with the target 100 mm above (omega*dt 0.63) gave the right
  CPU equilibria but chattered under GPU dynamics (Isaac 6.1 --gpu-full 2026-11-12: +0.6/+1.0 mm over the top stop,
  stalled at -0.1 of -0.5 mm). Now the CONVENTIONS short-stroke key recipe + GPU addendum (chiller_cw5200 values
  scaled to the 0.87 g cap): k 120 N/m (k dt^2 / m = 2.4 <= 3), damping 0.5 N s/m (c dt / m = 2.4 <= 3), target
  ~13.6 mm above the top stop -> 1.6 N at the top stop, 1.73 N bottomed (dome force 1.5-2.5 N class, estimate).
- pan contact report: PhysxContactReportAPI on the pan so the behaviour reads the real normal force on it.
"""
from __future__ import annotations

G = 9.81


def set_tol(joint, tol):
    joint.GetPrim().SetCustomDataByKey("exowatt:tol", float(tol))


def weigh_pan(a, body, *, center_xy, floor_top, floor_hole_r, pan_r, pan_t, gap, k, c, over_stop, lift_stop,
              base_top, mat_pan="stainless_304", name="pan", source=""):
    """Pan top = floor_top + gap + pan_t. Stem down through the floor hole to base_top + over_stop.
    Returns (link, joint, geometry dict). Body must leave the hole free (floor ring, base below)."""
    x, y = center_xy
    pan_bot = floor_top + gap
    pan_top = pan_bot + pan_t
    stem_r = min(0.007, floor_hole_r - 0.004)
    stem_bot = base_top + over_stop
    collar_t = 0.002
    floor_t = 0.004
    collar_top = floor_top - floor_t - lift_stop          # collar under the floor plate
    pan = a.link(name, pos=(x, y, pan_bot))
    pan.cylinder("disc", pan_r, pan_t, (x, y, pan_bot + pan_t / 2), mat_pan)
    pan.cylinder("stem", stem_r, pan_bot - stem_bot, (x, y, (pan_bot + stem_bot) / 2), mat_pan)
    pan.cylinder("collar", floor_hole_r + 0.006, collar_t, (x, y, collar_top - collar_t / 2), mat_pan)
    import math
    rho = 7900.0
    m_pan = rho * math.pi * (pan_r ** 2 * pan_t + stem_r ** 2 * (pan_bot - stem_bot) + (floor_hole_r + 0.006) ** 2 * collar_t)
    j = a.prismatic(f"{name}_load", body, pan, anchor=(x, y, pan_bot), axis="Z",
                    stop=(-over_stop, lift_stop), stiffness=k, damping=c, target=m_pan * G / k,
                    notes=f"weighing system: drive = force restoration (k {k:.0f} N/m, c {c} N s/m); the pan's own "
                          "weight is in the drive target (set in the build). Reading = k (q_zero - q) / g. Stops: stem "
                          f"bottom on the base (overload, -{over_stop*1000:.1f} mm) / collar under the floor plate "
                          f"(lift-off, +{lift_stop*1000:.1f} mm)", source=source)
    set_tol(j, min(over_stop, lift_stop) * 0.4)
    geo = dict(pan_top=pan_top, pan_bot=pan_bot, stem_bot=stem_bot, collar_top=collar_top, floor_t=floor_t,
               pan_r=pan_r, k=k, m_pan=m_pan)
    return pan, j, geo


def floor_ring(body, *, center_xy, half_x, half_y, top, t, hole_r, mat, name="floor"):
    """Plate around a square hole of half-size hole_r (4 boxes)."""
    x0, y0 = center_xy
    z = top - t / 2
    xs = (x0 - half_x, x0 + half_x)
    ys = (y0 - half_y, y0 + half_y)
    body.box(f"{name}_xn", (x0 - hole_r - xs[0], ys[1] - ys[0], t), ((xs[0] + x0 - hole_r) / 2, y0, z), mat)
    body.box(f"{name}_xp", (xs[1] - x0 - hole_r, ys[1] - ys[0], t), ((xs[1] + x0 + hole_r) / 2, y0, z), mat)
    body.box(f"{name}_yn", (2 * hole_r, y0 - hole_r - ys[0], t), (x0, (ys[0] + y0 - hole_r) / 2, z), mat)
    body.box(f"{name}_yp", (2 * hole_r, ys[1] - y0 - hole_r, t), (x0, (ys[1] + y0 + hole_r) / 2, z), mat)


def key(a, body, name, *, center, panel_top, size=0.012, stroke=0.0005, rise=0.0003, k=120.0, c=0.5, preload=1.6,
        mat="abs_plastic", mat_bezel="abs_plastic", source=""):
    """Key cap (size x size x 4 mm) whose bottom rests `stroke` above panel_top when up. Top stop: a 1 mm
    flange 2 mm wider than the cap rises `rise` into a bezel ring. Returns (link, joint, aff)."""
    x, y = center
    h = 0.004
    cap_bot = panel_top + stroke
    lk = a.link(f"key_{name}", pos=(x, y, cap_bot))
    lk.box("cap", (size, size, h), (x, y, cap_bot + h / 2), mat)
    fl = size + 0.004
    lk.box("flange", (fl, fl, 0.001), (x, y, cap_bot + 0.0005), mat)
    bz_bot = cap_bot + 0.001 + rise
    bz_t = 0.002
    inner = size / 2 + 0.0006
    outer = fl / 2 + 0.003
    w = outer - inner
    zc = bz_bot + bz_t / 2
    body.box(f"bezel_{name}_xn", (w, 2 * outer, bz_t), (x - inner - w / 2, y, zc), mat_bezel)
    body.box(f"bezel_{name}_xp", (w, 2 * outer, bz_t), (x + inner + w / 2, y, zc), mat_bezel)
    body.box(f"bezel_{name}_yn", (2 * inner, w, bz_t), (x, y - inner - w / 2, zc), mat_bezel)
    body.box(f"bezel_{name}_yp", (2 * inner, w, bz_t), (x, y + inner + w / 2, zc), mat_bezel)
    pre = rise + preload / k     # spring rest point far above the top stop -> ~constant force (dome plateau)
    j = a.prismatic(f"key_{name}", body, lk, anchor=(x, y, cap_bot), axis="Z", stop=(-stroke, rise),
                    stiffness=k, damping=c, target=pre,
                    notes=f"key: tactile-dome return as a soft preloaded spring (k {k:.0f} N/m, damping {c} N s/m, target "
                          f"{pre*1000:.1f} mm -> {preload:.2f} N at the top stop, {k*(pre+stroke):.2f} N bottomed; dome "
                          "force estimate, 1.5-2.5 N class); k dt^2/m and c dt/m <= 3 so the PhysX drive integrates it "
                          "on a 0.87 g cap on CPU and GPU (CONVENTIONS short-stroke keys; see weighkit.py); stops "
                          f"cap on the panel (-{stroke*1000:.1f} mm) / flange under the bezel (+{rise*1000:.1f} mm)",
                    source=source)
    set_tol(j, 0.0001)
    aff = a.affordance(lk, f"key_{name}", pos=(x, y, cap_bot + h), approach=(0, 0, -1), close=(0, 1, 0),
                       type="push_button", joint=f"key_{name}", action_dir=(0, 0, -1), open_at=-stroke * 0.8,
                       grip_width_m=size, grip_depth_m=0.0,
                       notes=f"press down with a fingertip (~{preload:.1f} N, {k*(pre+stroke):.2f} N bottomed); released it "
                             "springs back")
    return lk, j, aff


def finish_stage(path, key_links=(), pan_links=("pan",), contact_offset=0.001, key_contact_offset=0.0005):
    """Post-process the saved .usda: tight contact offsets (thin glass, sub-mm gaps), restOffset 0; key caps
    0.5 mm offsets and the PhysX angular-velocity clamp raised (solver default, not hardware); contact report on
    the pan (behaviour reads the real normal force)."""
    from pxr import Sdf, Usd, UsdPhysics
    st = Usd.Stage.Open(str(path))
    root = st.GetDefaultPrim().GetPath()
    keyp = [str(root.AppendChild(k)) + "/" for k in key_links]
    for pr in st.Traverse():
        ps = str(pr.GetPath())
        if "/collision/" in ps and pr.HasAPI(UsdPhysics.CollisionAPI):
            co = key_contact_offset if any(ps.startswith(k) for k in keyp) else contact_offset
            pr.AddAppliedSchema("PhysxCollisionAPI")
            pr.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(co)
            pr.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
    for k in key_links:
        pr = st.GetPrimAtPath(root.AppendChild(k))
        pr.CreateAttribute("physxRigidBody:maxAngularVelocity", Sdf.ValueTypeNames.Float).Set(1e7)
    for pl in pan_links:
        pr = st.GetPrimAtPath(root.AppendChild(pl))
        pr.AddAppliedSchema("PhysxContactReportAPI")
        pr.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.0)
    st.GetRootLayer().Save()
