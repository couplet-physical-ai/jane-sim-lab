"""Behaviour of the Uline H-12026 mobile lab cabinet workbench casters (bench_mobile_1 / bench_mobile_2).

Canonical copy: assets/equipment/bench_mobile_1/behavior_bench_mobile_1.py (the bench_mobile_2 build copies it).
Pure python + pxr (no Isaac import). Joint angles come from the runtime's `harness.joint_pos(name)` whenever a
harness is attached (lab-equip's validation ctx, lab-robots' MachinesPlugin: live PhysX poses, correct under GPU
dynamics, where PhysX writes poses to Fabric only and USD stays at the authored pose). Without a harness they are
computed from the USD link poses and the joint frames (needs /physics/updateToUsd); with stale USD the bench simply
keeps its authored state (brakes engaged, wheels locked).

What it models (per caster k in fl, fr, rl, rr):
  * pedal over-centre detent: the brake pedal (joint caster_k_brake, 0 = engaged, negative = released)
    gets a spring (drive stiffness K) whose target is just beyond the rest stop on the side of the
    over-centre point the pedal is on, so the pedal snaps onto either stop and needs a real push to flip
    (the real lever is an over-centre cam).
  * wheel lock: while the pedal is past the over-centre point toward the wheel (engaged), the fixed joint
    caster_k_lock (fork -> wheel) is enabled, framed at the wheel's angle at the moment of engagement = the
    shoe locking the wheel (rigid). The shoe's own contact with the tread is filtered (a 0.16 kg pedal cannot
    lock a wheel under a 133 kg bench in PhysX). It replaced a stiff axle drive (1e6 N*m/rad) that GPU PhysX
    did not hold in the composed lab (lab-world, tools/isaac/disturb_test.py).
  * rolling resistance: while caster k is released, Coulomb stick-slip friction of at most F_rr = Crr * N (PU tread
    on concrete) at its floor contact: joints/caster_k_rolling, a planar stiffness-only spring from the floor
    (k = F_rr / presliding distance, 1 mm) whose target is an anchor; the behaviour drags the anchor along whenever
    the live contact point is farther than the presliding distance from it (elastoplastic friction: sticks below
    F_rr, slides at F_rr). Position-based, so GPU velocity jitter does not drive it.
  * braked hold: while caster k is engaged the same spring carries F_hold = mu_s N r / lead (the locked tread
    scrubbing about its patch while the fork swings about the swivel: the braked caster's weakest way to move), so
    the braked bench sticks elastically under small loads and springs back; GPU contact friction alone let it
    ratchet ~0.5 mm per robot contact step (lab-robots P5).
    It replaced an axle-damping law c = T_rr / max(|w|, w0): GPU PhysX does not apply joint drive damping
    faithfully (a pushed bench crept on at 7-10 mm/s), stiffness drives match CPU. The axle keeps only its
    bearing damping (0.002 N m s/rad).
State written to the root prim: exowatt:brake_<k> (bool), exowatt:brakes_engaged (all four engaged),
exowatt:brakes_any_engaged.
"""
from __future__ import annotations

import math

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

CORNERS = ("fl", "fr", "rl", "rr")
AXES = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}
DEG = math.pi / 180.0


def _frame(pos, rot):
    m = Gf.Matrix4d(1.0)
    m.SetRotateOnly(Gf.Quatd(rot) if rot is not None else Gf.Quatd(1, 0, 0, 0))
    m.SetTranslateOnly(Gf.Vec3d(pos) if pos is not None else Gf.Vec3d(0, 0, 0))
    return m


class _Joint:
    def __init__(self, stage, prim):
        j = UsdPhysics.Joint(prim)
        self.prim = prim
        self.b0 = stage.GetPrimAtPath(j.GetBody0Rel().GetTargets()[0])
        self.b1 = stage.GetPrimAtPath(j.GetBody1Rel().GetTargets()[0])
        self.F0 = _frame(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get())
        self.F1 = _frame(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get())
        tok = UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get() or "X"
        self.axis = AXES[str(tok)]
        # eqkit authors localRot0 == localRot1 at the authored pose, so the raw twist is 0 there (same
        # convention as the validation harness)

    def raw(self):
        t = Usd.TimeCode.Default()
        W0 = UsdGeom.Xformable(self.b0).ComputeLocalToWorldTransform(t)
        W1 = UsdGeom.Xformable(self.b1).ComputeLocalToWorldTransform(t)
        J0, J1 = self.F0 * W0, self.F1 * W1          # row-vector convention: local -> world
        rel = J1 * J0.GetInverse()                    # frame 1 expressed in frame 0
        rel.Orthonormalize()
        q = rel.ExtractRotationQuat()
        im = q.GetImaginary()
        ang = 2.0 * math.atan2(im[0] * self.axis[0] + im[1] * self.axis[1] + im[2] * self.axis[2], q.GetReal())
        return (ang + math.pi) % (2 * math.pi) - math.pi


class Behavior:
    def __init__(self, stage, root_path):
        self.stage = stage
        self.root = stage.GetPrimAtPath(root_path)
        g = lambda n, d: (self.root.GetAttribute(f"exowatt:{n}").Get()  # noqa: E731
                          if self.root.GetAttribute(f"exowatt:{n}") else d)
        self.k_detent = float(g("brake_detent_nm_per_rad", 1.2))
        self.preload = float(g("brake_detent_preload_rad", 0.05))
        self.c_bearing = float(g("axle_bearing_damping_nms", 0.002))
        self.t_rr = float(g("rolling_resistance_torque_nm", 0.2))
        self.w0 = float(g("rolling_resistance_w0_rps", 0.05))
        self.f_rr = float(g("rolling_resistance_force_n", self.t_rr / 0.0635))
        crr, m0 = g("rolling_resistance_crr", None), g("unladen_mass_kg", None)
        m_tot = (float(m0) + float(g("payload_kg", 0.0) or 0.0)) if m0 is not None else None
        if crr is not None and m_tot:
            self.f_rr = float(crr) * m_tot * 9.81 / 4.0         # Crr x N per caster, N = laden weight / 4
        self.d_rr = float(g("rolling_resistance_presliding_m", 0.001))
        self.k_rr = self.f_rr / max(self.d_rr, 1e-6)
        # pre-sliding damping per caster (N s/m), ~0.7 of critical for a quarter of the laden bench on the stick
        # spring; only below rolling_resistance_stick_speed_mps (its force then stays < c v_s << F)
        m_q = (m_tot or 133.4) / 4.0
        self.c_rr = float(g("rolling_resistance_stick_damping_nsm", 0.7 * 2 * math.sqrt(self.k_rr * m_q)))
        self.v_stick = float(g("rolling_resistance_stick_speed_mps", 0.002))
        # braked hold: while caster k is engaged the same floor spring carries the braked caster's static friction,
        # F_hold = mu_s N r / lead per caster: a wheel-lock caster still swivels, so the weakest way for the bench to
        # move is the locked tread scrubbing about its contact patch (torsional patch radius r) while the fork swings
        # about the swivel axis (lead); below F_hold the bench sticks elastically (presliding 1 mm) and springs back.
        # GPU PhysX alone let the braked bench ratchet 0.2-0.8 mm per robot contact step (lab-robots P5, 2026-11-13):
        # contact friction creeps under sustained small loads there and the swivel damping is ignored
        n_k = (m_tot or 133.4) * 9.81 / 4.0
        self.f_hold = float(g("brake_hold_force_n", float(g("brake_hold_mu", 0.7)) * n_k
                              * float(g("brake_hold_patch_r_m", 0.008)) / float(g("brake_hold_lead_m", 0.041))))
        self.d_hold = float(g("brake_hold_presliding_m", 0.001))
        self.body_path = f"{root_path}/body"
        self._pose_prev_t = None
        self.harness = None          # set by the runtime (validation ctx / lab-robots MachinesPlugin): live joints
        self.c = {}
        self.casters = {}
        jroot = f"{root_path}/joints"
        for k in CORNERS:
            pb = stage.GetPrimAtPath(f"{jroot}/caster_{k}_brake")
            pa = stage.GetPrimAtPath(f"{jroot}/caster_{k}_axle")
            if not (pb and pa):
                continue
            cd = pb.GetCustomDataByKey("exowatt") or {}
            stop = list(cd.get("stop", [-0.384, 0.0]))
            thr = self.root.GetAttribute(f"exowatt:brake_threshold_{k}_rad")
            self.casters[k] = dict(brake=_Joint(stage, pb), axle=_Joint(stage, pa), lo=float(stop[0]),
                                   hi=float(stop[1]), thr=float(thr.Get()) if thr else 0.5 * (stop[0] + stop[1]),
                                   ad=pa.GetAttribute("drive:angular:physics:damping"),
                                   ak=pa.GetAttribute("drive:angular:physics:stiffness"),
                                   at=pa.GetAttribute("drive:angular:physics:targetPosition"),
                                   bt=pb.GetAttribute("drive:angular:physics:targetPosition"),
                                   bk=pb.GetAttribute("drive:angular:physics:stiffness"),
                                   lock=stage.GetPrimAtPath(f"{jroot}/caster_{k}_lock"),
                                   wprev=None, w=0.0, engaged=None)
            pr = stage.GetPrimAtPath(f"{jroot}/caster_{k}_rolling")
            if pr:
                j = UsdPhysics.Joint(pr)
                self.casters[k]["rr"] = dict(
                    lp0=Gf.Vec3d(j.GetLocalPos0Attr().Get()), lp1=Gf.Vec3d(j.GetLocalPos1Attr().Get()),
                    k=[pr.GetAttribute(f"drive:{ax}:physics:stiffness") for ax in ("transX", "transY")],
                    tgt=[pr.GetAttribute(f"drive:{ax}:physics:targetPosition") for ax in ("transX", "transY")],
                    c=[pr.GetAttribute(f"drive:{ax}:physics:damping") for ax in ("transX", "transY")],
                    anchor=None, f=(0.0, 0.0))
        self.t = 0.0

    def _q(self, k, which):
        """live joint coordinate: the harness (PhysX) when attached, else the USD link poses"""
        h = self.harness
        if h is not None:
            try:
                return float(h.joint_pos(f"caster_{k}_{which}"))
            except Exception:  # noqa: BLE001 - fall back to USD
                pass
        return self.casters[k][which].raw()

    def _body_world(self):
        """the bench body's world matrix (Gf row-vector convention): harness (PhysX) when attached, else USD"""
        h = self.harness
        if h is not None:
            try:
                pos, q = h.body_pose(self.body_path)        # q = (x, y, z, w)
                m = Gf.Matrix4d(1.0)
                m.SetTransform(Gf.Rotation(Gf.Quatd(float(q[3]), float(q[0]), float(q[1]), float(q[2]))),
                               Gf.Vec3d(*[float(v) for v in pos]))
                return m
            except Exception:  # noqa: BLE001 - fall back to USD
                pass
        return UsdGeom.Xformable(self.stage.GetPrimAtPath(self.body_path)).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default())

    def _rolling(self, c, released, Mb, dt):
        """caster c's rolling resistance: stick-slip anchor of its floor spring (see the module doc)"""
        rr = c.get("rr")
        if rr is None:
            return
        pw = Mb.Transform(rr["lp1"])                         # contact point (world) carried by the body
        x = (pw[0] - rr["lp0"][0], pw[1] - rr["lp0"][1])     # the spring's planar coordinate (frame 0 = world at lp0)
        F, dpre = (self.f_rr, self.d_rr) if released else (self.f_hold, self.d_hold)
        mode = "roll" if released else "hold"
        if rr.get("mode") != mode:                           # brake engaged / released: a fresh anchor where it is
            rr["mode"], rr["anchor"] = mode, None
        if F <= 0.0:
            rr["anchor"], rr["f"] = None, (0.0, 0.0)
            rr["xp"] = x
            rr["hist"] = []
            for a in rr["k"] + rr.get("c", []):
                self._set(a, 0.0, rel=1e-6)
            return
        k_now = F / max(dpre, 1e-6)
        if rr["anchor"] is None:
            rr["anchor"], rr["xp"], rr["v"] = x, x, (0.0, 0.0)
            rr["hist"] = []
        hist = rr.setdefault("hist", [])
        hist.append(x)
        if len(hist) > 25:
            del hist[0]
        # velocity for the pre-sliding damping: over a 0.1 s window (GPU pose jitter, ~0.05 mm per step, makes a
        # one-step velocity noisy by ~10 mm/s, which the damping would turn into random forces up to F)
        n = len(hist) - 1
        vd = ((hist[-1][0] - hist[0][0]) / (n * dt), (hist[-1][1] - hist[0][1]) / (n * dt)) if n and dt > 0 else (0.0, 0.0)
        # the spring is solved implicitly at the END of the coming step: aim at where the contact will be then
        # (x + v dt), else a rolling bench would stretch the stiff friction spring by v dt every step (a viscous drag)
        if dt > 0:
            rr["v"] = tuple(0.5 * rr["v"][i] + 0.5 * (x[i] - rr["xp"][i]) / dt for i in range(2))
        rr["xp"] = x
        lx, ly = rr["v"][0] * dt, rr["v"][1] * dt
        ll = math.hypot(lx, ly)
        if ll > dpre:                   # lead capped at the presliding distance (a wall stop must not shove the bench)
            lx, ly = lx * dpre / ll, ly * dpre / ll
        x = (x[0] + lx, x[1] + ly)
        dx, dy = x[0] - rr["anchor"][0], x[1] - rr["anchor"][1]
        d = math.hypot(dx, dy)
        if d > dpre:                                          # sliding: drag the anchor, force stays at F
            s = dpre / d
            rr["anchor"] = (x[0] - dx * s, x[1] - dy * s)
            dx, dy = dx * s, dy * s
        rr["f"] = (-k_now * dx, -k_now * dy)
        tgt = list(rr["anchor"])
        # pre-sliding damping (LuGre sigma1) while the contact sticks, as the drive's own implicit damping: without it
        # the bench rings on the stick springs (1-1.6 Hz) and creeps under half the friction force. Only while
        # sticking AND slower than v_stick (0.1 s window): the drive damping is not bounded by F, so at rolling speed
        # it would add c v (8 N per caster at 17 mm/s) on top of the Coulomb force.
        c_now = self.c_rr if (released and d <= dpre and math.hypot(*vd) < self.v_stick) else 0.0
        for a in rr.get("c", []):
            self._set(a, c_now, rel=1e-6)
        for i in range(2):
            self._set(rr["k"][i], k_now, rel=1e-6)
            if rr["tgt"][i] and abs((rr["tgt"][i].Get() or 0.0) - tgt[i]) > 1e-8:
                rr["tgt"][i].Set(float(tgt[i]))

    def brake_angle(self, k):
        return self._q(k, "brake")

    def _lock(self, c, on, qa):
        """enable the wheel lock framed at the current axle angle qa (fixed joint: frame 1 = Ry(-qa) in the wheel), or
        disable it"""
        lp = c["lock"]
        if not lp:
            return
        en = lp.GetAttribute("physics:jointEnabled")
        if on:
            r = lp.GetAttribute("physics:localRot1")
            r.Set(Gf.Quatf(math.cos(-qa / 2), Gf.Vec3f(0.0, math.sin(-qa / 2), 0.0)))
        if not en or en.Get() != on:
            (en or lp.CreateAttribute("physics:jointEnabled", Sdf.ValueTypeNames.Bool)).Set(bool(on))

    def joint_angle(self, name):
        """the joint angle from the USD link poses (what a pure-USD runtime sees)"""
        for k, c in self.casters.items():
            if name == f"caster_{k}_brake":
                return c["brake"].raw()
            if name == f"caster_{k}_axle":
                return c["axle"].raw()
        raise KeyError(name)

    def _set(self, attr, v, rel=0.02):
        if not attr:
            return
        old = attr.Get()
        if old is None or abs(old - v) > rel * max(abs(v), 1e-9):
            attr.Set(float(v))

    def step(self, dt):
        self.t += dt
        all_on, any_on = True, False
        try:
            Mb = self._body_world()
        except Exception:  # noqa: BLE001
            Mb = None
        for k, c in self.casters.items():
            qb = self._q(k, "brake")
            engaged = qb > c["thr"]
            # over-centre detent: spring toward the stop on this side (+ preload into the stop)
            tgt = (c["hi"] + self.preload) if engaged else (c["lo"] - self.preload)
            self._set(c["bt"], tgt / DEG, rel=1e-4)
            self._set(c["bk"], self.k_detent * DEG, rel=1e-4)
            # wheel speed from the axle angle (unwrapped finite difference, light low-pass)
            qa = self._q(k, "axle")
            if c["wprev"] is not None and dt > 0:
                d = (qa - c["wprev"] + math.pi) % (2 * math.pi) - math.pi
                c["w"] = 0.7 * c["w"] + 0.3 * (d / dt)
            c["wprev"] = qa
            if engaged != c["engaged"]:            # engaged: lock the wheel where it is; released: free it
                self._lock(c, engaged, qa)
            self._set(c["ak"], 0.0)
            self._set(c["ad"], self.c_bearing * DEG)
            if Mb is not None:
                self._rolling(c, not engaged, Mb, dt)
            if engaged != c["engaged"]:
                c["engaged"] = engaged
                a = self.root.GetAttribute(f"exowatt:brake_{k}")
                if a:
                    a.Set(bool(engaged))
            all_on &= engaged
            any_on |= engaged
        for n, v in (("brakes_engaged", all_on), ("brakes_any_engaged", any_on)):
            a = self.root.GetAttribute(f"exowatt:{n}")
            if a and a.Get() != v:
                a.Set(bool(v))


# ------------------------------------------------------------------------------ validation scenario
def _body_xy(ctx):
    p, _ = ctx.body_pose("body")
    return p


def _dist(p, q):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p[:2], q[:2])))


def validation_scenario(ctx):
    """Braked bench holds a 200 N push; pedals release; measured breakaway/rolling force; coast to rest;
    re-engage; holds again."""
    beh = ctx.behavior
    out = {}
    body = ctx.root_path + "/body"
    links = ["body", "door_l", "door_r", "handle"] + [f"{p}_{k}" for k in CORNERS for p in ("fork", "wheel", "pedal")]
    prev = {l: ctx.body_pose(l)[0] for l in links}
    vmax = {l: 0.0 for l in links}
    for _ in range(120):
        ctx.step(ctx.dt)
        for l in links:
            p = ctx.body_pose(l)[0]
            vmax[l] = max(vmax[l], math.dist(p, prev[l]) / ctx.dt)
            prev[l] = p
    ctx.log("start transient max link speed m/s: " + str({l: round(v, 3) for l, v in vmax.items()}))
    # 0. behaviour's USD joint angles == harness joint coordinates
    err = 0.0
    for k in CORNERS:
        for jn in (f"caster_{k}_brake", f"caster_{k}_axle"):
            d = beh.joint_angle(jn) - ctx.joint_pos(jn)
            err = max(err, abs((d + math.pi) % (2 * math.pi) - math.pi))
    out["usd_joint_angles_match"] = {"pass": err < 2e-3, "max_err_rad": err}
    out["authored_brakes_engaged"] = bool(ctx.attr("brakes_engaged"))
    def edge_now():
        return ctx.aff_world("push_edge")

    def hold_test(label, direction, limit, F=200.0, hold_s=1.0):
        """Braked bench pushed at the top front edge. Along the wheel rolling direction (X) it must not
        move (< 5 mm). Sideways a wheel-lock caster still swivels: the bench shifts by at most the swivel
        lead per caster (2 x 41 mm worst case) and must then stop (real behaviour of side-brake casters)."""
        p0 = _body_xy(ctx)
        q0 = {jn: ctx.joint_pos(jn) for jn in ctx.joint_names() if jn.startswith("caster_")}
        n = 30
        for i in range(n):                       # ramp to F over 0.5 s, hold 1.5 s
            f = F * (i + 1) / n
            ctx.apply_force_at(body, edge_now(), [direction[0] * f, direction[1] * f, 0.0], 0.5 / n)
        ctx.apply_force_at(body, edge_now(), [direction[0] * F, direction[1] * F, 0.0], hold_s)
        p_m = _body_xy(ctx)
        ctx.apply_force_at(body, edge_now(), [direction[0] * F, direction[1] * F, 0.0], 0.5)
        v_end = _dist(_body_xy(ctx), p_m) / 0.5
        ctx.step(0.3)
        disp = _dist(_body_xy(ctx), p0)
        moved = {jn: round(ctx.joint_pos(jn) - q, 4) for jn, q in q0.items()}
        damp = {k: c["ad"].Get() for k, c in beh.casters.items()}
        ctx.log(f"{label}: joint moves {moved}; axle damping attr (USD units) {damp}")
        out[label] = {"pass": disp < limit and v_end < 0.002, "push_n": F, "displacement_m": disp,
                      "limit_m": limit, "speed_last_0_5s_mps": v_end,
                      "brakes_engaged": bool(ctx.attr("brakes_engaged"))}

    # latch: with the L-handle hanging down (locked) a 40 N pull on the right door and on the left door's edge
    # must not open them (cam on the strike / astragal), and the handle must stay down
    q_r = ctx.press("door_r/aff_pull", 40.0, 1.0)
    q_l = ctx.press("door_l/aff_edge", 40.0, 1.0)
    ctx.step(0.3)
    out["latched_doors_hold_40n_pull"] = {
        "pass": abs(ctx.joint_pos("door_r_hinge")) < math.radians(3) and abs(ctx.joint_pos("door_l_hinge")) < math.radians(3)
        and abs(ctx.joint_pos("handle_turn")) < math.radians(5),
        "door_r_deg": math.degrees(ctx.joint_pos("door_r_hinge")), "door_l_deg": math.degrees(ctx.joint_pos("door_l_hinge")),
        "handle_deg": math.degrees(ctx.joint_pos("handle_turn")), "press_r": str(q_r), "press_l": str(q_l)}
    hold_test("braked_holds_200n_toward_wall", (-1.0, 0.0), 0.005)
    hold_test("braked_holds_200n_sideways", (0.0, 1.0), 0.092)
    # 1. release all four brakes (press the rear end of each pad down)
    rel = {}
    for k in CORNERS:
        ctx.press(f"brake_off_{k}", 40.0, 0.4)
        ctx.step(0.2)
        rel[k] = ctx.joint_pos(f"caster_{k}_brake")
    ctx.step(0.3)
    out["release_all"] = {"pass": (not ctx.attr("brakes_any_engaged")) and all(v < -0.2 for v in rel.values()),
                          "pedal_rad": rel}

    # 2. breakaway / rolling force: ramp a push at the top front edge toward the wall (-X) and sideways (+Y)
    def roll_test(label, direction, rate=10.0, fmax=200.0, fpass=100.0):
        """fpass: along the wheels' rolling direction a 133 kg bench on 5" PU casters must roll at <= 100 N;
        sideways the four trailing casters first have to swivel 90 deg (scrubbing the treads about the 41 mm
        lead), so up to 150 N is accepted there (measured value reported, not tuned)."""
        p0 = _body_xy(ctx)
        F, f_break, t = 0.0, None, 0.0
        prev = p0
        while F < fmax:
            F += rate / 60.0
            ctx.apply_force_at(body, edge_now(), [direction[0] * F, direction[1] * F, 0.0], 1 / 60.0)
            p = _body_xy(ctx)
            v = _dist(p, prev) * 60.0
            prev = p
            if f_break is None and (_dist(p, p0) > 0.003 and v > 0.005):
                f_break = F
                break
        res = {"breakaway_force_n": f_break}
        if f_break is not None:
            # keep pushing with the breakaway force for 2 s: steady rolling speed
            p1 = _body_xy(ctx)
            ctx.apply_force_at(body, edge_now(), [direction[0] * f_break, direction[1] * f_break, 0.0], 1.0)
            pa = _body_xy(ctx)
            ctx.apply_force_at(body, edge_now(), [direction[0] * f_break, direction[1] * f_break, 0.0], 1.0)
            pb = _body_xy(ctx)
            res["speed_at_breakaway_force_mps"] = _dist(pb, pa)
            res["distance_pushed_m"] = _dist(pb, p1)
            ctx.apply_force_at(body, edge_now(), [direction[0] * f_break, direction[1] * f_break, 0.0], 0.1)
            pr = _body_xy(ctx)
            v_rel = _dist(pr, pb) / 0.1
            res["speed_at_release_mps"] = round(v_rel, 4)
            # let go: coast to rest (Coulomb rolling resistance: s = v^2 / (2 g Crr), ~1.3 m from 0.5 m/s at Crr 1 %;
            # sideways the push at the swivel-scrub breakaway force keeps accelerating the bench once the casters
            # have turned, so it is let go fast)
            t_stop = None
            pb = pr
            pc = pb
            for i in range(int(10.0 * 60)):
                ctx.step(1 / 60.0)
                p = _body_xy(ctx)
                if _dist(p, pc) * 60.0 < 0.001:
                    t_stop = (i + 1) / 60.0
                    break
                pc = p
            res["coast_m"] = _dist(_body_xy(ctx), pb)
            res["coast_stop_s"] = t_stop
            if res["coast_m"] > 0.01:
                res["coast_decel_mps2"] = round(v_rel ** 2 / (2 * res["coast_m"]), 4)
                res["coast_crr"] = round(res["coast_decel_mps2"] / 9.81, 4)
        res["pass_limit_n"] = fpass
        res["pass"] = bool(f_break is not None and 3.0 <= f_break <= fpass and res.get("coast_stop_s") is not None)
        out[label] = res

    roll_test("roll_push_toward_wall", (-1.0, 0.0))

    # steady rolling force: a speed servo pushes on along the rolling direction at 20 mm/s for 3 s (casters aligned by
    # the roll above); its mean force over the last 2 s is the rolling resistance (design 4 x Crr x N = 13.2 N)
    def steady_roll(label, direction, v_cmd=0.020, secs=3.0):
        hist, Fs, vs = [_body_xy(ctx)], [], []
        n = int(secs * 60)
        for i in range(n):
            w = min(len(hist) - 1, 6)
            d = (hist[-1][0] - hist[-1 - w][0], hist[-1][1] - hist[-1 - w][1]) if w else (0.0, 0.0)
            v = (d[0] * direction[0] + d[1] * direction[1]) * 60.0 / w if w else 0.0
            F = min(100.0, max(0.0, 13.0 + 1500.0 * (v_cmd - v)))
            ctx.apply_force_at(body, edge_now(), [direction[0] * F, direction[1] * F, 0.0], 1 / 60.0)
            hist.append(_body_xy(ctx))
            if i >= n - 120:
                Fs.append(F)
                vs.append(v)
        ctx.step(1.0)
        f = sum(Fs) / len(Fs)
        out[label] = {"pass": 0.7 * 13.2 <= f <= 1.3 * 13.2, "force_n": round(f, 2), "design_n": 13.2,
                      "speed_mps": round(sum(vs) / len(vs), 4)}

    steady_roll("steady_roll_force_toward_wall", (-1.0, 0.0))
    roll_test("roll_push_sideways", (0.0, 1.0), fpass=150.0)
    # 3. re-engage (press the front end of each pad down) and hold again
    eng = {}
    for k in CORNERS:
        ctx.press(f"brake_on_{k}", 40.0, 0.4)
        ctx.step(0.2)
        eng[k] = ctx.joint_pos(f"caster_{k}_brake")
    ctx.step(0.3)
    out["re_engage_all"] = {"pass": bool(ctx.attr("brakes_engaged")), "pedal_rad": eng}
    # after the sideways roll the casters trail sideways (+-Y): a push toward the wall is now across the wheels,
    # and a wheel-lock caster still swivels, so the same lead allowance as the sideways test applies (must stop)
    # (held 5 s: the swivels realign slowly - raceway friction only - before the locked wheels take the load)
    hold_test("braked_again_holds_200n_toward_wall", (-1.0, 0.0), 0.092, hold_s=5.0)
    return out
