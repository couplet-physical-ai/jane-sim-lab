"""Behaviour of door_vestibule: the surface closer's hydraulics + door state (no Isaac import).

The closer SPRING is the hinge drive's stiffness/target (authored in the asset). A real rack-and-pinion
closer (LCN 4040XP class) is hydraulically asymmetric, which a symmetric PhysX drive damping cannot be:

  opening, below the backcheck angle   check valve open: ~free flow          C_OPEN       5 N*m*s/rad
  opening, beyond BC_START (70 deg)    backcheck valve (cushions the swing)  C_BACKCHECK 25 N*m*s/rad
  closing, above LATCH_ZONE (12 deg)   sweep valve (ADA 404.2.8.1: 90->12 deg >= 5 s)  C_SWEEP 70
  closing, below LATCH_ZONE            latch-speed valve (faster: drives the bolt over the strike) C_LATCH 30

step() reads the hinge angle, picks the damping from the motion direction and angle, and writes it to the
hinge drive (USD drive:angular:physics:damping, per degree) only when it changes. Without this script
the authored damping (= C_SWEEP) applies both ways (door still closes and latches; opening is stiffer).

State attributes on the root (exowatt:*): door_angle_deg (double), door_closed (bool, < 1 deg),
latched (bool: door < 1 deg and bolt > 4.7 mm out of the leaf edge, i.e. > 1.5 mm into the strike pocket).

validation_scenario(ctx) runs the real sequence (see README): push/pull the latched door -> stays shut;
lever down -> latch retracts; hold the lever and push -> unlatches and opens; release the lever when
ajar and push the leaf at a steady 0.08 rad/s to the open stop (measuring the opening force); release ->
the closer shuts it (90 -> 12 deg time measured), the bolt rides the strike lip and re-latches; the
corridor-side lever retracts the latch too.
"""
from __future__ import annotations

import math

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

D2R = math.pi / 180.0
C_OPEN, C_BACKCHECK, C_SWEEP, C_LATCH = 5.0, 25.0, 70.0, 30.0     # N*m*s/rad
BC_START, LATCH_ZONE = 70.0 * D2R, 12.0 * D2R
W_EPS = 0.01                                                      # rad/s direction threshold
LATCHED_Q = -0.0080      # latch coordinate above which the bolt is > 4.7 mm out of the edge (pocket at 3.2 mm)


def _M(prim):
    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), float).T


class Behavior:
    def __init__(self, stage, root_path):
        self.stage = stage
        self.root_path = root_path
        self.root = stage.GetPrimAtPath(root_path)
        self.harness = None
        jp = stage.GetPrimAtPath(f"{root_path}/joints/hinge")
        self.drive = UsdPhysics.DriveAPI(jp, "angular")
        self.c_attr = self.drive.GetDampingAttr()
        self.frame = stage.GetPrimAtPath(f"{root_path}/frame")
        self.leaf = stage.GetPrimAtPath(f"{root_path}/leaf")
        self.latch = stage.GetPrimAtPath(f"{root_path}/latch")
        self._rel0_leaf = self._rel(self.frame, self.leaf)
        self._rel0_latch = self._rel(self.leaf, self.latch)
        self.prev = None
        self.c_now = None
        self.mode = "sweep"
        self.angle = 0.0
        self.omega = 0.0
        self.latch_q = 0.0
        self._state = None

    # -- joint coordinates ---------------------------------------------------------------
    @staticmethod
    def _rel(a, b):
        return np.linalg.inv(_M(a)) @ _M(b)

    def _read(self):
        h = self.harness
        if h is not None:
            try:
                return h.joint_pos("hinge"), h.joint_pos("latch")
            except Exception:  # noqa: BLE001
                pass
        # pure-USD path (poses written back by the simulator): leaf rotation about -Z relative to the frame
        R = (np.linalg.inv(self._rel0_leaf) @ self._rel(self.frame, self.leaf))[:3, :3]
        th = math.atan2(R[0, 1], R[0, 0])          # rotation about -Z, opening positive
        d = (np.linalg.inv(self._rel0_latch) @ self._rel(self.leaf, self.latch))[:3, 3]
        return th, float(d[1])

    # -- step ----------------------------------------------------------------------------
    def step(self, dt):
        th, q = self._read()
        w = 0.0 if self.prev is None else (th - self.prev) / dt
        self.prev = th
        self.angle, self.omega, self.latch_q = th, w, q
        if w > W_EPS:
            mode = "backcheck" if th > BC_START else "open"
        elif w < -W_EPS:
            mode = "latch" if th < LATCH_ZONE else "sweep"
        else:
            mode = self.mode if self.mode in ("sweep", "latch") else ("latch" if th < LATCH_ZONE else "sweep")
        self.mode = mode
        c = {"open": C_OPEN, "backcheck": C_BACKCHECK, "sweep": C_SWEEP, "latch": C_LATCH}[mode]
        if c != self.c_now:
            self.c_attr.Set(float(c * D2R))          # USD angular drive damping is per degree
            self.c_now = c
        closed = th < 1.0 * D2R
        st = (round(math.degrees(th), 1), closed, closed and q > LATCHED_Q)
        if st != self._state:
            self._state = st
            self.root.GetAttribute("exowatt:door_angle_deg").Set(float(st[0]))
            self.root.GetAttribute("exowatt:door_closed").Set(bool(st[1]))
            self.root.GetAttribute("exowatt:latched").Set(bool(st[2]))


# ------------------------------------------------------------------------------------------ scenario
def _R(quat_xyzw):
    x, y, z, w = quat_xyzw
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def validation_scenario(ctx):
    dt = ctx.dt
    out = {}
    hq = lambda: ctx.joint_pos("hinge")          # noqa: E731
    lq = lambda: ctx.joint_pos("latch")          # noqa: E731
    vq = lambda: ctx.joint_pos("lever")          # noqa: E731
    deg = math.degrees

    def leaf_n():
        return _R(ctx.body_pose("leaf")[1]) @ np.array([1.0, 0, 0])

    def lever_t():
        return _R(ctx.body_pose("lever")[1]) @ np.array([0, 0, -1.0])

    def push(link, point_aff, f_vec_fn, seconds, stop_fn=None):
        n = max(1, int(round(seconds / dt)))
        for i in range(n):
            ctx.apply_force_at(link, ctx.aff_world(point_aff), f_vec_fn(i * dt), dt)
            if stop_fn is not None and stop_fn():
                return i * dt
        return seconds

    ctx.step(0.5)
    s0 = dict(hinge_deg=deg(hq()), latch_mm=lq() * 1000, lever_deg=deg(vq()), latched=bool(ctx.attr("latched")))
    out["initial_closed_latched"] = dict(s0, **{"pass": abs(s0["hinge_deg"]) < 0.5 and s0["latch_mm"] > -1.0
                                                 and s0["latched"]})
    stop_hi = math.degrees(float(list(ctx.stage.GetPrimAtPath(f"{ctx.root_path}/joints/hinge")
                                      .GetCustomDataByKey("exowatt")["stop"])[1]))
    ctx.log(f"initial: {s0}")

    # 1. latched door: push +X (vestibule push / corridor pull direction) 100 N, then -X 100 N
    mx = [0.0]
    def track():
        mx[0] = max(mx[0], hq()); return False
    push("leaf", "push_plate", lambda t: 100.0 * leaf_n(), 1.5, track)
    open_dir_max = deg(mx[0])
    mn = [0.0]
    def track2():
        mn[0] = min(mn[0], hq()); return False
    push("leaf", "push_plate", lambda t: -100.0 * leaf_n(), 1.0, track2)
    ctx.step(0.5)
    out["latched_door_holds"] = {"pass": open_dir_max < 0.5 and deg(mn[0]) > -0.2 and bool(ctx.attr("latched")),
                                 "push_100N_open_dir_max_deg": open_dir_max, "push_100N_close_dir_min_deg": deg(mn[0]),
                                 "note": "+X held by the strike pocket's +X wall (3.8 mm bolt play), -X by the frame stop"}
    ctx.log(f"latched push: +X 100 N -> {open_dir_max:.3f} deg, -X 100 N -> {deg(mn[0]):.3f} deg")

    # 2. lever down (push side): ramp 25 N/s along the lever's tangent at the grasp point
    rec = dict(f_start=None, f_full=None)
    fcur = [0.0]
    def lever_stop():
        q = vq()
        if rec["f_start"] is None and q > 2 * math.pi / 180:
            rec["f_start"] = fcur[0]
        if q > 43.0 * math.pi / 180:
            rec["f_full"] = fcur[0]; return True
        return False
    def f_lever(t):
        fcur[0] = 25.0 * t; return fcur[0] * lever_t()
    push("lever", "lever_push", f_lever, 3.0, lever_stop)
    f_hold = (rec["f_full"] or 40.0) + 5.0
    push("lever", "lever_push", lambda t: f_hold * lever_t(), 0.5)
    lat_mm, lev_deg = lq() * 1000, deg(vq())
    out["lever_retracts_latch"] = {"pass": rec["f_full"] is not None and lat_mm < -9.6 and rec["f_full"] <= 22.2,
                                   "force_start_n": rec["f_start"], "force_full_turn_n": rec["f_full"],
                                   "lever_deg": lev_deg, "latch_mm": lat_mm,
                                   "note": "grasp 85 mm from the spindle; bolt must retract > 9.5 mm to clear the strike lip; "
                                           "force <= 22.2 N (ADA 309.4)"}
    ctx.log(f"lever: start {rec['f_start']} N, full turn {rec['f_full']} N -> lever {lev_deg:.1f} deg, latch {lat_mm:.2f} mm")

    # 3. hold the lever down and push through it (+X) with a speed controller until 5 deg, then release the
    #    lever and push the leaf face above the lever at 0.08 rad/s to the open stop
    W_T, KP, KI = 0.08, 200.0, 400.0
    ctl = dict(ff=0.0, prev=hq(), F=0.0)
    log = []
    def ctl_force(target_w):
        th = hq()
        w = (th - ctl["prev"]) / dt
        ctl["prev"] = th
        ctl["ff"] = min(150.0, max(0.0, ctl["ff"] + KI * (target_w - w) * dt))
        F = min(150.0, max(0.0, ctl["ff"] + KP * (target_w - w)))
        ctl["F"] = F
        log.append((ctx.time, th, w, F))
        return F
    t0 = ctx.time
    t_unlatch = None
    for _ in range(int(6.0 / dt)):
        F = ctl_force(W_T)
        ctx.apply_force_at("lever", ctx.aff_world("lever_push"), f_hold * lever_t() + F * leaf_n(), dt)
        if t_unlatch is None and hq() > 1.0 * math.pi / 180:
            t_unlatch = ctx.time - t0
        if hq() > 5.0 * math.pi / 180:
            break
    lever_force_open = max((r[3] for r in log), default=None)
    out["unlatch_and_open"] = {"pass": hq() > 4.0 * math.pi / 180, "hinge_deg": deg(hq()), "t_to_1deg_s": t_unlatch,
                               "max_push_through_lever_n": lever_force_open}
    ctx.log(f"opened through the lever: {deg(hq()):.1f} deg, max push {lever_force_open} N")
    log.clear()
    reached = None
    for _ in range(int(40.0 / dt)):
        F = ctl_force(W_T)
        ctx.apply_force_at("leaf", ctx.aff_world("push_plate"), F * leaf_n(), dt)
        if reached is None and hq() > 92.0 * math.pi / 180:
            reached = ctx.time
        if reached is not None and ctx.time - reached > 1.0:
            break
    lever_back = deg(vq())
    arr = np.array(log) if log else np.zeros((0, 4))
    sel = arr[(arr[:, 1] > 10 * D2R) & (arr[:, 1] < 90 * D2R)] if len(arr) else arr
    k = max(1, int(0.25 / dt))
    fs = np.convolve(sel[:, 3], np.ones(k) / k, mode="valid") if len(sel) > k else sel[:, 3]
    f_max = float(fs.max()) if len(fs) else None
    f_mean = float(sel[:, 3].mean()) if len(sel) else None
    by_angle = {}
    for a_ in (15, 30, 45, 60, 75, 89):
        m = (np.abs(sel[:, 1] - a_ * D2R) < 1.0 * D2R) if len(sel) else []
        if len(sel) and m.any():
            by_angle[str(a_)] = float(sel[m, 3].mean())
    # hold at the stop with a firm push, then measure where it stays
    push("leaf", "push_plate", lambda t: 40.0 * leaf_n(), 1.0)
    th_stop = deg(hq())
    out["opening_force"] = {"pass": f_max is not None and f_max <= 22.2,
                            "max_n_10_to_90deg_0p25s_avg": f_max, "mean_n": f_mean, "by_angle_n": by_angle,
                            "speed_rad_s": W_T, "point": "push_plate (leaf face 150 mm above the lever, 0.99 m from the pin)",
                            "note": "ADA 404.2.9: interior doors 5 lbf (22.2 N), continuous force to fully open"}
    out["lever_returns_on_release"] = {"pass": abs(lever_back) < 1.0, "lever_deg": lever_back}
    out["open_stop"] = {"pass": abs(th_stop - stop_hi) < 2.0, "hinge_deg_pushed_40N": th_stop, "expected_deg": stop_hi,
                        "note": "pull-side lever meets the corridor west wall proxy"}
    ctx.log(f"opening force 10-90 deg: max {f_max} N, mean {f_mean} N, by angle {by_angle}; open stop {th_stop:.2f} deg; "
            f"lever back to {lever_back:.2f} deg")

    # 4. release: closer closes it; time 90 -> 12 deg; bevel rides the strike; re-latch
    t90 = t12 = t_closed = None
    lat_min = 0.0
    t_rel = ctx.time
    for _ in range(int(25.0 / dt)):
        ctx.step(dt)
        th = hq()
        if t90 is None and th <= 90 * D2R:
            t90 = ctx.time
        if t12 is None and th <= 12 * D2R:
            t12 = ctx.time
        if t12 is not None:
            lat_min = min(lat_min, lq())
        if t_closed is None and th < 0.5 * D2R and bool(ctx.attr("latched")):
            t_closed = ctx.time
        if t_closed is not None and ctx.time - t_closed > 1.0:
            break
    t_close = (t12 - t90) if (t90 is not None and t12 is not None) else None
    out["closing_time_90_to_12"] = {"pass": t_close is not None and t_close >= 5.0, "seconds": t_close,
                                    "note": "ADA 404.2.8.1: >= 5 s"}
    out["relatches"] = {"pass": t_closed is not None and lat_min < -0.0095 and bool(ctx.attr("latched")),
                        "t_release_to_latched_s": (t_closed - t_rel) if t_closed else None,
                        "t_12deg_to_latched_s": (t_closed - t12) if (t_closed and t12) else None,
                        "latch_min_mm_while_closing": lat_min * 1000, "final_latch_mm": lq() * 1000,
                        "final_hinge_deg": deg(hq()), "door_closed": bool(ctx.attr("door_closed")),
                        "latched": bool(ctx.attr("latched"))}
    ctx.log(f"closing 90->12: {t_close} s; latched after {out['relatches']['t_release_to_latched_s']} s "
            f"(bolt pushed in to {lat_min*1000:.2f} mm by the strike)")

    # 5. latched again: push holds; corridor-side lever also retracts the latch
    mx[0] = 0.0
    push("leaf", "push_plate", lambda t: 100.0 * leaf_n(), 1.0, track)
    rec2 = dict(f_full=None)
    fcur[0] = 0.0
    def lever_stop2():
        if vq() > 43.0 * math.pi / 180:
            rec2["f_full"] = fcur[0]; return True
        return False
    push("lever", "lever_pull", f_lever, 3.0, lever_stop2)
    out["relatched_holds_and_pull_lever_works"] = {
        "pass": deg(mx[0]) < 0.5 and rec2["f_full"] is not None and lq() < -0.0095,
        "push_100N_max_deg": deg(mx[0]), "pull_lever_force_full_turn_n": rec2["f_full"], "latch_mm": lq() * 1000}
    return out
