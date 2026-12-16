"""Live guard on the contact-derived read-outs (READ-OUT ONLY: nothing here writes to the simulation, no limit, no clamp,
no rate limit; physics bit-identical with the guard on, off or in shadow).

Why (jane-hegemon l12-world/delivered2.md ROOT CAUSE 2, wristguard.md): in some scenes GPU PhysX reports contact impulses
that are an exact integer multiple N (4..13 seen) of the impulses it applied, N set by the OTHER bodies in the scene. No
tally can correct it (N is not in the report) and rigs read 1.000. The Newton wrist F/T (wrist_sense._IsaacNewton: hand
subtree Newton-Euler with the contact report) inherits it. The guard cross-checks every wrist sample against an
INDEPENDENT estimate of the same contact wrench that never touches the contact report:

    arm rows of the articulation's equation of motion (fixed base, all DOFs incl. the fingers):
        M(q) qdd + c(q, qd) + g(q) = tau + J_p(q)^T W_c          (W_c = (F_c, M_c,p): the external wrench on the hand
                                                                   subtree, force + moment about the sensor point p)
    => W_c,est = J_p^-T [ (M qdd + c + g)_arm - tau_motor ]

  - tau_motor: the arm motor law (wrist_sense.ArmTau.motor: kp (q* - q) + kd (dq* - dq) + the applied feed-forward,
    bounded by the recorded ceiling; what JointReading.tau and the capacity monitor read). NOT the contact report, NOT
    get_link_incoming_joint_force / projected joint forces.
  - M, c, g: PhysX articulation tensors on the arm's existing physics view (get_generalized_mass_matrices,
    get_coriolis_and_centrifugal_compensation_forces, get_gravity_compensation_forces): no new view is created.
  - qdd: (qd after this physics step - qd after the previous physics step) / h, every DOF (fingers too: M couples them);
    qd is read after every physics step by ``StepCapture`` (serve_lab._after_step), read only.
  - J_p: the geometric Jacobian of the 6 arm joints at p (the hand origin), built from each joint's world origin and axis
    (the same joint table as wrist_sense.ArmNewton): column j = (a_j x (p - o_j), a_j).

  The guarded reading (load convention of wrist_sense: hand frame, about the hand origin) is
      reading = -(R_h^T (K - W_c))    with K = the subtree's own kinematic wrench (sum m a - M g ..., wrist_sense)
  for both channels; the Newton reading uses W_c from the contact report, the estimate W_c,est. The comparison is on
  dW = W_c,newton - W_c,est (world axes; = the reading difference, rotated).

Validity (pre-registered in jane-hegemon l12-world/wristguard-tolerance.md; constants in ``TOL``): a sample is
UNCHECKED (no comparison, no fallback, counted) when any arm joint's motor law sits at its ceiling, the Jacobian's
condition number is above ``cond_max``, any arm |qdd| or finger |qdd| is above its transient bound, or an input is
missing / not finite. Otherwise it is CHECKED, and it FIRES when |dF| > F_abs + F_rel |F_c,est| or |dM| > M_abs + M_rel
|M_c,est| (per validity regime: ``quiet`` / ``moving``); a fired sample's reading (force AND torque) is the estimate.
Counts per arm (checked / unchecked / fired, and the reasons) are teacher-side fields of each wrist.read answer
(``guard``) and the night totals; Jane sees only the reading itself.

Switch: ``LAB_WRIST_GUARD`` = on (default) | shadow (computed and counted, the answer stays the Newton reading) | off
(not computed). Test hook: ``LAB_WRIST_GUARD_TEST_XN`` = a factor applied to the Newton contact sums (and to wipe_cover's patch force) before the guard
(fault injection for tests only; unset = 1).
"""
from __future__ import annotations

import math
import os

import numpy as np

GUARD_ENV = "LAB_WRIST_GUARD"
TOL_ID = "wristguard-tolerance.md sha256 8965c45a782d3f06"   # the pre-registered tolerance this TOL implements (jane-hegemon l12-world)
MAX_FIRES = 50   # fire windows kept per arm (onset, end, peak dF / dM, Newton and estimate at the peak)
XN_ENV = "LAB_WRIST_GUARD_TEST_XN"

# Pre-registered tolerance (jane-hegemon l12-world/wristguard-tolerance.md, sha256 recorded by Hegemon). Never tuned on
# exam episodes. Values filled from the rigs (section 3 of that file).
TOL = {
    "cap_frac": 0.98,          # motor law at >= 98 % of its ceiling: the law is clipped, the estimate is a bound -> unchecked
    "cond_max": 50.0,          # Jacobian condition number above this -> unchecked (near a singularity W_c,est blows up)
    "qdd_arm_max": 40.0,       # rad/s^2: any arm joint above -> unchecked (contact / impact / reversal transient)
    "qdd_finger_max": 20.0,    # m/s^2 (finger coordinate): above -> unchecked (gripper closing / opening transient)
    "v_slip": 0.01,            # rad/s: a joint slower than this is STICKING (its friction is anywhere in +-static effort)
    "u_move": 0.10,            # N m: model error of a SLIPPING joint's friction torque (dynamic + viscous law), per joint
    "moving_qd": 0.05,         # rad/s: any arm |qd| above -> regime "moving", else "quiet"
    "F_abs": {"quiet": 2.0, "moving": 3.0},     # N
    "F_rel": {"quiet": 0.5, "moving": 0.5},     # x |F_c,est|
    "M_abs": {"quiet": 0.30, "moving": 0.45},   # N m about the hand origin
    "M_rel": {"quiet": 0.5, "moving": 0.5},     # x |M_c,est|
    "k_fric": 1.0,             # x the friction band mapped to the wrench (dF_fric, dM_fric), added to the limits
}

def guard_mode() -> str:
    v = (os.environ.get(GUARD_ENV) or "on").strip().lower()
    return v if v in ("shadow", "off") else "on"


def test_xn() -> float:
    v = os.environ.get(XN_ENV)
    try:
        return float(v) if v else 1.0
    except ValueError:
        return 1.0


def arm_jacobian(origins, axes, p) -> np.ndarray:
    """(6, n) geometric Jacobian at point p of revolute joints (world origins o_j (n, 3), unit axes a_j (n, 3)):
    rows 0-2 linear velocity of p, rows 3-5 angular velocity; column j = (a_j x (p - o_j), a_j). Pure."""
    o = np.asarray(origins, float).reshape(-1, 3)
    a = np.asarray(axes, float).reshape(-1, 3)
    p = np.asarray(p, float).reshape(3)
    return np.vstack([np.cross(a, p[None, :] - o).T, a.T])


def friction_torque(qd, fric, tol=None):
    """PhysX joint friction (PhysxJointAxisAPI: static effort Fs, dynamic effort Fd, viscous b; tensors
    get_dof_friction_properties) on the arm joints: (tau_f (n,), u (n,)). A slipping joint (|qd| > v_slip) gets
    tau_f = -(Fd sign(qd) + b qd) with model error u_move; a sticking joint tau_f = 0 with u = Fs (anywhere in +-Fs). Pure."""
    tol = tol or TOL
    qd = np.asarray(qd, float).reshape(-1)
    fr = np.asarray(fric, float).reshape(-1, 3)
    slip = np.abs(qd) > tol["v_slip"]
    tf = np.where(slip, -(fr[:, 1] * np.sign(qd) + fr[:, 2] * qd), 0.0)
    u = np.where(slip, tol["u_move"], fr[:, 0])
    return tf, u


def contact_wrench_estimate(J, tau_motor, h_arm, tau_fric=None, u_fric=None):
    """The external wrench on the hand subtree (F_c (3), M_c about p (3), world) from the arm rows of the equation of
    motion: J^T W = h_arm - tau_motor - tau_fric, h_arm = (M qdd + c + g + armature qdd) on the arm DOFs. Returns (F, M,
    cond, dF_fric, dM_fric): dF / dM_fric = the joint-friction uncertainty u mapped to the wrench (|J^-T| u). Pure."""
    J = np.asarray(J, float).reshape(6, -1)
    rhs = np.asarray(h_arm, float).reshape(-1) - np.asarray(tau_motor, float).reshape(-1)
    if tau_fric is not None:
        rhs = rhs - np.asarray(tau_fric, float).reshape(-1)
    s = np.linalg.svd(J, compute_uv=False)
    cond = float(s[0] / s[-1]) if s[-1] > 0 else math.inf
    W = np.linalg.lstsq(J.T, rhs, rcond=None)[0]
    dF = dM = 0.0
    if u_fric is not None and np.isfinite(cond):
        Ji = np.abs(np.linalg.pinv(J.T))          # (6, n): W = J^-T rhs
        dW = Ji @ np.abs(np.asarray(u_fric, float).reshape(-1))
        dF, dM = float(np.linalg.norm(dW[:3])), float(np.linalg.norm(dW[3:]))
    return W[:3], W[3:], cond, dF, dM


def validity(tau_motor, caps, cond, qdd_arm, qdd_finger, qd_arm, tol=None):
    """(regime, reasons): regime "quiet" | "moving" | None (unchecked); reasons = the unchecked causes. Pure."""
    tol = tol or TOL
    why = []
    tm = np.asarray(tau_motor, float).reshape(-1)
    for t, c in zip(tm, caps or [None] * len(tm)):
        if c is not None and np.isfinite(c) and c < 1e8 and abs(t) >= tol["cap_frac"] * c:
            why.append("ceiling")
            break
    if not np.isfinite(cond) or cond > tol["cond_max"]:
        why.append("cond")
    qa = np.asarray(qdd_arm, float).reshape(-1)
    qf = np.asarray(qdd_finger, float).reshape(-1)
    if qa.size and (not np.all(np.isfinite(qa)) or np.max(np.abs(qa)) > tol["qdd_arm_max"]):
        why.append("qdd_arm")
    if qf.size and (not np.all(np.isfinite(qf)) or np.max(np.abs(qf)) > tol["qdd_finger_max"]):
        why.append("qdd_finger")
    if not np.all(np.isfinite(tm)):
        why.append("input")
    if why:
        return None, why
    qv = np.asarray(qd_arm, float).reshape(-1)
    return ("moving" if qv.size and np.max(np.abs(qv)) > tol["moving_qd"] else "quiet"), []


def decide(Fc_newton, Mc_newton, Fc_est, Mc_est, regime, dF_fric=0.0, dM_fric=0.0, tol=None):
    """(fire, dF, dM, limF, limM) for a checked sample: fire when |dF| > F_abs + F_rel |F_c,est| + k dF_fric or
    |dM| > M_abs + M_rel |M_c,est| + k dM_fric. Pure."""
    tol = tol or TOL
    dF = float(np.linalg.norm(np.asarray(Fc_newton, float) - np.asarray(Fc_est, float)))
    dM = float(np.linalg.norm(np.asarray(Mc_newton, float) - np.asarray(Mc_est, float)))
    limF = tol["F_abs"][regime] + tol["F_rel"][regime] * float(np.linalg.norm(Fc_est)) + tol["k_fric"] * float(dF_fric)
    limM = tol["M_abs"][regime] + tol["M_rel"][regime] * float(np.linalg.norm(Mc_est)) + tol["k_fric"] * float(dM_fric)
    return (dF > limF or dM > limM), dF, dM, limF, limM


class Counts:
    """Per arm: checked / unchecked / fired samples and the unchecked reasons (teacher-side; never shown to Jane)."""

    def __init__(self):
        self.checked = self.unchecked = self.fired = 0
        self.reasons: dict[str, int] = {}
        self.max_dF = 0.0
        self.max_dM = 0.0
        self.last_fire = None
        self.fires: list[dict] = []   # fire windows: consecutive fired samples, the first MAX_FIRES
        self._open = None
        # the same over CONTACT PHASES only (samples whose hand subtree had >= 1 contact point; Hegemon 18:50Z)
        self.c_checked = self.c_unchecked = self.c_fired = 0
        self.c_reasons: dict[str, int] = {}

    def add(self, t, regime, why, fire=None, dF=0.0, dM=0.0, newton=None, est=None, contact=False) -> None:
        if regime is None:
            self.unchecked += 1
            for w in why:
                self.reasons[w] = self.reasons.get(w, 0) + 1
            if contact:
                self.c_unchecked += 1
                for w in why:
                    self.c_reasons[w] = self.c_reasons.get(w, 0) + 1
            return
        self.checked += 1
        if contact:
            self.c_checked += 1
            self.c_fired += int(bool(fire))
        self.max_dF = max(self.max_dF, float(dF))
        self.max_dM = max(self.max_dM, float(dM))
        if not fire:
            self._open = None
            return
        self.fired += 1
        self.last_fire = round(float(t), 4)
        w = self._open
        if w is None:
            if len(self.fires) >= MAX_FIRES:
                return
            w = self._open = {"t0": round(float(t), 4), "t1": round(float(t), 4), "n": 0, "regime": regime, "dF": 0.0, "dM": 0.0}
            self.fires.append(w)
        w["t1"], w["n"] = round(float(t), 4), w["n"] + 1
        if dF >= w["dF"]:
            w["dF"], w["dM"] = round(float(dF), 3), round(float(dM), 4)
            if newton is not None:
                w["newton_fc"] = [round(float(x), 3) for x in newton]
            if est is not None:
                w["est_fc"] = [round(float(x), 3) for x in est]

    def as_dict(self) -> dict:
        return {"checked": self.checked, "unchecked": self.unchecked, "fired": self.fired,
                "unchecked_reasons": dict(self.reasons), "max_dF_N": round(self.max_dF, 3),
                "max_dM_Nm": round(self.max_dM, 4), "last_fire": self.last_fire, "fire_windows": len(self.fires),
                "contact": {"checked": self.c_checked, "unchecked": self.c_unchecked, "fired": self.c_fired,
                            "unchecked_reasons": dict(self.c_reasons)}}


class StepCapture:
    """qd of every arm DOF after each physics step (serve_lab._after_step; read only): the guard's qdd = (qd_k - qd_k-1)
    / h of the tick's last step."""

    def __init__(self, be):
        self.be = be
        self.cur = {}
        self.prev = {}
        self.n = 0
        self.errors = 0

    def step(self) -> None:
        for side, a in self.be._arms.items():
            pv = a.view._physics_articulation_view
            qd = pv.get_dof_velocities()
            qd = np.asarray(qd.numpy() if hasattr(qd, "numpy") else qd, float).reshape(-1).copy()
            if side in self.cur:
                self.prev[side] = self.cur[side]
            self.cur[side] = qd
        self.n += 1

    def qdd(self, side: str, h: float):
        if side not in self.prev or side not in self.cur:
            return None
        return (self.cur[side] - self.prev[side]) / float(h)


class IsaacGuard:
    """One arm's independent contact-wrench estimate on the Isaac backend (module doc). Uses the arm's existing
    physics view (no new view) and wrist_sense.ArmNewton's joint table."""

    def __init__(self, be, side: str, arm_newton, arm_tau):
        self.be, self.side = be, side
        self.an = arm_newton
        self.at = arm_tau
        a = be._arms[side]
        self.a = a
        self.pv = a.view._physics_articulation_view
        self.arm_idx = [int(i) for i in a.arm_idx]
        self.finger_idx = [int(i) for i in list(a.grip_idx) + list(a.grip_follow_idx)]
        self.n = int(self.pv.max_dofs)
        self.counts = Counts()
        self.last = None
        from lab_autonomy.wrist_sense import _np
        self.armature = _np(self.pv.get_dof_armatures()).reshape(-1)[: self.n]
        try:   # PhysxJointAxisAPI friction (static effort, dynamic effort, viscous coefficient) per DOF
            self.fric = _np(self.pv.get_dof_friction_properties()).reshape(-1, 3)[: self.n]
        except Exception:  # noqa: BLE001 - an older tensors API: no joint friction known (u stays 0)
            self.fric = np.zeros((self.n, 3))

    def inputs(self, qdd):
        """(J at the hand origin, tau_motor, h_arm, qd_arm, qdd_arm, qdd_finger, tau_fric, u_fric) from the view now."""
        from lab_autonomy.wrist_sense import _np, _quat_xyzw_to_R

        an, pv, L = self.an, self.pv, self.an.L
        X = _np(pv.get_link_transforms()).reshape(-1, L, 7)[0]
        o, ax = [], []
        for dn, ci, lp, R1, e in an.joints:
            Rc = _quat_xyzw_to_R(X[ci, 3:7])
            o.append(X[ci, :3] + Rc @ lp)
            ax.append(Rc @ R1 @ e)
        hand = an.names.index(next(n for n in an.names if n.endswith("hand")))
        p = X[hand, :3]
        J = arm_jacobian(o, ax, p)
        q = _np(pv.get_dof_positions()).reshape(-1)
        qd = _np(pv.get_dof_velocities()).reshape(-1)
        tau = self.at.motor(self.side, self.a, q, qd)
        Mf = _np(pv.get_generalized_mass_matrices()).reshape(-1)
        nf = int(round(math.sqrt(Mf.size)))
        off = nf - self.n   # 6 when PhysX treats the arm as a floating-base articulation (root rows first), else 0
        M = Mf.reshape(nf, nf)
        c = _np(pv.get_coriolis_and_centrifugal_compensation_forces()).reshape(-1)[:nf]
        g = _np(pv.get_gravity_compensation_forces()).reshape(-1)[:nf]
        qddf = np.concatenate([np.zeros(off), np.asarray(qdd, float).reshape(-1)])   # the root is welded: its acceleration ~0
        h = M @ qddf + c + g
        ai = [off + i for i in self.arm_idx]
        ha = h[ai] + self.armature[self.arm_idx] * np.asarray(qdd, float)[self.arm_idx]   # PhysX's M leaves the joint armature out
        tf, u = friction_torque(qd[self.arm_idx], self.fric[self.arm_idx])
        return (J, tau, ha, qd[self.arm_idx], np.asarray(qdd, float)[self.arm_idx],
                np.asarray(qdd, float)[self.finger_idx] if self.finger_idx else np.zeros(0), tf, u)

    def arm_contact(self, csum) -> bool:
        """Does any of this arm's own links (outside the hand subtree) touch anything in the sampled step? (contact
        report HEADERS only, no impulse: the estimate would attribute that load to the hand.)"""
        keys = (getattr(self.be, "_wrist_arm_keys", None) or {}).get(self.side) or ()
        return any((csum or {}).get(k) is not None and (csum or {}).get(k)[2] for k in keys)

    def guard(self, f_newton, t_newton, parts: dict, t_now: float, csum=None):
        """One wrist sample: (force, torque) to answer (load convention, hand frame). The Newton reading unless the sample
        is checked and fires and the mode is "on": then the estimate. Counts every sample (checked / unchecked / fired)."""
        mode = guard_mode()
        ct = bool((parts or {}).get("n", 0))   # the hand subtree had >= 1 contact point in the sampled step
        try:
            be = self.be
            h = float(getattr(be, "physics_dt", None) or be.dt)
            qdd = be._wrist_steps.qdd(self.side, h)
            if qdd is None or parts is None:
                self.counts.add(t_now, None, ["input"], contact=ct)
                return f_newton, t_newton
            J, tau, ha, qd_a, qdd_a, qdd_f, tf, u = self.inputs(qdd)
            Fe, Me, cond, dFf, dMf = contact_wrench_estimate(J, tau, ha, tf, u)
            reg, why = validity(tau, self.at.caps.get(self.side), cond, qdd_a, qdd_f, qd_a)
            if self.arm_contact(csum):
                reg, why = None, why + ["arm_contact"]
            self.last_est = {"t": t_now, "regime": reg, "Fe": Fe, "dFf": dFf, "p": parts["p"]}   # the wipe guard reads it
            if reg is None:
                self.counts.add(t_now, None, why, contact=ct)
                return f_newton, t_newton
            fire, dF, dM, limF, limM = decide(parts["fc"], parts["mc"], Fe, Me, reg, dFf, dMf)
            self.counts.add(t_now, reg, why, fire, dF, dM, parts["fc"], Fe, contact=ct)
            self.last = {"t": t_now, "fire": fire, "dF": dF, "dM": dM, "limF": limF, "limM": limM, "regime": reg}
            if fire and mode == "on":
                Rh = parts["Rh"]
                return -(Rh.T @ (parts["KF"] - Fe)), -(Rh.T @ (parts["KM"] - Me))
            return f_newton, t_newton
        except Exception as e:  # noqa: BLE001 - a guard error never breaks the reading: counted unchecked
            self.counts.add(t_now, None, ["error"], contact=ct)
            self.errors = getattr(self, "errors", 0) + 1
            if self.errors <= 3:
                import logging

                logging.getLogger("lab_robots.wrist_guard").exception("wrist guard failed: %r", e)
            return f_newton, t_newton


def query(bench) -> dict:
    """Client side: one ``wrist.guard`` call through an openyam_bench client (the deep-contact audit's pattern): the
    server's guard counts per arm since it started (one server per episode on the lanes) + the instrument guards."""
    return bench._l.run(bench.aio._t.request("wrist.guard"))


# ------------------------------------------------------------------------------------------------ instruments
TOL_PAN = {"abs": 0.10, "rel": 0.10, "rest_m": 0.0005, "rest_deg": 0.5, "rest_s": 0.5}
TOL_WIPE = {"F_abs": {"quiet": 2.0, "moving": 3.0}, "rel": 0.5, "k_fric": 1.0, "hand_m": 0.15}
INSTRUMENTS: dict[str, Counts] = {}   # teacher-side counts of the instrument guards, by instrument (wrist.guard op)


def instrument_counts(name: str) -> Counts:
    c = INSTRUMENTS.get(name)
    if c is None:
        c = INSTRUMENTS[name] = Counts()
    return c


def pan_decide(reading: float, est: float, tol=None):
    """(fire, |diff|, limit) for the bench-scale pan: fire when |PanLoad - E| > abs + rel E. Pure."""
    tol = tol or TOL_PAN
    d = abs(float(reading) - float(est))
    lim = tol["abs"] + tol["rel"] * abs(float(est))
    return d > lim, d, lim


def wipe_decide(F: float, P: float, regime: str, dF_fric: float, tol=None):
    """(fire, |diff|, limit) for wipe_cover's patch force against the hand estimate along the surface normal. Pure."""
    tol = tol or TOL_WIPE
    d = abs(float(F) - float(P))
    lim = tol["F_abs"][regime] + tol["rel"] * abs(float(P)) + tol["k_fric"] * float(dF_fric)
    return d > lim, d, lim


def body_pose(stage, path):
    """(position (3,), R (3, 3)) of a rigid body NOW: PhysX's host-side actor (omni.physx get_rigidbody_transformation:
    what fetchResults copied back; no tensor view, no GPU work, no USD write), else the USD pose (which a GPU scene
    does not update)."""
    try:
        from omni.physx import get_physx_interface

        r = get_physx_interface().get_rigidbody_transformation(str(path))
        if r.get("ret_val", True):
            a, b = r["position"], r["rotation"]
            x, y, z, w = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
            n = x * x + y * y + z * z + w * w
            sc = 2.0 / n if n > 0 else 0.0
            R = np.array([[1 - sc * (y * y + z * z), sc * (x * y - z * w), sc * (x * z + y * w)],
                          [sc * (x * y + z * w), 1 - sc * (x * x + z * z), sc * (y * z - x * w)],
                          [sc * (x * z - y * w), sc * (y * z + x * w), 1 - sc * (x * x + y * y)]])
            return np.array([float(a[0]), float(a[1]), float(a[2])]), R
    except Exception:  # noqa: BLE001 - no PhysX interface: the USD pose
        pass
    from pxr import Usd, UsdGeom

    m = UsdGeom.Xformable(stage.GetPrimAtPath(str(path))).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    M = np.array(m, float).T
    return M[:3, 3].copy(), M[:3, :3].copy()


class PanGuard:
    """The bench-scale / moisture-analyzer pan's guard (read-out only): PanLoad's reading against |g| x the USD masses
    of the bodies resting on the pan alone (tolerance file section 2.1). ``check(heads, reading, t)`` -> the reading to
    use. Counts in INSTRUMENTS["pan:<root>"]."""

    def __init__(self, stage, pan: str, own: str, name: str):
        from pxr import PhysicsSchemaTools

        self.stage, self.pan, self.own = stage, pan, own
        self.i2p = PhysicsSchemaTools.intToSdfPath
        self.counts = instrument_counts(f"pan:{name}")
        self.hist: dict[str, list] = {}
        self.g = 9.81
        self.mode = guard_mode()

    def _pose(self, path):
        return body_pose(self.stage, path)

    def _mass(self, path):
        from pxr import UsdPhysics

        p = self.stage.GetPrimAtPath(path)
        if not p or not p.HasAPI(UsdPhysics.MassAPI):
            return None
        v = UsdPhysics.MassAPI(p).GetMassAttr().Get()
        return float(v) if v is not None and v > 0 else None

    def check(self, heads, reading, t: float, ready: bool = True):
        if self.mode == "off" or reading is None:
            return reading
        try:
            on_pan, other = set(), {}
            for h in heads or ():
                a0, a1 = str(self.i2p(h.actor0)), str(self.i2p(h.actor1))
                if "LOST" in str(h.type).upper():
                    continue
                for x, y in ((a0, a1), (a1, a0)):
                    if x == self.pan and not y.startswith(self.own):
                        on_pan.add(y)
                    elif not x.startswith(self.own) and x != self.pan:
                        other.setdefault(x, set()).add(y)
            if not on_pan:
                self.hist.clear()
                return reading
            why = []
            if not ready:
                why.append("young")
            est = 0.0
            for b in on_pan:
                if any(y != self.pan for y in other.get(b, ())):
                    why.append("other_support")
                m = self._mass(b)
                if m is None:
                    why.append("no_mass")
                else:
                    est += m * self.g
                pos, R = self._pose(b)
                hb = self.hist.setdefault(b, [])
                hb.append((t, pos, R))
                while hb and t - hb[0][0] > TOL_PAN["rest_s"] + 1e-9:
                    hb.pop(0)
                if t - hb[0][0] < TOL_PAN["rest_s"] - 0.05:
                    why.append("young")
                else:
                    dp = max(float(np.linalg.norm(p - pos)) for _, p, _ in hb)
                    dang = max(float(np.degrees(np.arccos(np.clip((np.trace(R0.T @ R) - 1) / 2, -1, 1)))) for _, _, R0 in hb)
                    if dp > TOL_PAN["rest_m"] or dang > TOL_PAN["rest_deg"]:
                        why.append("moving")
            for b in list(self.hist):
                if b not in on_pan:
                    del self.hist[b]
            if why:
                self.counts.add(t, None, sorted(set(why)))
                return reading
            fire, d, lim = pan_decide(reading, est)
            self.counts.add(t, "quiet", [], fire, d, 0.0, [reading], [est])
            return est if (fire and self.mode == "on") else reading
        except Exception:  # noqa: BLE001 - a guard error never changes the reading
            self.counts.add(t, None, ["error"])
            return reading


class WipeGuard:
    """wipe_cover's patch force against the holding hand's estimate along the surface normal (tolerance file 2.2):
    P = (F_c,est - m_w g) . n_s. ``check(...)`` -> the force to credit. Counts in INSTRUMENTS["wipe:<surface>"]."""

    def __init__(self, be):
        self.xn = test_xn()   # the test hook (module doc); 1.0 unless LAB_WRIST_GUARD_TEST_XN is set
        self.be = be
        self.mode = guard_mode()
        self.mass: dict[str, float | None] = {}

    def _mass(self, path):
        if path not in self.mass:
            from pxr import UsdPhysics

            p = self.be.stage.GetPrimAtPath(path)
            v = UsdPhysics.MassAPI(p).GetMassAttr().Get() if p and p.HasAPI(UsdPhysics.MassAPI) else None
            self.mass[path] = float(v) if v is not None and v > 0 else None
        return self.mass[path]

    def _pos(self, path):
        return body_pose(self.be.stage, path)[0]

    def count_unchecked(self, sname: str, t: float, why: str) -> None:
        instrument_counts(f"wipe:{sname}").add(t, None, [why])

    def check(self, sname: str, F: float, n_s, wiper: str, partners: dict, t: float) -> float:
        """sname: surface name; F: wipe_cover's patch force; n_s: the face normal (world); wiper: the wiper body path;
        partners: {actor path: [(partner actor path, partner collider path)]} of this step's report headers."""
        if self.mode == "off":
            return F
        c = instrument_counts(f"wipe:{sname}")
        try:
            guards = getattr(self.be, "_wrist_guards", None) or {}
            wp = self._pos(wiper)
            near = [(float(np.linalg.norm(g.last_est["p"] - wp)), s, g) for s, g in guards.items()
                    if getattr(g, "last_est", None) is not None]
            near = [x for x in near if x[0] <= TOL_WIPE["hand_m"]]
            if len(near) != 1:
                c.add(t, None, ["no_hand" if not near else "two_hands"])
                return F
            _, side, g = near[0]
            le = g.last_est
            why = []
            if abs(le["t"] - t) > 1e-6:
                why.append("no_wrist_sample")
            if le["regime"] is None:
                why.append("hand_unchecked")
            sub = set((getattr(self.be, "_wrist_ft", None) or {}).get("bodies", {}).get(side, []))
            surf = sname_path(self.be, sname)
            for pa, pc in partners.get(wiper, ()):
                if pa not in sub and not pa.startswith(surf) and not pc.startswith(surf):
                    why.append("wiper_other_contact")
                    break
            for b in sub:
                if any(pa != wiper and not pa.startswith(wiper + "/") and pa not in sub for pa, _ in partners.get(b, ())):
                    why.append("hand_other_contact")
                    break
            m = self._mass(wiper)
            if m is None:
                why.append("no_mass")
            if why:
                c.add(t, None, sorted(set(why)))
                return F
            gvec = np.array([0.0, 0.0, -9.81])
            n = np.asarray(n_s, float) / max(float(np.linalg.norm(n_s)), 1e-12)
            P = float((np.asarray(le["Fe"], float) - m * gvec) @ n)
            fire, d, lim = wipe_decide(F, P, le["regime"], le["dFf"])
            c.add(t, le["regime"], [], fire, d, 0.0, [F], [P])
            return P if (fire and self.mode == "on") else F
        except Exception:  # noqa: BLE001 - a guard error never changes the reading
            c.add(t, None, ["error"])
            return F


def sname_path(be, sname: str) -> str:
    ww = getattr(be, "_wipe_world", None)
    try:
        return ww.surfaces[sname]["path"]
    except Exception:  # noqa: BLE001
        return "\x00"
