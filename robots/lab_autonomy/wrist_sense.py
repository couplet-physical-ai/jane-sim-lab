"""Wrist force/torque measurement (MEASUREMENT ONLY: no limits, no clamps, nothing here acts on the robot).

The OpenYAM gripper hangs off the arm's flange through a fixed joint (``hand_joint``: link6 -> hand). The wrench that
joint transmits is what a 6-axis force/torque sensor between the flange and the gripper reads. The server plugin
reads it from the physics engine every control tick (240 Hz) and the controls layer asks for it once per frame:

    op ``wrist.read`` (arms=["left", "right"], every=None, stop=False)
        -> {side: {t, frame: "hand", force[3], torque[3], last_force[3], last_torque[3], force_std[3], torque_std[3], n,
                   R_world_hand, source, every, sample_ms}}
    ``every``: sample every n-th tick from now on (default every tick); ``stop``: passive again after this read.

Convention (both backends, the same numbers for the same physics):
- ``force`` (N) = the load on the wrist: the force the gripper (hand + fingers + whatever they hold or touch) exerts
  on the flange. At rest with nothing touching it is the gripper's own weight (~0.92 kg x g, pointing down); a held
  mass m adds m*g down; a surface pushing the gripper up with N adds N up. So reading - reading_at_rest = the external
  force on the gripper (``WristSensor.contact`` in force_moves.py does that taring, in the controls layer).
- ``torque`` (N*m) = the moment of that load about the sensor point (the hand_joint origin, 5 cm past joint6).
- axes = the gripper frame (``hand``; the TCP frame ``hand_tcp`` has the same axes, 8 cm further along +z).
- ``force``/``torque`` = the mean over the control ticks since the previous read of that arm (the frame's ticks, a
  plain box filter); ``last_*`` the last tick alone; ``*_std`` the spread over those ticks; ``n`` how many ticks.
- ``R_world_hand``: the gripper frame's rotation in the bench world frame at the last tick, when the backend has it
  (else null; the client then uses FK of the measured joints).

Backends:
- Isaac (GPU PhysX), default since world-l12-ftfix (jane-hegemon l12-world/ftfix.md): NEWTON ON THE HAND SUBTREE. The
  wrench the hand_joint transmits is what the subtree (hand + every link below it: fingers and their pads) needs beyond
  what touches it: F = sum m a - sum f_contact - M g, M_p = sum [(c - p) x m a + I alpha + w x I w] - sum (x - p) x
  f_contact - sum (c - p) x m g (p = the sensor point, the hand origin; c, a, alpha, w = each link's centre of mass,
  its acceleration and angular acceleration / velocity from the articulation view; I its inertia; every contact point
  and friction anchor on a subtree link from PhysX's full contact report of the last physics step, no threshold;
  contacts between two subtree links are internal and cancel). Negated into the load convention above. Why not the
  link incoming joint force any more: on GPU PhysX the hand's ``get_link_incoming_joint_force`` (i) omits the mimic
  FOLLOWER finger's contact load in some solver states (the follower link then reports -m g only, ~0, while a part
  presses it with ~44 N; the missing load lands in the hand's incoming force as a phantom ~44 N that vanishes in one
  step at a contact-topology change elsewhere in the island: jane-hegemon set ASK-jh-set-bottle 04:17Z, a90f3), and
  (ii) carries a bias tau_ff x m_finger / (m_finger + armature) along the finger axis while the gripper's closing
  feed-forward acts (1.04 N at the 0.8 N m grip). Both are read-out errors; the physics is untouched. The contact
  report needs PhysxContactReportAPI (threshold 0) on the subtree links: ``prepare(backend)`` applies it before play
  (reporting schema only, physics bit-identical; serve_lab does it). ``LAB_WRIST_FT=joint`` keeps the old channel
  (nothing applied); ``LAB_WRIST_FT=shadow`` prepares and computes Newton but answers the old channel (A/B runs). Every
  answer carries ``joint_force`` / ``joint_torque`` (the old channel) and ``newton_force`` / ``newton_torque``.
- Isaac, the LIVE GUARD (jh-l12-wristguard, lab_autonomy/wrist_guard.py; ``LAB_WRIST_GUARD`` = on (default) | shadow
  | off): every sample's Newton contact wrench is cross-checked against an independent estimate from the arm's own
  dynamics (motor law, PhysX M qdd + c + g, armature, joint friction, through the arm Jacobian; no contact impulse, no
  joint force). Beyond the pre-registered tolerance (jane-hegemon l12-world/wristguard-tolerance.md) the answer is the
  estimate: GPU PhysX can report N x the impulses it applied (l12-world/delivered2.md ROOT CAUSE 2). Counts per arm in
  the teacher-side ``guard`` field and the ``wrist.guard`` op. Read-out only: physics bit-identical on, off or shadow.
- MuJoCo: ``mj_rnePostConstraint`` then ``cfrc_int`` of the hand body (the interaction force its parent applies, at the
  subtree centre of mass, world axes; what MuJoCo's own force/torque sensors read), moved to the hand origin, rotated
  into the hand frame and negated the same way.

The plugin is passive (no per-tick work) until the first ``wrist.read``; from then on it accumulates every tick (GPU
box, both arms: 0.39 ms per tick against ~16 ms of the lab server's own tick).
Installed by robots/tools/serve_lab.py (Isaac) and jane-hegemon sim/mujoco/serve.py (MuJoCo).
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any

import numpy as np

log = logging.getLogger("lab_robots.wrist_sense")

OP = "wrist.read"
GUARD_OP = "wrist.guard"   # the live guard's counts (teacher side; lab_autonomy/wrist_guard.py)
SIDES = ("left", "right")
HAND = re.compile(r"(?:^|_)hand$")


def _np(x) -> np.ndarray:
    if hasattr(x, "numpy"):
        x = x.numpy()
    return np.asarray(x, dtype=np.float64)


def _quat_wxyz_to_R(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = w * w + x * x + y * y + z * z
    s = 2.0 / n if n > 0 else 0.0
    return np.array([[1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
                     [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
                     [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)]])


MODE_ENV = "LAB_WRIST_FT"   # "newton" (default) | "joint" (the old incoming-joint-force channel, nothing applied)
#                             | "shadow" (Newton prepared and computed, but the answer's force/torque = the old channel)


def ft_mode() -> str:
    import os

    v = (os.environ.get(MODE_ENV) or "newton").strip().lower()
    return v if v in ("joint", "shadow") else "newton"


def _guard_xn() -> float:
    try:
        from lab_autonomy.wrist_guard import test_xn
    except Exception:  # noqa: BLE001
        return 1.0
    return test_xn()


def _quat_xyzw_to_R(q) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    return _quat_wxyz_to_R((w, x, y, z))


def subtree_wrench(m, com, inertia, acc, omega, g, p, f_contact, t0_contact):
    """Newton-Euler on a set of rigid bodies (one articulation subtree): the wrench its incoming joint applies to it.

    m (K,) masses; com (K, 3) centres of mass; inertia (K, 3, 3) inertia tensors about the COM, world axes; acc (K, 6)
    COM linear acceleration (3) + angular acceleration (3); omega (K, 3) angular velocity; g (3,) gravity; p (3,) the
    moment point; f_contact (3,) the summed external contact force on the subtree; t0_contact (3,) the summed moment of
    those contact forces about the world origin (sum x × f). All world frame. Returns (F, M_p): the force and the
    moment about p that the joint applies (F = sum m a - sum f - M g, M_p = sum [(c - p) × m a + I alpha + w × I w]
    - (sum x × f - p × sum f) - sum (c - p) × m g)."""
    m = np.asarray(m, float).reshape(-1)
    com = np.asarray(com, float).reshape(-1, 3)
    acc = np.asarray(acc, float).reshape(-1, 6)
    omega = np.asarray(omega, float).reshape(-1, 3)
    inertia = np.asarray(inertia, float).reshape(-1, 3, 3)
    g = np.asarray(g, float).reshape(3)
    p = np.asarray(p, float).reshape(3)
    fc = np.asarray(f_contact, float).reshape(3)
    tc = np.asarray(t0_contact, float).reshape(3) - np.cross(p, fc)
    ma = m[:, None] * acc[:, :3]
    mg = m[:, None] * g[None, :]
    r = com - p[None, :]
    Iw = np.einsum("kij,kj->ki", inertia, omega)
    Ia = np.einsum("kij,kj->ki", inertia, acc[:, 3:])
    F = ma.sum(0) - fc - mg.sum(0)
    M = (np.cross(r, ma) + Ia + np.cross(omega, Iw) - np.cross(r, mg)).sum(0) - tc
    return F, M


def contact_sums(headers, data, anchors, owner: dict, h: float) -> dict:
    """One physics step's contact report (omni.physx get_full_contact_report: headers, contact points, friction
    anchors) -> {key: [sum f (3), sum x \u00d7 f about the world origin (3), pairs]} over the pairs with an actor in a
    subtree. ``owner`` maps an actor (the header's int path encoding) to its subtree key. PhysX's impulses act on
    actor0 (normal from shape 1 to shape 0): the force on the subtree link is +J/h as actor0, -J/h as actor1. A pair
    whose two actors lie in the same subtree is internal (it cancels) and is skipped. Normal points and friction
    anchors both count; no threshold. ``out["_miss"]``: headers on a subtree whose friction anchors were NOT in the
    report (omni.physx fills the anchors only for the step's FIRST report read, and only if that read is the full one:
    ``ContactCapture`` reads first; a miss means the friction of that pair is absent from the reading)."""
    out = {"_miss": 0}
    inv_h = 1.0 / float(h)
    na = len(anchors) if anchors is not None else 0
    for hd in headers or ():
        k0, k1 = owner.get(hd.actor0), owner.get(hd.actor1)
        if k0 is None and k1 is None or k0 == k1:
            continue
        f = np.zeros(3)
        t = np.zeros(3)
        o, n = int(hd.contact_data_offset), int(hd.num_contact_data)
        for i in range(o, o + n):
            d = data[i]
            J = np.array((float(d.impulse[0]), float(d.impulse[1]), float(d.impulse[2])))
            x = np.array((float(d.position[0]), float(d.position[1]), float(d.position[2])))
            f += J
            t += np.cross(x, J)
        fo, fn = int(getattr(hd, "friction_anchors_offset", 0)), int(getattr(hd, "num_friction_anchors_data", 0))
        if fn and fo + fn > na:
            out["_miss"] += 1
        elif fn:
            for i in range(fo, fo + fn):
                d = anchors[i]
                J = np.array((float(d.impulse[0]), float(d.impulse[1]), float(d.impulse[2])))
                x = np.array((float(d.position[0]), float(d.position[1]), float(d.position[2])))
                f += J
                t += np.cross(x, J)
        f *= inv_h
        t *= inv_h
        for key, sg in ((k0, 1.0), (k1, -1.0)):
            if key is None:
                continue
            acc = out.setdefault(key, [np.zeros(3), np.zeros(3), 0])
            acc[0] += sg * f
            acc[1] += sg * t
            acc[2] += 1
    return out


class ContactCapture:
    """The hand subtrees' contact sums of a physics step, read FIRST in that step (serve_lab.LabIsaacBackend._after_step
    calls ``capture`` before the contact trace / deep-contact audit read their reports): omni.physx fills the friction
    anchors of get_full_contact_report only for the step's first report read, so any earlier get_contact_report() call
    (the L12 lanes' deep audit reads one after every step) would leave the pads' friction out of the wrist reading.
    Read-only."""

    def __init__(self, owner: dict):
        self.owner = owner
        self.csum = None
        self.tick = None
        self.n = 0
        self.miss = 0
        self.errors = 0
        self.wall = 0.0

    def capture(self, be) -> None:
        import time as _time

        from omni.physx import get_physx_simulation_interface

        t0 = _time.perf_counter()
        h = float(getattr(be, "physics_dt", None) or be.dt)
        headers, data, anchors = get_physx_simulation_interface().get_full_contact_report()
        self.csum = contact_sums(headers, data, anchors, self.owner, h)
        self.miss += self.csum["_miss"]
        self.tick = getattr(be, "_tick_seq", None)
        self.n += 1
        self.wall += _time.perf_counter() - t0


def _subtree_bodies(be, side: str) -> tuple[str, list[str]]:
    """The hand link's prim path and every rigid body at or below it (the hand subtree: fingers, pads)."""
    from pxr import Usd, UsdPhysics

    root = be.stage.GetPrimAtPath(f"/World/Bench/{side}_arm")
    hands = [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI) and HAND.search(p.GetName())]
    if not hands:
        raise RuntimeError(f"{side}: no hand rigid body under /World/Bench/{side}_arm")
    hand = hands[0]
    return str(hand.GetPath()), [str(p.GetPath()) for p in Usd.PrimRange(hand) if p.HasAPI(UsdPhysics.RigidBodyAPI)]


def prepare(be) -> dict | None:
    """Before play (serve_lab.LabIsaacBackend._prepare_arms): the contact report on the hand subtrees (reporting schema
    only: PhysxContactReportAPI, threshold 0; /physics/disableContactProcessing False). Nothing when LAB_WRIST_FT=joint.
    Records what it did on ``be._wrist_ft``."""
    if ft_mode() == "joint":
        be._wrist_ft = None
        be._wrist_capture = None
        be._wrist_steps = None
        return None
    from pxr import PhysxSchema

    rec = {"mode": ft_mode(), "bodies": {}, "report_api_added": 0}
    for side in SIDES:
        try:
            hand, bodies = _subtree_bodies(be, side)
        except RuntimeError as e:
            rec.setdefault("missing", []).append(str(e))
            continue
        rec["bodies"][side] = bodies
        for path in bodies:
            p = be.stage.GetPrimAtPath(path)
            if not p.HasAPI(PhysxSchema.PhysxContactReportAPI):
                PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr().Set(0.0)
                rec["report_api_added"] += 1
    from lab_autonomy import wrist_guard as WG

    arm_links: dict[str, list[str]] = {}
    if WG.guard_mode() != "off":   # the guard's validity: the arm's own links (link0..link6) must touch nothing
        from pxr import Usd, UsdPhysics

        for side, bodies in rec["bodies"].items():
            root = be.stage.GetPrimAtPath(f"/World/Bench/{side}_arm")
            moved = {str(t) for j in Usd.PrimRange(root) if j.IsA(UsdPhysics.RevoluteJoint) or j.IsA(UsdPhysics.PrismaticJoint)
                     for t in UsdPhysics.Joint(j).GetBody1Rel().GetTargets()}
            # the links a revolute joint moves (link1..link6); the welded base (link0) loads only the root, not the arm rows
            links = [str(p.GetPath()) for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)
                     and str(p.GetPath()) not in bodies and str(p.GetPath()) in moved]
            arm_links[side] = links
            for path in links:
                p = be.stage.GetPrimAtPath(path)
                if not p.HasAPI(PhysxSchema.PhysxContactReportAPI):
                    PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr().Set(0.0)
                    rec["report_api_added"] += 1
        rec["guard_arm_links"] = {k: len(v) for k, v in arm_links.items()}
    import carb
    from pxr import PhysicsSchemaTools

    s = carb.settings.get_settings()
    rec["disableContactProcessing_was"] = s.get("/physics/disableContactProcessing")
    s.set_bool("/physics/disableContactProcessing", False)
    keys = [PhysicsSchemaTools.sdfPathToInt(b) for bs in rec["bodies"].values() for b in bs]
    be._wrist_arm_keys = {sd: [PhysicsSchemaTools.sdfPathToInt(b) for b in bs] for sd, bs in arm_links.items()}
    keys += [k for ks in be._wrist_arm_keys.values() for k in ks]
    be._wrist_capture = ContactCapture({k: k for k in keys})
    be._wrist_steps = WG.StepCapture(be) if WG.guard_mode() != "off" else None   # qd per physics step (read only)
    rec["guard"] = WG.guard_mode()
    be._wrist_ft = rec
    log.info("wrist F/T newton read-out prepared: %s", rec)
    return rec


class _IsaacNewton:
    """Newton-Euler on the hand subtree of one arm (module doc): the load on the wrist, hand frame, about the hand
    origin. Needs ``prepare`` to have run before play."""

    def __init__(self, be, side: str, joint: "_IsaacArm"):
        from pxr import PhysicsSchemaTools, UsdPhysics

        self.be, self.side, self.joint = be, side, joint
        self.pv = joint.view._physics_articulation_view if hasattr(joint.view, "_physics_articulation_view") else joint.view
        names = [str(n).split("/")[-1] for n in joint.names]
        hand_path, bodies = _subtree_bodies(be, side)
        short = {b.split("/")[-1]: b for b in bodies}
        self.idx = [names.index(n) for n in short if n in names]
        self.hand = joint.idx
        if self.hand not in self.idx:
            self.idx.insert(0, self.hand)
        self.L = len(names)
        self.extra_bodies = sorted(n for n in short if n not in names)   # rigid bodies below the hand outside the articulation
        self.keys = [PhysicsSchemaTools.sdfPathToInt(short[names[i]]) for i in self.idx]
        m = _np(self.pv.get_masses()).reshape(-1, self.L)[0]
        coms = _np(self.pv.get_coms()).reshape(-1, self.L, 7)[0]
        inert = _np(self.pv.get_inertias()).reshape(-1, self.L, 9)[0]
        self.m = m[self.idx]
        self.com_p = coms[self.idx, :3]
        self.com_R = np.array([_quat_xyzw_to_R(coms[i, 3:7]) for i in self.idx])
        self.I_com = inert[self.idx].reshape(-1, 3, 3)
        sc = next((q for q in be.stage.Traverse() if q.IsA(UsdPhysics.Scene)), None)
        gd, gm = (0.0, 0.0, -1.0), 9.81
        if sc is not None:
            s_ = UsdPhysics.Scene(sc)
            gd = s_.GetGravityDirectionAttr().Get() or gd
            gm_ = s_.GetGravityMagnitudeAttr().Get()
            gm = 9.81 if gm_ is None or not np.isfinite(gm_) or gm_ < 0 else float(gm_)   # USD: -inf = earth gravity
        self.g = np.asarray(gd, float) * gm
        self.mode = ("newton: hand subtree " + ",".join(names[i] for i in self.idx)
                     + " (PhysX full contact report + link COM motion)")
        self.last_contacts = 0

    def read(self, csum: dict) -> tuple[np.ndarray, np.ndarray]:
        pv, L, ix = self.pv, self.L, self.idx
        X = _np(pv.get_link_transforms()).reshape(-1, L, 7)[0]
        V = _np(pv.get_link_velocities()).reshape(-1, L, 6)[0]
        A = _np(pv.get_link_accelerations()).reshape(-1, L, 6)[0]
        Rl = [_quat_xyzw_to_R(X[i, 3:7]) for i in ix]
        com = np.array([X[i, :3] + R @ c for i, R, c in zip(ix, Rl, self.com_p)])
        Rc = [R @ Rcm for R, Rcm in zip(Rl, self.com_R)]
        Iw = np.array([R @ I @ R.T for R, I in zip(Rc, self.I_com)])
        fc, tc = np.zeros(3), np.zeros(3)
        n = 0
        for k in self.keys:
            s = csum.get(k)
            if s is not None:
                fc += s[0]
                tc += s[1]
                n += s[2]
        self.last_contacts = n
        xn = _guard_xn()
        if xn != 1.0:   # TEST HOOK ONLY (LAB_WRIST_GUARD_TEST_XN): the contact sums x N, PhysX's fault (wrist_guard.py)
            fc, tc = xn * fc, xn * tc
        Rh = Rl[ix.index(self.hand)]
        p = X[self.hand, :3]
        F, M = subtree_wrench(self.m, com, Iw, A[ix], V[ix, 3:], self.g, p, fc, tc)
        # the guard's parts (world): the contact wrench about p and the subtree's own kinematic wrench K (F = K - f_c)
        self.last_parts = {"fc": fc, "mc": tc - np.cross(p, fc), "KF": F + fc, "KM": M + (tc - np.cross(p, fc)), "Rh": Rh, "p": p,
                           "n": n}
        return -(Rh.T @ F), -(Rh.T @ M)


class _IsaacArm:
    """Reads the hand link's incoming joint wrench from an isaacsim Articulation view."""

    def __init__(self, be, side: str):
        self.be, self.side = be, side
        self.view = None
        self.idx = None
        self.mode = ""
        self._bind()

    def _bind(self) -> None:
        a = self.be._arms[self.side]
        self.view = a.view
        names = None
        for attr in ("link_names", "body_names"):
            try:
                names = list(getattr(self.view, attr))
                break
            except Exception:  # noqa: BLE001
                continue
        if not names:
            pv = getattr(self.view, "_physics_articulation_view", None)
            meta = getattr(pv, "shared_metatype", None)
            names = list(getattr(meta, "link_names", []) or [])
        hits = [i for i, n in enumerate(names) if HAND.search(str(n).split("/")[-1])]
        if not hits:
            raise RuntimeError(f"{self.side}: no hand link in {names}")
        self.idx = hits[0]
        self.names = names
        log.info("wrist_sense isaac %s: hand link %d of %s", self.side, self.idx, names)

    def _raw(self) -> np.ndarray:
        """(6,) = the incoming joint's force (3) and torque (3) on the hand link, child-joint frame (= hand frame)."""
        v = self.view
        fn = getattr(v, "get_link_incoming_joint_force", None)
        if fn is not None:
            r = fn()
            if isinstance(r, tuple):
                f, t = _np(r[0]).reshape(-1, len(self.names), 3), _np(r[1]).reshape(-1, len(self.names), 3)
                self.mode = "articulation.get_link_incoming_joint_force (forces, torques)"
                return np.concatenate([f[0, self.idx], t[0, self.idx]])
            w = _np(r).reshape(-1, len(self.names), 6)
            self.mode = "articulation.get_link_incoming_joint_force (N, L, 6)"
            return w[0, self.idx]
        pv = getattr(v, "_physics_articulation_view")
        w = _np(pv.get_link_incoming_joint_force()).reshape(-1, len(self.names), 6)
        self.mode = "tensors.get_link_incoming_joint_force (N, L, 6)"
        return w[0, self.idx]

    def R_world_hand(self):
        try:
            pv = getattr(self.view, "_physics_articulation_view", None)
            if pv is not None:
                tr = _np(pv.get_link_transforms()).reshape(-1, len(self.names), 7)[0, self.idx]  # px py pz qx qy qz qw
                R_stage = _quat_wxyz_to_R([tr[6], tr[3], tr[4], tr[5]])
            else:
                pos, quat = self.view.get_link_poses()
                R_stage = _quat_wxyz_to_R(_np(quat).reshape(-1, len(self.names), 4)[0, self.idx])
        except Exception:  # noqa: BLE001
            return None
        W = getattr(self.be, "_world_T_stage", None)  # stage -> bench world, when the stage is not the world
        return (np.asarray(W)[:3, :3] @ R_stage) if W is not None else R_stage

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        w = self._raw()
        return -w[:3], -w[3:]


class _MuJoCoArm:
    """cfrc_int of the hand body (mj_rnePostConstraint), at the hand origin, hand axes."""

    def __init__(self, be, side: str):
        self.be, self.side = be, side
        self.mode = "mujoco cfrc_int (mj_rnePostConstraint)"

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        be = self.be
        m, d = be.m, be.data
        b = int(be._arms[self.side].hand_body)
        c = d.subtree_com[m.body_rootid[b]]
        tc, f = d.cfrc_int[b, :3], d.cfrc_int[b, 3:]
        p = d.xpos[b]
        t = tc + np.cross(c - p, f)        # the same spatial force, its moment taken about the hand origin
        R = d.xmat[b].reshape(3, 3)       # hand -> world
        return -(R.T @ f), -(R.T @ t)

    def R_world_hand(self):
        be = self.be
        R_lab = be.data.xmat[int(be._arms[self.side].hand_body)].reshape(3, 3)
        W = getattr(be, "_world_T_stage", None)  # lab (MuJoCo world) -> bench world
        return (np.asarray(W)[:3, :3] @ R_lab) if W is not None else R_lab


class _Acc:
    def __init__(self):
        self.reset()

    def reset(self):
        self.n = 0
        self.s = np.zeros(12)
        self.ss = np.zeros(12)
        self.last = None

    def add(self, w: np.ndarray):
        self.n += 1
        self.s += w
        self.ss += w * w
        self.last = w


class WristSensePlugin:
    """openyam_bench server plugin: the ``wrist.read`` op (see the module docstring). Measurement only."""

    def __init__(self):
        self.server = None
        self.on = False
        self.arms: dict[str, Any] = {}
        self.newton: dict[str, Any] = {}
        self.acc = {s: _Acc() for s in SIDES}
        self.t = {s: None for s in SIDES}
        self.errors = 0
        self.every = 1          # sample every n-th control tick (op arg ``every``)
        self.ticks = 0
        self.sample_s = 0.0     # wall time spent sampling (diagnostics, ``sample_ms`` in the answer)
        self.samples = 0
        self.owner: dict = {}
        self.captured = self.direct = self.miss = 0   # contact sums from the step capture / read here; anchor misses
        self.guard: dict[str, Any] = {}   # wrist_guard.IsaacGuard per arm (Isaac, Newton on, LAB_WRIST_GUARD != off)

    # ---- plugin protocol
    def start(self, server) -> None:
        self.server = server
        server.extra_ops[OP] = self._op_read
        server.extra_ops[GUARD_OP] = self._op_guard

    def close(self) -> None:
        pass

    def _bind(self) -> None:
        be = self.server.backend
        kind = getattr(be, "kind", "")
        self.newton, self.owner = {}, {}
        for s in SIDES:
            if kind == "isaac":
                self.arms[s] = _IsaacArm(be, s)
                if getattr(be, "_wrist_ft", None) and ft_mode() in ("newton", "shadow"):
                    nw = _IsaacNewton(be, s, self.arms[s])
                    self.newton[s] = nw
                    for k in nw.keys:
                        self.owner[k] = k
                    self._bind_guard(be, s)
            elif kind == "mujoco":
                self.arms[s] = _MuJoCoArm(be, s)
            else:
                raise RuntimeError(f"wrist.read: no wrist measurement on backend {kind!r}")

    def _bind_guard(self, be, side: str) -> None:
        """The live guard on this arm's Newton reading (lab_autonomy/wrist_guard.py): only with the per-step qd capture
        that wrist_sense.prepare installed (LAB_WRIST_GUARD != off). Read-out only."""
        from lab_autonomy import wrist_guard as WG

        if WG.guard_mode() == "off" or getattr(be, "_wrist_steps", None) is None:
            self.guard.pop(side, None)
            return
        at = getattr(be, "_arm_tau", None) or getattr(be, "_guard_arm_tau", None)
        if at is None:
            at = be._guard_arm_tau = ArmTau(be)
        old = self.guard.get(side)
        g = WG.IsaacGuard(be, side, ArmNewton(be, side), at)
        if old is not None:   # a rebind keeps the counts
            g.counts = old.counts
        self.guard[side] = g
        be._wrist_guards = self.guard   # the wipe guard reads each hand's last estimate (wrist_guard.WipeGuard)

    def _sample(self) -> None:
        t0 = time.perf_counter()
        self._sample_now()
        self.sample_s += time.perf_counter() - t0
        self.samples += 1

    def _contacts(self) -> dict:
        """The last physics step's contact sums on the hand subtrees: the backend's first-read capture of that step
        (ContactCapture), else (a backend without the per-step hook) one report read now."""
        be = self.server.backend
        cap = getattr(be, "_wrist_capture", None)
        if cap is not None and cap.csum is not None and cap.tick is not None and cap.tick == getattr(be, "_tick_seq", None):
            self.captured += 1
            return cap.csum
        from omni.physx import get_physx_simulation_interface

        h = float(getattr(be, "physics_dt", None) or be.dt)
        headers, data, anchors = get_physx_simulation_interface().get_full_contact_report()
        cs = contact_sums(headers, data, anchors, self.owner, h)
        self.direct += 1
        self.miss += cs["_miss"]
        return cs

    def _sample_now(self) -> None:
        be = self.server.backend
        if getattr(be, "kind", "") == "mujoco":
            be._mj.mj_rnePostConstraint(be.m, be.data)
        csum = self._contacts() if self.newton else None
        for s, a in self.arms.items():
            jf, jt = a.read()
            nw = self.newton.get(s)
            if nw is not None:
                f, t = nw.read(csum)
                gd = self.guard.get(s)
                if gd is not None:
                    f, t = gd.guard(f, t, nw.last_parts, float(be.now()), csum)
            else:
                f, t = jf, jt
            self.acc[s].add(np.concatenate([f, t, jf, jt]))   # [Newton (or the old channel without it), old channel]
            self.t[s] = float(be.now())

    def on_tick(self, server, state, commands) -> None:
        if not self.on:
            return
        self.ticks += 1
        if self.ticks % self.every:
            return
        try:
            self._sample()
        except Exception:  # noqa: BLE001 - a stage edit may have invalidated the views: rebind on the next read
            self.errors += 1
            if self.errors <= 5:
                log.exception("wrist sample failed")
            self.arms = {}
            self.newton = {}
            self.on = False

    def read(self, arms=None, every=None, stop=False) -> dict:
        """Runs on the server's control thread. ``every``: sample every n-th tick from now on; ``stop``: no per-tick
        sampling after this read (passive again until the next read)."""
        if every is not None:
            self.every = max(1, int(every))
        if not self.arms:
            self._bind()
        if not self.on or any(self.acc[s].n == 0 for s in self.arms):
            self._sample()   # first read (or after a rebind): the current tick's value
            self.on = True
        out = {}
        for s in (arms or SIDES):
            a, acc = self.arms[s], self.acc[s]
            n = max(acc.n, 1)
            mean = acc.s / n
            var = np.maximum(acc.ss / n - mean * mean, 0.0)
            R = a.R_world_hand()
            nw = self.newton.get(s)
            o = 6 if (nw is not None and ft_mode() == "shadow") else 0   # shadow: the answer stays the old channel
            out[s] = {"t": self.t[s], "frame": "hand", "n": int(acc.n),
                      "force": mean[o:o + 3].tolist(), "torque": mean[o + 3:o + 6].tolist(),
                      "last_force": acc.last[o:o + 3].tolist(), "last_torque": acc.last[o + 3:o + 6].tolist(),
                      "force_std": np.sqrt(var[o:o + 3]).tolist(), "torque_std": np.sqrt(var[o + 3:o + 6]).tolist(),
                      "R_world_hand": None if R is None else np.asarray(R).tolist(),
                      "source": (a.mode + " (shadow: Newton in newton_*)") if o else (nw.mode if nw is not None else a.mode),
                      "newton_force": mean[:3].tolist() if nw is not None else None,
                      "newton_torque": mean[3:6].tolist() if nw is not None else None,
                      "joint_force": mean[6:9].tolist(), "joint_torque": mean[9:12].tolist(),
                      "joint_source": a.mode,
                      **arm_tau_fields(self.server.backend, s),
                      "contacts": {"captured": self.captured, "direct": self.direct, "anchor_miss": self.miss + (
                          getattr(getattr(self.server.backend, "_wrist_capture", None), "miss", 0) or 0)},
                      "every": self.every, "sample_ms": round(1e3 * self.sample_s / max(self.samples, 1), 3),
                      **self._guard_fields(s)}
            acc.reset()
        if stop:
            self.on = False
        return out

    def _guard_fields(self, side: str) -> dict:
        """Teacher-side guard fields of a wrist.read answer (counts since the server started; never shown to Jane):
        ``guard`` {mode, checked, unchecked, fired, unchecked_reasons, max_dF_N, max_dM_Nm, last_fire}."""
        gd = self.guard.get(side)
        if gd is None:
            return {}
        from lab_autonomy import wrist_guard as WG

        return {"guard": {"mode": WG.guard_mode(), **gd.counts.as_dict()}}

    def guard_summary(self) -> dict:
        """op ``wrist.guard``: the guard's counts per arm since the server started + the first fire windows (teacher side;
        learning/eval/episode.py writes it into result.json ``wrist_guard``)."""
        from lab_autonomy import wrist_guard as WG

        out = {"mode": WG.guard_mode(), "tol": WG.TOL_ID, "on": bool(self.guard), "samples": self.samples, "arms": {}}
        for s, gd in self.guard.items():
            out["arms"][s] = {**gd.counts.as_dict(), "fires": list(gd.counts.fires)}
        if WG.INSTRUMENTS:
            out["instruments"] = {k: {**c.as_dict(), "fires": list(c.fires)} for k, c in WG.INSTRUMENTS.items()}
        return out

    async def _op_guard(self, net, conn, **_):
        return await net._call(self.guard_summary)

    async def _op_read(self, net, conn, arms=None, every=None, stop=False, **_):
        return await net._call(lambda: self.read(arms, every, stop))


def install(server) -> WristSensePlugin:
    """Add the plugin to a BenchServer that is not running yet (its plugins start with it)."""
    p = WristSensePlugin()
    server.plugins.append(p)
    return p


# ------------------------------------------------------------------------------------------------ gripper effort
GRIP_ENV = "LAB_GRIP_EFFORT"   # "motor" (default) | "joint" (the old sum of the finger DOFs' projected joint forces)
#                               | "shadow" (the motor law computed and kept in GripEffort.last_motor, the old value read)


def grip_mode() -> str:
    import os

    v = (os.environ.get(GRIP_ENV) or "motor").strip().lower()
    return v if v in ("joint", "shadow") else "motor"


def motor_force(act, kp, kd, pt, vt, q, dq, cap=None) -> float:
    """The gripper motor's force on its finger coordinate (N): what the one actuator delivers and what its current reads,
    the driver's law tau = kp (q* - q) + kd (dq* - dq) + tau_ff at the measured state, bounded by the motor's ceiling
    when the cell authors one under PhysX's drive envelope (the envelope bounds drive + feed-forward together, as the
    real driver bounds its sum; lab_autonomy/actuators.py). Pure."""
    f = float(act) + float(kp) * (float(pt) - float(q)) + float(kd) * (float(vt) - float(dq))
    if cap is not None and np.isfinite(cap) and cap < 1e8:
        f = float(np.clip(f, -cap, cap))
    return f


class GripEffort:
    """The gripper EFFORT reading (JointReading.gripper_tau, N m on the gripper motor) from the motor law instead of the
    finger DOFs' projected joint forces. Why: the old reading summed get_dof_projected_joint_forces over the leader and
    the mimic follower; in the solver states where GPU PhysX omits the follower's contact load (module doc) the
    follower's term reads ~0 and the effort halves (jumps back at a contact-topology change). A real OpenYAM gripper
    reports its ONE motor's current, i.e. the torque its driver applies: tau_ff + kp (q* - q) + kd (dq* - dq) through
    the rack pinion, which in statics equals both fingers' loads summed (the mimic pair shares the pinion). Read-out
    only: nothing here is written to the simulation."""

    def __init__(self, be):
        from pxr import PhysxSchema, Usd

        self.be = be
        self.caps = {}
        for side, a in be._arms.items():
            pv = a.view._physics_articulation_view
            mf = _np(pv.get_dof_max_forces()).reshape(-1)
            names = list(a.view.dof_names)
            env = set()
            for p in Usd.PrimRange(be.stage.GetPrimAtPath(f"/World/Bench/{side}_arm")):
                if any("DrivePerformanceEnvelope" in str(x) for x in p.GetAppliedSchemas()):
                    env.add(p.GetName())
            self.caps[side] = {i: (float(mf[i]) if names[i] in env else None) for i in list(a.grip_idx) + list(a.grip_follow_idx)}
        self.last_joint = {}
        self.last_motor = {}

    def effort(self, side: str, a, q, dq) -> float:
        pv = a.view._physics_articulation_view
        act = _np(pv.get_dof_actuation_forces()).reshape(-1)
        pt = _np(pv.get_dof_position_targets()).reshape(-1)
        vt = _np(pv.get_dof_velocity_targets()).reshape(-1)
        kp = _np(pv.get_dof_stiffnesses()).reshape(-1)
        kd = _np(pv.get_dof_dampings()).reshape(-1)
        cap = self.caps.get(side, {})
        f = sum(sg * motor_force(act[i], kp[i], kd[i], pt[i], vt[i], q[i], dq[i], cap.get(i))
                for i, sg in zip(a.grip_idx, a.grip_sign))
        f += sum(motor_force(act[i], kp[i], kd[i], pt[i], vt[i], q[i], dq[i], cap.get(i)) for i in a.grip_follow_idx)
        return f * self.be.description.arms[side].gripper.m_per_rad


# ------------------------------------------------------------------------------------------------ arm joint torque
ARM_ENV = "LAB_ARM_TAU"   # "motor" (default: JointReading.tau = the motor law, overseer ruling 06:00Z Nov 29) |
#                            "shadow" (the motor law computed and answered beside; JointReading.tau = PhysX's projected
#                            joint force, the old reading) | "joint" (not computed: the old read-out exactly)


def arm_mode() -> str:
    import os

    v = (os.environ.get(ARM_ENV) or "motor").strip().lower()
    return v if v in ("joint", "shadow") else "motor"


class ArmTau:
    """The arm motors' torque by the driver's law, tau = kp (q* - q) + kd (dq* - dq) + tau_ff (tau_ff = the joint force
    the server applies: gravity compensation, or the commanded effort in effort mode), bounded by the recorded ceiling
    where the cell authors one under PhysX's drive envelope (lab_autonomy/actuators.py), at the measured state: what a
    real motor's current reads. Why: the reported joint torque (get_dof_projected_joint_forces) carries the mimic
    follower's missing contact load in the solver states where GPU PhysX drops it (module doc; a90f3: J5 -7.75 N m for
    50 s, the executor's capacity monitor trips J4-J6 at 7 N m), and with physxScene:enableExternalForcesEveryIteration
    on (the L12 world) it does not carry the gravity feed-forward the server applies as a joint effort the way it did
    with the flag off (J2 under-read by up to 12 N m in reaching poses; jane-hegemon l12-world/ftfix.md, j2readers.md).
    The DEFAULT JointReading.tau (LAB_ARM_TAU=motor): what the real arm's current-based driver reports. Answered beside
    in wrist.read: ``arm_tau_joint`` (PhysX's projected joint force, the old reading) and ``arm_tau_newton``
    (ArmNewton). Never written to the simulation."""

    def __init__(self, be):
        from pxr import Usd

        self.be = be
        self.caps = {}
        for side, a in be._arms.items():
            pv = a.view._physics_articulation_view
            mf = _np(pv.get_dof_max_forces()).reshape(-1)
            names = list(a.view.dof_names)
            env = set()
            for p in Usd.PrimRange(be.stage.GetPrimAtPath(f"/World/Bench/{side}_arm")):
                if any("DrivePerformanceEnvelope" in str(x) for x in p.GetAppliedSchemas()):
                    env.add(p.GetName())
            self.caps[side] = [float(mf[i]) if names[i] in env else None for i in a.arm_idx]
        self.last = {}

    def motor(self, side: str, a, q, dq) -> np.ndarray:
        pv = a.view._physics_articulation_view
        act = _np(pv.get_dof_actuation_forces()).reshape(-1)
        pt = _np(pv.get_dof_position_targets()).reshape(-1)
        vt = _np(pv.get_dof_velocity_targets()).reshape(-1)
        kp = _np(pv.get_dof_stiffnesses()).reshape(-1)
        kd = _np(pv.get_dof_dampings()).reshape(-1)
        cap = self.caps.get(side) or [None] * len(a.arm_idx)
        return np.array([motor_force(act[i], kp[i], kd[i], pt[i], vt[i], q[i], dq[i], c) for i, c in zip(a.arm_idx, cap)])


def arm_tau_fields(be, side: str) -> dict:
    """wrist.read answer fields: the last joint reading's arm torques: motor law, PhysX's projected joint force (the
    old reading) and Newton (ArmNewton, computed now, at the answer); absent when not computed (LAB_ARM_TAU=joint)."""
    at = getattr(be, "_arm_tau", None)
    rec = at.last.get(side) if at is not None else None
    if not rec:
        return {}
    out = {"arm_tau_motor": [round(float(x), 4) for x in rec["motor"]], "arm_tau_joint": [round(float(x), 4) for x in rec["joint"]],
           "arm_tau_t": rec["t"], "arm_tau_mode": arm_mode()}
    try:
        an = getattr(be, "_arm_newton", None)
        if an is None:
            an = be._arm_newton = {}
        if side not in an:
            an[side] = ArmNewton(be, side)
        cap = getattr(be, "_wrist_capture", None)
        cs = cap.csum if cap is not None else None
        out["arm_tau_newton"] = [round(float(x), 4) for x in an[side].tau(cs)]
        out["arm_tau_newton_t"] = round(float(be.now()), 6)
    except Exception as e:  # noqa: BLE001 - a cross-check field never breaks the answer
        out["arm_tau_newton_error"] = repr(e)[:200]
    return out


class ArmNewton:
    """Each arm joint's torque by Newton-Euler on everything beyond it (its child link, the links after it, the hand and
    fingers): tau_j = axis_j . M_oj, (F, M_oj) = subtree_wrench(...) about the joint origin o_j (the joint frame on its
    child link, localPos1 / localRot1 and the authored axis), with gravity, the links' COM motion and inertia, and the
    contact forces on the hand subtree (the capture's sums; contacts on arm links 1-6 are NOT included: none in the
    reaching / holding states it is used for). The total joint torque about the axis: what the motor AND the joint's
    friction deliver; in statics = motor law + PhysX joint friction. Independent of how PhysX reports joint forces (no
    incoming / projected joint force read). Read-out only."""

    def __init__(self, be, side: str):
        from pxr import Gf, Usd, UsdPhysics

        a = be._arms[side]
        self.be, self.side, self.a = be, side, a
        self.pv = a.view._physics_articulation_view
        pv = self.pv
        self.names = [str(n).split("/")[-1] for n in _IsaacArm(be, side).names]
        self.L = len(self.names)
        dofs = list(a.view.dof_names)
        root = be.stage.GetPrimAtPath(f"/World/Bench/{side}_arm")
        J = {}
        for p in Usd.PrimRange(root):
            if p.IsA(UsdPhysics.RevoluteJoint) and p.GetName() in dofs:
                j = UsdPhysics.RevoluteJoint(p)
                b1 = j.GetBody1Rel().GetTargets()
                child = str(b1[0]).split("/")[-1] if b1 else None
                lp = j.GetLocalPos1Attr().Get() or Gf.Vec3f(0, 0, 0)
                lr = j.GetLocalRot1Attr().Get() or Gf.Quatf(1, 0, 0, 0)
                ax = str(j.GetAxisAttr().Get() or "X")
                J[p.GetName()] = (child, np.array(list(lp), float),
                                  _quat_wxyz_to_R([lr.GetReal(), *list(lr.GetImaginary())]), ax)
        self.joints = []
        for i in a.arm_idx:
            dn = dofs[i]
            child, lp, R1, ax = J[dn]
            ci = self.names.index(child)
            e = {"X": np.array([1.0, 0, 0]), "Y": np.array([0, 1.0, 0]), "Z": np.array([0, 0, 1.0])}[ax]
            self.joints.append((dn, ci, lp, R1, e))
        # serial chain: the subtree of a joint = its child link and every link after it in the articulation order
        # (OpenYAM: link0..link6, hand, fingers; the fingers hang off the hand)
        m = _np(pv.get_masses()).reshape(-1, self.L)[0]
        coms = _np(pv.get_coms()).reshape(-1, self.L, 7)[0]
        inert = _np(pv.get_inertias()).reshape(-1, self.L, 9)[0]
        self.m, self.com_p = m, coms[:, :3]
        self.com_R = np.array([_quat_xyzw_to_R(coms[i, 3:7]) for i in range(self.L)])
        self.I_com = inert.reshape(-1, 3, 3)
        from pxr import UsdPhysics as UP
        sc = next((q for q in be.stage.Traverse() if q.IsA(UP.Scene)), None)
        gd, gm = (0.0, 0.0, -1.0), 9.81
        if sc is not None:
            s_ = UP.Scene(sc)
            gd = s_.GetGravityDirectionAttr().Get() or gd
            gm_ = s_.GetGravityMagnitudeAttr().Get()
            gm = 9.81 if gm_ is None or not np.isfinite(gm_) or gm_ < 0 else float(gm_)
        self.g = np.asarray(gd, float) * gm
        from pxr import PhysicsSchemaTools
        hand_path, bodies = _subtree_bodies(be, side)
        short = {b.split("/")[-1]: b for b in bodies}
        self.hand_keys = [PhysicsSchemaTools.sdfPathToInt(short[n]) for n in short if n in self.names]

    def tau(self, csum: dict | None) -> np.ndarray:
        pv, L = self.pv, self.L
        X = _np(pv.get_link_transforms()).reshape(-1, L, 7)[0]
        V = _np(pv.get_link_velocities()).reshape(-1, L, 6)[0]
        A = _np(pv.get_link_accelerations()).reshape(-1, L, 6)[0]
        Rl = [_quat_xyzw_to_R(X[i, 3:7]) for i in range(L)]
        com = np.array([X[i, :3] + Rl[i] @ self.com_p[i] for i in range(L)])
        Iw = np.array([(Rl[i] @ self.com_R[i]) @ self.I_com[i] @ (Rl[i] @ self.com_R[i]).T for i in range(L)])
        fc, tc = np.zeros(3), np.zeros(3)
        for k in self.hand_keys:
            s = (csum or {}).get(k)
            if s is not None:
                fc += s[0]
                tc += s[1]
        out = []
        for dn, ci, lp, R1, e in self.joints:
            ix = list(range(ci, L))
            o = X[ci, :3] + Rl[ci] @ lp
            axis = Rl[ci] @ R1 @ e
            F, M = subtree_wrench(self.m[ix], com[ix], Iw[ix], A[ix], V[ix, 3:], self.g, o, fc, tc)
            out.append(float(axis @ M))
        return np.array(out)
