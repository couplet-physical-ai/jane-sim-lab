"""Arm-give diagnostics server (era2-sag, jane-hegemon D99 note 16): the lanes' eval server (learning/eval/serve_eval.py:
serve_lab.py + serve_rec + the A20 unwrapped joints) + ONE read-only op. Measurement only: nothing here is imported by
a lane, nothing is set on the robot.

    LAB_GPU=1 python robots/tools/give_lab/serve_give.py serve --backend isaac --port 8790 \
        --stage robots/stages/lab_boat_fill.usda --rosbridge-port 0 --no-teleop

op ``give.read``: per arm, what PhysX really runs and where the hand really is:
    q, dq, tau (projected joint forces), q_target / dq_target (the last command), the drive gains read back from the
    articulation (stiffness, damping), max efforts / velocities, joint friction (static, dynamic, viscous) and armature
    read back, the gravity-compensation torque PhysX adds this tick, the hand link's ground-truth pose (PhysX link
    transform, bench frame) and the TCP from it (hand_tcp offset); the PhysicsScene's step rate and solver settings.

Diagnostic only (never a lane setting): ``LAB_GIVE_FRICTION_SCALE=<f>`` scales the arm joints' PhysX joint friction
(static, dynamic, viscous effort; the vendor model's values are labelled "inferred" in openyam-bench specs) before play,
to show how much of the arm's static error the friction figure decides. Logged in every ``give.read`` answer.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "learning" / "eval"))   # serve_eval: serve_rec + serve_lab patches + A20

import numpy as np  # noqa: E402

import serve_eval  # noqa: E402,F401  (the lanes' server, unchanged)

log = logging.getLogger("lab_robots.give_lab")
FRICTION_SCALE = os.environ.get("LAB_GIVE_FRICTION_SCALE")
TCP_IN_HAND_Z = 0.08   # hand_tcp = hand + 0.08 m along hand +Z (openyam-bench specs/openyam.yaml gripper.tcp_in_hand, Anvil SDK)


def _np(x) -> np.ndarray:
    if hasattr(x, "numpy"):
        x = x.numpy()
    return np.asarray(x, dtype=np.float64)


def _try(fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 - one missing API does not end the read
        return {"error": repr(e)[:200]}


def _quat_xyzw_to_R(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class GivePlugin:
    def __init__(self):
        self.server = None
        self.hand_idx: dict = {}

    def start(self, server) -> None:
        self.server = server
        server.extra_ops["give.read"] = self._op

    def on_tick(self, server, state, commands) -> None:
        pass

    def close(self) -> None:
        pass

    def _hand(self, s, a) -> int:
        if s not in self.hand_idx:
            names = list(a.view._physics_articulation_view.shared_metatype.link_names)
            self.hand_idx[s] = (next(i for i, n in enumerate(names) if n.endswith("_hand") or n == "hand"), len(names))
        return self.hand_idx[s]

    def read(self) -> dict:
        be = self.server.backend
        out: dict = {"t": float(be.now()), "dt": float(be.dt), "gain_scale": float(be.gain_scale), "gravity": be.gravity,
                     "friction_diag": getattr(be, "_give_friction", None)}
        ps = next((q for q in be.stage.Traverse() if q.IsA(be._UsdPhysics.Scene)), None)
        if ps is not None:
            out["scene"] = {at.GetName(): str(at.Get()) for at in ps.GetAttributes()
                            if at.GetName().startswith(("physxScene:", "physics:")) and at.HasAuthoredValue()}
        tcp_in_hand = np.eye(4)
        tcp_in_hand[2, 3] = TCP_IN_HAND_Z
        for s, a in be._arms.items():
            pv = a.view._physics_articulation_view
            ai = a.arm_idx
            r: dict = {}
            r["q"] = _np(pv.get_dof_positions()).reshape(-1)[ai].tolist()
            r["dq"] = _np(pv.get_dof_velocities()).reshape(-1)[ai].tolist()
            r["tau"] = _np(pv.get_dof_projected_joint_forces()).reshape(-1)[ai].tolist()
            c = be._cmd.get(s)
            if c is not None:
                r["q_target"] = np.asarray(c.q, float).tolist() if c.q is not None else None
                r["dq_target"] = np.asarray(c.dq, float).tolist() if getattr(c, "dq", None) is not None else None
                r["mode"] = c.mode
            r["kp_set"] = np.asarray(a.kp, float).tolist()
            r["kd_set"] = np.asarray(a.kd, float).tolist()
            r["stiffness_readback"] = _try(lambda: _np(pv.get_dof_stiffnesses()).reshape(-1)[ai].tolist())
            r["damping_readback"] = _try(lambda: _np(pv.get_dof_dampings()).reshape(-1)[ai].tolist())
            r["max_force_readback"] = _try(lambda: _np(pv.get_dof_max_forces()).reshape(-1)[ai].tolist())
            r["max_velocity_readback"] = _try(lambda: _np(pv.get_dof_max_velocities()).reshape(-1)[ai].tolist())
            r["armature_readback"] = _try(lambda: _np(pv.get_dof_armatures()).reshape(-1)[ai].tolist())
            r["friction_readback"] = _try(lambda: _np(pv.get_dof_friction_properties()).reshape(-1, 3)[ai].tolist())
            r["friction_coef_readback"] = _try(lambda: _np(pv.get_dof_friction_coefficients()).reshape(-1)[ai].tolist())
            r["gravity_comp"] = _try(lambda: _np(a.view.get_dof_gravity_compensation_forces()).reshape(-1)[-a.num_dofs:][ai].tolist())
            def hand():
                hi, n = self._hand(s, a)
                tr = _np(pv.get_link_transforms()).reshape(-1, n, 7)[0, hi]
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = _quat_xyzw_to_R(tr[3:7]), tr[:3]
                Tw = be._world_T_stage @ T
                Tw[:3, :3] /= np.linalg.norm(Tw[:3, :3], axis=0)
                d = {"hand_T": Tw.tolist()}
                d["tcp_T"] = (Tw @ tcp_in_hand).tolist()
                return d
            r["gt"] = _try(hand)
            out[s] = r
        return out

    async def _op(self, net, conn, **_):
        return await net._call(self.read)


def _scale_friction(be) -> list:
    from pxr import UsdPhysics

    done = []
    for side in ("left", "right"):
        for p in be._Usd.PrimRange(be.stage.GetPrimAtPath(f"/World/Bench/{side}_arm")):
            if not p.IsA(UsdPhysics.RevoluteJoint):
                continue
            for a in p.GetAttributes():
                n = a.GetName()
                if n.startswith("physxJointAxis:angular:") and n.endswith(
                        ("staticFrictionEffort", "dynamicFrictionEffort", "viscousFrictionCoefficient")):
                    v = a.Get()
                    if v is not None:
                        a.Set(float(v) * float(FRICTION_SCALE))
                        done.append(f"{p.GetName()}:{n.split(':')[-1]}")
    return done


def _install() -> None:
    import openyam_bench.server.core as core

    orig = core.BenchServer.__init__

    def init(self, *a, **kw):
        orig(self, *a, **kw)
        self.plugins.append(GivePlugin())

    core.BenchServer.__init__ = init


_install()

if FRICTION_SCALE is not None:
    import serve_lab  # noqa: E402  (already imported by serve_eval)

    _orig_prepare = serve_lab.LabIsaacBackend._prepare_arms

    def _prepare(self, *a, **kw):
        self._give_friction = {"scale": float(FRICTION_SCALE), "applied": _scale_friction(self)}
        log.info("give: joint friction x %s on %d attributes", FRICTION_SCALE, len(self._give_friction["applied"]))
        return _orig_prepare(self, *a, **kw)

    serve_lab.LabIsaacBackend._prepare_arms = _prepare

if __name__ == "__main__":
    from openyam_bench.cli import main

    sys.exit(main(sys.argv[1:]))
