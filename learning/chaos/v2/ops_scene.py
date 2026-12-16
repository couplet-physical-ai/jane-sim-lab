"""chaos v2 "scene" server ops (learning/chaos/v2/server_ops.py collects PLUGINS): put a machine joint in a state.

    chaos.joint_set(joint=<PhysicsPrismaticJoint prim path>, q=<m>, retarget=False)

The lab's machines are maximal-coordinate rigid bodies joined by USD physics joints (no articulation), so a joint's
position is the relative pose of its two bodies. This op moves body1 (e.g. a door) along the joint's own axis (body0's
frame x localRot0) by (q - q_now), keeps its orientation and zeroes its velocity: like a person sliding the door there
by hand before the task. Live PhysX rigid-body views (GPU), as praxrec.prop_velocity. The machine's own behaviour then
holds it (stick-slip rail friction / the counterbalance spring + friction of the furnace door). retarget=True also
shifts the joint's linear drive target by the same (q - q_now): the machines' Coulomb friction is a stiff spring on that
drive (assets/equipment/_lib/coulomb.py, anchor = the last position), the behaviour re-anchors it only in on_tick AFTER
the next physics step, so without the shift that step pulls the moved body back toward its old position with k_f * dq
(balance door: 1000 N/m x 47-90 mm on a 0.35 kg door = one 0.6-1.1 m/s kick that slid it shut; GPU P2 s900022). The
shift only moves the friction anchor with the body (what a hand sliding the door does); it adds no force. Nothing is clamped,
limited or damped; the robot is never touched. Deterministic given its arguments. Passive unless called.
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger("learning.chaos.v2.ops_scene")


def quat_wxyz_to_R(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = (w * w + x * x + y * y + z * z) ** 0.5 or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def joint_offset(p0, o0, p1, o1, lp0, lr0, lp1, axis: int, q_target: float):
    """(new body1 position, q_now, axis in the stage frame) for a prismatic joint: q = axis . ((p1 + R1 lp1) - (p0 + R0 lp0))
    with axis = (R0 Rl0)[:, axis]; body1 moves by (q_target - q_now) * axis. Quaternions wxyz."""
    R0, R1 = quat_wxyz_to_R(o0), quat_wxyz_to_R(o1)
    a = (R0 @ quat_wxyz_to_R(lr0))[:, axis]
    x0 = np.asarray(p0, float) + R0 @ np.asarray(lp0, float)
    x1 = np.asarray(p1, float) + R1 @ np.asarray(lp1, float)
    q_now = float(a @ (x1 - x0))
    return np.asarray(p1, float) + (float(q_target) - q_now) * a, q_now, a


class SceneOps:
    def start(self, server) -> None:
        self.server = server
        self._views: dict = {}
        server.extra_ops["chaos.joint_set"] = self._op_joint_set

    def on_tick(self, server, state, commands) -> None:
        pass

    def close(self) -> None:
        self._views = {}

    def _view(self, path: str):
        if path not in self._views:
            from isaacsim.core.experimental.prims import RigidPrim

            self._views[path] = RigidPrim(path)
        return self._views[path]

    async def _op_joint_set(self, net, conn, joint: str, q: float, retarget: bool = False, **_):
        be = self.server.backend

        def go():
            from pxr import UsdPhysics

            prim = be.stage.GetPrimAtPath(joint)
            if not prim or not prim.IsValid():
                raise KeyError(f"no joint {joint}")
            pj = UsdPhysics.PrismaticJoint(prim)
            if not pj:
                raise ValueError(f"{joint} is not a prismatic joint")
            b0 = [str(t) for t in pj.GetBody0Rel().GetTargets()]
            b1 = [str(t) for t in pj.GetBody1Rel().GetTargets()]
            ax = "XYZ".index(str(pj.GetAxisAttr().Get() or "X"))
            lp0 = list(pj.GetLocalPos0Attr().Get() or (0, 0, 0))
            lp1 = list(pj.GetLocalPos1Attr().Get() or (0, 0, 0))
            r0 = pj.GetLocalRot0Attr().Get()
            lr0 = [1.0, 0.0, 0.0, 0.0] if r0 is None else [r0.GetReal(), *list(r0.GetImaginary())]
            v0, v1 = self._view(b0[0]), self._view(b1[0])
            p0, o0 = (x.numpy().reshape(-1) for x in v0.get_world_poses())
            p1, o1 = (x.numpy().reshape(-1) for x in v1.get_world_poses())
            p1n, q_now, a = joint_offset(p0, o0, p1, o1, lp0, lr0, lp1, ax, float(q))
            v1.set_world_poses(positions=[p1n.tolist()], orientations=[o1.tolist()])
            v1.set_velocities(linear_velocities=[[0.0, 0.0, 0.0]], angular_velocities=[[0.0, 0.0, 0.0]])
            tgt = None
            if retarget:  # move the friction drive's anchor with the body (see the module doc)
                ta = prim.GetAttribute("drive:linear:physics:targetPosition")
                if ta and ta.HasValue():
                    t_old = float(ta.Get())
                    tgt = [round(t_old, 5), round(t_old + float(q) - q_now, 5)]
                    ta.Set(t_old + float(q) - q_now)
            log.info("chaos.joint_set %s: q %.4f -> %.4f (body %s moved %.1f mm)", joint, q_now, float(q), b1[0],
                     1e3 * float(np.linalg.norm(p1n - p1)))
            return {"joint": joint, "body1": b1[0], "q_before_m": round(q_now, 5), "q_target_m": float(q),
                    "axis_stage": np.round(a, 4).tolist(), "moved_mm": round(1e3 * float(np.linalg.norm(p1n - p1)), 2),
                    "drive_target_m": tgt}

        return await net._call(go)


PLUGINS = [SceneOps]
