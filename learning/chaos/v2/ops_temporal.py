"""chaos v2 "temporal" server ops (learning/chaos/v2/server_ops.py collects PLUGINS): the control-stall freeze.

A control stall (temporal.py, ``stall_*``) freezes the robot's control stack for D s while physics keeps stepping with
the current command held. Learned policies stream servo targets (bench.act): the server simply holds the last one, no
op needed. The scripted teacher streams TIME-INDEXED trajectories: openyam-bench's ArmController samples a running
trajectory at ``now - motion.t0`` every physics tick, so a stall that only stopped the client would jump the trajectory
ahead by D. These two ops pause the trajectory clock instead:

    chaos.stall_hold()     every arm in "trajectory" mode -> "hold" at its last sampled target (the command held,
                           velocity feed-forward 0); the motion object is kept (its future stays pending)
    chaos.stall_release()  each held motion back in "trajectory" mode with t0 shifted by the stall's sim duration, so
                           it resumes from the same point of the trajectory

Nothing is clamped, limited or damped: the command the arm had is held as it was (a stalled command stream), the
world (props, machines, other chaos bodies) keeps going. Deterministic given the server state. Only the episode that
runs a temporal scenario calls them; the plugin is passive otherwise.
"""
from __future__ import annotations

import logging

log = logging.getLogger("learning.chaos.v2.ops_temporal")


class StallOps:
    def start(self, server) -> None:
        self.server = server
        self._held: dict = {}  # side -> motion (openyam_bench.server.controller._Motion)
        self._t_hold: float | None = None
        server.extra_ops["chaos.stall_hold"] = self._op_hold
        server.extra_ops["chaos.stall_release"] = self._op_release

    def on_tick(self, server, state, commands) -> None:
        pass

    def close(self) -> None:
        pass

    # ---------------------------------------------------------------- control thread
    def hold(self) -> dict:
        now = float(self.server.backend.now())
        frozen = {}
        for side, c in self.server.arms.items():
            m = getattr(c, "motion", None)
            if c.mode == "trajectory" and m is not None and side not in self._held:
                self._held[side] = m
                c.motion = None  # no preempt: the motion's future stays pending, it resumes on release
                c.mode = "hold"  # ArmController.update in hold: q_target kept (the last sampled point), dq_ff 0
                frozen[side] = {"motion_id": m.id, "elapsed_s": round(now - float(m.t0), 4), "duration_s": round(float(m.traj.duration), 4)}
        if self._t_hold is None:
            self._t_hold = now
        return {"t": now, "frozen": frozen, "modes": {s: c.mode for s, c in self.server.arms.items()}}

    def release(self) -> dict:
        now = float(self.server.backend.now())
        dt = 0.0 if self._t_hold is None else now - self._t_hold
        resumed, dropped = {}, {}
        for side, m in self._held.items():
            c = self.server.arms[side]
            if c.mode == "hold" and c.motion is None:  # nothing new was commanded meanwhile (a stalled stack sends nothing)
                m.t0 = float(m.t0) + dt
                c.motion = m
                c.mode = "trajectory"
                resumed[side] = {"motion_id": m.id, "t0_shift_s": round(dt, 4)}
            else:  # something else took the arm (never expected): the held motion is dropped, as a preempt would
                if not m.future.done():
                    m.future.set_exception(RuntimeError(f"motion {m.id} dropped: arm in {c.mode} after a chaos stall"))
                dropped[side] = {"motion_id": m.id, "mode": c.mode}
        self._held, self._t_hold = {}, None
        return {"t": now, "stall_s": round(dt, 4), "resumed": resumed, "dropped": dropped}

    # ---------------------------------------------------------------- ops (network thread -> control thread)
    async def _op_hold(self, net, conn, **_):
        return await net._call(self.hold)

    async def _op_release(self, net, conn, **_):
        return await net._call(self.release)


PLUGINS = [StallOps]
