"""Per-frame contact summary of the robot's links against everything else (OPT-IN, off by default; MEASUREMENT ONLY).

Why (jane-hegemon L12 list): the lab trace had no per-frame finger / pad contacts, so a "finger past closed" snap or a
cap's crush force could not be ruled from the trace. With ``LAB_CONTACT_TRACE=1`` in the SERVER's environment the lab
server reads PhysX's contact report after EVERY physics step (all n steps of a 1/240 s tick at 480 Hz, not only the
tick's last one) and sums, per pair (robot link, other body), the normal force |impulse . normal| / h (h = the physics
step) and the number of contact points. With ``LAB_CONTACT_TRACE=1`` in the CLIENT's environment the executor reads the
summary once per video frame (op ``world.contacts``) and every executor frame / trace.json exec row gets

    "contacts": [[link, other, f_mean_n, f_max_n, points_max, steps_in_contact], ...]

for the physics steps since the previous frame: ``link`` = the robot link's prim name (e.g. follower_r_left_finger),
``other`` = the other body's prim path (a prop, a fixed part of the setting, or another robot link: finger on finger),
``f_mean_n`` = the pair's normal force averaged over ALL the frame's steps (N), ``f_max_n`` = its largest single-step
force, ``points_max`` = the most contact points in one step, ``steps_in_contact`` of the frame's steps (``"steps"``
alongside: the frame's step count). Pairs sorted by link then other; a frame without contact has an empty list.

Two more opt-in records under the same switch (jane-hegemon L12 lane blow-up check: a dynamic body ending inside a
fixed one; the unexplained-displacement test):

- ``static_boxes`` (trace.json, ONCE per episode): the world box of every static collider (a collider under no rigid
  body: the setting's table, walls, shelves, the cell's bracket and lift base), ``[path, xmin, ymin, zmin, xmax, ymax,
  zmax]`` in the bench world frame (the frame of the props' poses; a box is the axis-aligned bound of the collider's
  world bound's corners). Read from USD (static colliders never move), at the executor's first read.
- ``props`` (every 3rd video frame = 10 Hz, in that exec row): ``{name: [x, y, z]}``, the bench-world position of
  every listed prop the server ALREADY holds a view of (IsaacBackend's world_list views, which the episode creates
  when it first reads a prop). No view is ever created here: a new physics view mid-run changes the trajectory
  (jh-l12-lab C12 caveat), so a prop the episode never read is not listed.

Server side, only when enabled, before play: PhysxContactReportAPI (threshold 0) on every rigid body of the robot
arms (the articulation links under /World/Bench/<side>_arm), and ``/physics/disableContactProcessing`` False (as the
wipe referee does: reports are processed; recorded in physx.json). Reporting only: no schema that changes contact
behaviour, nothing limited. Off (the default): nothing is touched, no setting, no schema, no per-step work, no op
answer beyond ``{"on": false}``, and the executor never asks.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any

log = logging.getLogger("lab_robots.contact_trace")

OP = "world.contacts"
ENV = "LAB_CONTACT_TRACE"
ARMS = ("/World/Bench/left_arm", "/World/Bench/right_arm")


def enabled(env=None) -> bool:
    return (os.environ if env is None else env).get(ENV) == "1"


class ContactTrace:
    """Per-step accumulation of (robot link, other body) normal force and point count; read and reset per frame."""

    def __init__(self, be):
        self.be = be
        self.links: dict[str, str] = {}    # link body path -> its prim name
        self.acc: dict[tuple, list] = {}   # (link, other) -> [sum force over steps, max step force, max points, steps]
        self.steps = 0
        self.total_steps = 0
        self.cost_s = 0.0
        self.errors = 0
        self.prepared: dict = {}
        self.reads = 0
        self.props_cost_s = 0.0
        self.props_reads = 0

    # before play
    def prepare(self) -> None:
        from pxr import PhysxSchema, Usd, UsdPhysics

        st = self.be.stage
        added = 0
        for root in ARMS:
            r = st.GetPrimAtPath(root)
            if not r.IsValid():
                continue
            for p in Usd.PrimRange(r):
                if not p.HasAPI(UsdPhysics.RigidBodyAPI):
                    continue
                self.links[str(p.GetPath())] = p.GetName()
                if not p.HasAPI(PhysxSchema.PhysxContactReportAPI):
                    PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr().Set(0.0)
                    added += 1
        import carb

        s = carb.settings.get_settings()
        before = s.get("/physics/disableContactProcessing")
        s.set_bool("/physics/disableContactProcessing", False)
        self.prepared = {"links": len(self.links), "report_api_added": added, "disableContactProcessing_was": before}
        log.info("contact trace on: %s", self.prepared)

    def _h(self) -> float:
        h = getattr(self.be, "physics_dt", None)
        return float(h) if h else float(self.be.dt)

    def step(self) -> None:
        """After each physics step: that step's contact report, every pair with a robot link on one side."""
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools

        t0 = time.perf_counter()
        headers, data = get_physx_simulation_interface().get_contact_report()
        self.steps += 1
        self.total_steps += 1
        if headers:
            self.add(headers, data, PhysicsSchemaTools.intToSdfPath, self._h())
        self.cost_s += time.perf_counter() - t0
        if self.total_steps % 4800 == 0:   # the reading's own cost, in the server log (measurement of the opt-in)
            log.info("contact trace: %d physics steps, %.4f ms per step reading the report", self.total_steps,
                     1e3 * self.cost_s / self.total_steps)

    def add(self, headers, data, to_path, h: float) -> None:
        """One step's report into the accumulators (pure: ``to_path`` maps the report's ints to paths)."""
        step: dict[tuple, list] = {}
        for hd in headers:
            n = int(hd.num_contact_data)
            if n <= 0:
                continue
            a0, a1 = str(to_path(hd.actor0)), str(to_path(hd.actor1))
            l0, l1 = self.links.get(a0), self.links.get(a1)
            if l0 is None and l1 is None:
                continue
            if l0 is not None and l1 is not None:
                key = tuple(sorted((l0, l1)))   # robot on robot (finger on finger): one pair, named by both links
            elif l0 is not None:
                key = (l0, a1)
            else:
                key = (l1, a0)
            o = int(hd.contact_data_offset)
            f = 0.0
            for i in range(o, o + n):
                d = data[i]
                f += abs(d.impulse[0] * d.normal[0] + d.impulse[1] * d.normal[1] + d.impulse[2] * d.normal[2])
            s = step.setdefault(key, [0.0, 0])
            s[0] += f / h
            s[1] += n
        for key, (f, n) in step.items():
            a = self.acc.setdefault(key, [0.0, 0.0, 0, 0])
            a[0] += f
            a[1] = max(a[1], f)
            a[2] = max(a[2], n)
            a[3] += 1

    def read(self, clear: bool = True, statics: bool = False, props_every: int = 3) -> dict:
        steps = max(self.steps, 1)
        pairs = [[k[0], k[1], round(v[0] / steps, 4), round(v[1], 4), int(v[2]), int(v[3])]
                 for k, v in sorted(self.acc.items())]
        out: dict[str, Any] = {"on": True, "t": float(self.be.now()), "steps": int(self.steps), "pairs": pairs}
        if self.errors:
            out["errors"] = self.errors
        if statics:
            t0 = time.perf_counter()
            out["statics"] = static_boxes(self.be)
            log.info("contact trace: %d static collider boxes in %.1f ms", len(out["statics"]), 1e3 * (time.perf_counter() - t0))
        if props_every and self.reads % int(props_every) == 0:
            t0 = time.perf_counter()
            out["props"] = prop_positions(self.be)
            self.props_cost_s += time.perf_counter() - t0
            self.props_reads += 1
            if self.props_reads % 100 == 0:
                log.info("contact trace: %d prop reads, %.3f ms per read", self.props_reads,
                         1e3 * self.props_cost_s / self.props_reads)
        self.reads += 1
        if clear:
            self.acc = {}
            self.steps = 0
        return out


def prop_positions(be) -> dict:
    """{prop name: [x, y, z]} (bench world, m) of every listed prop whose view the server already holds; never creates
    a view (a new physics view mid-run changes the trajectory)."""
    out = {}
    for p in list(getattr(be, "_props", {}).values()):
        if getattr(p, "view", None) is None:
            continue
        try:
            pos = be._prop_state(p).pose.position
            out[p.name] = [round(float(v), 5) for v in pos]
        except Exception:  # noqa: BLE001 - a prop that cannot be read is left out of this frame
            continue
    return out


def static_boxes(be) -> list:
    """[[path, xmin, ymin, zmin, xmax, ymax, zmax], ...]: the world box of every enabled collider under no rigid body,
    in the bench world frame (be._world_T_stage when the backend has one, else the stage frame). USD only."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render,
                                                       UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide], useExtentsHint=False)
    M = getattr(be, "_world_T_stage", None)
    M = np.asarray(M, float) if M is not None else None
    out = []
    it = iter(Usd.PrimRange(be.stage.GetPseudoRoot()))
    for p in it:
        if p.HasAPI(UsdPhysics.RigidBodyAPI):   # a body and everything under it moves: not static
            it.PruneChildren()
            continue
        if not p.HasAPI(UsdPhysics.CollisionAPI) or p.GetAttribute("physics:collisionEnabled").Get() is False:
            continue
        r = cache.ComputeWorldBound(p).ComputeAlignedRange()
        if r.IsEmpty():
            continue
        lo, hi = np.array(r.GetMin(), float), np.array(r.GetMax(), float)
        if M is not None:
            c = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            w = (M @ c.T).T[:, :3]
            lo, hi = w.min(0), w.max(0)
        out.append([str(p.GetPath())] + [round(float(v), 5) for v in (*lo, *hi)])
    return out


def gate(be) -> ContactTrace | None:
    """serve_lab calls this when the stage opens: a ContactTrace only with LAB_CONTACT_TRACE=1, else None (nothing
    touched)."""
    return ContactTrace(be) if enabled() else None


class ContactTracePlugin:
    """openyam_bench server plugin: the ``world.contacts`` op (``{"on": false}`` when the trace is off)."""

    def __init__(self):
        self.server = None

    def start(self, server) -> None:
        self.server = server
        server.extra_ops[OP] = self._op

    def close(self) -> None:
        pass

    def on_tick(self, server, state, commands) -> None:   # the per-step work runs inside the backend's tick
        pass

    async def _op(self, net, conn, clear=True, statics=False, props_every=3, **_):
        def go():
            ct = getattr(self.server.backend, "_contact_trace", None) if self.server is not None else None
            if ct is None:
                return {"on": False}
            return ct.read(bool(clear), bool(statics), int(props_every))

        return await net._call(go)


def query(bench, **kw) -> dict:
    """Client side: one world.contacts call through an openyam_bench client (the wrist.read / world.wiped pattern)."""
    return bench._l.run(bench.aio._t.request(OP, **kw))
