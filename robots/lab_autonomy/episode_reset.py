"""Full episode reset for the lab server (jh-l13-dyn-reset, Dec 1 2026; prereg Amendment 12 build item).

openyam-bench's ``IsaacBackend.reset`` puts the props back at their initial poses and nothing else: the arms, their
drive targets / efforts / gains, the server clock, the routine controllers and every PhysX-internal cache carry over
from the previous episode, so an attempt replayed later in the same server is not the attempt a fresh server runs
(research/L13/dynamics/labhook.md section 4: 2 of 8 repeats bit-identical). This module makes ``reset`` return the
server to the state a fresh server has right after ``start()``.

Two tiers (``LAB_EPISODE_RESET`` or the stage's customLayerData ``exowatt:episode_reset``; dynamics cells default to
``recreate``; any other stage: ``off`` = nothing touched, every record unchanged):

- ``state``: every tensor-visible state of every articulation (root pose / velocity, DOF positions, velocities,
  position and velocity targets, efforts, gains, max efforts, max velocities) and every free rigid body (pose,
  velocity) is written back to the values captured at the end of ``start()``; the server clock, tick counter, last
  command, per-arm effort mode and the routine controllers go back to their boot values. PhysX-internal state (contact
  manifolds and friction anchors, solver warm start, sleep / wake counters, articulation caches) is NOT reachable this
  way.
- ``recreate``: the PhysX scene is released and parsed again from USD in the same process (timeline stop / play: the
  PhysX objects are destroyed and the stage's initial transforms put back), the backend's views, gains and recorded
  torque ceilings are set up again exactly as ``start()`` does, and the Python-side state goes back as in ``state``.
  No process restart, no Kit restart, no stage reload.

The reset changes nothing the robot or the judge sees except that the episode starts from the boot state. No limits
anywhere (D103). The first reset of a server that has not stepped since ``start()`` is a no-op (already fresh).
"""
from __future__ import annotations

import copy
import hashlib
import logging
import os
import time

import numpy as np

log = logging.getLogger("lab.episode_reset")

KEY = "exowatt:episode_reset"
TIERS = ("off", "state", "recreate")
_CTRL_KEYS = ("mode", "q_target", "dq_target", "vel_cmd", "vel_deadline", "gripper_target", "gripper_torque",
              "_initialized", "last", "motion", "tau_cmd")


def tier_for(be) -> str:
    env = os.environ.get("LAB_EPISODE_RESET")
    if env:
        if env not in TIERS:
            raise ValueError(f"LAB_EPISODE_RESET={env!r}: one of {TIERS}")
        return env
    cld = dict(be.stage.GetRootLayer().customLayerData)
    t = cld.get(KEY)
    if t:
        if t not in TIERS:
            raise ValueError(f"{KEY}={t!r}: one of {TIERS}")
        return str(t)
    return "recreate" if "exowatt:dyn_reflex" in cld else "off"


_READOUTS = ("_wrist_capture", "_wrist_steps")


def _state_of(obj) -> dict:
    """An object's own fields (deep copies), without its backend / view references."""
    out = {}
    for k, v in vars(obj).items():
        if k in ("be", "backend") or "view" in k:
            continue
        try:
            out[k] = copy.deepcopy(v)
        except Exception:  # noqa: BLE001 - an un-copyable handle (subscription): left as it is
            pass
    return out


def _np(x):
    return np.array(x.numpy() if hasattr(x, "numpy") else x, copy=True)


class EpisodeReset:
    """Boot snapshot + restore. ``server`` (BenchServer) is attached by the driver / serve loop when it exists."""

    def __init__(self, be, tier: str):
        self.be, self.tier = be, tier
        self.server = None
        self.arts: dict[str, object] = {}     # articulation root path -> view
        self.bodies: dict[str, object] = {}   # free rigid body path -> view
        self.snap: dict | None = None
        self.py: dict | None = None
        self.resets, self.last_cost_s = 0, None
        self.costs: list[float] = []

    # ------------------------------------------------------------------ discovery
    def _discover(self) -> None:
        be = self.be
        UP = be._UsdPhysics
        from isaacsim.core.experimental.prims import Articulation, RigidPrim

        arm_views = {a.root: a.view for a in be._arms.values()}
        roots, bodies = [], []
        for p in be.stage.Traverse():
            if p.HasAPI(UP.ArticulationRootAPI):
                roots.append(p.GetPath().pathString)
        for p in be.stage.Traverse():
            if p.HasAPI(UP.RigidBodyAPI):
                path = p.GetPath().pathString
                if any(path == r or path.startswith(r + "/") for r in roots):
                    continue
                # an articulation root applied on an ancestor Xform (the arms: root on the arm Xform)
                if any(r.startswith(path + "/") for r in roots):
                    continue
                a = p.GetAttribute("physics:kinematicEnabled")
                if a and a.Get():
                    continue   # kinematic: driven by its xform, no dynamic state
                bodies.append(path)
        self.arts = {r: arm_views.get(r) or Articulation(r) for r in roots}
        self.bodies = {b: RigidPrim(b) for b in bodies}

    # ------------------------------------------------------------------ capture / digest
    def _capture_physx(self) -> dict:
        out = {}
        for r, v in self.arts.items():
            pos, quat = v.get_world_poses()
            lv, av = v.get_velocities()
            kp, kd = v.get_dof_gains()
            out[r] = dict(pos=_np(pos), quat=_np(quat), lv=_np(lv), av=_np(av), q=_np(v.get_dof_positions()),
                          dq=_np(v.get_dof_velocities()), qt=_np(v.get_dof_position_targets()),
                          dqt=_np(v.get_dof_velocity_targets()), eff=_np(v.get_dof_efforts()), kp=_np(kp), kd=_np(kd),
                          fmax=_np(v.get_dof_max_efforts()), vmax=_np(v.get_dof_max_velocities()))
        for b, v in self.bodies.items():
            pos, quat = v.get_world_poses()
            lv, av = v.get_velocities()
            out[b] = dict(pos=_np(pos), quat=_np(quat), lv=_np(lv), av=_np(av))
        return out

    def _capture_py(self) -> dict:
        be = self.be
        d = dict(t=be._t, tick_seq=getattr(be, "_tick_seq", 0), cmd=copy.deepcopy(be._cmd),
                 effort_mode={s: a.effort_mode for s, a in be._arms.items()})
        # read-out state (wrist F/T capture, the guard's per-step qd): what the routine reads, kept as at boot
        d["readouts"] = {n: _state_of(getattr(be, n)) for n in _READOUTS if getattr(be, n, None) is not None}
        srv = self.server = self.server or getattr(be, "_bench_server", None)
        if srv is not None:
            d["ctrl"] = {s: {k: copy.deepcopy(getattr(c, k)) for k in _CTRL_KEYS if hasattr(c, k)}
                         for s, c in srv.arms.items()}
            d["clock_steps"] = srv.clock.steps
            d["next_render"] = getattr(srv, "_next_render", None)
            d["last_commands"] = copy.deepcopy(getattr(srv, "_last_commands", None))
        return d

    def digest(self) -> str:
        """sha256 over every captured PhysX array (bit for bit) + the clock: equal digests = equal visible state."""
        h = hashlib.sha256()
        st = self._capture_physx()
        for k in sorted(st):
            h.update(k.encode())
            for f in sorted(st[k]):
                h.update(f.encode())
                h.update(np.ascontiguousarray(st[k][f]).tobytes())
        h.update(np.float64(self.be._t).tobytes())
        return h.hexdigest()[:16]

    def diff_fields(self) -> list:
        """Every captured array that differs from the boot snapshot now: (path, field, max abs diff, n differing)."""
        out = []
        st = self._capture_physx()
        for k in sorted(st):
            for f in sorted(st[k]):
                a, b = np.asarray(st[k][f], float), np.asarray(self.snap[k][f], float)
                if a.shape != b.shape or not np.array_equal(a, b):
                    dd = np.abs(a - b) if a.shape == b.shape else np.array([np.inf])
                    out.append([k.split("/")[-1], f, float(np.nanmax(dd)), int(np.sum(dd > 0))])
        return out

    def take_snapshot(self) -> None:
        """End of start(): the boot state."""
        self._discover()
        self.snap = self._capture_physx()
        self.py = self._capture_py()
        self.boot_seq = getattr(self.be, "_tick_seq", 0)
        self.boot_digest = self.digest()
        log.info("episode reset (%s): %d articulations, %d free bodies; boot digest %s", self.tier, len(self.arts),
                 len(self.bodies), self.boot_digest)

    def attach_server(self, srv) -> None:
        """The routine controllers as they are at boot (before the first tick)."""
        self.server = srv
        self.py = self._capture_py()

    # ------------------------------------------------------------------ restore
    def _restore_physx(self) -> None:
        skip = set(filter(None, os.environ.get("LAB_ER_SKIP", "").split(",")))   # diagnostics only: groups not written
        for r, v in self.arts.items():
            s = self.snap[r]
            if "drive" not in skip:
                v.set_dof_gains(stiffnesses=s["kp"], dampings=s["kd"])
                v.set_dof_max_efforts(s["fmax"])
                v.set_dof_max_velocities(s["vmax"])
            if "root" not in skip:
                v.set_world_poses(positions=s["pos"], orientations=s["quat"])
                v.set_velocities(linear_velocities=s["lv"], angular_velocities=s["av"])
            if "dof" not in skip:
                v.set_dof_positions(s["q"])
                v.set_dof_velocities(s["dq"])
            if "targets" not in skip:
                v.set_dof_position_targets(s["qt"])
                v.set_dof_velocity_targets(s["dqt"])
                v.set_dof_efforts(s["eff"])
        for b, v in self.bodies.items():
            if "bodies" in skip:
                continue
            s = self.snap[b]
            v.set_world_poses(positions=s["pos"], orientations=s["quat"])
            v.set_velocities(linear_velocities=s["lv"], angular_velocities=s["av"])

    def _restore_py(self) -> None:
        be, d = self.be, self.py
        if self.server is None and getattr(be, "_bench_server", None) is not None:
            raise RuntimeError("episode reset: the server's controllers were not captured at boot (attach_server)")
        be._t = d["t"]
        be._tick_seq = d["tick_seq"]
        be._cmd = copy.deepcopy(d["cmd"])
        for s, a in be._arms.items():
            a.effort_mode = d["effort_mode"][s]
        srv = self.server
        if srv is not None and "ctrl" in d:
            for s, c in srv.arms.items():
                for k, v in d["ctrl"][s].items():
                    setattr(c, k, copy.deepcopy(v))
            srv.clock.steps = d["clock_steps"]
            if d["next_render"] is not None:
                srv._next_render = d["next_render"]
            srv._last_commands = copy.deepcopy(d["last_commands"])
        for n, st in d.get("readouts", {}).items():
            obj = getattr(be, n, None)
            if obj is not None:
                obj.__dict__.update({k: copy.deepcopy(v) for k, v in st.items()})
        for name in ("_grip_effort", "_arm_tau"):   # read-out caches: rebuilt on the next read, as at boot
            if hasattr(be, name):
                setattr(be, name, None)

    def _recreate(self) -> None:
        """Release the PhysX scene and parse it again from USD (timeline stop / play), then the views, gains and
        ceilings exactly as start() set them."""
        be = self.be
        import omni.timeline

        tl = omni.timeline.get_timeline_interface()
        tl.stop()
        be._app.update()
        # as IsaacBackend.start(): play with the player's simulation switch on (PhysX parses the stage on play), then
        # off before the next update (no physics step outside the server tick)
        be._carb.settings.get_settings().set("/app/player/playSimulations", True)
        be._app_utils.play(commit=True)
        be._carb.settings.get_settings().set("/app/player/playSimulations", False)
        be._app.update()
        be._arms = {}
        be._init_arms()            # views, gains, max efforts / velocities, recorded ceilings (LabIsaacBackend)
        for p in be._props.values():
            p.view = None
        be._app.update()           # as LabIsaacBackend.start() ends: one update after the views exist
        self._discover()
        self.recreate_updates = 1
        for _ in range(10):        # views initialize on an app update (no physics step: playSimulations is off)
            if all(v.is_physics_tensor_entity_valid() for v in (*self.arts.values(), *self.bodies.values())):
                break
            be._app.update()
            self.recreate_updates += 1
        else:
            raise RuntimeError("episode reset (recreate): physics views not valid after 10 updates")

    def reset(self) -> dict:
        """Back to the boot state. Returns a record (tier, cost, digest)."""
        if self.tier == "off" or self.snap is None:
            return {"tier": self.tier, "skipped": True}
        if getattr(self.be, "_tick_seq", 0) == self.boot_seq and self.resets == 0:
            return {"tier": self.tier, "skipped": "fresh", "digest": self.digest()}
        t0 = time.perf_counter()
        if self.tier == "recreate":
            self._recreate()
        else:
            self._restore_physx()
        self._restore_py()
        cost = time.perf_counter() - t0
        self.resets += 1
        self.last_cost_s = cost
        self.costs.append(cost)
        return {"tier": self.tier, "cost_s": round(cost, 4), "digest": self.digest(), "boot_digest": self.boot_digest,
                "diff": self.diff_fields() if os.environ.get("LAB_ER_DIFF") == "1" else None,
                "updates": getattr(self, "recreate_updates", None)}

    def info(self) -> dict:
        c = np.asarray(self.costs, float)
        return dict(tier=self.tier, resets=self.resets, arts=len(self.arts), bodies=len(self.bodies),
                    cost_p50_s=float(np.median(c)) if len(c) else None, cost_max_s=float(c.max()) if len(c) else None)


def gate(be) -> EpisodeReset | None:
    t = tier_for(be)
    return None if t == "off" else EpisodeReset(be, t)
