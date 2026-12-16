"""Lab machines inside the openyam_bench server: step lab-equip's behaviour scripts, expose state and affordances.

lab-equip's functional equipment (assets/equipment/<id>/, see assets/equipment/CONVENTIONS.md) ships a behaviour
script ``behavior_<id>.py`` with ``Behavior(stage, root_path).step(dt)`` that reads its buttons/switch/door joints
and drives its process state (``exowatt:*`` attributes on the asset root, e.g. a furnace's chamber temperature). The
openyam_bench server knows nothing about it, so :class:`MachinesPlugin` (installed by robots/tools/serve_lab.py):

- finds every composed asset root with ``customData["exowatt"]["state_api"]`` (machines) and, for each whose
  ``behavior_<id>.py`` exists, creates the Behavior and calls ``step(dt)`` every physics tick, after the robot
  command (so a button the gripper pressed this tick is seen this tick);
- hands each Behavior a ``harness`` with the same API as lab-equip's validation harness (joint_pos, body_pose,
  aff_world, attr/set_attr, dt, time ...), computed from the live PhysX rigid-body poses;
- adds two protocol ops: ``machine.list`` (ids, state attributes, joint coordinates, affordance frames in the
  bench ``world`` frame) and ``machine.set`` (write an ``exowatt:`` input attribute: only for controls that are
  software on the real machine, e.g. the test rig's start; physical buttons are pressed by the robot).

Affordance frames are what a deployment teaches the robot about a machine (like the station priors of the transfer
task); the robot still acts on the machine only physically, through contact.
"""
from __future__ import annotations

import importlib.util
import logging
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("lab_robots.machines")
REPO = Path(__file__).resolve().parents[2]
EQUIPMENT = REPO / "assets" / "equipment"
# LAB_MACHINES_PROFILE=1: log wall ms per physics tick (server _tick, its physics step and renders, this plugin and each
# machine's step) every PROFILE_WINDOW ticks and at close. Timing only: nothing it wraps changes behaviour.
PROFILE = os.environ.get("LAB_MACHINES_PROFILE", "") not in ("", "0")
PROFILE_WINDOW = 2400
# LAB_MACHINES_VERIFY=1: shadow mode. Every pose served from the per-tick cache / batched read is compared (bitwise) with
# the uncached per-body read the plugin used to do at that instant, every joint coordinate with the one computed from
# those uncached reads, and the thermal analyzer compares its cached densetone list with a full stage scan; checks and
# mismatches are logged every PROFILE_WINDOW ticks and at close. Off = the fast path only.
VERIFY = os.environ.get("LAB_MACHINES_VERIFY", "") not in ("", "0")
VERIFY_WINDOW = 480


def _quat_wxyz_to_R(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _R_to_quat_wxyz(R: np.ndarray):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return (0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    i = int(np.argmax(np.diag(R)))
    if i == 0:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return ((R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s)
    if i == 1:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return ((R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s)
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return ((R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s)


def _jsonable(v):
    """USD values (Vt arrays, Gf vectors, dicts) -> plain JSON types for the protocol."""
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    try:
        return [_jsonable(x) for x in v]
    except TypeError:
        return str(v)


def _T(R, p) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


_isaac = {}


def _backend_set() -> bool:
    """an explicit isaacsim backend context is active (RigidPrim then may not read the tensor backend): no batch"""
    if "bu" not in _isaac:
        import isaacsim.core.experimental.utils.backend as bu

        _isaac["bu"] = bu
    return _isaac["bu"].is_backend_set()


def _sim_view():
    """the physics tensor simulation view RigidPrim creates its views on (None before the simulation starts)"""
    if "sm" not in _isaac:
        from isaacsim.core.simulation_manager import SimulationManager

        _isaac["sm"] = SimulationManager
    return _isaac["sm"]._physics_sim_view__warp


def _joint_coord(j: "_Joint", B0, B1) -> float:
    """joint coordinate from the world poses of its bodies (B0 None = world); angular: unwrapped against j.prev
    (the caller stores the new value)"""
    T0 = B0 @ j.L0 if B0 is not None else j.L0
    T1 = B1 @ j.L1
    rel = np.linalg.inv(T0) @ T1
    if j.lin:
        return float(rel[:3, 3] @ j.a)
    w, x, y, z = _R_to_quat_wxyz(rel[:3, :3])
    ang = 2.0 * math.atan2(float(np.array([x, y, z]) @ j.a), float(w))
    if j.prev is not None:
        ang = j.prev + (ang - j.prev + math.pi) % (2 * math.pi) - math.pi
    return ang


class _BodyBatch:
    """One PhysX tensor view over the rigid bodies the plugin reads (the call RigidPrim makes for its one body), read
    once per tick: one GPU->host copy instead of one per body_T. A pure read view (no USD write, no flush). A body
    is in it only if its own RigidPrim reads one pose from the tensor backend that equals the batch's, bitwise."""

    def __init__(self, views: dict, sv):
        self.sv = sv
        self.index: dict[str, int] = {}
        self.data = None                     # this tick's (N, 7) host array (xyz, qx qy qz qw); False = unusable
        cand = [p for p, v in views.items() if not isinstance(v, np.ndarray) and v.valid and v.is_physics_tensor_entity_valid()]
        if not cand or self.sv is None or not self.sv.is_valid:
            self.view = None
            return
        self.view = self.sv.create_rigid_body_view(cand)
        if self.view is None or not self.view.check():
            self.view = None
            return
        pp = [str(p) for p in self.view.prim_paths]
        a = self.read()
        for p in cand:
            if pp.count(p) != 1:
                continue
            i = pp.index(p)
            try:
                pos, quat = (x.numpy() for x in views[p].get_world_poses())
            except Exception:  # noqa: BLE001 - not batchable: body_T keeps reading it alone
                continue
            if (pos.shape == (1, 3) and quat.shape == (1, 4) and pos.reshape(-1).tobytes() == a[i, :3].tobytes()
                    and quat.reshape(-1).tobytes() == a[i, [6, 3, 4, 5]].tobytes()):
                self.index[p] = i

    def current(self) -> bool:
        return self.view is not None and _sim_view() is self.sv and self.sv.is_valid

    def read(self) -> np.ndarray:
        return self.view.get_transforms().numpy().reshape(-1, 7)


class _Joint:
    def __init__(self, prim, axis_token: str, lin: bool):
        from pxr import UsdPhysics

        j = UsdPhysics.Joint(prim)
        self.path = str(prim.GetPath())
        self.name = prim.GetName()
        b0 = [str(t) for t in j.GetBody0Rel().GetTargets()]
        b1 = [str(t) for t in j.GetBody1Rel().GetTargets()]
        self.b0, self.b1 = (b0[0] if b0 else None), (b1[0] if b1 else None)
        p0, p1 = j.GetLocalPos0Attr().Get(), j.GetLocalPos1Attr().Get()
        r0, r1 = j.GetLocalRot0Attr().Get(), j.GetLocalRot1Attr().Get()
        q = lambda r: (r.GetReal(), *r.GetImaginary()) if r is not None else (1, 0, 0, 0)  # noqa: E731
        self.L0 = _T(_quat_wxyz_to_R(q(r0)), np.array(p0 if p0 is not None else (0, 0, 0), float))
        self.L1 = _T(_quat_wxyz_to_R(q(r1)), np.array(p1 if p1 is not None else (0, 0, 0), float))
        self.a = {"X": np.array([1.0, 0, 0]), "Y": np.array([0, 1.0, 0]), "Z": np.array([0, 0, 1.0])}[axis_token or "X"]
        self.lin = lin
        self.prev: float | None = None


class Harness:
    """lab-equip validation-harness API on the live server (stage frame = lab frame)."""

    def __init__(self, plugin: "MachinesPlugin", machine: "_Machine"):
        self._p, self._m = plugin, machine
        self.stage = plugin.stage
        self.root_path = machine.root
        self.id = machine.id
        self.dt = plugin.dt

    @property
    def time(self) -> float:
        return self._p.t

    @property
    def behavior(self):
        return self._m.behavior

    def joint_names(self):
        return list(self._m.joints)

    def _joint(self, name: str) -> _Joint:
        n = name.split("/")[-1]
        if n not in self._m.joints:
            raise KeyError(f"no joint {name!r}")
        return self._m.joints[n]

    def joint_pos(self, name: str) -> float:
        return self._m.q(self._joint(name), self._p)

    def body_pose(self, link: str):
        path = link if link.startswith("/") else f"{self.root_path}/{link}"
        T = self._p.body_T(path)
        q = _R_to_quat_wxyz(T[:3, :3])
        return T[:3, 3].tolist(), [*q[1:], q[0]]

    def aff_world(self, name: str):
        return self._m.aff_T(name, self._p)[:3, 3].tolist()

    def attr(self, name: str):
        a = self.stage.GetPrimAtPath(self.root_path).GetAttribute(f"exowatt:{name}")
        return a.Get() if a else None

    def set_attr(self, name: str, value) -> None:
        a = self.stage.GetPrimAtPath(self.root_path).GetAttribute(f"exowatt:{name}")
        if a:
            a.Set(value)

    def log(self, msg: str) -> None:
        log.info("[%s] %s", self.id, msg)


class _Machine:
    def __init__(self, prim, info: dict, behavior_cls):
        from pxr import Usd, UsdGeom, UsdPhysics

        self.root = str(prim.GetPath())
        self.id = info.get("id", prim.GetName())
        self.info = info
        self.joints: dict[str, _Joint] = {}
        self.affs: dict[str, dict] = {}
        for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            if p.IsA(UsdPhysics.RevoluteJoint):
                self.joints[p.GetName()] = _Joint(p, UsdPhysics.RevoluteJoint(p).GetAxisAttr().Get(), False)
            elif p.IsA(UsdPhysics.PrismaticJoint):
                self.joints[p.GetName()] = _Joint(p, UsdPhysics.PrismaticJoint(p).GetAxisAttr().Get(), True)
            elif p.GetName().startswith("aff_"):
                body = p.GetParent()
                while body and body.GetPath() != prim.GetPath() and not body.HasAPI(UsdPhysics.RigidBodyAPI):
                    body = body.GetParent()
                cache = UsdGeom.XformCache()
                Tw_aff = np.array(cache.GetLocalToWorldTransform(p)).T
                Tw_body = np.array(cache.GetLocalToWorldTransform(body)).T
                rel = str(p.GetPath())[len(self.root) + 1:]
                self.affs[rel] = {"path": str(p.GetPath()), "body": str(body.GetPath()), "T_in_body": np.linalg.inv(Tw_body) @ Tw_aff,
                                  "meta": dict(p.GetCustomData().get("affordance", {}))}
        self.behavior = None
        if behavior_cls is not None:
            try:
                self.behavior = behavior_cls(prim.GetStage(), self.root)
            except Exception:  # noqa: BLE001 - a broken behaviour must not take the robot server down
                log.exception("Behavior(%s) failed", self.id)

    def q(self, j: _Joint, plug: "MachinesPlugin") -> float:
        B0 = plug.body_T(j.b0) if j.b0 else None
        v = _joint_coord(j, B0, plug.body_T(j.b1))
        if plug._ver is not None and plug._tickT is not None:
            plug._verify_q(j, v)
        if not j.lin:
            j.prev = v
        return v

    def aff_T(self, name: str, plug: "MachinesPlugin") -> np.ndarray:
        key = next((k for k in self.affs if k == name or k.endswith("/" + name) or k.endswith("aff_" + name)), None)
        if key is None:
            raise KeyError(f"no affordance {name!r} on {self.id}")
        a = self.affs[key]
        return plug.body_T(a["body"]) @ a["T_in_body"]

    def state(self, stage) -> dict:
        prim = stage.GetPrimAtPath(self.root)
        out = {}
        for a in prim.GetAttributes():
            n = a.GetName()
            if n.startswith("exowatt:"):
                out[n[len("exowatt:"):]] = _jsonable(a.Get())
        return out


class MachinesPlugin:
    """openyam_bench server plugin (see module docstring)."""

    def __init__(self):
        self.machines: list[_Machine] = []
        self._views: dict[str, Any] = {}
        self.t = 0.0
        self.dt = 1.0 / 240.0
        self.stage = None
        self._be = None
        self._prof = None
        # per-tick pose cache: {path: T}, only while on_tick runs (no physics step inside it and no behaviour writes a
        # pose, so a body's pose cannot change during a tick); protocol ops outside it always read afresh
        self._tickT: dict[str, np.ndarray] | None = None
        self._batch: _BodyBatch | None = None
        self._batch_dirty = False            # a RigidPrim view was added since the batch was built
        self._batch_sv = None                # the simulation view the batch was (last tried to be) built on
        self._ver = {"ticks": 0, "poses": 0, "poses_memo": 0, "poses_batch": 0, "poses_bad": 0, "joints": 0, "joints_bad": 0,
                     "logged": 0} if VERIFY else None
        self._src = ""                       # where the last _tick_read came from (shadow-mode stats)

    # ---- poses
    def body_T(self, path: str) -> np.ndarray:
        """World (stage) transform of a rigid body from PhysX (static prims: from USD)."""
        v = self._views.get(path)
        if v is None:
            from pxr import UsdGeom, UsdPhysics

            prim = self.stage.GetPrimAtPath(path)
            if prim and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                from isaacsim.core.experimental.prims import RigidPrim

                v = RigidPrim(path)
                self._batch_dirty = True
                if self._tickT is not None:   # RigidPrim() flushed pending USD changes to PhysX: read afresh after it
                    self._tickT.clear()
                    if self._batch is not None:
                        self._batch.data = None
            else:
                v = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(prim)).T if prim else np.eye(4)
            self._views[path] = v
        if isinstance(v, np.ndarray):
            return v
        memo = self._tickT
        if memo is None:                     # outside on_tick: the plain per-body read
            return self._read(v)
        T = memo.get(path)
        src = "memo"
        if T is None:
            T = self._tick_read(path, v)
            memo[path] = T
            src = self._src
        if self._prof is not None:
            self._prof["calls"] += 1
        if self._ver is not None:
            self._verify_T(path, v, T, src)
        return T.copy()

    @staticmethod
    def _read(v) -> np.ndarray:
        pos, quat = (x.numpy().reshape(-1) for x in v.get_world_poses())
        return _T(_quat_wxyz_to_R(quat), pos)

    def _tick_read(self, path: str, v) -> np.ndarray:
        """first read of a body this tick: from the batch (one copy per tick for every batched body) when it holds the
        body and the body's RigidPrim would read the tensor backend now, else the per-body read"""
        b = self._batch
        if b is not None and path in b.index and v.valid and v.is_physics_tensor_entity_valid() and not _backend_set():
            if b.data is None:
                try:
                    b.data = b.read() if b.current() else False
                except Exception:  # noqa: BLE001 - per-body reads then
                    b.data = False
                if self._prof is not None and b.data is not False:
                    self._prof["reads"] += 1
            if b.data is not False:
                a, i = b.data, b.index[path]
                self._src = "batch"
                return _T(_quat_wxyz_to_R(a[i, [6, 3, 4, 5]]), a[i, :3])
        if self._prof is not None:
            self._prof["reads"] += 1
        self._src = "read"
        return self._read(v)

    def _build_batch(self, sv) -> None:
        self._batch_dirty, self._batch_sv, self._batch = False, sv, None
        try:
            b = _BodyBatch(self._views, sv)
        except Exception:  # noqa: BLE001 - no batch: per-body reads (the old path)
            log.exception("machines: batched pose view failed; per-body reads")
            return
        if b.view is not None and b.index:
            self._batch = b
        log.info("machines: batched pose view over %d of %d rigid bodies", len(b.index),
                 sum(not isinstance(v, np.ndarray) for v in self._views.values()))

    # ---- LAB_MACHINES_VERIFY (shadow mode)
    def _uncached(self, path):
        v = self._views.get(path)
        return v if isinstance(v, np.ndarray) else self._read(v)

    def _verify_T(self, path: str, v, T: np.ndarray, src: str) -> None:
        c = self._ver
        c["poses"] += 1
        if src in ("memo", "batch"):
            c["poses_" + src] += 1
        try:
            T0 = self._read(v)
            ok = T0.tobytes() == T.tobytes()
        except Exception as e:  # noqa: BLE001
            ok, T0 = False, repr(e)
        if not ok:
            c["poses_bad"] += 1
            if c["logged"] < 20:
                c["logged"] += 1
                log.warning("machines VERIFY pose mismatch t=%.4f %s: fast %s uncached %s", self.t, path, T.tolist(),
                            T0 if isinstance(T0, str) else T0.tolist())

    def _verify_q(self, j: _Joint, val: float) -> None:
        c = self._ver
        c["joints"] += 1
        try:
            v0 = _joint_coord(j, self._uncached(j.b0) if j.b0 else None, self._uncached(j.b1))
            ok = float(v0).hex() == float(val).hex()
        except Exception as e:  # noqa: BLE001
            ok, v0 = False, repr(e)
        if not ok:
            c["joints_bad"] += 1
            if c["logged"] < 20:
                c["logged"] += 1
                log.warning("machines VERIFY joint mismatch t=%.4f %s: fast %r uncached %r", self.t, j.path, val, v0)

    def _verify_log(self, what: str) -> None:
        c = dict(self._ver)
        for m in self.machines:
            for k, (n, bad) in (getattr(m.behavior, "verify_counts", None) or {}).items():
                c[f"{m.id}.{k}"], c[f"{m.id}.{k}_bad"] = n, bad
        c.pop("logged")
        log.info("machines VERIFY %s t=%.2f: %s", what, self.t, " ".join(f"{k}={v}" for k, v in c.items()))

    # ---- plugin hooks
    def start(self, server) -> None:
        from pxr import Usd

        be = server.backend
        self._be = be
        self.stage = be.stage
        self.dt = float(be.dt)
        for prim in Usd.PrimRange(self.stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
            info = prim.GetCustomData().get("exowatt") if prim.IsValid() else None
            if not isinstance(info, dict) or "state_api" not in info:
                continue
            mid = info.get("id", prim.GetName())
            beh = EQUIPMENT / mid / f"behavior_{mid}.py"
            cls = None
            if beh.exists():
                spec = importlib.util.spec_from_file_location(f"behavior_{mid}", beh)
                mod = importlib.util.module_from_spec(spec)
                try:
                    spec.loader.exec_module(mod)
                    cls = getattr(mod, "Behavior", None)
                except Exception:  # noqa: BLE001
                    log.exception("loading %s failed", beh)
            m = _Machine(prim, info, cls)
            if m.behavior is not None:
                try:
                    m.behavior.harness = Harness(self, m)
                except AttributeError:
                    pass
            self.machines.append(m)
            log.info("machine %s at %s: behaviour %s, %d joints, %d affordances", mid, m.root, "yes" if m.behavior else "no",
                     len(m.joints), len(m.affs))
        if PROFILE:
            self._prof_install(server)
        server.extra_ops["machine.list"] = self._op_list
        server.extra_ops["machine.set"] = self._op_set
        server.extra_ops["prop.set"] = self._op_prop_set

    def on_tick(self, server, state, commands) -> None:
        self.t += self.dt
        prof = self._prof
        if prof is not None:
            t_in = time.perf_counter()
        try:
            sv = _sim_view()
        except Exception:  # noqa: BLE001 - no Isaac tensor API: per-body reads
            sv = None
        if self._batch_dirty or sv is not self._batch_sv:
            self._build_batch(sv)
        if self._batch is not None:
            self._batch.data = None
        self._tickT = {}
        try:
            for m in self.machines:
                if m.behavior is not None:
                    if prof is not None:
                        t0 = time.perf_counter()
                    try:
                        m.behavior.step(self.dt)
                    except Exception:  # noqa: BLE001
                        log.exception("Behavior(%s).step failed", m.id)
                        m.behavior = None
                    if prof is not None:
                        prof["m"][m.id] = prof["m"].get(m.id, 0.0) + time.perf_counter() - t0
        finally:
            self._tickT = None
        if prof is not None:
            prof["machines"] += time.perf_counter() - t_in
        if self._ver is not None:
            self._ver["ticks"] += 1
            if self._ver["ticks"] % VERIFY_WINDOW == 0:
                self._verify_log("window")

    # ---- LAB_MACHINES_PROFILE (timing only)
    _PROF_KEYS = ("tick", "physics", "render_in", "renders_in", "render_out", "renders_out", "machines", "calls", "reads", "n")

    def _prof_new(self) -> dict:
        return {"m": {}, "wall0": time.perf_counter(), "in_tick": False, **{k: 0 for k in self._PROF_KEYS}}

    def _prof_install(self, server) -> None:
        """wrap the server's _tick and its backend's tick (physics step) and render with wall-clock timers"""
        self._prof = self._prof_new()
        self._prof_total = self._prof_new()
        be = server.backend
        phys, rend, orig_tick = be.tick, be.render, server._tick

        def tick_physics(*a, **kw):
            t0 = time.perf_counter()
            try:
                return phys(*a, **kw)
            finally:
                self._prof["physics"] += time.perf_counter() - t0

        def render(*a, **kw):
            t0 = time.perf_counter()
            try:
                return rend(*a, **kw)
            finally:
                p = self._prof
                k = "_in" if p["in_tick"] else "_out"
                p["render" + k] += time.perf_counter() - t0
                p["renders" + k] += 1

        def tick():
            p = self._prof
            t0 = time.perf_counter()
            p["in_tick"] = True
            try:
                orig_tick()
            finally:
                p["in_tick"] = False
            p["tick"] += time.perf_counter() - t0
            p["n"] += 1
            if p["n"] >= PROFILE_WINDOW:
                self._prof_flush("window")

        be.tick, be.render, server._tick = tick_physics, render, tick

    def _prof_flush(self, what: str) -> None:
        p, tot = self._prof, self._prof_total
        if what == "window":
            wall = time.perf_counter() - p["wall0"]
            for k in self._PROF_KEYS:
                tot[k] += p[k]
            for k, v in p["m"].items():
                tot["m"][k] = tot["m"].get(k, 0.0) + v
            tot["wall"] = tot.get("wall", 0.0) + wall
            src = p
        else:
            wall, src = tot.get("wall", 0.0), tot
        n = max(src["n"], 1)
        top = sorted(src["m"].items(), key=lambda kv: -kv[1])[:10]
        log.info("machines profile %s t=%.2f: %d ticks, ms/tick: loop wall %.3f, tick %.3f = physics %.3f + render %.3f (%d) + "
                 "machines %.3f + other %.3f; out-of-tick renders %.3f (%d); body_T calls/tick %.2f, GPU pose reads/tick %.2f; "
                 "machines ms/tick %s", what, self.t, src["n"], 1e3 * wall / n, 1e3 * src["tick"] / n, 1e3 * src["physics"] / n,
                 1e3 * src["render_in"] / n, src["renders_in"], 1e3 * src["machines"] / n,
                 1e3 * (src["tick"] - src["physics"] - src["render_in"] - src["machines"]) / n, 1e3 * src["render_out"] / n,
                 src["renders_out"], src["calls"] / n, src["reads"] / n, ", ".join(f"{k} {1e3 * v / n:.3f}" for k, v in top))
        if what == "window":
            self._prof = self._prof_new()

    def close(self) -> None:
        if self._ver is not None:
            self._verify_log("total")
        if self._prof is not None:
            try:
                self._prof_flush("window")
                self._prof_flush("total")
            except Exception:  # noqa: BLE001
                log.exception("machines profile")

    # ---- protocol ops (run on the network thread -> hop to the control thread)
    async def _op_list(self, net, conn, **_):
        def go():
            W = getattr(self._be, "_world_T_stage", None)  # stage (lab) -> bench world
            out = []
            for m in self.machines:
                affs = {}
                for k, a in m.affs.items():
                    T = m.aff_T(k, self)
                    if W is not None:
                        T = W @ T
                    affs[k] = {"T_world": T.round(6).tolist(), **_jsonable(a["meta"])}
                out.append({"id": m.id, "root": m.root, "state": m.state(self.stage), "affordances": affs,
                            "joints": {n: round(m.q(j, self), 6) for n, j in m.joints.items()}})
            return out

        return await net._call(go)

    async def _op_set(self, net, conn, id: str, name: str, value=None, **_):
        def go():
            m = next(x for x in self.machines if x.id == id)
            a = self.stage.GetPrimAtPath(m.root).GetAttribute(f"exowatt:{name}")
            if not a:
                raise KeyError(f"{id} has no exowatt:{name}")
            a.Set(value)
            return {"id": id, name: value}

        return await net._call(go)

    async def _op_prop_set(self, net, conn, prop: str, name: str, value=None, **_):
        """Scenario setup only (like a person handing over a sample): write a float ``exowatt:<name>`` attribute on a
        free prop under /World/Props (created if missing), e.g. a hot densetone's ``temperature_c`` / ``temperature_t0``
        hand-off state that a probe behaviour reads. Returns the behaviours' clock ``t`` (the time base of such
        attributes)."""
        def go():
            from pxr import Sdf

            path = prop if prop.startswith("/World/Props/") else f"/World/Props/{prop}"
            p = self.stage.GetPrimAtPath(path)
            if not p or not p.IsValid():
                raise KeyError(f"no prop {path}")
            a = p.GetAttribute(f"exowatt:{name}") or p.CreateAttribute(f"exowatt:{name}", Sdf.ValueTypeNames.Double)
            a.Set(float(value))
            return {"prop": path, name: float(value), "t": self.t}

        return await net._call(go)
