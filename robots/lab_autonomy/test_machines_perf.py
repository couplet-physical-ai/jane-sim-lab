"""Offline checks of the MachinesPlugin speed-ups (robots/lab_autonomy/machines.py) and the thermal analyzer's densetone
cache: every value served from a cache equals, bitwise, the value the uncached code computes.

    PYTHONPATH=.:robots python -m pytest robots/lab_autonomy/test_machines_perf.py    (or run this file directly)

No Isaac: the RigidPrim views and the PhysX tensor view are small fakes over one "GPU" pose table. The densetone tests
need pxr (usd-core) and are skipped without it.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from lab_autonomy import machines as M

REPO = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------------------------------- fakes (Isaac stand-ins)
class _Arr:
    def __init__(self, a):
        self.a = np.asarray(a, np.float32)

    def numpy(self):
        return self.a.copy()


class _Gpu:
    """the PhysX pose table: path -> (x, y, z, qx, qy, qz, qw) float32; counts the reads"""

    def __init__(self, paths, seed=0):
        rng = np.random.default_rng(seed)
        self.T = {}
        for p in paths:
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            self.T[p] = np.array([*rng.normal(size=3), *q], np.float32)
        self.body_reads = 0
        self.batch_reads = 0
        self.sv = SimpleNamespace(is_valid=True, create_rigid_body_view=lambda paths: _BatchView(self, paths))


class _RigidPrim:
    """isaacsim.core.experimental.prims.RigidPrim(path).get_world_poses() on the tensor backend"""

    def __init__(self, gpu, paths):
        self.gpu, self.paths, self.valid, self.tensor_ok = gpu, list(paths), True, True

    def is_physics_tensor_entity_valid(self):
        return self.tensor_ok and self.gpu.sv.is_valid

    def get_world_poses(self):
        self.gpu.body_reads += 1
        d = np.stack([self.gpu.T[p] for p in self.paths])
        return _Arr(d[:, :3]), _Arr(d[:, [6, 3, 4, 5]])


class _BatchView:
    def __init__(self, gpu, paths):
        self.gpu, self.prim_paths = gpu, list(reversed(paths))       # any order: the batch maps by prim path

    def check(self):
        return True

    def get_transforms(self):
        self.gpu.batch_reads += 1
        return _Arr(np.stack([self.gpu.T[p] for p in self.prim_paths]))


def _orig_body_T(gpu, path):
    """machines.MachinesPlugin.body_T before the speed-up (one RigidPrim read per call)"""
    pos, quat = (x.numpy().reshape(-1) for x in _RigidPrim(gpu, [path]).get_world_poses())
    return M._T(M._quat_wxyz_to_R(quat), pos)


def _orig_q(j, B0, B1):
    """machines._Machine.q before the speed-up, with the poses passed in (it set j.prev)"""
    T0 = B0 @ j.L0 if B0 is not None else j.L0
    T1 = B1 @ j.L1
    rel = np.linalg.inv(T0) @ T1
    if j.lin:
        return float(rel[:3, 3] @ j.a)
    w, x, y, z = M._R_to_quat_wxyz(rel[:3, :3])
    ang = 2.0 * math.atan2(float(np.array([x, y, z]) @ j.a), float(w))
    if j.prev is not None:
        ang = j.prev + (ang - j.prev + math.pi) % (2 * math.pi) - math.pi
    j.prev = ang
    return ang


def _joint(b0, b1, lin, seed):
    rng = np.random.default_rng(seed)

    def frame():
        q = rng.normal(size=4)
        return M._T(M._quat_wxyz_to_R(q / np.linalg.norm(q)), rng.normal(size=3) * 0.1)

    return SimpleNamespace(path=f"/j{seed}", name=f"j{seed}", b0=b0, b1=b1, L0=frame(), L1=frame(),
                           a=np.array([0.0, 0.0, 1.0]) if seed % 2 else np.array([1.0, 0.0, 0.0]), lin=lin, prev=None)


class _Beh:
    """a behaviour: reads its joints and bodies (several times, like the thermal analyzer) and records what it saw"""

    def __init__(self, plug, machine, bodies, reps=3, hook=None):
        self.plug, self.m, self.bodies, self.reps, self.hook, self.seen = plug, machine, bodies, reps, hook, []

    def step(self, dt):
        for _ in range(self.reps):
            for j in self.m.joints.values():
                self.seen.append(("q", j.path, self.m.q(j, self.plug)))
            for b in self.bodies:
                T = self.plug.body_T(b)
                self.seen.append(("T", b, T.tobytes()))
                if b != "/World/static":        # (static prims: the shared USD matrix, as before)
                    T[:] = 0.0                  # a caller scribbling on its copy must not reach the cache
            if self.hook:
                self.hook()


def _setup(n_bodies=6, reps=3, hook=None, verify=False, seed=0):
    paths = [f"/World/m/b{i}" for i in range(n_bodies)]
    gpu = _Gpu(paths, seed)
    M._isaac.clear()
    M._isaac["sm"] = SimpleNamespace(_physics_sim_view__warp=gpu.sv)
    M._isaac["bu"] = SimpleNamespace(is_backend_set=lambda: False)
    plug = M.MachinesPlugin()
    plug._views = {p: _RigidPrim(gpu, [p]) for p in paths}
    plug._batch_dirty = True                     # as after the first tick created the views
    plug._views["/World/static"] = np.eye(4)
    if verify:
        plug._ver = {"ticks": 0, "poses": 0, "poses_memo": 0, "poses_batch": 0, "poses_bad": 0, "joints": 0, "joints_bad": 0,
                     "logged": 0}
    m = SimpleNamespace(id="m", joints={}, behavior=None)
    m.q = lambda j, plug_: M._Machine.q(m, j, plug_)
    for k in range(4):
        j = _joint(paths[k] if k != 2 else None, paths[k + 1], lin=(k == 3), seed=k + 1)
        m.joints[j.name] = j
    m.behavior = _Beh(plug, m, paths + ["/World/static"], reps, hook)
    plug.machines = [m]
    return gpu, plug, m


# ------------------------------------------------------------------------------------------- machines.py
def test_joint_coord_matches_original_q():
    rng = np.random.default_rng(3)
    for seed in range(40):
        j, j_ref = _joint("/a", "/b", lin=(seed % 3 == 0), seed=seed), None
        j_ref = SimpleNamespace(**vars(j))
        for _ in range(30):                      # a sequence: exercises the angle unwrapping against prev
            q0, q1 = rng.normal(size=4), rng.normal(size=4)
            B0 = M._T(M._quat_wxyz_to_R(q0 / np.linalg.norm(q0)), rng.normal(size=3))
            B1 = M._T(M._quat_wxyz_to_R(q1 / np.linalg.norm(q1)), rng.normal(size=3))
            ref = _orig_q(j_ref, B0, B1)
            v = M._joint_coord(j, B0, B1)
            if not j.lin:
                j.prev = v
            assert float(v).hex() == float(ref).hex()
            assert j.prev == j_ref.prev or (j.lin and j.prev is None)


def test_tick_values_bitwise_equal_to_uncached_and_one_read_per_tick():
    gpu, plug, m = _setup()
    # reference: the same behaviour on the original (uncached) code path
    ref_joints = {n: SimpleNamespace(**vars(j)) for n, j in m.joints.items()}
    for tick in range(5):
        gpu.T = {p: (v + np.float32(0.001 * (tick + 1))).astype(np.float32) for p, v in gpu.T.items()}   # physics step
        expect = []
        for _ in range(m.behavior.reps):
            for n, j in ref_joints.items():
                B0 = _orig_body_T(gpu, j.b0) if j.b0 else None
                expect.append(("q", j.path, _orig_q(j, B0, _orig_body_T(gpu, j.b1))))
            for b in m.behavior.bodies:
                T = np.eye(4) if b == "/World/static" else _orig_body_T(gpu, b)
                expect.append(("T", b, T.tobytes()))
        m.behavior.seen.clear()
        gpu.body_reads = gpu.batch_reads = 0
        plug.on_tick(None, None, None)
        assert [(k, p, float(v).hex() if k == "q" else v) for k, p, v in m.behavior.seen] == \
               [(k, p, float(v).hex() if k == "q" else v) for k, p, v in expect]
        assert plug._batch is not None and len(plug._batch.index) == 6
        if tick:                                                         # (tick 0 also builds and checks the batch)
            assert gpu.batch_reads == 1 and gpu.body_reads == 0      # one GPU read per tick, none per body
    assert plug._tickT is None                                           # cache only lives inside on_tick


def test_outside_on_tick_reads_afresh():
    gpu, plug, m = _setup()
    plug.on_tick(None, None, None)
    gpu.body_reads = 0
    T1 = plug.body_T("/World/m/b1")
    gpu.T["/World/m/b1"][0] += np.float32(1.0)                           # e.g. a protocol op after a step
    T2 = plug.body_T("/World/m/b1")
    assert gpu.body_reads == 2 and T2[0, 3] != T1[0, 3]
    assert T2.tobytes() == _orig_body_T(gpu, "/World/m/b1").tobytes()


def test_shadow_mode_counts_and_catches_a_pose_write_inside_a_tick():
    gpu, plug, m = _setup(verify=True)
    for _ in range(3):
        plug.on_tick(None, None, None)
    c = plug._ver
    assert c["ticks"] == 3 and c["poses"] > 0 and c["poses_batch"] > 0 and c["poses_memo"] > 0
    assert c["poses_bad"] == 0 and c["joints"] > 0 and c["joints_bad"] == 0

    def teleport():                                                      # what no behaviour may do inside step()
        gpu.T["/World/m/b4"][2] += np.float32(0.5)

    gpu, plug, m = _setup(verify=True, hook=teleport)
    plug.on_tick(None, None, None)
    assert plug._ver["poses_bad"] > 0                                    # the shadow mode sees it


def test_new_view_mid_tick_drops_the_cache():
    """RigidPrim() for a body seen for the first time flushes pending USD changes to PhysX: reads after it are fresh,
    as they were without the cache"""
    try:
        from pxr import Usd, UsdPhysics
    except ImportError:
        print("skip: no pxr")
        return
    gpu, plug, m = _setup()
    st = Usd.Stage.CreateInMemory()
    UsdPhysics.RigidBodyAPI.Apply(st.DefinePrim("/World/m/new", "Xform"))
    plug.stage = st
    gpu.T["/World/m/new"] = gpu.T["/World/m/b0"].copy()

    def rigid_prim(path):                     # its flush applies a pending pose change of b1 (the worst case)
        gpu.T["/World/m/b1"] = gpu.T["/World/m/b1"] + np.float32(0.25)
        return _RigidPrim(gpu, [path])

    mod = type(sys)("isaacsim.core.experimental.prims")
    mod.RigidPrim = rigid_prim
    saved = {k: sys.modules.get(k) for k in ("isaacsim", "isaacsim.core", "isaacsim.core.experimental",
                                             "isaacsim.core.experimental.prims")}
    for k in list(saved)[:-1]:
        sys.modules.setdefault(k, type(sys)(k))
    sys.modules["isaacsim.core.experimental.prims"] = mod
    try:
        plug.on_tick(None, None, None)                                   # builds the batch
        seen = []

        class Beh:
            def step(self, dt):
                seen.append(plug.body_T("/World/m/b1").tobytes())
                plug.body_T("/World/m/new")
                seen.append(plug.body_T("/World/m/b1").tobytes())
        m.behavior = Beh()
        plug.on_tick(None, None, None)
        assert seen[0] != seen[1] and seen[1] == _orig_body_T(gpu, "/World/m/b1").tobytes()
        assert plug._batch_dirty
        plug.on_tick(None, None, None)
        assert "/World/m/new" in plug._batch.index
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_batch_excludes_bodies_whose_view_is_not_one_tensor_pose():
    gpu, plug, m = _setup()
    plug._views["/World/m/b0"] = _RigidPrim(gpu, ["/World/m/b0", "/World/m/b1"])   # 2 bodies matched: reads raise
    plug._views["/World/m/b2"].tensor_ok = False                                     # USD-backend view
    plug._build_batch(gpu.sv)
    assert "/World/m/b0" not in plug._batch.index and "/World/m/b2" not in plug._batch.index
    assert set(plug._batch.index) == {f"/World/m/b{i}" for i in (1, 3, 4, 5)}
    plug._tickT = {}
    try:
        try:
            plug.body_T("/World/m/b0")
            raise AssertionError("expected the old ValueError")
        except ValueError:
            pass
    finally:
        plug._tickT = None


def test_batch_rebuilt_on_new_view_and_new_sim_view_and_unused_when_invalid():
    gpu, plug, m = _setup()
    plug.on_tick(None, None, None)
    b1 = plug._batch
    plug.on_tick(None, None, None)
    assert plug._batch is b1                                             # stable set: no rebuild
    plug._batch_dirty = True
    plug.on_tick(None, None, None)
    assert plug._batch is not b1
    sv2 = SimpleNamespace(is_valid=True, create_rigid_body_view=gpu.sv.create_rigid_body_view)
    M._isaac["sm"] = SimpleNamespace(_physics_sim_view__warp=sv2)
    plug.on_tick(None, None, None)
    assert plug._batch.sv is sv2
    sv2.is_valid = False                                                 # invalidated: per-body reads (old path)
    gpu.body_reads = gpu.batch_reads = 0
    plug.on_tick(None, None, None)
    assert gpu.batch_reads == 0 and gpu.body_reads > 0


def test_harness_body_pose_unchanged():
    gpu, plug, m = _setup()
    h = SimpleNamespace(_p=plug, root_path="/World/m")
    for b in ("b0", "b3", "/World/m/b5"):
        pos, q = M.Harness.body_pose(h, b)
        T = _orig_body_T(gpu, b if b.startswith("/") else f"/World/m/{b}")
        assert pos == T[:3, 3].tolist()
        assert q == [*M._R_to_quat_wxyz(T[:3, :3])[1:], M._R_to_quat_wxyz(T[:3, :3])[0]]


# ------------------------------------------------------------------------------------------- thermal analyzer cache
def _thermal():
    try:
        from pxr import Usd  # noqa: F401
    except ImportError:
        return None
    path = REPO / "assets/equipment/thermal_analyzer_gray/behavior_thermal_analyzer_gray.py"
    spec = importlib.util.spec_from_file_location("behavior_thermal_analyzer_gray_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_densetone_cache_tracks_every_stage_change():
    B = _thermal()
    if B is None:
        print("skip: no pxr")
        return
    from pxr import Sdf, Usd, UsdPhysics

    st = Usd.Stage.CreateInMemory()
    st.DefinePrim("/World/Lab/thermal", "Xform")
    beh = B.Behavior.__new__(B.Behavior)
    beh.stage, beh._dt_list, beh._dt_gen, beh._dt_listener, beh.verify_counts = st, None, 0, None, {"densetones": [0, 0]}
    scans = [0]
    scan = beh._densetones_scan

    def counted():
        scans[0] += 1
        return scan()
    beh._densetones_scan = counted

    def mk(path, shape=None, rigid=True, diam=True):
        p = st.DefinePrim(path, "Xform")
        if rigid:
            UsdPhysics.RigidBodyAPI.Apply(p)
        if diam:
            p.CreateAttribute("exowatt:diameter_m", Sdf.ValueTypeNames.Double).Set(0.025)
        if shape:
            vs = p.GetVariantSets().AddVariantSet("shape")
            vs.AddVariant("sphere")
            vs.AddVariant("hemisphere")
            vs.SetVariantSelection(shape)
        return p

    def check(rescan):
        n = scans[0]
        got = [(str(p.GetPath()), s) for p, s in beh._densetones()]
        want = [(str(p.GetPath()), s) for p, s in scan()]
        assert got == want, (got, want)
        assert (scans[0] - n) == (1 if rescan else 0) + 1, (scans[0] - n, rescan)   # + the shadow-mode scan
        return got

    assert check(True) == []
    check(False)
    a = mk("/World/Props/ball_a")
    assert check(True) == [("/World/Props/ball_a", "sphere")]           # spawned: seen on the very next call
    a.GetAttribute("exowatt:diameter_m").Set(0.03)                       # value edits keep the cache
    check(False)
    a.CreateAttribute("exowatt:temp_c", Sdf.ValueTypeNames.Double).Set(25.0)   # new property: rescan (conservative)
    check(True)
    a.GetAttribute("exowatt:temp_c").Set(26.0)
    check(False)
    h = mk("/World/Props/half_1", shape="hemisphere")
    assert check(True)[-1] == ("/World/Props/half_1", "hemisphere")
    h.GetVariantSets().GetVariantSet("shape").SetVariantSelection("sphere")
    assert check(True)[-1] == ("/World/Props/half_1", "sphere")
    mk("/World/Props/no_rb", rigid=False)
    check(True)
    UsdPhysics.RigidBodyAPI.Apply(st.GetPrimAtPath("/World/Props/no_rb"))  # an applied API schema
    assert ("/World/Props/no_rb", "sphere") in check(True)
    st.GetPrimAtPath("/World/Props/no_rb").RemoveAPI(UsdPhysics.RigidBodyAPI)
    assert ("/World/Props/no_rb", "sphere") not in check(True)
    a.SetActive(False)
    assert ("/World/Props/ball_a", "sphere") not in check(True)
    a.SetActive(True)
    check(True)
    with Sdf.ChangeBlock():
        for k in range(3):
            pp = Sdf.CreatePrimInLayer(st.GetRootLayer(), f"/World/Props/blk_{k}")
            pp.specifier = Sdf.SpecifierDef
            pp.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhysicsRigidBodyAPI"]))
            Sdf.AttributeSpec(pp, "exowatt:diameter_m", Sdf.ValueTypeNames.Double)
    assert sum(p.startswith("/World/Props/blk_") for p, _ in check(True)) == 3
    sub = Sdf.Layer.CreateAnonymous()
    sp = Sdf.CreatePrimInLayer(sub, "/World/Props/from_sublayer")
    sp.specifier = Sdf.SpecifierDef
    sp.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhysicsRigidBodyAPI"]))
    Sdf.AttributeSpec(sp, "exowatt:diameter_m", Sdf.ValueTypeNames.Double)
    st.GetRootLayer().subLayerPaths.append(sub.identifier)                # a whole layer of props
    assert ("/World/Props/from_sublayer", "sphere") in check(True)
    st.RemovePrim("/World/Props/half_1")
    assert all(p != "/World/Props/half_1" for p, _ in check(True))
    st.GetPrimAtPath("/World/Lab/thermal").SetCustomDataByKey("x", 1)    # prim metadata: rescan (conservative)
    check(True)
    for _ in range(5):
        check(False)
    assert beh.verify_counts["densetones"][1] == 0 and beh.verify_counts["densetones"][0] > 20


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
