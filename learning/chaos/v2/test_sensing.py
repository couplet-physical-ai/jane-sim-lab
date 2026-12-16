"""Offline tests of the chaos v2 sensing family (no Isaac): registry, deterministic draws, image effects, geometry, the
server plugin's read_camera wrapper on a fake backend (windows, frozen frames, pose fix, light schedule).

    PYTHONPATH=.:robots:<openyam-bench> python -m learning.chaos.v2.test_sensing      (or pytest)
"""
from __future__ import annotations

import asyncio
import dataclasses
import math

import numpy as np

from learning.chaos import v2
from learning.chaos.v2 import ops_sensing as O
from learning.chaos.v2 import sensing as S

NAMES = ("light_dim_steps", "light_flicker", "glare_lamp", "side_light", "occlusion_top", "lens_smudge", "camera_dropouts",
         "frozen_frames", "heavy_noise", "extrinsic_bump", "exposure_wb")


def test_registry():
    fam = [s for s in v2.SCENARIOS.values() if s.family == "sensing"]
    assert sorted(s.name for s in fam) == sorted(NAMES)
    for s in fam:
        assert set(s.tasks) == set(v2.TAUGHT_TASKS), s.name
        assert s.description and s.params and s.severity in (1, 2, 3)
        assert not s.moved_stations
    ok = sum(s.train_ok for s in fam)
    assert 0.55 <= ok / len(fam) <= 0.75, ok


def _cfg(name, seed, task="P4a"):
    sc = v2.instantiate(v2.SCENARIOS[name], task=task)
    sc.server_overrides({"seed": seed})
    return S._py(sc.build(v2.scenario_rng(f"v2:{name}:run", seed), {"seed": seed}))


def test_deterministic_draws():
    for n in NAMES:
        a, b, c = _cfg(n, 900020), _cfg(n, 900020), _cfg(n, 900021)
        assert a == b, n
        if n not in ("side_light",):  # every scenario draws something per seed
            assert a != c, n


def test_windows_and_schedules():
    for seed in range(900020, 900050):
        w = _cfg("camera_dropouts", seed)["windows"]
        assert 1.0 <= w[0]["t0"] <= 4.0 and len(w) > 20
        for a, b in zip(w, w[1:]):
            assert 0.5 - 1e-6 <= a["t1"] - a["t0"] <= 2.0 + 1e-6
            assert 3.0 - 1e-6 <= b["t0"] - a["t1"] <= 8.0 + 1e-6
            assert set(a["cams"]) == set(S.GROUPS[a["group"]])
        f = _cfg("frozen_frames", seed)["windows"]
        assert all(1.0 - 1e-6 <= x["t1"] - x["t0"] <= 2.0 + 1e-6 and x["kind"] == "freeze" for x in f)
        ev = _cfg("light_dim_steps", seed)["light_events"]
        cct = [e for e in ev if e["attr"] == "inputs:colorTemperature"]
        assert 2.0 <= ev[0]["t"] <= 5.0 and 0.10 <= ev[0]["scale"] <= 0.15 and 2700 <= cct[0]["value"] <= 3000
        assert {e["path"] for e in ev} == set(S.LAB_LIGHTS) and len(cct) == 3
        assert all(x["t"] <= y["t"] for x, y in zip(ev, ev[1:]))
        fl = _cfg("light_flicker", seed)
        ts = [e["t"] for e in fl["light_events"]]
        assert ts == sorted(ts) and fl["light_events"][-1]["scale"] == 1.0
        for b0, b1, hz, low in fl["bursts"]:
            assert 4.0 <= hz <= 10.0 and 0.05 <= low <= 0.25 and 1.9 <= b1 - b0 <= 4.4
    bump = _cfg("extrinsic_bump", 900020)
    assert 0.01 <= bump["top_moved_m"] <= 0.03 and 2.0 <= bump["top_rot_deg"] <= 5.0 and 3.0 <= bump["wrist_rot_deg"] <= 8.0
    assert bump["bump"]["top"] == bump["bump"]["praxis_top"]
    ex = _cfg("exposure_wb", 900020)
    assert ex["fx"]["gain"] in (0.4, 1.8)


def test_image_effects():
    img = np.full((120, 160, 3), 128, np.uint8)
    n = O.process(img, {"noise_std": 30.0}, "top", 5, 1)
    assert 27 < float(np.std(n.astype(float) - 128)) < 33
    assert np.array_equal(n, O.process(img, {"noise_std": 30.0}, "top", 5, 1))  # same instant -> same noise
    assert not np.array_equal(n, O.process(img, {"noise_std": 30.0}, "top", 6, 1))
    assert not np.array_equal(n, O.process(img, {"noise_std": 30.0}, "wrist_l", 5, 1))
    j = O.process(n, {"jpeg_q": 10}, "top", 5, 1)
    assert j.shape == n.shape and not np.array_equal(j, n)
    hi = O.apply_gain_wb(img, 1.8)
    lo = O.apply_gain_wb(img, 0.4)
    assert hi.mean() > 150 and lo.mean() < 100
    w = O.apply_gain_wb(img, 1.0, (1.0, 0.86, 0.62))
    assert w[..., 0].mean() > w[..., 1].mean() > w[..., 2].mean()
    m = O.smudge_mask(120, 160, [[0.5, 0.5, 0.2, 0.1, 30, 1.0]])
    assert m.max() <= 1.0 and m[60, 80] > 0.9 and m[0, 0] < 0.05
    ramp = np.tile(np.linspace(0, 255, 160, dtype=np.uint8)[None, :, None], (120, 1, 3))
    s = O.apply_smudge(ramp, m)
    assert np.array_equal(s[0, :20], ramp[0, :20]) or np.abs(s[0, :20].astype(int) - ramp[0, :20]).max() <= 2
    assert np.abs(s[60, 70:90].astype(int) - ramp[60, 70:90]).mean() > 10
    b = O.box_blur(np.arange(25, dtype=np.float32).reshape(5, 5), 1)
    assert abs(float(b[2, 2]) - 12.0) < 1e-4


def test_geometry():
    K = np.array([[400.0, 0, 320], [0, 400.0, 240], [0, 0, 1]])
    for side in ("left", "right"):
        for cover in (0.2, 0.3, 0.4):
            T = O.occluder_box(K, 640, 480, side, cover, 0.1, thickness=0.0005)
            c = O.box_coverage(T, K, 640, 480)
            assert abs(c - cover) < 0.02, (side, cover, c)
            T2 = O.occluder_box(K, 640, 480, side, cover, 0.1, tilt_deg=15)
            assert abs(O.box_coverage(T2, K, 640, 480) - cover) < 0.08
    tgt, cam = np.array([1.0, 0.0, 0.9]), np.array([0.3, 0.1, 1.6])
    p = O.lamp_position(tgt, cam, "toward_cam", 0.0, 60.0, 1.0)
    assert abs(np.linalg.norm(p - tgt) - 1.0) < 1e-9 and abs(math.degrees(math.asin((p - tgt)[2])) - 60) < 1e-6
    assert np.dot((p - tgt)[:2], (cam - tgt)[:2]) > 0
    q = O.lamp_position(tgt, cam, "side", 90.0, 20.0, 1.2)
    assert abs(np.dot((q - tgt)[:2], (cam - tgt)[:2])) < 1e-6
    A = O.aim_matrix(p, tgt)
    assert np.allclose(-A[:3, 2], (tgt - p) / np.linalg.norm(tgt - p)) and np.allclose(A[:3, :3].T @ A[:3, :3], np.eye(3))
    c = list(O.lamp_candidates({"az_deg": 90.0, "el_deg": 20.0, "dist_m": 1.0, "mode": "side", "az_step_deg": 15.0, "az_steps": 2}))
    assert c[0] == (90.0, 20.0, 1.0) and c[1] == (90.0, 20.0, 0.8) and c[4] == (90.0, 35.0, 1.0) and c[12] == (105.0, 20.0, 1.0)
    assert (-90.0, 20.0, 1.0) in c and len(c) == 10 * 12
    D = O.delta_T([0.01, 0.02, 0.0], [0, 0, 3.0])
    assert np.allclose(D[:3, 3], [0.01, 0.02, 0]) and abs(math.degrees(math.acos((np.trace(D[:3, :3]) - 1) / 2)) - 3.0) < 1e-6


# ---------------------------------------------------------------------------------------------- fake server
@dataclasses.dataclass
class Frame:
    name: str
    t: float
    rgb: np.ndarray
    depth: np.ndarray | None
    K: np.ndarray
    pose: object


class Attr:
    def __init__(self, v):
        self.v = v

    def __bool__(self):
        return True

    def Get(self):
        return self.v

    def Set(self, v):
        self.v = v


class Prim:
    def __init__(self, attrs):
        self.attrs = {k: Attr(v) for k, v in attrs.items()}

    def IsValid(self):
        return True

    def GetAttribute(self, a):
        return self.attrs.get(a)


class Stage:
    def __init__(self):
        self.prims = {S.HIGHBAY: Prim({"inputs:intensity": 1000.0, "inputs:colorTemperature": 5000.0})}

    def GetPrimAtPath(self, p):
        return self.prims[p]


class Backend:
    dt = 1.0 / 240.0

    def __init__(self):
        self._t = 0.0
        self.stage = Stage()
        self._cams = {}
        self.renders = 0

    def now(self):
        return self._t

    def render(self):
        self.renders += 1

    def read_camera(self, name, depth=False):
        from openyam_bench.geometry import Pose

        v = int(self._t * 240) % 200 + 20  # the image changes every tick
        return Frame(name, self._t, np.full((48, 64, 3), v, np.uint8), np.full((48, 64), 1.0, np.float32) if depth else None,
                     np.eye(3), Pose.from_matrix(np.eye(4)))


class Server:
    def __init__(self):
        self.backend = Backend()
        self.extra_ops = {}


class Net:
    async def _call(self, fn):
        return fn()


def _op(srv, name, **kw):
    return asyncio.run(srv.extra_ops[name](Net(), None, **kw))


def test_plugin_windows_and_lights():
    srv = Server()
    pl = O.SensingFx()
    pl.start(srv)
    be = srv.backend
    be._cams = {"top": type("C", (), {"sensor": object(), "path": "/x"})()}
    cfg = {"cams": list(v2.POLICY_CAMS), "seed": 3, "fx": {"noise_std": 0.0},
           "windows": [{"kind": "black", "group": "wrist_l", "cams": ["wrist_l", "praxis_wrist_l"], "t0": 1.0, "t1": 2.0},
                       {"kind": "freeze", "group": "top", "cams": ["top", "praxis_top"], "t0": 3.0, "t1": 4.5}],
           "light_events": [{"t": 0.5, "path": S.HIGHBAY, "attr": "inputs:intensity", "scale": 0.1, "log": True},
                            {"t": 0.5, "path": S.HIGHBAY, "attr": "inputs:colorTemperature", "value": 2800.0}]}
    out = _op(srv, "chaos.sensing_set", **cfg)
    assert out["n_windows"] == 2
    # before arming: nothing windowed, lights untouched
    be._t = 1.5
    assert be.read_camera("wrist_l").rgb.max() > 0
    _op(srv, "chaos.sensing_arm", t0=0.0)
    pl.on_tick(srv, None, None)
    assert srv.backend.stage.prims[S.HIGHBAY].attrs["inputs:intensity"].v == 100.0
    assert srv.backend.stage.prims[S.HIGHBAY].attrs["inputs:colorTemperature"].v == 2800.0
    fr = be.read_camera("wrist_l", depth=True)
    assert fr.rgb.max() == 0 and fr.depth.max() == 0
    assert be.read_camera("hero").rgb.max() > 0  # never a referee camera
    assert be.read_camera("wrist_r").rgb.max() > 0
    be._t = 3.0
    pl.on_tick(srv, None, None)  # window opens: the rendering top camera is captured now
    first = be.read_camera("top").rgb.copy()
    be._t = 3.9
    assert np.array_equal(be.read_camera("top").rgb, first)
    assert not np.array_equal(be.read_camera("praxis_top").rgb, first)  # captured on its first read (not rendering at 3.0)
    p0 = be.read_camera("praxis_top").rgb.copy()
    be._t = 4.2
    assert np.array_equal(be.read_camera("praxis_top").rgb, p0)
    be._t = 4.6
    assert not np.array_equal(be.read_camera("top").rgb, first)
    st = _op(srv, "chaos.sensing_status")
    assert st["stats"]["black"] == 1 and st["stats"]["frozen"] >= 3
    assert [e["event"] for e in st["log"]][:2] == ["set", "arm"]


def test_plugin_pose_fix():
    srv = Server()
    pl = O.SensingFx()
    pl.start(srv)
    D = O.delta_T([0.01, -0.02, 0.005], [1.0, 2.0, -3.0])
    pl.cfg = {"cams": ["top"], "seed": 0}
    pl._pose_fix["top"] = np.linalg.inv(D)
    from openyam_bench.geometry import Pose

    W = O.delta_T([0.3, 0.1, 1.2], [10, 50, 5])
    srv.backend.read_camera = lambda name, depth=False, _f=srv.backend.read_camera: dataclasses.replace(_f(name, depth), pose=Pose.from_matrix(W @ D))
    pl._orig = srv.backend.read_camera

    def rc(name, depth=False):
        return pl._apply(name, pl._orig(name, depth))

    assert np.allclose(rc("top").pose.matrix, W, atol=1e-6)


class FakeBench:
    def __init__(self):
        self.calls = []


def test_scenario_setup_tick(monkeypatch=None):
    calls = []

    def fake_req(bench, op, **args):
        calls.append((op, args))
        return {"ok": True, "t0": args.get("t0"), "log": [], "stats": {}, "t_rel": 0, "light_events_applied": 0, "frozen_captures": 0}

    orig = S.req
    S.req = fake_req
    try:
        for n in NAMES:
            calls.clear()
            sc = v2.instantiate(v2.SCENARIOS[n], task="P2")
            sc.server_overrides({"seed": 900021})
            info = sc.setup(FakeBench(), None, v2.scenario_rng(f"v2:{n}:run", 900021), {"seed": 900021})
            assert info["scenario"] == f"v2:{n}" and calls[0][0] == "chaos.sensing_set"
            assert set(calls[0][1]["cams"]) == set(v2.POLICY_CAMS)
            assert sc.tick(None, 12.0)["sensing_armed"]["t0"] == 12.0 and sc.tick(None, 12.1) is None
            sc.before_score(type("T", (), {"bench": FakeBench(), "score": lambda self: {}})())
            assert calls[-1][0] == "chaos.sensing_status"
            import json

            json.dumps(info)
            json.dumps(sc.plan)
    finally:
        S.req = orig


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            print("ok", k)
