"""Offline tests of the chaos hand (no simulator): stage layer, trajectory maths, planners and every registered
(scenario, task) cell on the nominal world of dev seed 900020 (body poses from the episode stages).

    PYTHONPATH=.:robots:<openyam-bench> python -m pytest -q learning/chaos/v2/test_hand.py   (if pytest is installed)
    PYTHONPATH=... python learning/chaos/v2/test_hand.py          # the same tests, plus a per-cell plan summary
"""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np

from learning.chaos import v2 as V
from learning.chaos.v2 import hand as HS
from learning.chaos.v2 import ops_hand as H
from learning.chaos.v2.stage import header_entries, write_layer


def _q_yaw(deg: float) -> list:
    a = math.radians(deg) / 2
    return [0.0, 0.0, math.sin(a), math.cos(a)]


# nominal world of dev seed 900020 (episode stages, lab frame): body origin + yaw; bench frame from the bracket
WORLD = {
    "P4a": {"bracket": ([-2.0148, 0.229, 0.842], 179.77), "bodies": {
        "densetone": ([-2.44, 0.13, 0.8815], 0), "sample_dish": ([-2.4502, 0.1344, 0.865], -6.66),
        HS.BOAT: ([-2.2302, 0.3693, 0.865], -2.35)}},
    "P1": {"bracket": ([0.416, 2.2983, 0.842], 166.31), "bodies": {
        HS.CARTON: ([-0.1148, 2.3016, 0.345], -1.55), "sample_dish": ([0.4881, 1.6346, 0.777], -21.6)}},
    "P2": {"bracket": ([1.63, 3.4157, 0.842], 90.31), "bodies": {
        "densetone": ([1.96, 3.665, 0.8665], 0), "sample_dish": ([1.965, 3.6701, 0.85], 125.2),
        HS.BALANCE: ([1.73, 3.9, 0.85], 180), HS.BAL_DOOR: ([1.8615, 3.794, 0.935], 180), HS.BAL_PAN: ([1.7582, 3.9, 0.941], 180)}},
    "P4b": {"bracket": ([-1.8642, 1.0466, 0.842], 180.74), "bodies": {
        "densetone": ([-2.2254, 0.3462, 0.885], 0), HS.BOAT: ([-2.2431, 0.3678, 0.865], -1.31),
        HS.FURNACE_DOOR: ([-2.1195, 1.055, 1.225], 0)}},
    "P4c": {"bracket": ([-1.78, 1.0, 0.842], 180.0), "bodies": {
        "densetone": ([-2.1418, 1.0213, 1.245], 0), HS.BOAT: ([-2.1615, 1.0028, 1.225], 0), HS.FURNACE_DOOR: ([-2.1195, 1.055, 1.5037], 0)}},
    "P5": {"bracket": ([-1.78, 1.0, 0.842], 180.0), "bodies": {
        "densetone": ([-2.2522, 0.9912, 1.245], 0), HS.BOAT: ([-2.2399, 0.9913, 1.225], 1.23), HS.FURNACE_DOOR: ([-2.1195, 1.055, 1.225], 0)}},
    "P6": {"bracket": ([0.348, 3.46, 0.842], 90.0), "bodies": {
        "densetone": ([0.1681, 3.9401, 1.1245], 0), "sample_dish": ([0.17, 3.95, 1.108], 0),
        HS.ANALYZER: ([0.268, 3.975, 0.858], -90), HS.PROBE: ([0.24, 3.7265, 1.018], -90)}},
}
WORLD["P7"] = WORLD["P2"]


class FakeBench:
    """Answers chaos.hand_poll from a world dict; records chaos.hand_go. Bodies can be moved by tests."""

    def __init__(self, task: str):
        W = WORLD[task]
        o, yaw = W["bracket"]
        f = [math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0]
        l_ = [-f[1], f[0], 0.0]
        self.bench = {"o": o, "f": f, "l": l_}
        self.bodies = {k: [*p, *_q_yaw(y), 0.0, 0.0, 0.0] for k, (p, y) in W["bodies"].items()}
        o_, f_, l2 = (np.array(v) for v in (o, f, l_))
        # arms tucked beside the bracket (the T2/T3 start pose region): TCP 15 cm ahead, 10 cm above the bracket
        self.tcp = {"left": (o_ + 0.15 * f_ + 0.30 * l2 + [0, 0, 0.10]).tolist(), "right": (o_ + 0.15 * f_ - 0.30 * l2 + [0, 0, 0.10]).tolist()}
        self.links = {s: {"link4": (o_ + 0.02 * f_ + sg * 0.30 * l2 + [0, 0, 0.28]).tolist(),
                          "link5": (o_ + 0.12 * f_ + sg * 0.30 * l2 + [0, 0, 0.22]).tolist()} for s, sg in (("left", 1), ("right", -1))}
        self.t = 1.0
        self.gos: list = []
        self.parks = 0

    def __call__(self, bench, op, **a):
        if op == "chaos.hand_poll":
            busy = bool(self.gos) and self.t <= self.gos[-1]["t_end"]
            out = {"t": self.t, "busy": busy, "error": None, "hand": [*H.PARK, 0, 0, 0, 1],
                   "bodies": {b: (list(self.bodies[b]) if b in self.bodies else None) for b in a.get("bodies") or ()},
                   "tcp": dict(self.tcp), "bench": dict(self.bench), "events": []}
            if a.get("links"):
                out["links"] = self.links
            if self.gos and self.t > self.gos[-1]["t_end"]:
                out["events"] = [{"event": "done"}]
            return out
        if op == "chaos.hand_go":
            rows = a["traj"]
            self.gos.append({"t": self.t, "t_end": self.t + rows[-1][0], "rows": rows, "grab": a.get("grab")})
            return {"t": self.t, "n": len(rows)}
        if op == "chaos.hand_park":
            self.parks += 1
            return {"t": self.t}
        if op == "chaos.hand_abort":
            self.aborts = getattr(self, "aborts", 0) + 1
            if self.gos:
                self.gos[-1]["t_end"] = self.t + 0.5
            return {"t": self.t, "aborted": True}
        raise KeyError(op)


def run_cell(name: str, task: str, seed: int = 900020, mutate=None, t_max: float = 70.0) -> tuple:
    """Drive a scenario through setup + ticks on the fake world; returns (scenario, fake bench)."""
    fb = FakeBench(task)
    old = HS.req
    HS.req = fb
    try:
        sc = V.instantiate(V.SCENARIOS[name], task=task)
        sc.server_overrides({"seed": seed})
        sc.setup(None, None, V.scenario_rng(f"v2:{name}:run", seed), {"seed": seed})
        t = 0.0
        while t < t_max:
            if mutate is not None:
                mutate(fb, t)
            sc.tick(None, fb.t)
            t += 1 / 30
            fb.t += 1 / 30
            if sc._finished:
                break
        sc.before_score(type("T", (), {"bench": object()})())
        return sc, fb
    finally:
        HS.req = old


def _cells():
    for name, sc in V.SCENARIOS.items():
        if sc.family != "hand":
            continue
        for task in sc.tasks:
            yield name, task


# ------------------------------------------------------------------------------------------------------------ tests
def test_stage_layer_roundtrip():
    src = ('#usda 1.0\n(\n    customLayerData = {\n        dictionary renderSettings = {\n            double "rtx:post:tonemap:fNumber" = 5\n'
           '        }\n    }\n    defaultPrim = "World"\n    kilogramsPerUnit = 1\n    metersPerUnit = 1\n    upAxis = "Z"\n'
           '    doc = "ep (x)"\n    subLayers = [\n        @../a (1).usda@\n    ]\n)\n\nover "World"\n{\n}\n')
    e = header_entries(src)
    assert set(e) >= {"customLayerData", "defaultPrim", "metersPerUnit", "upAxis", "kilogramsPerUnit", "subLayers", "doc"}
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "gen").mkdir()
        (Path(d) / "gen" / "ep.usda").write_text(src)
        out = write_layer(str(Path(d) / "gen" / "ep.usda"), str(Path(d) / "gen"), "hand", H.hand_usda())
        txt = Path(out).read_text()
        assert "@ep.usda@" in txt and 'defaultPrim = "World"' in txt and "rtx:post:tonemap:fNumber" in txt
        assert 'def Xform "hand"' in txt and "physics:kinematicEnabled = 1" in txt and "subLayers" in txt
        assert txt.count("subLayers") == 1  # the episode stage's own sublayers are not copied
        assert header_entries(txt)["upAxis"] == 'upAxis = "Z"'


def test_traj_minjerk_and_teleport():
    rows = [[0.0, *H.PARK, 0, 0, 0, 1, 0], [0.05, 1.0, 0.0, 1.0, 0, 0, 0, 1, 1], [1.05, 1.2, 0.0, 1.0, 0, 0, 0, 1, 0],
            [1.10, *H.PARK, 0, 0, 0, 1, 1]]
    tr = H.Traj(rows)
    assert np.allclose(tr.pose(0.04)[0], H.PARK)  # before the teleport: parked
    assert np.allclose(tr.pose(0.05)[0], [1.0, 0, 1.0])
    assert np.allclose(tr.pose(0.55)[0], [1.1, 0, 1.0], atol=1e-9)  # min-jerk midpoint
    assert np.allclose(tr.pose(1.07)[0], [1.2, 0, 1.0])  # held until the park teleport
    assert abs(tr.peak_speed() - 1.875 * 0.2 / 1.0) < 1e-9
    v, _ = tr.vel(0.55)
    assert abs(v[0] - 0.375) < 1e-3


class _OpsServer:
    """The server side of HandOps without a simulator: a clock, an arm (link origins) and the hand's set poses."""

    def __init__(self, arm_x: float):
        self.t, self.dt, self.sets = 0.0, 1.0 / 240, []
        ops = H.HandOps()
        ops.server = self
        self.backend = self
        ops._set = lambda body, p, q, v=None, w=None, kinematic=False, teleport=False: self.sets.append((self.t, tuple(np.round(p, 4)), teleport))
        ops._links = lambda: {"left": {"link4": [arm_x, -0.3, 1.0], "link5": [arm_x, 0.3, 1.0]}}
        ops._tcps = lambda: {}
        self.ops = ops

    def now(self) -> float:
        return self.t

    def run(self, rows, until: float):
        self.ops.traj, self.ops._wp_done, self.ops._exit_tries = H.Traj(rows), 0, 0
        while self.t < until:
            self.t += self.dt
            self.ops.on_tick(self, None, None)
        return [s for s in self.sets if s[2]]


def test_exit_teleport_waits_until_clear():
    """An exit teleport to PARK next to an arm is put off: the hand withdraws first (away from the arm, up), then parks.
    With the arm far away the same plan teleports exactly on time (identical poses)."""
    q = [0, 0, 0, 1]
    rows = [[0.0, 0.0, 0.0, 1.0, *q, 0], [0.5, 0.0, 0.0, 1.05, *q, 0], [0.55, *H.PARK, 0, 0, 0, 1, 1]]
    far = _OpsServer(arm_x=5.0)
    tele = far.run(rows, 1.0)
    assert len(tele) == 1 and tele[0][1] == tuple(np.round(H.PARK, 4)) and abs(tele[0][0] - 0.55) < 2 * far.dt, tele
    assert not [e for e in far.ops.events if e["event"].startswith("exit")]
    near = _OpsServer(arm_x=-0.2)  # an arm 4-9 cm behind the hand's forearm when the exit comes
    tele = near.run(rows, 3.0)
    wd = [e for e in near.ops.events if e["event"] == "exit_withdraw"]
    assert wd and len(tele) == 1 and tele[0][0] > 0.55 + H.EXIT_T, (tele, near.ops.events)
    last = [s for s in near.sets if not s[2] and s[0] < tele[0][0]][-1][1]
    pts = H.sample_points(0.02) + np.asarray(last)
    d, _ = H.clearance(pts, H._arm_segments(near.ops._links(), {}))
    assert d >= H.EXIT_CLEAR and last[0] > 0.0 and last[2] > 1.05, (d, last, wd)
    assert near.ops.traj is None and any(e["event"] == "done" for e in near.ops.events)


def test_hand_geometry():
    sh = {s["name"]: s for s in H.shapes()}
    assert set(sh) == {"palm", "finger_0", "finger_1", "finger_2", "finger_3", "thumb", "forearm"}
    fa = sh["forearm"]
    R = H._R_wxyz(*fa["quat_wxyz"])
    ax = R @ [1, 0, 0]  # the forearm axis must be +-_A (wrist -> elbow: back and up toward the back of the hand)
    assert abs(abs(float(ax @ H._A)) - 1) < 1e-6
    P = H.sample_points(0.01)
    assert P[:, 0].max() <= H.FINGER_TIP_X + 1e-6 and P[:, 0].min() < -0.3
    # "down" pose: fingertips are the lowest point; the forearm rises toward the person (-d)
    d = np.array([1.0, 0, 0])
    Rq = H.quat_xyzw_to_R(HS.pose_down(d))
    W = P @ Rq.T
    assert abs(W[:, 2].min() + H.FINGER_TIP_X) < 1e-3
    assert W[W[:, 2] > 0.2][:, 0].mean() < 0  # forearm behind (toward -d)


def test_every_cell_plans_clear():
    """Every registered (scenario, task) cell fires on the nominal world and its plan is keep-out clear, at human
    speed (<= 0.6 m/s peak), with exactly two teleports (park -> entry, exit -> park)."""
    bad = []
    for name, task in _cells():
        def mut(fb, t, name=name, task=task):
            _scripted_like(fb, t, name, task)
        sc, fb = run_cell(name, task, mutate=mut)
        if not fb.gos:
            bad.append((name, task, (sc.plan.get("fire") or {}).get("skip", "never fired")))
            continue
        rows = fb.gos[0]["rows"]
        tele = [r for r in rows if r[8]]
        pk = H.Traj(rows).peak_speed()
        if len(tele) != 2 or pk > 0.6 + 1e-6:
            bad.append((name, task, f"teleports {len(tele)} peak {pk:.3f}"))
    assert not bad, bad


def _scripted_like(fb: FakeBench, t: float, name: str, task: str) -> None:
    """A crude stand-in for the robot: the carried object rises at 9 s, the door opens at 8 s."""
    c = HS.TASKS[task]
    car = c.get("carried")
    if car and car in fb.bodies and 9.0 <= t < 9.0 + 1 / 30:
        fb.bodies[car][2] += 0.10
        if task == "P5":  # the boat pulled out of the furnace toward the robot
            fb.bodies[car][:3] = [-2.21, 0.52, 1.0]
    d = c.get("door")
    if d and d["body"] in fb.bodies and 8.0 <= t < 8.0 + 1 / 30:
        if d["kind"] == "lift":
            fb.bodies[d["body"]][2] += d["open_m"]
        else:
            fb.bodies[d["body"]][0] += 0.147  # the re-homed balance (yaw 180): the draft door opens toward +x


def test_knock_two_stages():
    """The knock waits in its ready pose, then strikes (a second hand_go from the ready pose, no teleport in)."""
    for task in ("P4a", "P2", "P4b"):
        sc, fb = run_cell("hand_knock_carried", task, mutate=lambda fb, t, k=task: _scripted_like(fb, t, "x", k))
        assert len(fb.gos) == 2 and "strike" in sc.plan, (task, sc.plan.get("fire"))
        r = fb.gos[1]["rows"]
        assert not r[0][8] and sum(x[8] for x in r) == 1  # starts where the hand is; only the final park teleports
        assert H.Traj(r).peak_speed() <= 0.6 + 1e-6


def test_knock_hits_a_moving_object():
    """The ball carried along the transport line at 0.3 / 0.6 m/s: the strike, timed by prediction, meets it (some hand
    point inside the ball's radius + 5 mm at some moment of the strike)."""
    pts = H.sample_points(0.01)
    for speed in (0.3, 0.6):
        st = {}

        def carry(fb, t, st=st, speed=speed):
            if 9.0 <= t < 9.0 + 1 / 30:
                fb.bodies["densetone"][2] += 0.10  # lifted -> stage 1
            pl = (st.get("sc").plan.get("fire") or {}).get("plan") if st.get("sc") else None
            if pl and "strike_point" in pl and "t_go" not in st:
                st["t_go"] = t
            if "t_go" in st:
                S, c = np.asarray(pl["strike_point"]), np.asarray(pl["cdir"])
                tt = t - st["t_go"] - 1.2  # starts 1.2 s after the ready pose was ordered
                if tt >= 0:
                    p = S - c * (0.35 - speed * tt)
                    fb.bodies["densetone"][:3] = p.tolist()
                    fb.bodies["densetone"][7:10] = (c * speed).tolist()
                    st.setdefault("traj", []).append((fb.t, p.copy()))

        orig = V.instantiate

        def inst(*a, **k):
            sc = orig(*a, **k)
            st["sc"] = sc
            return sc
        V.instantiate = inst
        try:
            sc, fb = run_cell("hand_knock_carried", "P4a", mutate=carry)
        finally:
            V.instantiate = orig
        assert "strike" in sc.plan, sc.plan.get("fire")
        g = fb.gos[1]
        tr = H.Traj([[g["t"] + r[0], *r[1:]] for r in g["rows"]])
        best = 9.0
        for t, p in st["traj"]:
            if t < g["t"] or t > g["t"] + g["rows"][2][0]:
                continue
            hp, hq = tr.pose(t)
            W = pts @ H.quat_xyzw_to_R(hq).T + hp
            best = min(best, float(np.min(np.linalg.norm(W - p, axis=1))))
        assert best < 0.02 + 0.005, (speed, best, sc.plan["strike"])


def test_draws_deterministic():
    a, _ = run_cell("hand_push_target", "P4a", seed=900021)
    b, _ = run_cell("hand_push_target", "P4a", seed=900021)
    c, _ = run_cell("hand_push_target", "P4a", seed=900022)
    assert a.plan["draw"] == b.plan["draw"] and a.plan["waypoints"] == b.plan["waypoints"]
    assert a.plan["draw"] != c.plan["draw"]


def test_push_distance_and_contact():
    sc, fb = run_cell("hand_push_target", "P4a")
    pl = sc.plan["fire"]["plan"]
    p0, p1 = np.array(pl["p0"]), np.array(pl["p1"])
    D = sc.plan["draw"]["D"]
    assert abs(np.linalg.norm(p1 - p0) - (HS.GAP + D)) < 1e-3
    ball = np.array(WORLD["P4a"]["bodies"]["densetone"][0])
    # the finger front starts GAP behind the ball's back surface (horizontal distance)
    d = np.array(pl["d"])
    front0 = p0[:2] + d[:2] * H.FINGER_R
    assert abs(float((ball[:2] - front0) @ d[:2]) - (0.014 + HS.GAP)) < 1e-3
    assert 0.03 <= D <= 0.08


def test_steal_never_from_gripper():
    def grip(fb, t):  # a TCP sits on the ball the whole time
        fb.tcp["right"] = list(fb.bodies["densetone"][:3])
    sc, fb = run_cell("hand_steal_relocate", "P4a", mutate=grip)
    assert not fb.gos and "skip" in sc.plan["fire"]


def test_steal_drop_spot_free():
    sc, fb = run_cell("hand_steal_relocate", "P4a")
    g = fb.gos[0]
    assert g["grab"]["body"] == "densetone" and g["grab"]["t_off"] > g["grab"]["t_on"]
    to = np.array(sc.plan["fire"]["plan"]["to"][:2])
    dish = np.array(WORLD["P4a"]["bodies"]["sample_dish"][0][:2])
    assert np.linalg.norm(to - dish) > 0.075 + 0.014
    assert 0.08 - 1e-6 <= sc.plan["fire"]["plan"]["carry_m"] <= 0.15 + 1e-6


def test_guard_abort():
    """The robot reaches for the ball while the hand comes down for it: the hand pulls back (chaos.hand_abort)."""
    def reach(fb, t):
        if t > 0.2:
            fb.tcp["left"] = list(np.asarray(fb.bodies["densetone"][:3]) + [0.0, 0.0, 0.05])
    sc, fb = run_cell("hand_steal_relocate", "P4a", mutate=reach)
    assert fb.gos and getattr(fb, "aborts", 0) == 1 and "abort" in sc.plan, sc.plan.get("fire")
    assert "target" in sc.plan["abort"]["why"]


def test_steal_grab_clears_the_dish_rim():
    """P4a / P2: at the grab no hand point (the wrist / forearm included) is over the dish wall below the rim + 1 cm."""
    for task in ("P4a", "P2"):
        sc, fb = run_cell("hand_steal_relocate", task)
        assert fb.gos, (task, sc.plan.get("fire"))
        pl = sc.plan["fire"]["plan"]
        rows = fb.gos[0]["rows"]
        g = min(rows, key=lambda r: abs(r[0] - pl["marks"]["grab"]))
        P = HS.HAND_PTS @ H.quat_xyzw_to_R(g[4:8]).T + np.asarray(g[1:4])
        dish = HS.Body("sample_dish", fb.bodies["sample_dish"])
        rr = np.linalg.norm(P[:, :2] - dish.center[:2], axis=1)
        ring = P[(rr > dish.s["r"] - 0.013) & (rr < dish.s["r"] + 0.010)]
        assert not len(ring) or ring[:, 2].min() >= dish.top + 0.0099, (task, ring[:, 2].min(), dish.top)


def test_bump_retries_until_clear():
    """P1: the left forearm is down beside the centre table at t_fire (no sideways strike is keep-out clear): the bump
    is re-planned every 0.5 s and fires once the forearm is up again; before that nothing is sent."""
    o, yaw = WORLD["P1"]["bracket"]
    f = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0])
    l_ = np.array([-f[1], f[0], 0.0])
    o = np.asarray(o, float)
    low = {"link4": [0.05, 2.10, 0.70], "link5": [-0.05, 2.13, 0.66]}
    high = {"link4": (o + 0.10 * f + 0.30 * l_ + [0, 0, 0.35]).tolist(), "link5": (o + 0.25 * f + 0.30 * l_ + [0, 0, 0.30]).tolist()}

    def arm(fb, t):
        fb.tcp["left"] = [-0.05, 2.15, 0.62] if t < 23.0 else (o + 0.35 * f + 0.30 * l_ + [0, 0, 0.25]).tolist()
        fb.links["left"] = low if t < 23.0 else high
    sc, fb = run_cell("hand_bump_arm", "P1", mutate=arm)
    fi = sc.plan.get("fire") or {}
    dr = sc.plan["draw"]["t_fire"]
    assert dr < 23.0 - 0.5, dr
    assert fb.gos and "skip" not in fi, (fi.get("skip"), sc.plan.get("retry"))
    assert fi["t_rel"] >= 23.0 and fi["retried"]["n"] >= 1 and abs(fi["retried"]["first_t_rel"] - dr) < 0.05, (fi, sc.plan.get("retry"))
    assert fb.gos[0]["t"] >= 23.0 + 1.0  # nothing was sent while it was re-planning (fb.t starts at 1.0)


if __name__ == "__main__":
    for name, task in _cells():
        sc, fb = run_cell(name, task, mutate=lambda fb, t, n=name, k=task: _scripted_like(fb, t, n, k))
        fi = sc.plan.get("fire") or {}
        pl = fi.get("plan") or {}
        print(f"{name:22s} {task:4s} fired@{fi.get('t_rel')!s:7s} why={fi.get('why')!s:45.45s} "
              f"{'SKIP ' + str(fi.get('skip'))[:90] if 'skip' in fi else 'peak %.2f m/s cand %s' % (pl.get('peak_mps', 0), (pl.get('checked') or {}).get('candidate'))}")
    bad = 0
    for k, fn in sorted(globals().items()):
        if k.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", k)
            except AssertionError as e:
                bad += 1
                print("FAIL", k, str(e)[:2000])
    raise SystemExit(1 if bad else 0)


def test_glove_colour_is_linear():
    """GLOVE_SRGB is an sRGB triple; the stage's diffuseColor / displayColor get it decoded to linear (L12 colour fix)."""
    assert H.GLOVE_SRGB == (0.24, 0.45, 0.86)
    assert H.GLOVE_RGB == (0.047, 0.1706, 0.7106)
    txt = H.hand_usda()
    assert "color3f inputs:diffuseColor = (0.047, 0.1706, 0.7106)" in txt
    assert "(0.24, 0.45, 0.86)" not in txt
