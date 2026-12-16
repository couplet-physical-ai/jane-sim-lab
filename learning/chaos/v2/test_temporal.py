"""Offline checks of the chaos v2 temporal family (no GPU, no Isaac): the REAL lab_autonomy Executor and the REAL
openyam-bench ArmController on a kinematic fake plant (240 Hz ticks, ideal tracking), the server ops of ops_temporal.py
on that plant, and a fake routine for the restart pre-roll.

    PYTHONPATH=.:robots:<openyam-bench> python -m learning.chaos.v2.test_temporal

Covers: registry + descriptions; draws (deterministic per seed, windows, slots, no overlap); chaos.stall_hold/release
(the trajectory clock pauses and resumes from the same point); the stall hook with Executor.follow (a scripted
trajectory with a 0.2 s timeout pad survives a 0.5 s stall: control clock), continuity of the commanded path (the
non-stall frames equal a no-stall run's frames), the arm frozen during the stall, ex.t / ex.t_sim, after_policy
restoring the executor; a servo (learned-policy) loop: rows resume, none skipped, the held command during the stall;
the restart hook: the boundary from the routine's own notes (record_ep.subtask_bounds), the reboot, the station refs
kept from the episode start and restored in before_score, the return move (plain vs retrace + plain), the invalid row when the
pre-roll never reaches the boundary, the bookkeeping resets.
"""
from __future__ import annotations

import sys
import types

import numpy as np

from . import SCENARIOS, instantiate, scenario_rng
from . import temporal as TP
from .ops_temporal import StallOps


def check(name: str, cond: bool) -> None:
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        check.failed += 1


check.failed = 0
SIDES = ("left", "right")


# ------------------------------------------------------------------------------------------------ fake plant / bench
class Plant:
    """openyam-bench's control loop order (core._tick): update(reading, now, dt) -> write -> tick (time advances)."""

    def __init__(self):
        from openyam_bench.description import default_description
        from openyam_bench.server.controller import ArmController

        self.desc = default_description()
        self.arms = {s: ArmController(self.desc.arms[s]) for s in SIDES}
        self.t, self.dt = 0.0, 1.0 / 240.0
        self.q = {s: np.asarray(self.desc.arms[s].home, float).copy() for s in SIDES}
        self.g = {s: 0.04 for s in SIDES}
        self.backend = types.SimpleNamespace(now=lambda: self.t)
        self.extra_ops: dict = {}
        self.ops = StallOps()
        self.ops.start(self)
        self.calls: list = []

    def tick(self):
        from openyam_bench.server.backend import JointReading

        for s in SIDES:
            r = JointReading(q=self.q[s].copy(), dq=np.zeros(6), tau=np.zeros(6), gripper_q=self.g[s], gripper_dq=0.0, gripper_tau=0.0)
            cmd = self.arms[s].update(r, self.t, self.dt)
            self.q[s], self.g[s] = cmd.q.copy(), float(cmd.gripper_q)
        self.t += self.dt


class FakeBench:
    simulated = True

    def __init__(self, plant: Plant):
        P = plant
        self.p = P
        self.sim = types.SimpleNamespace(info=lambda: {"t": P.t, "dt": P.dt}, pause=lambda: None,
                                         step=lambda n: [P.tick() for _ in range(int(n))])
        self._l = types.SimpleNamespace(run=lambda x, timeout=None: x)
        self.aio = types.SimpleNamespace(_t=types.SimpleNamespace(request=self._request))
        self.arms = {s: self._arm(s) for s in SIDES}
        self.cameras = types.SimpleNamespace(names=[])
        self.world = types.SimpleNamespace(list=lambda: [], __getitem__=None)

    def _request(self, op, _timeout=None, **kw):
        self.p.calls.append(op)
        if op == "chaos.stall_hold":
            return self.p.ops.hold()
        if op == "chaos.stall_release":
            return self.p.ops.release()
        if op == "machine.list":
            return []
        raise KeyError(op)

    def _arm(self, s):
        P = self.p
        c = P.arms[s]
        g = types.SimpleNamespace(set=lambda pos, torque=None, wait=False: c.set_gripper(pos, torque))
        return types.SimpleNamespace(follow=lambda tr, wait=False: c.start_trajectory(tr, P.t), stop=c.stop, gripper=g)

    def refresh(self):
        P = self.p

        def arm(s):
            c = P.arms[s]
            return types.SimpleNamespace(q=P.q[s].copy(), dq=np.zeros(6), tau=np.zeros(6), mode=c.mode,
                                         motion_id=c.motion.id if c.motion is not None else None,
                                         gripper=types.SimpleNamespace(position=P.g[s], grasped=False, effort=0.0))

        return types.SimpleNamespace(t=P.t, left=arm("left"), right=arm("right"))


class Cap:
    """Counts frames and logs (true sim time, left q) as the referee capture sees them."""

    def __init__(self, bench):
        self.bench, self.n, self.log = bench, 0, []
        self.overlay, self.active_robot_cam = {}, None

    def grab(self, ex):
        self.log.append((float(ex.t), self.bench.p.q["left"].copy()))
        self.n += 1


def make_ex():
    from lab_autonomy.executor import Executor

    plant = Plant()
    bench = FakeBench(plant)
    cap = Cap(bench)
    ex = Executor(bench, capture=cap)
    return plant, bench, cap, ex


def ctx_for(bench, policy="scripted"):
    return types.SimpleNamespace(bench=bench, t0=None, status="policy running", events=[], trace=[], goal_since=None,
                                 video=None, inset_cam=None, gt=types.SimpleNamespace(), spec={"policy": policy})


def stall_sc(stalls, name="stall_short", task="P4a"):
    sc = instantiate(SCENARIOS[name], task=task)
    sc.plan = {"stalls": [list(s) for s in stalls], "fired": []}
    return sc


# ------------------------------------------------------------------------------------------------ tests
def t_registry():
    print("-- t_registry")
    names = sorted(n for n, s in SCENARIOS.items() if s.family == "temporal")
    check("5 temporal scenarios registered", names == ["restart_early", "restart_late", "stall_jitter", "stall_long", "stall_short"])
    tok = [SCENARIOS[n].train_ok for n in names]
    check("3 of 5 train_ok (unseen: stall_long + restart_late = both mechanics)", sum(tok) == 3 and not SCENARIOS["stall_long"].train_ok
          and not SCENARIOS["restart_late"].train_ok)
    check("stalls on all 8 tasks", all(len(SCENARIOS[n].tasks) == 8 for n in ("stall_short", "stall_long", "stall_jitter")))
    check("restart: no P4a / P1 / P6", not ({"P4a", "P1", "P6"} & set(SCENARIOS["restart_early"].tasks + SCENARIOS["restart_late"].tasks)))
    check("restart_late not on P4b", "P4b" not in SCENARIOS["restart_late"].tasks)
    try:
        instantiate(SCENARIOS["restart_early"], task="P4a")
        check("restart_early refuses P4a", False)
    except ValueError:
        check("restart_early refuses P4a", True)
    for t in SCENARIOS["restart_early"].tasks:
        check(f"{t} early/late split non-empty where registered", len(TP.restart_split(t, "early")) >= 1
              and (t not in SCENARIOS["restart_late"].tasks or len(TP.restart_split(t, "late")) >= 1))
    d = SCENARIOS["stall_long"].describe()
    check("describe() carries v2 name + numbers", d["name"] == "v2:stall_long" and "0.80-1.50 s" in d["description"])


def t_draws():
    print("-- t_draws")
    for name in ("stall_short", "stall_long", "stall_jitter"):
        for task in ("P4a", "P2", "P4b"):
            a = instantiate(SCENARIOS[name], task=task)
            b = instantiate(SCENARIOS[name], task=task)
            pa = a.setup(None, None, scenario_rng(f"v2:{name}:run", 900021), {"seed": 900021})
            pb = b.setup(None, None, scenario_rng(f"v2:{name}:run", 900021), {"seed": 900021})
            pc = instantiate(SCENARIOS[name], task=task).setup(None, None, scenario_rng(f"v2:{name}:run", 900022), {"seed": 900022})
            st = pa["stalls"]
            check(f"{name} {task}: same seed same draw, other seed other draw", pa == pb and pa["stalls"] != pc["stalls"])
            lo, hi = a.params["frames"]
            ends = [s[0] + s[1] * TP.FRAME_S for s in st]
            ok = all(lo <= s[1] <= hi for s in st) and all(st[k + 1][0] > ends[k] for k in range(len(st) - 1)) and st[0][0] >= 1.0
            if name == "stall_jitter":
                T = TP.TEACHER_S[task]
                ok = ok and len(st) > 20 and st[-1][0] < 3 * T + 30 and all(st[k + 1][0] - ends[k] >= 0.5 - 1e-9 for k in range(len(st) - 1))
            else:
                T = TP.TEACHER_S[task]
                ok = ok and 2 <= len(st) <= 4 and ends[-1] <= max(3.0, 0.8 * T) + 1e-6
            check(f"{name} {task}: {len(st)} stalls, frames in [{lo},{hi}], ordered, no overlap, inside the window", ok)
    for name in ("restart_early", "restart_late"):
        for task in SCENARIOS[name].tasks:
            ks = {instantiate(SCENARIOS[name], task=task).setup(None, None, scenario_rng(f"v2:{name}:run", s), {"seed": s})["boundary"]
                  for s in range(900020, 900050)}
            elig = set(TP.restart_split(task, SCENARIOS[name].params["stage"]))
            check(f"{name} {task}: boundaries drawn from the fixed list {sorted(elig)} (got {sorted(ks)})", ks <= elig and (len(elig) == 1 or ks == elig))


def t_ops():
    print("-- t_ops")
    from openyam_bench.control.trajectory import min_jerk

    p = Plant()
    q0 = p.q["left"].copy()
    q1 = q0 + np.array([0.6, -0.3, 0.2, 0.0, 0.4, -0.5])
    tr = min_jerk(q0, q1, duration=1.0)
    p.arms["left"].start_trajectory(tr, p.t)
    for _ in range(60):
        p.tick()
    qa = p.q["left"].copy()
    h = p.ops.hold()
    check("hold freezes the trajectory arm only", list(h["frozen"]) == ["left"] and p.arms["left"].mode == "hold")
    for _ in range(96):  # 0.4 s
        p.tick()
    check("held: the command stays the last sampled point", np.allclose(p.q["left"], qa))
    r = p.ops.release()
    check("release resumes with t0 shifted by the stall", "left" in r["resumed"] and abs(r["stall_s"] - 0.4) < 1e-9 and p.arms["left"].mode == "trajectory")
    # reference: the same trajectory without a stall, 60 + 1 ticks
    ref = Plant()
    ref.arms["left"].start_trajectory(tr, ref.t)
    for _ in range(61):
        ref.tick()
    p.tick()
    check("the next tick continues exactly where the trajectory stopped", np.allclose(p.q["left"], ref.q["left"], atol=1e-12))
    for _ in range(300):
        p.tick()
    check("the motion completes at its end point", np.allclose(p.q["left"], q1) and p.arms["left"].mode == "hold")
    r2 = p.ops.release()
    check("release without a hold is a no-op", r2["stall_s"] == 0.0 and not r2["resumed"])


def _follow_run(stalls, pad=0.2):
    from openyam_bench.control.trajectory import min_jerk

    plant, bench, cap, ex = make_ex()
    sc = stall_sc(stalls) if stalls is not None else None
    ctx = ctx_for(bench)
    hook = TP.StallHook(sc) if sc is not None else None
    if hook is not None:
        check("before_policy ok (ops present)", hook.before_policy(ctx, ex, None) is None)
    ctx.t0 = ex.t
    q0 = plant.q["left"].copy()
    q1 = q0 + np.array([0.5, 0.3, -0.4, 0.2, 0.0, 0.3])
    tr = min_jerk(q0, q1, duration=2.0)
    r = ex.follow("left", tr, timeout_pad=pad)
    t_ctrl, t_sim = ex.t, getattr(ex, "t_sim", ex.t)
    out = None
    if hook is not None:
        out = hook.after_policy(ctx, ex, None)
    return dict(r=r, plant=plant, cap=cap, ex=ex, sc=sc, ctx=ctx, out=out, q1=q1, t_ctrl=t_ctrl - ctx.t0, t_sim=t_sim - ctx.t0)


def t_stall_scripted():
    print("-- t_stall_scripted")
    ref = _follow_run(None)
    run = _follow_run([[0.5, 15]])  # 0.5 s stall (15 frames) 0.5 s into a 2.0 s trajectory, timeout pad 0.2 s
    check("no-stall reference completes", ref["r"].ok)
    check("with a 0.5 s stall the trajectory still completes (pad 0.2 s: the routine's clock paused)", run["r"].ok and run["r"].reason == "")
    check("end point reached", np.allclose(run["plant"].q["left"], run["q1"], atol=1e-9))
    check("control time = the no-stall run's, sim time = + 0.5 s", abs(run["t_ctrl"] - ref["t_ctrl"]) < 1e-6 and abs(run["t_sim"] - run["t_ctrl"] - 0.5) < 1e-6)
    fired = run["sc"].plan["fired"]
    check("one stall fired at t_rel 0.5 s, 15 frames, left arm frozen and resumed",
          len(fired) == 1 and abs(fired[0]["t_rel"] - 0.5) < 1e-6 and fired[0]["frames"] == 15 and fired[0]["frozen"] == ["left"]
          and fired[0]["resumed"] == ["left"])
    check("stall record: measured arm motion during the stall 0 (evidence field)", fired[0]["arm_moved_rad"] == {"left": 0.0, "right": 0.0})
    L, R = run["cap"].log, ref["cap"].log
    k = next(i for i, (t, _) in enumerate(L) if t - L[0][0] > 0.5 - 1e-6) - 1  # last frame before the stall
    frozen = [q for t, q in L[k + 1:k + 16]]
    check("arm frozen during the stall frames (command held)", all(np.allclose(q, L[k][1], atol=1e-12) for q in frozen))
    rest = [q for _, q in L[:k + 1]] + [q for _, q in L[k + 16:]]
    check("the non-stall frames equal the no-stall run's frames (no jump ahead)", len(rest) == len(R) and all(np.allclose(a, b[1], atol=1e-12) for a, b in zip(rest, R)))
    check("capture saw true sim time during the stall (monotonic, 1/30 s steps)", all(abs((L[i + 1][0] - L[i][0]) - 1 / 30) < 1e-9 for i in range(len(L) - 1)))
    ex = run["ex"]
    check("after_policy: ex.frame restored, ex.t = sim time, no t_sim", "frame" not in ex.__dict__ and not hasattr(ex, "t_sim")
          and abs(ex.t - (run["ctx"].t0 + run["t_sim"])) < 1e-9)
    check("after_policy summary", run["out"]["stalls_fired"] == 1 and abs(run["out"]["stall_s"] - 0.5) < 1e-6)
    check("stall event in ctx.events", any(e["event"] == "chaos_stall" for e in run["ctx"].events))
    check("status restored", run["ctx"].status == "policy running")
    # a stall later than the policy: never fires
    late = _follow_run([[50.0, 10]])
    check("a stall due after the policy ends never fires", late["r"].ok and not late["sc"].plan["fired"])


def _servo_loop(stalls):
    plant, bench, cap, ex = make_ex()
    ctx = ctx_for(bench, "vla")
    sc = stall_sc(stalls) if stalls is not None else None
    hook = TP.StallHook(sc) if sc is not None else None
    if hook is not None:
        hook.before_policy(ctx, ex, None)
    ctx.t0 = ex.t
    q0 = plant.q["left"].copy()
    rows = [q0 + 0.01 * (i + 1) for i in range(40)]  # a queued chunk: one row per 30 Hz frame (vla loop: act, frame)
    t_end = ex.t + 0.8  # the horizon, as run_vla computes it (control clock)
    used, held, q_log = 0, [], []
    while ex.t < t_end and used < len(rows):
        plant.arms["left"].servo_joints(rows[used])  # bench.act
        used += 1
        n0 = len(cap.log)
        ex.frame()
        q_log += [q for _, q in cap.log[n0:]]
        if len(cap.log) - n0 > 1:  # this frame carried the stall: the command held through it
            held.append((used, len(cap.log) - n0, all(np.allclose(q, rows[used - 1]) for q in q_log[n0:])))
    out = dict(used=used, held=held, ex=ex, ctx=ctx, sc=sc, t_ctrl=ex.t - ctx.t0, t_sim=getattr(ex, "t_sim", ex.t) - ctx.t0)
    if hook is not None:
        hook.after_policy(ctx, ex, None)
    return out


def t_stall_learned():
    print("-- t_stall_learned")
    ref, run = _servo_loop(None), _servo_loop([[0.3, 9]])
    check("every row executed once, in order (same rows as the no-stall run: none skipped)", run["used"] == ref["used"] >= 24)
    check("the stall ran inside the frame after row 10 (9 extra frames), the queued row held through it", run["held"] == [(10, 10, True)])
    check("horizon on the control clock: same control time, + 0.3 s of sim time", abs(run["t_ctrl"] - ref["t_ctrl"]) < 1e-6
          and abs(run["t_sim"] - run["t_ctrl"] - 0.3) < 1e-6)
    check("no hold/release needed for servo arms (frozen none)", run["sc"].plan["fired"][0]["frozen"] == [])


# ------------------------------------------------------------------------------------------------ restart
class FakeRoutine:
    """A P4c-like routine: notes, steps with motion between them, its own start bookkeeping (taught_refs)."""

    def __init__(self, bench, ex, reach=True):
        self.bench, self.ex, self.reach = bench, ex, reach
        self.events: list = []
        self.cfg = {"densetone": {"prop": "densetone"}}
        self.stage_T_world = np.eye(4)
        self._refs = None
        # the lab map: the left arm's straight path home is always free; the right arm's only from within 0.15 rad of home
        self.planners = {s: types.SimpleNamespace(path_free=(lambda path, s=s, **ck: s == "left" or float(np.max(np.abs(
            np.asarray(path[0]) - np.asarray(path[-1])))) < 0.15)) for s in SIDES}
        self.runs = 0

    def note(self, what, **kw):
        self.events.append({"t": round(self.ex.t, 3), "event": what, **kw})

    def _ck(self, side, *, avoid_balls=True, finger_q=None, **kw):
        return {"finger_q": finger_q}

    def taught_refs(self):
        self._refs = {"furnace": np.eye(4) * (1 + self.runs)}

    def run(self, ex):
        from openyam_bench.control.trajectory import min_jerk

        self.runs += 1
        self.events = []
        self.taught_refs()
        for s, dq in (("left", 0.3), ("right", -0.2)):
            q = np.asarray(getattr(self.bench.refresh(), s).q, float)
            ex.follow(s, min_jerk(q, q + dq, duration=0.5))
        try:
            self.note("step", name="push boat home", ok=bool(self.reach))
        except Exception:  # noqa: BLE001 - a routine's broad except must not swallow the boundary
            self.note("swallowed")
        ex.settle(0.3)
        self.note("step", name="close door", ok=True)
        self.note("step", name="power on", ok=True)
        return {"success": True}



def _fake_transfer_module():
    """lab_autonomy.transfer needs scipy (not offline): a stand-in carrying the REAL smooth_path_time (its source from
    transfer.py, executed here) for the retrace."""
    import ast
    from pathlib import Path

    from openyam_bench.control.trajectory import Trajectory

    src = (Path(__file__).resolve().parents[3] / "robots" / "lab_autonomy" / "transfer.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "smooth_path_time")
    m = types.ModuleType("lab_autonomy.transfer")
    m.__dict__.update(np=np, Trajectory=Trajectory)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "transfer.py", "exec"), m.__dict__)
    sys.modules["lab_autonomy.transfer"] = m
    return m


def _fake_planner_module():
    m = types.ModuleType("lab_autonomy.planner")

    class ArmPlanner:
        def plan(self, *a, timeout: float = 3.0, **kw):
            return timeout

    m.ArmPlanner = ArmPlanner
    sys.modules["lab_autonomy.planner"] = m
    return m


def _restart_run(reach=True, name="restart_early", task="P4c", seed=900021):
    plant, bench, cap, ex = make_ex()
    sc = instantiate(SCENARIOS[name], task=task)
    sc.server_overrides({"seed": seed})
    sc.setup(bench, None, scenario_rng(f"v2:{name}:run", seed), {"seed": seed})
    st = FakeRoutine(bench, ex, reach)
    ex.trace.append({"t": -1})
    ctx = ctx_for(bench, "scripted")
    ctx.trace = [{"t": -1}]
    ctx.goal_since = 3.0
    ctx.gt = types.SimpleNamespace(read={"x": 1}, _hist=[1], _pan=[2])
    pm = _fake_planner_module()
    _fake_transfer_module()
    q_start = {s: plant.q[s].copy() for s in SIDES}
    hooks = sc.hooks({})
    res = hooks[0].before_policy(ctx, ex, st)
    return dict(plant=plant, bench=bench, ex=ex, sc=sc, st=st, ctx=ctx, res=res, q_start=q_start, pm=pm)


def t_restart():
    print("-- t_restart")
    r = _restart_run()
    sc, st, plan, ctx, ex = r["sc"], r["st"], r["sc"].plan, r["ctx"], r["ex"]
    check("P4c restart_early boundary = close_from_t", plan["boundary"] == "close_from_t")
    check("before_policy ok", r["res"] is None and plan["preroll_reached"])
    check("the routine's broad except did not swallow the boundary", not any(e["event"] == "swallowed" for e in st.events))
    check("pre-roll stopped AT the boundary (no later step ran)", [s["name"] for s in plan["preroll_steps"]] == ["push boat home"])
    check("note() unwrapped after the pre-roll", "note" not in st.__dict__)
    check("arms back at the start pose (both)", all(np.allclose(r["plant"].q[s], r["q_start"][s], atol=1e-9) for s in SIDES))
    ret = plan["return"]
    rt = ret["right"].get("retrace") or {}
    check("left: plain min-jerk (straight path free), right: retrace of its own pre-roll path, then plain",
          ret["left"]["kind"] == "plain" and ret["right"]["kind"] == "retrace+plain" and rt.get("ok") and ret["right"]["ok"])
    check(f"right retraced back to the latest free logged pose ({rt.get('back_to_log_index')} of {rt.get('log_len')}), not to the start",
          0 < rt.get("back_to_log_index", -1) < rt.get("log_len", 0) - 1)
    check("pre-roll + return + settle recorded", plan["preroll_s"] > 1.0 and plan["return_s"] > 0.5 and abs(plan["setup_s"] - plan["preroll_s"] - plan["return_s"]) < 0.005)
    check("state at boundary / restart recorded", "arms" in plan["state_at_boundary"] and "arms" in plan["state_at_restart"]
          and plan["held_at_boundary"] == {"left": False, "right": False})
    check("bookkeeping reset for the policy (ex.trace, ctx.trace, goal_since, referee reading)",
          ex.trace == [] and ctx.trace == [] and ctx.goal_since is None and ctx.gt.read is None and ctx.gt._hist == [] and ctx.gt._pan == [])
    check("capture restored after the pre-roll", isinstance(ex.capture, Cap))
    check("planner budget patched during the pre-roll only (restored)", not getattr(r["pm"].ArmPlanner.plan, "_eval_scaled", False))
    check("chaos_restart event", any(e["event"] == "chaos_restart" for e in ctx.events))
    check("wrong-station start reference = the world at the restart (sc.ws_snap0), pre-roll stations not in moved_stations",
          isinstance(getattr(sc, "ws_snap0", None), dict) and set(sc.ws_snap0) == {"props", "machines"} and sc.moved_stations == [])
    refs0 = st._refs
    st.run(ex)  # the scripted restart (or RoutineGT.begin) re-takes the station refs at the restart
    check("restart run re-took the refs", not np.allclose(st._refs["furnace"], refs0["furnace"]))
    sc.before_score(st)
    check("before_score restores the episode-start station refs", np.allclose(st._refs["furnace"], refs0["furnace"])
          and plan["station_refs_restored"] == ["_refs"])
    import json

    try:
        json.dumps(plan, default=float)
        check("chaos_plan JSON-serialisable", True)
    except Exception as e:  # noqa: BLE001
        check(f"chaos_plan JSON-serialisable ({e!r})", False)
    bad = _restart_run(reach=False)
    check("pre-roll that never reaches the boundary -> invalid row", bad["res"] == {"invalid": "chaos: preroll did not reach close_from_t"}
          and bad["sc"].plan["preroll_reached"] is False)
    check("... and capture / note restored", isinstance(bad["ex"].capture, Cap) and "note" not in bad["st"].__dict__)
    orig = TP._return_to_start
    TP._return_to_start = lambda *a, **k: {"left": {"kind": "retrace+plain"}, "right": {"kind": "plain"}, "left_check_error": "x",
                                           "err_rad": {"left": 0.2, "right": 0.0}}
    try:
        stuck = _restart_run()
    finally:
        TP._return_to_start = orig
    check("a return move that misses the start pose (> 0.05 rad) -> invalid row", stuck["res"] == {"invalid": "chaos: return to the start pose failed (left 0.2 rad)"})
    late = _restart_run(name="restart_late")
    check("P4c restart_late boundary = power_from_t, pre-roll ran 'close door'", late["sc"].plan["boundary"] == "power_from_t"
          and [s["name"] for s in late["sc"].plan["preroll_steps"]] == ["push boat home", "close door"])


def main() -> int:
    t_registry()
    t_draws()
    t_ops()
    t_stall_scripted()
    t_stall_learned()
    t_restart()
    print("ALL OK" if not check.failed else f"FAILED {check.failed}", check.failed)
    return 1 if check.failed else 0


if __name__ == "__main__":
    sys.exit(main())
