"""The learned R2 cup catch on the per-tick runtime (dyn/runtime, ABI v1): the world side (R2-catch, the trainer's
stand-in 3-axis Cartesian stage carrying the cup, the trainer's MJCF and task.py judge) as a runtime task, and the
policy exported as a reflex. Same pattern as export/r1_runtime.py.

  python export/r2_runtime.py <run_dir> --n 100 --tick_hz 480 --mode deadline --latency 0.01 [--who trained|expert|zero]

World: build_mjcf(spec) at the runtime's physics rate (4,800 Hz; trained at 2 kHz, contacts are time-constant
defined, so 8 ms ball-cup contacts span 38 steps), with two layout edits so the ABI's joint vector lines up: the stage
bodies come before the ball (qpos[0:3] = stage x / y / z) and three INERT padding slide joints with their own servos
fill ABI joints 4-6 (a separate 1 kg body far below the floor, no contact; it carries nothing, its command is 0). The
ball and the cup see the same pairs, air, integrator and launcher as the trainer. The launcher's draw uses a disjoint
stream (1,000,000 + seed); release at its exact time (the trainer quantized release to its 20 ms step).

Reflex (`LearnedR2Reflex`): NumPy MLP (no torch in the tick), a ring buffer fed only by the ABI's delivered tracker
samples, the trainer's observation function, the 50 Hz decision inside the tick (first tick at or after each 20 ms
mark, command re-sent every tick), the trainer's low-pass. Command: stage joint targets = the policy's target offset.
Force: the stand-in stage has no recorded actuator ceiling (it is a named stand-in, not the lab arm); the task reports
servo force peaks per axis (N) and the over-ceiling fraction as n/a. No clamp, bound or rate limit (D103).
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse, copy, json, re, sys, time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "runtime"))
from dyntrain import task as T                                   # noqa: E402
from dyntrain.scene import STAGE_HOME, build_mjcf                # noqa: E402
from dyntrain.vecenv import ACTION_ALPHA, ACT_SCALE, expert_r2   # noqa: E402
from jldyn.abi import C_Q, C_DQ, C_TAU, C_GRIP_Q, CMD_LEN, NJ, O_T, O_Q, O_DQ, ST_NEW, Reflex, samples   # noqa: E402

HOME = np.array(STAGE_HOME["r2"])


def runtime_xml(spec, dt):
    sp = copy.deepcopy(spec)
    sp.phys_dt = dt
    x = build_mjcf(sp)
    m = re.search(r'\s*<body name="ball".*?</body>', x, re.S)
    ball = m.group(0)
    x = x[:m.start()] + x[m.end():]
    pad = ('<body name="pad" pos="0 0 -5"><inertial pos="0 0 0" mass="1" diaginertia="1e-2 1e-2 1e-2"/>'
           '<joint name="p1" type="slide" axis="1 0 0"/><joint name="p2" type="slide" axis="0 1 0"/>'
           '<joint name="p3" type="slide" axis="0 0 1"/></body>')
    x = x.replace("</worldbody>", pad + ball + "\n  </worldbody>")
    acts = "".join(f'<position name="ap{i}" joint="p{i}" kp="400" kv="40"/>' for i in (1, 2, 3))
    x = x.replace("</actuator>", acts + "</actuator>")
    x = x.replace('<option ', '<option gravity="0 0 -9.81" ', 1) if 'gravity' not in x else x
    return x


class R2CatchTask:
    name = "r2-catch-stage"

    def __init__(self, spec, tick_hz):
        self.spec, self.tick_hz = spec, tick_hz
        self._m = {}

    def reset(self, seed, dt):
        sp = copy.deepcopy(self.spec)
        sp.phys_dt = dt
        self.sp = sp
        if dt not in self._m:
            m = mujoco.MjModel.from_xml_string(runtime_xml(self.spec, dt))
            # the pad body must not feel gravity (it is inert padding): gravcomp
            m.body_gravcomp[m.body("pad").id] = 1.0
            self._m[dt] = m
        m = self._m[dt]
        d = mujoco.MjData(m)
        self.m, self.d, self.dt = m, d, dt
        D = T.Draw(1_000_000 + seed)
        self.L = T.launcher_draw(sp, 1, D)
        R = T.dr_draw(sp, T.DR_FULL, 1, D, 0.0)
        self.ts = T.init_state(np, sp, 1, self.L, R, np.zeros(1))
        j = m.joint("ball").id
        self.bq, self.bv = m.jnt_qposadr[j], m.jnt_dofadr[j]
        assert self.bq == 6 and m.nu == 6, (self.bq, m.nu)
        self.ball_b = m.body("ball").id
        self.p0 = self.L["p"][0].copy()
        d.qpos[self.bq:self.bq + 3] = self.p0
        d.qpos[self.bq + 3:self.bq + 7] = [1, 0, 0, 0]
        mujoco.mj_forward(m, d)
        self.t_rel = float(self.L["t_rel"][0])
        self.released = False
        self.nj = int(round(1.0 / self.tick_hz / dt))
        self.buf = {k: [] for k in ("bp", "bv", "tp", "tv")}
        self.f_peak = np.zeros(3)
        self.n_steps = int(round((self.t_rel + float(self.L["limit"][0]) + 0.1) / dt))
        self.credit, self.done_t = 0.0, None
        self.seed, self.rec = seed, []
        return m, d

    def start_command(self):
        return np.zeros(CMD_LEN)

    def gripper_state(self):
        return 0.0, 0.0

    def fill_extra(self, obs):
        pass

    def ball_pos(self):
        return self.d.xpos[self.ball_b].copy()

    def pre_step(self, step, t):
        d = self.d
        if not self.released:
            if t >= self.t_rel:
                self.released = True
                d.qvel[self.bv:self.bv + 3] = self.L["v"][0]
                d.qvel[self.bv + 3:self.bv + 6] = self.L["w"][0]
                self.ts = {**self.ts, "released": np.ones(1, bool)}
            else:
                d.qpos[self.bq:self.bq + 3] = self.p0
                d.qpos[self.bq + 3:self.bq + 7] = [1, 0, 0, 0]
                d.qvel[self.bv:self.bv + 6] = 0

    def post_step(self, step, t):
        d = self.d
        self.buf["bp"].append(d.qpos[self.bq:self.bq + 3].copy())
        self.buf["bv"].append(d.qvel[self.bv:self.bv + 3].copy())
        self.buf["tp"].append(d.qpos[0:3] + HOME)
        self.buf["tv"].append(d.qvel[0:3].copy())
        self.f_peak = np.maximum(self.f_peak, np.abs(d.actuator_force[:3]))
        if getattr(self, "record", None) and step % self.nj == 0:
            self.rec.append(np.concatenate([[t + self.dt], d.qpos.copy()]))
        if len(self.buf["bp"]) == self.nj:
            if not self.ts["done"][0]:
                A = {k: np.array(v)[None] for k, v in self.buf.items()}
                self.ts, _, newly, credit = T.judge_and_reward(np, self.sp, self.ts, A["bp"], A["bv"], A["tp"], A["tv"],
                                                               np.zeros((1, 3)))
                if newly[0]:
                    self.credit, self.done_t = float(credit[0]), t
            self.buf = {k: [] for k in self.buf}

    def result(self):
        if getattr(self, "record", None):        # plates: qpos per tick (t, qpos[nq]) + the world MJCF, per seed
            os.makedirs(self.record, exist_ok=True)
            np.savez_compressed(os.path.join(self.record, f"seed{self.seed:04d}.npz"), t_qpos=np.array(self.rec),
                                credit=self.credit, done_t=-1.0 if self.done_t is None else self.done_t,
                                t_rel=self.t_rel)
            xp = os.path.join(self.record, "world.xml")
            if not os.path.exists(xp):
                open(xp, "w").write(runtime_xml(self.spec, self.dt))
        return dict(task=self.name, credit=self.credit, success=self.credit > 0, done_t=self.done_t,
                    force_peak_N=np.round(self.f_peak, 2).tolist(), over_ceiling=None)


def load_policy(run_dir):
    import torch
    man = json.load(open(os.path.join(run_dir, "manifest.json")))
    from dyntrain.spec import spec_from_dict
    spec = spec_from_dict(man["spec"])
    spec.act_delay = (0.0, 0.0)
    ck = torch.load(os.path.join(run_dir, "policy.pt"), map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    ws = sorted([k for k in sd if k.startswith("pi.") and k.endswith(".weight")], key=lambda k: int(k.split(".")[1]))
    W = [sd[k].numpy().astype(np.float64) for k in ws]
    b = [sd[k.replace("weight", "bias")].numpy().astype(np.float64) for k in ws]
    mean, var, _ = ck["norm"]
    return spec, W, b, np.asarray(mean, float), 1.0 / np.sqrt(np.asarray(var, float) + 1e-4), man.get("sha256", "")


class LearnedR2Reflex(Reflex):
    name = "py:learned-r2cup@1"

    def __init__(self, config):
        super().__init__(config)
        self.spec, self.W, self.b, self.mu, self.isd, self.sha = load_policy(config["run_dir"])
        self.scale = ACT_SCALE["r2"]
        self.B = T.buf_len(self.spec)
        self.reset(0)

    def reset(self, episode_seed):
        B = self.B
        self.ts = {"buf_tc": np.full((1, B), -1e3), "buf_td": np.full((1, B), 1e3), "buf_xyz": np.zeros((1, B, 3)),
                   "prev_a": np.zeros((1, 3))}
        self.k = 0
        self.next_dec = 0.0
        self.target = np.zeros(3)

    def _forward(self, o):
        h = np.clip((o - self.mu) * self.isd, -10, 10)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = W @ h + b
            if i < len(self.W) - 1:
                h = np.tanh(h)
        return h

    def _ingest(self, obs):
        for s in samples(obs):
            j = self.k % self.B
            self.ts["buf_tc"][0, j], self.ts["buf_td"][0, j] = s[0], s[1]
            self.ts["buf_xyz"][0, j] = s[2:5]
            self.k += 1

    def decide(self, obs, t):
        tp = (obs[O_Q:O_Q + 3] + HOME)[None]
        tv = obs[O_DQ:O_DQ + 3][None]
        o = T.observe(np, self.spec, self.ts, tp, tv, np.array([t]))[0]
        return self._forward(o)

    def tick(self, obs, cmd):
        self._ingest(obs)
        t = obs[O_T]
        if t + 1e-9 >= self.next_dec:
            self.next_dec += 1.0 / self.spec.policy_hz
            a = self.decide(obs, t)
            self.target = self.target + ACTION_ALPHA * (a * self.scale - self.target)
            self.ts["prev_a"] = a[None]
        cmd[:] = 0.0
        cmd[C_Q:C_Q + 3] = self.target
        return ST_NEW


class ExpertR2Reflex(LearnedR2Reflex):
    """The privileged scripted expert (reads the launcher's release state from the task: a teacher only)."""
    name = "py:expert-r2cup@1"

    def bind(self, task):
        self.task = task

    def reset(self, episode_seed):
        super().reset(episode_seed)
        self._a = None

    def decide(self, obs, t):
        if self._a is None:            # depends only on the release state: computed once per episode (first decision)
            class E:
                pass
            e = E(); e.ts = {"p0": self.task.L["p"], "v0": self.task.L["v"]}
            e.be = E(); e.be.home = HOME; e.spec = self.spec
            e.scale = self.scale
            self._a = expert_r2(e)[0]
        return self._a


class ZeroR2Reflex(LearnedR2Reflex):
    name = "py:zero-r2cup@1"

    def decide(self, obs, t):
        return np.zeros(3)


def main():
    from jldyn.host import Host, RunConfig
    from jldyn.tracker import PROFILES
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--tick_hz", type=float, default=480.0)
    ap.add_argument("--physics_hz", type=float, default=4800.0)
    ap.add_argument("--mode", default="deadline")
    ap.add_argument("--latency", type=float, default=0.0)
    ap.add_argument("--who", default="trained", help="trained | expert | zero")
    ap.add_argument("--out", default=None)
    ap.add_argument("--record", default=None, help="dir: per-seed qpos at the tick rate + world.xml (for plates)")
    a = ap.parse_args()
    cls = {"trained": LearnedR2Reflex, "expert": ExpertR2Reflex, "zero": ZeroR2Reflex}[a.who]
    rf = cls({"run_dir": a.run_dir})
    task = R2CatchTask(rf.spec, a.tick_hz)
    task.record = a.record
    if a.who == "expert":
        rf.bind(task)
    cfg = RunConfig(physics_hz=a.physics_hz, tick_hz=a.tick_hz, tracker=PROFILES["nominal"], mode=a.mode,
                    action_latency_s=a.latency)
    host = Host(task, rf, cfg)
    res, ns = [], []
    t0 = time.time()
    for s in range(a.seed0, a.seed0 + a.n):
        r = host.run(s)
        ns.append(r.pop("tick_ns"))
        res.append(r)
    ns = np.concatenate(ns) / 1e3
    F = np.array([r["force_peak_N"] for r in res])
    out = {"run": os.path.basename(os.path.abspath(a.run_dir)), "policy_sha256": rf.sha, "who": a.who,
           "reflex": rf.name, "episodes": len(res), "seeds": [a.seed0, a.seed0 + a.n - 1], "tick_hz": a.tick_hz,
           "physics_hz": a.physics_hz, "mode": a.mode, "action_latency_s": a.latency, "tracker": "nominal (P-4)",
           "mean_credit": round(float(np.mean([r["credit"] for r in res])), 4),
           "successes": int(sum(r["success"] for r in res)),
           "tick_p50_us": round(float(np.percentile(ns, 50)), 1), "tick_p99_us": round(float(np.percentile(ns, 99)), 1),
           "tick_max_us": round(float(ns.max()), 1), "budget_us": round(0.5e6 / a.tick_hz, 1),
           "overruns": int(sum(r["ticks"]["overruns"] for r in res)), "missed": int(sum(r["ticks"]["missed"] for r in res)),
           "ticks": int(sum(r["ticks"]["ticks"] for r in res)),
           "force_peak_N_p50": np.round(np.percentile(F, 50, 0), 2).tolist(),
           "force_peak_N_p99": np.round(np.percentile(F, 99, 0), 2).tolist(),
           "force_peak_N_max": np.round(F.max(0), 2).tolist(),
           "share_over_ceiling": None, "ceiling_note": "stand-in Cartesian stage: no recorded actuator ceiling",
           "wall_s": round(time.time() - t0, 1), "episodes_detail": res}
    path = a.out or os.path.join(a.run_dir, f"runtime_{a.who}_{int(a.tick_hz)}hz_{a.mode}_lat{int(a.latency * 1000)}.json")
    json.dump(out, open(path, "w"), indent=1, default=str)
    print("RUNTIME", json.dumps({k: v for k, v in out.items() if k != "episodes_detail"}))


if __name__ == "__main__":
    main()
