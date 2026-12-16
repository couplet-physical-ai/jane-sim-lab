"""A trained R1 policy on the per-tick runtime (dyn/runtime, ABI v1): the world side (R1-trap on the recorded 6-joint lab
arm with the mounted blocker, the trainer's task.py judge) as a runtime task, and the policy exported as a reflex.

  python export/r1_runtime.py <run_dir> --n 200 --tick_hz 240 --mode deadline [--latency 0.01]

Reflex (`LearnedR1Reflex`): weights exported to plain NumPy (no torch in the tick), a sample buffer fed only by the
ABI's delivered tracker samples, the trainer's observation function (task.observe on a one-env buffer: same code,
same features), the 50 Hz decision period kept inside a 240 Hz tick (a decision on the first tick at or after each
20 ms mark; the command is re-sent every tick so a missed tick costs one tick, not a decision), the trainer's action
low-pass, and 3 damped-least-squares IK iterations to joint targets on its OWN MuJoCo model (never the world's).
No clamp, bound or rate limit (D103). The world physics runs at the runtime's 4,800 Hz (trained at 2 kHz; the contact
law is set by time constants, so both satisfy sim-fidelity's >= 8 / 16 steps per contact).
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # a reflex is single-threaded: BLAS thread
    os.environ.setdefault(_k, "1")                                          # pools stalled 256x256 matmuls to 59 ms p99
import argparse, copy, json, sys, time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "runtime"))
from dyntrain import task as T                                   # noqa: E402
from dyntrain.armenv import build_arm_xml, ik_blocker, Q_NOM, TABLE_Z, BLK_HZ, CEIL   # noqa: E402
from dyntrain.scene import STAGE_HOME                            # noqa: E402
from dyntrain.vecenv import ACTION_ALPHA, ACT_SCALE, expert_r1   # noqa: E402
from jldyn.abi import C_Q, C_DQ, C_TAU, C_GRIP_Q, CMD_LEN, NJ, O_T, O_Q, O_DQ, ST_NEW, Reflex, samples   # noqa: E402


def _model(spec, dt):
    sp = copy.deepcopy(spec)
    sp.phys_dt = dt
    return mujoco.MjModel.from_xml_string(build_arm_xml(sp))


def ready_q(m):
    d = mujoco.MjData(m)
    site = m.site("blk").id
    p = np.array([[STAGE_HOME["r1"][0], STAGE_HOME["r1"][1], TABLE_Z + BLK_HZ]])
    return ik_blocker(m, d, site, Q_NOM[None], p, iters=200)[0]


class R1TrapArmTask:
    """World + judge: launcher, ball hold / release, the trainer's judge (task.judge_and_reward on 1 env, run every
    tick over that tick's physics steps), motor torque peaks (servo + gravity load) vs the recorded ceilings."""
    name = "r1-trap-arm"

    def __init__(self, spec, tick_hz):
        self.spec, self.tick_hz = spec, tick_hz
        self._m = {}

    def reset(self, seed, dt):
        sp = copy.deepcopy(self.spec)
        sp.phys_dt = dt
        self.sp = sp
        if dt not in self._m:
            m = _model(self.spec, dt)
            self._m[dt] = (m, ready_q(m))
        m, q0 = self._m[dt]
        d = mujoco.MjData(m)
        self.m, self.d, self.dt, self.q0 = m, d, dt, q0
        D = T.Draw(1_000_000 + seed)
        self.L = T.launcher_draw(sp, 1, D)
        R = T.dr_draw(sp, T.DR_FULL, 1, D, 0.0)
        self.ts = T.init_state(np, sp, 1, self.L, R, np.zeros(1))
        j = m.joint("ball").id
        self.bq, self.bv = m.jnt_qposadr[j], m.jnt_dofadr[j]
        self.site = m.site("blk").id
        self.ball_b = m.body("ball").id
        d.qpos[:6] = q0
        d.ctrl[:6] = q0
        self.p0 = self.L["p"][0] + np.array([0, 0, TABLE_Z])
        d.qpos[self.bq:self.bq + 3] = self.p0
        d.qpos[self.bq + 3:self.bq + 7] = [1, 0, 0, 0]
        mujoco.mj_forward(m, d)
        self.t_rel = float(self.L["t_rel"][0])
        self.released = False
        self.nj = int(round(1.0 / (tick_hz := self.tick_hz) / dt))
        self.buf = {k: [] for k in ("bp", "bv", "tp", "tv")}
        self.tau_peak = np.zeros(6)
        self.n_steps = int(round((self.t_rel + sp.r1_limit + 0.1) / dt))
        self.credit, self.done_t = 0.0, None
        return m, d

    def start_command(self):
        c = np.zeros(CMD_LEN)
        c[C_Q:C_Q + NJ] = self.q0
        return c

    def gripper_state(self):
        return float(self.d.qpos[6]), float(self.d.qvel[6])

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
        z = np.array([0, 0, TABLE_Z])
        self.buf["bp"].append(d.qpos[self.bq:self.bq + 3] - z)
        self.buf["bv"].append(d.qvel[self.bv:self.bv + 3].copy())
        self.buf["tp"].append(d.site_xpos[self.site] - z - np.array([0, 0, BLK_HZ]))
        self.buf["tv"].append(np.zeros(3))
        self.tau_peak = np.maximum(self.tau_peak, np.abs(d.actuator_force[:6] + d.qfrc_gravcomp[:6]))
        if len(self.buf["bp"]) == self.nj:
            if not self.ts["done"][0]:
                A = {k: np.array(v)[None] for k, v in self.buf.items()}
                self.ts, _, newly, credit = T.judge_and_reward(np, self.sp, self.ts, A["bp"], A["bv"], A["tp"], A["tv"],
                                                               np.zeros((1, 2)))
                if newly[0]:
                    self.credit, self.done_t = float(credit[0]), t
            self.buf = {k: [] for k in self.buf}

    def result(self):
        return dict(task=self.name, credit=self.credit, success=self.credit > 0, done_t=self.done_t,
                    tau_peak=np.round(self.tau_peak, 2).tolist(),
                    over_ceiling=bool((self.tau_peak > CEIL).any()))


class LearnedR1Reflex(Reflex):
    name = "py:learned-r1@1"

    def __init__(self, config):
        super().__init__(config)
        import torch
        man = json.load(open(os.path.join(config["run_dir"], "manifest.json")))
        from dyntrain.spec import spec_from_dict
        self.spec = spec_from_dict(man["spec"])
        self.spec.act_delay = (0.0, 0.0)
        ck = torch.load(os.path.join(config["run_dir"], "policy.pt"), map_location="cpu", weights_only=False)
        sd = ck["state_dict"]
        ws = sorted([k for k in sd if k.startswith("pi.") and k.endswith(".weight")], key=lambda k: int(k.split(".")[1]))
        self.W = [sd[k].numpy().astype(np.float64) for k in ws]
        self.b = [sd[k.replace("weight", "bias")].numpy().astype(np.float64) for k in ws]
        mean, var, _ = ck["norm"]
        self.mu, self.isd = np.asarray(mean, float), 1.0 / np.sqrt(np.asarray(var, float) + 1e-4)
        self.sha = man.get("sha256", "")
        self.m = _model(self.spec, 0.0005)
        self.kd = mujoco.MjData(self.m)
        self.site = self.m.site("blk").id
        self.q0 = ready_q(self.m)
        self.home = np.array(STAGE_HOME["r1"])
        self.scale = ACT_SCALE["r1"]
        self.B = T.buf_len(self.spec)
        self.jp, self.jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        self.reset(0)

    def reset(self, episode_seed):
        B = self.B
        self.ts = {"buf_tc": np.full((1, B), -1e3), "buf_td": np.full((1, B), 1e3), "buf_xyz": np.zeros((1, B, 3)),
                   "prev_a": np.zeros((1, 2))}
        self.k = 0
        self.next_dec = 0.0
        self.target = np.zeros(2)
        self.qdes = self.q0.copy()

    def _forward(self, o):
        h = np.clip((o - self.mu) * self.isd, -10, 10)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = W @ h + b
            if i < len(self.W) - 1:
                h = np.tanh(h)
        return h

    def tick(self, obs, cmd):
        S = samples(obs)
        for s in S:                                   # copy the delivered samples into the ring (oldest overwritten)
            j = self.k % self.B
            self.ts["buf_tc"][0, j], self.ts["buf_td"][0, j] = s[0], s[1]
            self.ts["buf_xyz"][0, j] = s[2:5] - np.array([0, 0, TABLE_Z])
            self.k += 1
        t = obs[O_T]
        if t + 1e-9 >= self.next_dec:
            self.next_dec += 1.0 / self.spec.policy_hz
            d, m = self.kd, self.m
            d.qpos[:6] = obs[O_Q:O_Q + 6]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_jacSite(m, d, self.jp, self.jr, self.site)
            tp = (d.site_xpos[self.site] - np.array([0, 0, TABLE_Z + BLK_HZ]))[None]
            tv = (self.jp[:, :6] @ obs[O_DQ:O_DQ + 6])[None]
            o = T.observe(np, self.spec, self.ts, tp, tv, np.array([t]))[0]
            a = self._forward(o)
            self.target = self.target + ACTION_ALPHA * (a * self.scale - self.target)
            self.ts["prev_a"] = a[None]
            p = np.array([[self.home[0] + self.target[0], self.home[1] + self.target[1], TABLE_Z + BLK_HZ]])
            self.qdes = ik_blocker(m, d, self.site, self.qdes[None], p, iters=3)[0]
        cmd[C_Q:C_Q + NJ] = self.qdes
        cmd[C_DQ:C_DQ + NJ] = 0.0
        cmd[C_TAU:C_TAU + NJ] = 0.0
        cmd[C_GRIP_Q] = 0.0
        return ST_NEW


class ExpertR1Reflex(LearnedR1Reflex):
    """The privileged scripted expert through the same path (reads the launcher state from the task: a teacher only)."""
    name = "py:expert-r1@1"

    def bind(self, task):
        self.task = task

    def tick(self, obs, cmd):
        t = obs[O_T]
        if t + 1e-9 >= self.next_dec:
            self.next_dec += 1.0 / self.spec.policy_hz


            class E:
                pass
            e = E(); e.ts = {"p0": self.task.L["p"], "v0": self.task.L["v"]}
            e.be = E(); e.be.home = self.home; e.spec = self.spec; e.scale = self.scale
            a = expert_r1(e)[0]
            self.target = self.target + ACTION_ALPHA * (a * self.scale - self.target)
            p = np.array([[self.home[0] + self.target[0], self.home[1] + self.target[1], TABLE_Z + BLK_HZ]])
            self.qdes = ik_blocker(self.m, self.kd, self.site, self.qdes[None], p, iters=3)[0]
        cmd[C_Q:C_Q + NJ] = self.qdes
        cmd[C_DQ:C_DQ + NJ] = 0.0
        cmd[C_TAU:C_TAU + NJ] = 0.0
        cmd[C_GRIP_Q] = 0.0
        return ST_NEW


def main():
    from jldyn.host import Host, RunConfig
    from jldyn.tracker import PROFILES
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--tick_hz", type=float, default=240.0)
    ap.add_argument("--physics_hz", type=float, default=4800.0)
    ap.add_argument("--mode", default="deadline")
    ap.add_argument("--latency", type=float, default=0.0)
    ap.add_argument("--who", default="trained", help="trained | expert")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rf = (ExpertR1Reflex if a.who == "expert" else LearnedR1Reflex)({"run_dir": a.run_dir})
    task = R1TrapArmTask(rf.spec, a.tick_hz)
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
    out = {"run": os.path.basename(os.path.abspath(a.run_dir)), "policy_sha256": rf.sha, "who": a.who,
           "episodes": len(res), "seeds": [a.seed0, a.seed0 + a.n - 1], "tick_hz": a.tick_hz,
           "physics_hz": a.physics_hz, "mode": a.mode, "action_latency_s": a.latency, "tracker": "nominal (P-4)",
           "mean_credit": round(float(np.mean([r["credit"] for r in res])), 4),
           "successes": int(sum(r["success"] for r in res)),
           "tick_p50_us": round(float(np.percentile(ns, 50)), 1), "tick_p99_us": round(float(np.percentile(ns, 99)), 1),
           "tick_max_us": round(float(ns.max()), 1), "budget_us": round(0.5e6 / a.tick_hz, 1),
           "overruns": int(sum(r["ticks"]["overruns"] for r in res)), "missed": int(sum(r["ticks"]["missed"] for r in res)),
           "ticks": int(sum(r["ticks"]["ticks"] for r in res)),
           "tau_peak_p50": np.round(np.percentile([r["tau_peak"] for r in res], 50, 0), 2).tolist(),
           "tau_peak_max": np.round(np.max([r["tau_peak"] for r in res], 0), 2).tolist(),
           "share_over_ceiling": round(float(np.mean([r["over_ceiling"] for r in res])), 3),
           "share_successes_over_ceiling": round(float(np.mean([r["over_ceiling"] for r in res if r["success"]])), 3)
           if any(r["success"] for r in res) else None,
           "ceiling_Nm": CEIL.tolist(), "wall_s": round(time.time() - t0, 1), "episodes_detail": res}
    path = a.out or os.path.join(a.run_dir, f"runtime_{a.who}_{int(a.tick_hz)}hz_{a.mode}_lat{int(a.latency * 1000)}.json")
    json.dump(out, open(path, "w"), indent=1, default=str)
    print("RUNTIME", json.dumps({k: v for k, v in out.items() if k != "episodes_detail"}))


if __name__ == "__main__":
    main()
