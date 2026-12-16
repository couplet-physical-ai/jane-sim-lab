"""The bench's reference client of vla-policy/1 (spec: learning/vla/common/protocol.md): any model server as a lab policy.

    from learning.eval.vla_client import make_vla_policy
    pol = make_vla_policy("P4a", bench.description, url="ws://<ip>:8000/ws/<checkpoint>", checkpoint="<checkpoint>")
    pol.reset(seed=900003, episode="r1/P4a/nominal/900003")
    while running:
        if pol.needs_images():                     # only the frames the server will see are rendered
            obs = <observation with observation.images.{top,wrist_l,wrist_r}>
        a = pol.select_action(obs)                 # (14,) bench-order joint + finger_joint1 targets, one per 30 Hz frame
        bench.act(a); ex.frame()

* ``fps`` = 30: one action per executor frame. Rows arrive at the server's ``action_hz`` (a divisor of 30) and are
  interpolated linearly in joint space, landing on each row target at its last frame (the PraxisPolicy recipe).
* History: ``history`` rows at ``obs_hz``, newest = the frame of the calling tick; earlier rows are the frames at
  exactly k / obs_hz before it (a fixed grid relative to the call). The start of an episode repeats the first row.
* Actions: ``eef20`` -> learning/vla/common/rig20.py IK (link6 target from the TCP, restarts 4, seeded on the previous
  row's solution, 2pi-unwrapped), or ``joints14`` applied as given. No limits are added (controls layer, BRIEF).
* ``subtask``: the subtask the POLICY last reported (echo), starting at subtasks[0]. Never ground truth.
* Identity: the session's ``checkpoint_id`` / ``weights_sha256`` must equal the plan's id and /health's sha; every
  step reply is counted in ``served`` (episode.py turns a mismatch into an invalid row).

For a ``praxis-bridge/1`` server ``make_vla_policy`` returns learning.praxis.policy's LabPraxisPolicy unchanged (the
code path of every published Praxis number).
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "robots" / "vendor" / "openyam-bench", REPO / "robots"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from learning.vla.common.protocol import (EXECUTOR_HZ, IMAGE_SIZE, PROTOCOL, VIEW_CAMERAS, VIEWS, ProtocolError,  # noqa: E402
                                          checkpoint_of_url, frames_per_row, health_url, pack, unpack, validate_opened,
                                          validate_result)


def get_health(url: str, timeout: float = 10.0) -> dict:
    try:
        with urllib.request.urlopen(health_url(url), timeout=timeout) as r:
            return json.loads(r.read())
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def task_prompts(task: str) -> tuple[str, list[str]]:
    """(task prompt, ordered subtask list) from vla-data's shared bake-off table learning/vla/common/prompts.py (= the
    training data's strings). No fallback: a vla policy must see exactly the strings it was trained with."""
    from learning.vla.common import prompts as VP  # vla-data (bake-off)

    return VP.prompt(task), list(VP.subtasks(task))


def to_view(img: np.ndarray) -> np.ndarray:
    """The recorder's view geometry (learning/data/praxrec.to_view: centre-crop 16:10, PIL LANCZOS to 416x260)."""
    from learning.data.praxrec import to_view as _tv

    return _tv(img, IMAGE_SIZE)


class SimBlowup(RuntimeError):
    """The simulated robot's state is non-finite (a physics blow-up): a sim-internal error, infra (BAKEOFF §3)."""


class IKRunaway(RuntimeError):
    """BAKEOFF A10: the bench's IK (eef20 -> joints) commanded an arm joint more than ``IK_RUNAWAY_RAD`` from the
    chunk's seed within one chunk WHILE the rows up to there were solved (residual <= ``IK_CONVERGED_MM``) and the
    commanded tool motion stayed within the teacher's own (<= ``TEACHER_MAX_ROT_DEG_S`` / ``TEACHER_MAX_TRANS_M_S``):
    bench numerics, not the policy; the row is infra (re-run; invalid if it repeats). The same excursion on rows the
    arm cannot reach (``vla.unreachable``) or with tool motion faster than any teacher row (``vla.fast_command``) is
    the policy's command: recorded, executed as given, scored (A10 refinements)."""


# Thresholds from the teacher's own commanded joints in bakeoff_v1 (all 1,222 episodes; A10 evidence): the largest
# excursion inside any 8/16/24/32-row window is 3.16/4.71/4.91/4.91 rad (a P4a wrist spin) and the largest |q| 5.75 rad,
# so a per-chunk pi limit would flag teacher-like motion. A1's runaway added ~2pi per row (up to 47 rad). Flag: an
# excursion from the chunk seed > 2pi. Raw radians (not mod 2pi): the sim joint really turns. |q| > 3pi (cumulative
# turns) is infra only on an arm whose every commanded row so far was solved and teacher-like (else recorded: on cosmos
# dev #1 it came from the policy's own 79-90 deg-per-row tool rotations through the singular wrist). A single large row step at the singular
# home wrist (eef20 cannot carry j4/j6 there; A1's disclosed residual, <= ~pi) is recorded (max_row_step_rad).
IK_RUNAWAY_RAD = float(__import__("os").environ.get("VLA_IK_RUNAWAY_RAD", "6.2832"))
# cumulative wind-up (overseer, A10 freeze): |q| > 3pi on an arm whose every commanded row since the episode start was
# solved and teacher-like can only come from the IK's unwrapping: infra; otherwise recorded (vla.abs_q_events)
IK_ABS_Q_RAD = float(__import__("os").environ.get("VLA_IK_ABS_Q_RAD", "9.4248"))
# a row counts as solved when the IK's position residual is at most this (A1's runaway rows: 0.1 mm; the solver's own
# tolerance 0.1 mm); cosmos dev #1 on 7e5fc14: the flagged rows' targets left the arm's reach (wrist centre 0.70 ->
# 1.0 m from the shoulder; best of 64 random restarts 36-358 mm residual)
IK_CONVERGED_MM = float(__import__("os").environ.get("VLA_IK_CONVERGED_MM", "2.0"))
# numerics = a large excursion while the COMMANDED tool motion stays within the teacher's own: the fastest commanded row
# in bakeoff_v1 (all 1,222 episodes, both arms, 15 Hz rows) turns the tool 30.9 deg and moves it 113.8 mm, i.e.
# 463 deg/s and 1.71 m/s. Rows faster than that are the policy's command (cosmos dev #1 P5 900026: 79 / 90 deg per row
# through the singular wrist), executed as given.
TEACHER_MAX_ROT_DEG_S = 463.0
TEACHER_MAX_TRANS_M_S = 1.71
ARM_IDX = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]


def tool_rates(eef_prev: np.ndarray | None, rows: np.ndarray, hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Per row, per arm: commanded tool rotation (deg/s) and translation (m/s) from the row before (the first row: from
    ``eef_prev``, the last executed row / the FK of the seed at the first call)."""
    from learning.vla.common.rig20 import matrix_from_rot6d

    e = np.atleast_2d(np.asarray(rows, float))
    if eef_prev is not None:
        e = np.vstack([np.asarray(eef_prev, float).reshape(1, -1), e])
    rot, tr = np.zeros((len(e) - 1, 2)), np.zeros((len(e) - 1, 2))
    for k in range(2):
        R = matrix_from_rot6d(e[:, 10 * k + 3 : 10 * k + 9])
        c = np.einsum("nij,nij->n", R[:-1], R[1:])
        rot[:, k] = np.degrees(np.arccos(np.clip((c - 1) / 2, -1, 1))) * hz
        tr[:, k] = np.linalg.norm(np.diff(e[:, 10 * k : 10 * k + 3], axis=0), axis=1) * hz
    if eef_prev is None:  # no previous row: the first row has no rate
        rot, tr = np.vstack([np.zeros((1, 2)), rot]), np.vstack([np.zeros((1, 2)), tr])
    return rot, tr


class Conn:
    def __init__(self, url: str, timeout: float = 120.0):
        from websockets.sync.client import connect

        self.url, self.timeout = url, timeout
        self.ws = connect(url, open_timeout=timeout, max_size=512 * 1024 * 1024, close_timeout=5)

    def call(self, msg: dict) -> dict:
        self.ws.send(pack(msg))
        return unpack(self.ws.recv(timeout=self.timeout))

    def close(self) -> None:
        try:
            self.call({"op": "close"})
        except Exception:  # noqa: BLE001
            pass
        try:
            self.ws.close()
        except Exception:  # noqa: BLE001
            pass


@dataclass
class ChunkRecord:
    index: int
    tick: int
    rows: int
    executed: int
    action_hz: float
    space: str
    rtt_s: float
    timing: dict
    ik_err_mm: np.ndarray | None
    subtask: str | None
    served: tuple
    eef20: np.ndarray | None = None  # rig-frame rows as sent (eef20) or FK of the joints14 rows (logging)
    extra: dict = field(default_factory=dict)


class VLAPolicy:
    fps = EXECUTOR_HZ
    camera_names = [VIEW_CAMERAS[v] for v in VIEWS]

    def __init__(self, description, *, task: str, url: str, checkpoint: str | None = None, seed: int = 0, timeout: float = 120.0,
                 ik_restarts: int = 4, prompt: str | None = None, subtasks: list | None = None):
        from learning.vla.common.rig20 import Rig20

        self.task_id, self.url, self.seed, self.timeout, self.ik_restarts = task, url, int(seed), float(timeout), int(ik_restarts)
        self.rig = Rig20.from_description(description)
        self.names = list(description.state_names())
        self.health = get_health(url)
        self.checkpoint = checkpoint or checkpoint_of_url(url) or self.health.get("checkpoint_id")
        p, st = task_prompts(task)
        self.prompt, self.subtasks = prompt or p, list(subtasks if subtasks is not None else st)
        self.task = self.prompt
        self.conn: Conn | None = None
        self.on_call = None  # hook(call_index, record) after each reply, before its first row runs (chaos latency spikes)
        self._reset_state()

    # ------------------------------------------------------------------ lifecycle
    def _reset_state(self) -> None:
        self.session: dict = {}
        self.opened: dict = {}
        self.tick = 0
        self.queue: deque = deque()
        self.frames: dict = {}  # tick -> history row (images + state), only the ticks the server will see
        self.chunks: list[ChunkRecord] = []
        self.served: dict = {}
        self.last_target: np.ndarray | None = None
        self.prev_row_target: np.ndarray | None = None  # the commanded row before the last one (IK velocity seed)
        self.subtask = self.subtasks[0] if self.subtasks else ""
        self.subtask_log: list = []
        self.next_call = 0
        self.max_chunk_dq = self.max_row_step = self.max_abs_q = 0.0
        self.ik_runaway: dict | None = None
        self.unreachable: list = []  # A10: chunks whose large excursion came with targets out of the arm's reach
        self.fast_command: list = []  # A10: chunks whose large excursion came with tool motion faster than any teacher row
        self.last_eef: np.ndarray | None = None  # the last executed row (eef20), for the commanded tool rates
        self.clean_arm = [True, True]  # every commanded row so far solved and teacher-like, per arm (A10 wind-up test)
        self.abs_q_events: list = []  # |q| > 3pi with a non-clean history: recorded, not infra

    def reset(self, prompt: str | None = None, seed: int | None = None, episode: str = "") -> None:
        if prompt:
            self.prompt = self.task = prompt
        if seed is not None:
            self.seed = int(seed)
        self.close()
        self._reset_state()
        self.conn = Conn(self.url, self.timeout)
        o = self.conn.call({"op": "open", "protocol": PROTOCOL, "episode": episode, "seed": self.seed, "task_id": self.task_id,
                            "prompt": self.prompt, "subtasks": self.subtasks,
                            "meta": {"fps": EXECUTOR_HZ, "state_frame": "rig20", "views": list(VIEWS), "image_size": list(IMAGE_SIZE)}})
        self.opened = {k: v for k, v in o.items() if isinstance(v, (str, int, float, bool, dict, list, type(None)))}
        self.session = validate_opened(o)
        if self.checkpoint and self.session["checkpoint_id"] != self.checkpoint:
            raise RuntimeError(f"bridge session serves {self.session['checkpoint_id']}, planned {self.checkpoint}")
        self.fpr_obs = frames_per_row(self.session["obs_hz"])

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    @property
    def checkpoint_id(self) -> str | None:
        return self.session.get("checkpoint_id") or self.checkpoint

    # ------------------------------------------------------------------ observation
    def needed_ticks(self) -> set:
        """Ticks whose frames the next call will send (newest = the call tick)."""
        H = self.session.get("history", 1)
        return {self.next_call - k * self.fpr_obs for k in range(H) if self.next_call - k * self.fpr_obs >= 0}

    def needs_images(self) -> bool:
        return self.tick in self.needed_ticks()

    def _row(self, obs: dict) -> dict:
        st = np.asarray(obs["observation.state"], dtype=np.float64)
        j14 = self.rig.bench_to_joints14(st)[0]
        row = {v: to_view(obs[f"observation.images.{VIEW_CAMERAS[v]}"]) for v in VIEWS}
        row["state.joints14"] = j14.astype(np.float32)
        row["state.eef20"] = self.rig.joints14_to_eef20(j14)[0].astype(np.float32)
        row["t"] = self.tick / EXECUTOR_HZ
        return row

    def _stack(self) -> dict:
        H = self.session.get("history", 1)
        ticks = [max(self.next_call - k * self.fpr_obs, 0) for k in range(H)][::-1]  # oldest first; start repeats tick 0
        rows = [self.frames.get(t) or self.frames[min(self.frames, key=lambda x: abs(x - t))] for t in ticks]
        out = {k: np.stack([r[k] for r in rows]) for k in (*VIEWS, "state.eef20", "state.joints14")}
        out["t"] = np.asarray([r["t"] for r in rows], dtype=np.float64)
        return out

    # ------------------------------------------------------------------ the policy
    def select_action(self, obs: dict) -> np.ndarray:
        if self.conn is None:
            self.reset()
        if self.tick in self.needed_ticks():
            if not any(f"observation.images.{c}" in obs for c in self.camera_names):
                raise RuntimeError(f"tick {self.tick}: images needed (needs_images() was True) but the observation has none")
            self.frames[self.tick] = self._row(obs)
        if not self.queue:
            self._call(np.asarray(obs["observation.state"], dtype=np.float64))
        a = self.queue.popleft()
        self.last_target = a
        self.tick += 1
        return a

    def _call(self, state_bench: np.ndarray) -> None:
        if not np.all(np.isfinite(state_bench)):  # the sim's articulation blew up (e.g. openyam-bench#1): never sent
            raise SimBlowup(f"non-finite robot state at tick {self.tick}: {np.round(state_bench, 4).tolist()}")
        if self.tick != self.next_call:  # the schedule is exact: a call happens when the queue empties
            self.next_call = self.tick
        msg = {"op": "step", "obs": self._stack(), "prompt": self.prompt, "subtask": self.subtask,
               "subtask_index": self.subtasks.index(self.subtask) if self.subtask in self.subtasks else -1,
               "time_s": round(self.tick / EXECUTOR_HZ, 6), "call": len(self.chunks)}
        t0 = time.perf_counter()
        r = self.conn.call(msg)
        rtt = time.perf_counter() - t0
        if isinstance(r, dict) and r.get("ok"):  # identity of every reply, malformed ones included
            key = f"{r.get('checkpoint_id')}|{r.get('weights_sha256')}"
            self.served[key] = self.served.get(key, 0) + 1
        # raises ProtocolError: an error reply = infra (re-run); MalformedActions = re-run once, then a policy exception
        space, rows, hz = validate_result(r, self.session["action_hz"])
        n_rows = len(rows)
        n_exec = min(self.session["execute_rows"] or n_rows, n_rows)
        rows = rows[:n_exec]
        seed_bench = self.last_target if self.last_target is not None else state_bench  # continue from the command
        ik = None
        if space == "eef20":
            # rig20 branch-continuous IK (75a56ac, BAKEOFF Amendments A1): each row seeded on the velocity-extrapolated
            # previous row; across chunks the velocity comes from the last two commanded rows
            targets, ik = self.rig.eef20_to_bench_action(rows, seed_bench, restarts=self.ik_restarts,
                                                         prev_seed_state14_bench=self.prev_row_target)
            eef = rows
            # BAKEOFF A10 precursor check, before anything is executed: the commanded excursion from the seed
            j_seed = self.rig.bench_to_joints14(np.atleast_2d(seed_bench))[0]
            j_t = self.rig.bench_to_joints14(np.atleast_2d(targets))
            dq = np.abs(j_t[:, ARM_IDX] - j_seed[ARM_IDX])
            step = np.abs(np.diff(np.vstack([j_seed[ARM_IDX], j_t[:, ARM_IDX]]), axis=0))
            self.max_chunk_dq = max(getattr(self, "max_chunk_dq", 0.0), float(dq.max()))
            self.max_row_step = max(getattr(self, "max_row_step", 0.0), float(step.max()))
            absq = np.abs(j_t[:, ARM_IDX])
            self.max_abs_q = max(getattr(self, "max_abs_q", 0.0), float(absq.max()))  # recorded (cumulative turns), not flagged
            if self.last_eef is None:
                self.last_eef = np.asarray(self.rig.joints14_to_eef20(j_seed)[0], float)
            rot, tr = tool_rates(self.last_eef, rows, hz)
            ik_a = np.asarray(ik, float) if ik is not None else np.zeros((len(rows), 2))
            clean_rows = (ik_a <= IK_CONVERGED_MM) & (rot <= TEACHER_MAX_ROT_DEG_S) & (tr <= TEACHER_MAX_TRANS_M_S)  # (T, 2)
            # cumulative wind-up: the first row with |q| > 3pi; infra only if that arm's history up to it is clean
            wind = absq > IK_ABS_Q_RAD
            if wind.any() and not (dq > IK_RUNAWAY_RAD)[: int(np.argmax(wind.any(axis=1))) + 1].any():
                row_w = int(np.argmax(wind.any(axis=1)))
                jw = int(np.argmax(absq[row_w]))
                arm_w = 0 if ARM_IDX[jw] < 7 else 1
                hist_clean = self.clean_arm[arm_w] and bool(clean_rows[: row_w + 1, arm_w].all())
                recw = {"tick": self.tick, "chunk": len(self.chunks), "row": row_w, "joint": ARM_IDX[jw], "kind": "abs_q",
                        "rad": round(float(absq[row_w, jw]), 3), "history_clean": hist_clean,
                        "threshold_rad": IK_ABS_Q_RAD}
                if hist_clean:
                    recw.update({"seed_bench": np.round(np.asarray(seed_bench, float), 5).tolist(),
                                 "eef20": np.round(np.asarray(rows, float), 5).tolist()})
                    self.ik_runaway = recw
                    raise IKRunaway(f"ik_runaway: joint {ARM_IDX[jw]} wound up to |q| {recw['rad']:.2f} rad (> {IK_ABS_Q_RAD}) at row "
                                    f"{row_w} of chunk {len(self.chunks)} with every commanded row so far solved and teacher-like "
                                    f"(tick {self.tick})")
                if not any(e["joint"] == recw["joint"] for e in self.abs_q_events):
                    self.abs_q_events.append(recw)
            over = dq > IK_RUNAWAY_RAD
            if over.any():
                row_i = int(np.argmax(over.any(axis=1)))  # the first row past the threshold
                jj = int(np.argmax(dq[row_i]))
                arm = 0 if ARM_IDX[jj] < 7 else 1
                err_upto = np.asarray(ik, float)[: row_i + 1] if ik is not None else np.zeros((1, 2))
                solved = bool(float(err_upto[:, arm].max()) <= IK_CONVERGED_MM)
                rot_m, tr_m = float(rot[: row_i + 1, arm].max()), float(tr[: row_i + 1, arm].max())
                smooth = rot_m <= TEACHER_MAX_ROT_DEG_S and tr_m <= TEACHER_MAX_TRANS_M_S
                rec = {"tick": self.tick, "chunk": len(self.chunks), "row": row_i, "joint": ARM_IDX[jj], "kind": "excursion",
                       "rad": round(float(dq[row_i, jj]), 3), "max_excursion_rad": round(float(dq.max()), 3),
                       "max_step_rad": round(float(step.max()), 3), "max_abs_q_rad": round(float(absq.max()), 3),
                       "ik_err_mm_upto_row": round(float(err_upto[:, arm].max()), 2),
                       "ik_err_mm_max": round(float(np.max(ik)), 2) if ik is not None else None, "solved": solved,
                       "tool_rot_deg_s_upto_row": round(rot_m, 1), "tool_trans_m_s_upto_row": round(tr_m, 3), "teacher_like": smooth,
                       "thresholds": {"excursion_rad": IK_RUNAWAY_RAD, "converged_mm": IK_CONVERGED_MM,
                                      "teacher_rot_deg_s": TEACHER_MAX_ROT_DEG_S, "teacher_trans_m_s": TEACHER_MAX_TRANS_M_S}}
                if solved and smooth:  # bench numerics (A1 type): infra, with the chunk for the record
                    rec.update({"seed_bench": np.round(np.asarray(seed_bench, float), 5).tolist(),
                                "prev_bench": None if self.prev_row_target is None else np.round(np.asarray(self.prev_row_target, float), 5).tolist(),
                                "eef20": np.round(np.asarray(rows, float), 5).tolist(),
                                "ik_err_mm": np.round(np.asarray(ik, float), 2).tolist() if ik is not None else None})
                    self.ik_runaway = rec
                    raise IKRunaway(f"ik_runaway: commanded joint {ARM_IDX[jj]} excursion {rec['rad']:.2f} rad at row {row_i} of "
                                    f"chunk {len(self.chunks)} on solved rows (residual <= {rec['ik_err_mm_upto_row']} mm) with "
                                    f"teacher-like tool motion (<= {rot_m:.0f} deg/s, {tr_m:.2f} m/s; tick {self.tick}; limit {IK_RUNAWAY_RAD} rad)")
                # the policy's own command: out of reach, or tool motion faster than any teacher row; executed as given
                (self.unreachable if not solved else self.fast_command).append(rec)
            self.last_eef = np.asarray(rows, float)[-1].copy()
            for k in range(2):
                self.clean_arm[k] = self.clean_arm[k] and bool(clean_rows[:, k].all())
        else:
            # joints14 as given; the arm joints are unwrapped to the commanded seed (same pose, no 2pi jump)
            from learning.vla.common.rig20 import unwrap

            j = rows.copy()
            seed_j = self.rig.bench_to_joints14(seed_bench)[0]
            for k in (0, 7):
                prev = seed_j[k : k + 6]
                for i in range(len(j)):
                    j[i, k : k + 6] = prev = unwrap(j[i, k : k + 6], prev)
            targets = self.rig.joints14_to_bench(j)
            eef = self.rig.joints14_to_eef20(j)
        self.prev_row_target = (targets[-2] if len(targets) > 1 else seed_bench).copy()
        fpr = frames_per_row(hz)
        prev = seed_bench.copy()
        for i in range(len(targets)):
            for k in range(fpr):
                self.queue.append(prev + (targets[i] - prev) * ((k + 1) / fpr))
            prev = targets[i]
        if r.get("subtask"):
            if r["subtask"] != self.subtask:
                self.subtask_log.append({"tick": self.tick, "t": round(self.tick / EXECUTOR_HZ, 3), "subtask": r["subtask"]})
            self.subtask = str(r["subtask"])
        rec = ChunkRecord(index=len(self.chunks), tick=self.tick, rows=int(n_rows), executed=n_exec,
                          action_hz=hz, space=space, rtt_s=rtt, timing=dict(r.get("timing") or {}), ik_err_mm=ik,
                          subtask=r.get("subtask"), served=(r.get("checkpoint_id"), r.get("weights_sha256")),
                          eef20=np.asarray(eef, np.float32),
                          extra={"joints14": np.asarray(self.rig.bench_to_joints14(np.atleast_2d(targets)), np.float32)})
        self.chunks.append(rec)
        self.next_call = self.tick + n_exec * fpr
        # keep only the frames a later call can still use
        lo = self.next_call - (self.session.get("history", 1) - 1) * self.fpr_obs
        self.frames = {t: f for t, f in self.frames.items() if t >= min(lo, self.tick)}
        if self.on_call is not None:
            self.on_call(rec.index, rec)

    def summary(self) -> dict:
        rtt = [c.rtt_s for c in self.chunks]
        ik = [float(np.max(c.ik_err_mm)) for c in self.chunks if c.ik_err_mm is not None and np.size(c.ik_err_mm)]
        lat = None
        if rtt:
            from learning.vla.common.protocol import latency_ratio

            c0 = self.chunks[0]
            lat = latency_ratio(rtt[1:] or rtt, self.session.get("execute_rows", 0), c0.action_hz, c0.executed)
        return {"protocol": PROTOCOL, "session": self.opened, "calls": len(self.chunks), "served": dict(self.served),
                "action_space": sorted({c.space for c in self.chunks}), "action_hz": sorted({c.action_hz for c in self.chunks}),
                "rows": sorted({c.executed for c in self.chunks}), "rtt_mean_s": round(float(np.mean(rtt)), 4) if rtt else None,
                "latency": lat, "ik_err_mm_max": round(max(ik), 2) if ik else None, "subtasks_reported": self.subtask_log,
                "max_chunk_dq_rad": round(getattr(self, "max_chunk_dq", 0.0), 3), "max_row_step_rad": round(getattr(self, "max_row_step", 0.0), 3),
                "ik_runaway": getattr(self, "ik_runaway", None), "unreachable": list(getattr(self, "unreachable", []))[:20],
                "unreachable_chunks": len(getattr(self, "unreachable", [])),
                "fast_command": list(getattr(self, "fast_command", []))[:20], "fast_command_chunks": len(getattr(self, "fast_command", [])),
                "max_abs_q_rad": round(getattr(self, "max_abs_q", 0.0), 3), "abs_q_events": list(getattr(self, "abs_q_events", []))[:20],
                "history_clean": list(getattr(self, "clean_arm", [True, True])),
                "ik_recipe": f"rig20 branch-continuous, extrapolate {__import__('learning.vla.common.rig20', fromlist=['EXTRAPOLATE']).EXTRAPOLATE}, restarts {self.ik_restarts}",
                "infer_s_mean": round(float(np.mean([c.timing.get("infer_s", np.nan) for c in self.chunks])), 4) if self.chunks else None}


def make_vla_policy(task: str, description, *, url: str, checkpoint: str | None = None, seed: int = 0, **kw):
    """vla-policy/1 -> VLAPolicy; praxis-bridge/1 -> learning.praxis.policy.LabPraxisPolicy (unchanged Praxis path)."""
    h = get_health(url)
    proto = h.get("protocol")
    if proto == "praxis-bridge/1":
        from learning.praxis import policy as LP

        return LP.make_policy(task, description, url=url, seed=seed, mapping=kw.get("mapping", "primary"))
    if proto not in (PROTOCOL, None):
        raise ProtocolError(f"{url}: unknown protocol {proto!r}")
    return VLAPolicy(description, task=task, url=url, checkpoint=checkpoint, seed=seed, **{k: v for k, v in kw.items() if k != "mapping"})
