"""Paradigm 5, "Scripted + Jev": the scripted teacher with its edge-case handling WITHHELD (the mainline), plus an
async TypeSafe Jev supervisor that course-corrects what the mainline did not anticipate.

Harness wiring (no harness change): a scripted episode spec gets
    "hooks": ["learning.vla.jev.supervisor:make_hook"], "jev": {"mode": "mainline" | "jev", ...}
- on_start: the routine's ``run`` is wrapped (instance attribute). The restart pre-roll of chaos v2 (setup, before the
  policy clock) still runs the FULL teacher, as for every other policy; the withholding patches
  (learning/vla/jev/mainline_t1t2.py, mainline_t3.py) are applied when the policy clock starts.
- mode "mainline": the withheld teacher alone (the MAINLINE-ALONE rows). Nothing else changes.
- mode "jev": plus the supervisor:
  * monitor: every ``period_s`` of sim time (default 1/3 s), when no request is in flight, the robot's own cameras
    (top + both wrists, the frame the RTX annotator delivered last, i.e. one 30 Hz frame old) and its own sensors
    (gripper opening / effort / grasp flag per arm, arm moving or not, the routine's current caption = its stage) go to
    Jev (images as base64 JPEG assets). A decision is applied only once the sim clock has passed
    t_obs + the call's measured wall latency (latency-faithful: a slow sim does not get a free fast supervisor).
    Typed decisions: CONTINUE | PAUSE (hold the arm where it is until Jev says clear, then finish the same planned
    path at the contact speed caps) | ABORT_STAGE (stop this motion: the step fails, the routine's own failure path
    runs). Confidence gate: a PAUSE / ABORT needs ``k_confirm`` consecutive votes at probability >= its gate.
  * decision point: when the mainline returns without success (a withheld branch fired, or its own verdict failed),
    Jev picks RETRY_STAGE | REGRASP | REPLAN_TO_OBSERVED | WAIT_CLEAR | BACK_OFF | GIVE_UP from the same inputs plus
    the routine's failure reason; all but GIVE_UP: BACK_OFF (open grippers that hold nothing useful, up 5 cm, park:
    resume.back_off, the planner + executor of the routine) and the routine runs again from its own perception
    (RESET_TO_STAGE(0): every routine starts with its own park + observe); at most ``max_attempts`` attempts in total
    (the withheld teacher retry budget was 3). WAIT_CLEAR first holds still until Jev sees no hand (<= ``max_hold_s``).
Jev never reads simulator ground truth, chaos scenario definitions or the referee; only the robot's cameras + sensors
+ the routine's own captions / failure reasons. Any Jev error fails OPEN (CONTINUE).

Outputs in the episode dir: jev_events.json (film overlay: decisions with the exact images Jev saw, in jev_frames/),
jev_calls.jsonl (every call: latency, answers), and the row's hook_results["jev"] summary.
"""
from __future__ import annotations

import json
import logging
import os
import time
import types
from pathlib import Path

import numpy as np

from . import client as JC

log = logging.getLogger("vla.jev")

DEFAULTS = {
    "mode": "jev",
    "period_s": 1 / 3,          # monitor period, sim s
    "cams": ["top", "wrist_l", "wrist_r"],
    "max_side": 640,
    "pause_gate": 0.5,          # P(PAUSE) gate (training-split chaos-DR frames: hand phases 0.5-0.95, others <= 0.26)
    "abort_gate": 0.8,          # P(ABORT_STAGE) gate
    "hand_gate": 0.65,          # Noul "a person's hand in the work area" needed with a PAUSE (dev: 0.5 paused nominal P2 on h 0.6)
    "k_confirm": 2,             # consecutive gated ABORT votes before acting
    "k_pause": 1,               # consecutive gated PAUSE votes before holding (a false hold only costs time)
    "clear_k": 2,               # consecutive clear votes to resume
    "clear_gate": 0.3,          # a clear vote: P(PAUSE) < this and P(hand) < this
    "max_hold_s": 8.0,          # a pause never lasts longer (sim s)
    "accept_ids": ["door_topup", "T1.recentre_iterate", "B.recentre_iterate"],  # withheld post-motion checks Jev may judge inline (GO_ON = no correction needed)
    "accept_gate": 0.5,         # GO_ON is Jev's own choice (argmax of two)
    "max_attempts": 3,          # mainline attempts with motion (the withheld teacher's own retry budget was 3)
    "instant_s": 0.5,           # an attempt shorter than this (sim s) made no motion: a perception-only failure
    "max_look_again": 3,        # perception-only failures retried (each after a settle wait)
    "wide_m": 0.06,             # P4a look wider: the pick search square grows by this (dish half 8 cm -> 14 cm)
    "look_again_s": 2.0,        # the settle wait before looking again (sim s; and until no hand)
    "give_up_gate": 0.7,        # GIVE_UP only at P >= this; else the most likely other action (giving up never scores)
    "retry_tasks": ["P4a", "P1", "P2", "P7", "P4b", "P5", "P6"],  # not P4c: a retry after the door shut re-plans the push into the closed door (dev: 27 min per planner call)
    "save_continue_every": 6,   # also save the images of every n-th CONTINUE call (~every 2 s; film overlay)
    "film_label": None,
}

TASK_TEXT = {
    "P4a": "move the white ceramic ball (densetone) from its sample dish into the alumina boat",
    "P1": "take the item out of the open carton and put it in the dish",
    "P2": "weigh the ball: open the balance door, put the ball on the pan, close the door, read, take it back",
    "P7": "re-weigh the ball on the balance and carry it back to its dish",
    "P4b": "load the boat with the ball into the tube furnace (open the lift door, push the boat in)",
    "P4c": "close the furnace door and start the program",
    "P5": "unload the boat from the furnace (open the door, pull the boat out to the bench)",
    "P6": "measure the ball's temperature with the thermocouple probe",
}

MONITOR_Q = {
    "action": {"type": "choice", "instructions": (
        "You supervise a scripted two-arm lab robot doing `task`. It is now in `stage` (the robot's own caption) and its "
        "sensors read `sensors`. Images: `cameras.top` (fixed pole camera looking down at the bench), `cameras.wrist_l` / "
        "`cameras.wrist_r` (cameras on the robot's left / right gripper). The robot's own arms and grippers are dark grey "
        "metal. Decide what the robot should do right now."),
        "criteria": {
            "CONTINUE": "Nothing unexpected: no person's hand or arm near the robot or its path, and what the robot holds and "
                        "does matches its stage.",
            "PAUSE": "A person's hand or arm (skin or glove, not the robot's own grey arm) is inside the work area near the "
                     "robot's gripper or right in its path: the robot must hold still until it leaves.",
            "ABORT_STAGE": "The current motion can no longer succeed: the object the robot carries fell or was knocked out of "
                           "its gripper, or the object it is reaching for was moved away; stop and re-plan."}},
    "hand": {"type": "noul", "instructions": "A person's hand or arm (not the robot's own grey arms) is visible in `cameras.top` "
                                             "inside the bench work area."},
    # film overlay + logs only (no control use): where the hand is when Jev holds the arm (box adds ~0 ms)
    "hand_box": {"type": "box", "instructions": "the person's hand and forearm (skin or glove, not the robot's grey arms) in "
                                                "`cameras.top`"},
}

DECIDE_Q = {
    "next": {"type": "choice", "instructions": (
        "You supervise a scripted two-arm lab robot doing `task`. Its scripted program just stopped without success "
        "(`failure` is its own reason; `stage` its last caption; `history` what was tried already). Images: `cameras.top` "
        "(pole camera over the bench), `cameras.wrist_l` / `cameras.wrist_r` (gripper cameras). Choose the next action."),
        "criteria": {
            "RETRY_STAGE": "The objects are where the robot expects them and nothing is in the way: back off and repeat the task "
                           "from a fresh look.",
            "REGRASP": "The object slipped, dropped or was knocked out of the gripper but is still reachable on the bench or in "
                       "its dish/boat: back off and pick it up again.",
            "REPLAN_TO_OBSERVED": "The object or the target station was moved by someone: back off, look again and re-plan to "
                                  "where it is now.",
            "WAIT_CLEAR": "A person's hand or arm is still in the work area: wait until it leaves, then retry.",
            "GIVE_UP": "The task cannot be completed (the object is gone, fell off the bench, or retrying cannot help)."}},
    "hand": MONITOR_Q["hand"],
    "hand_box": MONITOR_Q["hand_box"],
}


_ACCEPT_TEXT = {
    "door_open": ("Its last stroke was meant to raise the furnace door fully; its own hand-travel check says the hand ended "
                  "about a centimetre lower than planned (`check`), and its program has no correction for that. Its next "
                  "step slides the boat into the furnace opening. Decide from the images whether the door is up enough for that.",
                  "The door is up and the furnace opening below it is open and clear: continue (the boat can go in).",
                  "The door visibly hangs down into the opening, or you cannot see the door or the opening: stop this "
                  "attempt as the program would."),
    "door_close": ("Its last stroke was meant to lower the furnace door shut; its own hand-travel check says the hand ended "
                   "about a centimetre short of the plan (`check`), and its program has no correction for that. "
                   "`sensors.furnace_door_lift_mm` is the furnace's own door lift sensor (0 = shut). Decide from the "
                   "images and that sensor whether the door is down.",
                   "The door is down: the door lift sensor reads within a few mm of shut, or the images show the door "
                   "covering the furnace opening. Continue.",
                   "The sensor reads the door well above shut, or a visible gap remains under the door: stop this attempt "
                   "as the program would."),
    "ball": ("Its open gripper is lowered around the white ball, ready to close. Its own gripper-camera check says the ball "
             "still sits slightly off the aim after one side-step (`check`), and its program has no further correction. "
             "Decide from the images (mainly the gripper cameras) whether closing the gripper now would grip the ball.",
             "The ball is between the two finger pads: closing now grips it. Close here.",
             "The ball is not between the pads, or a pad is on top of it, or you cannot see it: stop this attempt as the "
             "program would."),
}
ACCEPT_KIND = {"door_topup": "door", "T1.recentre_iterate": "ball", "B.recentre_iterate": "ball"}


def accept_kind(wid: str, reason: str) -> str:
    k = ACCEPT_KIND.get(wid, "door")
    if k == "door":  # the stroke's own label: "open the door: top up" / "close the door ...: top up"
        return "door_open" if str(reason).lstrip().lower().startswith("open") else "door_close"
    return k


def accept_q(kind: str) -> dict:
    lead, go, stop = _ACCEPT_TEXT[kind]
    return {"go_on": {"type": "choice", "instructions": (
        "You supervise a scripted two-arm lab robot doing `task`. " + lead + " Images: `cameras.top` (pole camera over the "
        "bench), `cameras.wrist_l` / `cameras.wrist_r` (gripper cameras)."), "criteria": {"GO_ON": go, "STOP": stop}}}


def make_hook(spec: dict):
    return JevSupervisor(spec)


class JevSupervisor:
    name = "jev"

    def __init__(self, spec: dict):
        self.spec = spec
        self.cfg = {**DEFAULTS, **(spec.get("jev") or {})}
        self.mode = self.cfg["mode"]
        self.task = spec.get("task")
        self.out = Path(spec.get("out") or ".")
        self.jev = JC.Jev() if self.mode == "jev" else None
        self.aj = JC.AsyncJev(self.jev) if self.jev is not None else None
        self.ctx = self.stask = self.ex = None
        self.withheld_ids: list[str] = []
        self.withheld_fired: list[dict] = []
        self.events: list[dict] = []       # film overlay (jev_events.json)
        self.calls: list[dict] = []        # every call (jev_calls.jsonl)
        self.attempts: list[dict] = []
        self.active = False                # policy clock running (after the pre-roll)
        self.t_first = None
        self.t_last_submit = -1e9
        self.pending: list = []            # (tag, res) received, waiting for the sim clock to pass t_obs + latency
        self.pause_votes = self.abort_votes = self.clear_votes = 0
        self.want_pause = False
        self.want_abort = ""
        self.paused_s = 0.0
        self.n_img = 0
        self.n_cont = 0
        self.bad_yaws: list[float] = []    # P4a retries: grasp yaws whose approach failed (rad)
        self.bad_spots: list = []          # P4a retries: place spots that failed
        self.wide = None                   # P4a look wider: (dish station, place station) once engaged
        self.stats = {"pauses": 0, "aborts": 0, "decisions": 0, "pause_s": 0.0, "pause_skipped_dual": 0,
                      "accept_asks": 0, "accepted": 0}

    # ------------------------------------------------------------------ hook interface
    def on_start(self, ctx, bench, stask) -> None:
        self.ctx, self.stask, self.bench = ctx, stask, bench
        if ctx.video is not None:
            ctx.video.title = self.cfg.get("film_label") or (
                f"{getattr(ctx.video, 'title', '').split(':')[0]}: Scripted mainline + Jev (TypeSafe, hosted, zero task training)"
                if self.mode == "jev" else
                f"{getattr(ctx.video, 'title', '').split(':')[0]}: Scripted mainline only (edge-case handling withheld)")
        orig_run = stask.run  # the bound method of the class

        def run(ex, *a, **k):
            if self.ctx.t0 is None:  # chaos v2 restart pre-roll (setup, not policy time): the full teacher, untouched
                return orig_run(ex, *a, **k)
            return self.supervised_run(orig_run, ex, *a, **k)

        stask.run = run

    def before_policy(self, ctx, ex, stask) -> dict:
        self.ex = ex
        return {}

    def on_frame(self, ctx, ex, t) -> str | None:
        if self.t_first is None:
            self.t_first = float(t)
        if self.mode != "jev" or not self.active:
            return None
        try:
            self._monitor(ex, float(t))
        except Exception as e:  # noqa: BLE001 - fail open
            log.warning("jev monitor error: %r", e)
        return None

    def after_policy(self, ctx, ex, stask) -> dict:
        self.active = False
        if self.aj is not None:
            self.aj.wait(5.0)
        self._save()
        lat = [c["latency_ms"] for c in self.calls if c.get("ok")]
        return {"paradigm": "scripted_mainline" if self.mode == "mainline" else "scripted_jev", "mode": self.mode,
                "withheld_applied": self.withheld_ids, "withheld_fired": self.withheld_fired, "attempts": self.attempts,
                "calls": len(self.calls), "errors": sum(1 for c in self.calls if not c.get("ok")),
                "latency_ms_p50": round(float(np.median(lat)), 1) if lat else None,
                "latency_ms_p95": round(float(np.percentile(lat, 95)), 1) if lat else None,
                "events": len(self.events), "box": _box(), **self.stats, "cfg": {k: v for k, v in self.cfg.items() if k != "film_label"}}

    # ------------------------------------------------------------------ withholding
    def report(self, wid: str, reason: str) -> None:
        t = float(self.ex.t) if self.ex is not None else None
        self.withheld_fired.append({"id": wid, "reason": str(reason)[:300], "t": t})
        log.info("withheld branch would fire: %s (%s)", wid, reason)

    def _withhold(self) -> None:
        if self.withheld_ids:
            return
        mods = []
        try:
            from . import mainline_t1t2 as M12
            mods.append(M12)
        except Exception as e:  # noqa: BLE001
            log.warning("mainline_t1t2 missing: %r", e)
        try:
            from . import mainline_t3 as M3
            mods.append(M3)
        except Exception as e:  # noqa: BLE001
            log.warning("mainline_t3 missing: %r", e)
        for M in mods:
            try:
                ids = M.withhold(self.task, self.stask, self.report) or []
                self.withheld_ids += list(ids)
            except ValueError:
                continue  # not this module's task
            except Exception as e:  # noqa: BLE001
                log.exception("withhold failed")
                self.withheld_ids.append(f"ERROR:{e!r}")

    # ------------------------------------------------------------------ the supervised run
    def supervised_run(self, orig_run, ex, *a, **k) -> dict:
        self.ex = ex
        # the withholding patches wrap / replace the routine's run (P4a: a single-pass copy; all: a safety net): they must
        # see the routine's own run, never this supervisor's wrapper (no recursion), and their result IS the mainline
        wrapper = self.stask.__dict__.pop("run", None)  # this supervisor's own wrapper (on_start)
        self._withhold()
        cur = self.stask.__dict__.get("run")
        if cur is not None:
            orig_run = cur
        if wrapper is not None:
            self.stask.run = wrapper
        if self.mode == "jev":
            self._wrap_executor(ex)
            if self.cfg.get("accept_ids"):
                g = getattr(self.stask, "_mainline_guard", None)
                if g is not None:
                    g.accept = self._accept  # T3 furnace checks
                self.stask._jev_accept = self._accept  # T1/T2 checks (mainline_t1t2)
        self.active = True
        verdict: dict = {}
        n = n_instant = 0
        while True:
            n += 1
            self.want_abort, self.abort_votes = "", 0
            t0 = float(ex.t)
            nf0 = len(self.withheld_fired)
            try:
                verdict = orig_run(ex, *a, **k) or {}
            except Exception as e:  # noqa: BLE001 - a crash of the mainline is a failed attempt
                log.exception("mainline attempt raised")
                verdict = {"success": False, "reason": f"mainline raised {e!r}"}
            att = {"n": n, "t0": round(t0, 3), "t1": round(float(ex.t), 3), "success": bool(verdict.get("success")),
                   "reason": _reason(verdict, self.stask)[:300], "withheld_fired": self.withheld_fired[nf0:]}
            self.attempts.append(att)
            # an attempt that ended before any motion (its own look found nothing to do) is a perception-only
            # failure: it does not use up a motion attempt, the next one waits until the scene has settled
            instant = float(ex.t) - t0 < float(self.cfg["instant_s"])
            n_instant += instant
            n_motion = n - n_instant
            if verdict.get("success") or self.mode != "jev" or n_motion >= int(self.cfg["max_attempts"]) \
                    or n_instant > int(self.cfg["max_look_again"]) or self.task not in self.cfg["retry_tasks"]:
                break
            act = self._decide(ex, verdict, att)
            att["jev_next"] = act
            if act["action"] == "GIVE_UP":
                break
            if act["action"] == "WAIT_CLEAR" or instant:
                att["waited_s"] = round(self._hold_until_clear(
                    ex, reason="wait for the hand to leave" if act["action"] == "WAIT_CLEAR" else "look again once the scene settles",
                    min_s=float(self.cfg["look_again_s"]) if instant else 0.0), 2)
            att["vary"] = self._vary(verdict, act, n_instant)
            self._back_off(ex)
        self.active = False
        verdict = dict(verdict)
        verdict["jev"] = {"mode": self.mode, "attempts": len(self.attempts)}
        return verdict

    def _vary(self, verdict: dict, act: dict | None = None, n_instant: int = 0) -> dict:
        """A retry never repeats the identical (deterministic) attempt: P4a approaches from another grasp yaw when the
        pick failed after its pre-grasp, and takes another free spot when the place failed. Read from the robot's own
        state (arm joints -> TCP yaw) and the routine's own notes; applied as instance-level filters on its candidate
        grasp yaws / perceived free spots (the routine's planner still checks everything).

        Look wider (P4a): when the dish is empty ("no densetone found at the pick station") and Jev says the object was
        moved / dropped (REPLAN_TO_OBSERVED / REGRASP), or a settled look-again still finds the dish empty, the pick
        search widens from the dish to the bench round it (+wide_m): the robot's own top-camera depth detections that
        rest on the table (centre at table + r, +-6 mm), never inside the boat's region."""
        out: dict = {}
        if self.task != "P4a":
            return out
        st = self.stask
        try:
            if "no densetone found at the pick station" in str(verdict.get("reason") or "") and self.wide is None and (
                    (act or {}).get("action") in ("REPLAN_TO_OBSERVED", "REGRASP") or n_instant >= 2):
                import dataclasses

                stn0 = st.stations["pick"]
                self.wide = (stn0, st.stations.get("place"))
                st.stations["pick"] = dataclasses.replace(stn0, half_size=float(stn0.half_size) + float(self.cfg["wide_m"]))
                out["look_wider_m"] = self.cfg["wide_m"]
                self._event(self.ex, "look wider", "object moved: search the bench round the dish", frames=None)
        except Exception as e:  # noqa: BLE001
            log.warning("look wider failed: %r", e)
            out["wide_error"] = repr(e)
        try:
            ev = list(getattr(st, "events", []) or [])
            k0 = max([i for i, e in enumerate(ev) if e.get("event") == "plan_task"], default=0)
            last = ev[k0:]
            side = verdict.get("arm")
            if side and any(e.get("event") == "pick_failed" for e in last) and any(
                    e.get("event") == "plan" and e.get("label") == "pre-grasp" for e in last):
                T = st.models[side].tcp_pose(np.asarray(getattr(self.bench.refresh(), side).q, float)).matrix
                yaw = float(np.arctan2(T[1, 0], T[0, 0]))
                self.bad_yaws.append(yaw)
                out["exclude_yaw_deg"] = round(float(np.degrees(yaw)), 1)
            pt = next((e for e in ev[k0:k0 + 1] if e.get("event") == "plan_task"), None)
            if pt is not None and any(e.get("event") == "place_failed" for e in last):
                self.bad_spots.append(np.asarray(pt["spot"], float))
                out["exclude_spot"] = pt["spot"]
            if not getattr(st, "_jev_vary", False):
                st._jev_vary = True
                o_gc, o_ot = st.grasp_candidates, st.observe_top

                def grasp_candidates(ball_c, yaws=None):
                    c = o_gc(ball_c, yaws)
                    keep = [(p_, y) for p_, y in c if all(abs((y - b + np.pi) % (2 * np.pi) - np.pi) > np.radians(10)
                                                          for b in self.bad_yaws)]
                    return keep or c

                def observe_top(*a, **k):
                    sc = o_ot(*a, **k)
                    if self.wide is not None and sc is not None:
                        sc.balls = [b for b in sc.balls if self._wide_ok(b, sc)]
                    if self.bad_spots and sc is not None and getattr(sc, "spots", None):
                        keep = [s_ for s_ in sc.spots if all(np.linalg.norm(np.asarray(s_["xy"], float)[:2] - b[:2]) > 0.006
                                                             for b in self.bad_spots)]
                        if keep:
                            sc.spots = keep
                    return sc

                st.grasp_candidates, st.observe_top = grasp_candidates, observe_top
        except Exception as e:  # noqa: BLE001 - fail open: a plain retry
            log.warning("vary failed: %r", e)
            out["error"] = repr(e)
        return out

    def _wide_ok(self, b, sc) -> bool:
        """Widened P4a search: a pick-station detection outside the dish counts only if it rests on the table and is
        not in the boat's region."""
        if b.extra.get("station") != "pick":
            return True
        stn0, plc = self.wide
        c = np.asarray(b.center, float)
        if np.max(np.abs(c[:2] - np.asarray(stn0.center[:2], float))) < stn0.half_size:
            return True
        if plc is not None and np.max(np.abs(c[:2] - np.asarray(plc.center[:2], float))) < plc.half_size + 0.02:
            return False
        pl = (getattr(sc, "planes", {}) or {}).get("pick")
        if pl is None:
            return False
        return abs(c[2] - (float(pl.z_at) + float(self.stask.r))) < 0.006

    def _back_off(self, ex) -> None:
        try:
            from lab_autonomy import resume

            moves = resume.back_off(self.stask, ex)
            self._event(ex, "back off", "open, up 5 cm, park", frames=None)
            self.attempts[-1]["back_off"] = [{k: m.get(k) for k in ("side", "move", "ok") if k in m} for m in moves][:12]
        except Exception as e:  # noqa: BLE001
            log.warning("back_off failed: %r", e)
            self.attempts[-1]["back_off"] = repr(e)

    # ------------------------------------------------------------------ inputs
    def _sensors(self) -> dict:
        st = self.bench.state
        out = {}
        for sd in ("left", "right"):
            a = getattr(st, sd)
            g = a.gripper
            out[f"{sd}_gripper_opening_mm"] = round(2e3 * float(g.position), 1)  # both fingers
            out[f"{sd}_gripper_effort"] = round(float(getattr(g, "effort", 0.0) or 0.0), 2)
            out[f"{sd}_gripper_closed_on_object"] = bool(getattr(g, "grasped", False))
            dq = np.asarray(getattr(a, "dq", np.zeros(6)), float)
            out[f"{sd}_arm_moving"] = bool(np.max(np.abs(dq)) > 0.02) if dq.size else False
        # strict JSON: an arm without a gripper reading gives NaN (P4c dev: HTTP 400 on every call with a NaN in it)
        return {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in out.items()}

    def _frames(self) -> dict:
        names = set(self.bench.cameras.names)
        out = {}
        for c in self.cfg["cams"]:
            if c in names:
                try:
                    out[c] = np.asarray(self.bench.cameras[c].read(encoding="raw").rgb)
                except Exception as e:  # noqa: BLE001
                    log.debug("camera %s: %r", c, e)
        return out

    def _request(self, ex, questions: dict, extra_state: dict | None = None) -> tuple[dict, dict, dict]:
        """-> (state, assets, jpeg bytes per cam). t_obs = the delivered frame's time (one 30 Hz frame old)."""
        frames = self._frames()
        assets, refs, jpg = {}, {}, {}
        for c, rgb in frames.items():
            a = JC.jpeg_asset(rgb, max_side=int(self.cfg["max_side"]))
            r = JC.new_ref(c)
            assets[r], refs[c] = a, r
            jpg[c] = a["data_base64"]
        caption = ""
        try:
            caption = (ex.capture.overlay or {}).get("caption", "") if ex.capture is not None else ""
        except Exception:  # noqa: BLE001
            pass
        state = {"task": TASK_TEXT.get(self.task, self.task), "stage": caption or "(starting)",
                 "sensors": self._sensors(), "cameras": refs, **(extra_state or {})}
        return state, assets, jpg

    # ------------------------------------------------------------------ monitor (async)
    def _monitor(self, ex, t: float) -> None:
        for tag, res in self.aj.poll():
            self.pending.append((tag, res))
        keep = []
        for tag, res in self.pending:
            if t >= tag["t_obs"] + res.get("latency_ms", 0.0) / 1000.0:
                self._apply(ex, tag, res, t)
            else:
                keep.append((tag, res))
        self.pending = keep
        if t - self.t_last_submit >= float(self.cfg["period_s"]) and not self.aj.busy() and not self.pending:
            state, assets, jpg = self._request(ex, MONITOR_Q)
            tag = {"kind": "monitor", "t_obs": t - 1 / 30, "t_submit": t, "jpg": jpg, "stage": state["stage"],
                   "sensors": state["sensors"]}
            if self.aj.submit(tag, state, MONITOR_Q, assets):
                self.t_last_submit = t

    def _apply(self, ex, tag: dict, res: dict, t: float) -> None:
        rec = {"kind": tag["kind"], "t_obs": round(tag["t_obs"], 3), "t_apply": round(t, 3), "ok": res.get("ok"),
               "latency_ms": round(res.get("latency_ms", 0.0), 1), "stage": tag.get("stage"), "sensors": tag.get("sensors")}
        if not res.get("ok"):
            rec["error"] = res.get("error")
            self.calls.append(rec)
            return
        ans = res.get("answers") or {}
        a = ans.get("action") or {}
        probs = a.get("probabilities") or {}
        choice = a.get("choice", "CONTINUE")
        hand = _noul(ans.get("hand"))
        hb = (ans.get("hand_box") or {}).get("box")
        hboxes = {"top": [{"label": "hand", "box_frac": hb, "score": (ans.get("hand_box") or {}).get("confidence")}]} \
            if hb and hand is not None and hand >= self.cfg["hand_gate"] else None
        rec.update(choice=choice, probs=probs, confidence=a.get("confidence"), hand=hand, usage=res.get("usage"),
                   hand_box=hb if hboxes else None)
        self.calls.append(rec)
        p_pause, p_abort = float(probs.get("PAUSE", 0.0)), float(probs.get("ABORT_STAGE", 0.0))
        gate_pause = p_pause >= self.cfg["pause_gate"] and (hand is None or hand >= self.cfg["hand_gate"])
        # resume only on clearly-clear votes (P(PAUSE) and hand both < clear_gate): an uncertain vote keeps the hold
        # (dev: a resume on hand 0.48 drove the arm into the still-parked hand)
        clear = p_pause < self.cfg["clear_gate"] and (hand is None or hand < self.cfg["clear_gate"])
        self.pause_votes = self.pause_votes + 1 if gate_pause else 0
        self.clear_votes = self.clear_votes + 1 if clear else 0
        self.abort_votes = self.abort_votes + 1 if p_abort >= self.cfg["abort_gate"] else 0
        k = int(self.cfg["k_confirm"])
        if not self.want_pause and self.pause_votes >= int(self.cfg["k_pause"]):
            self.want_pause = True
            self.stats["pauses"] += 1
            self._event(ex, "pause", "hand in the robot's path", frames=tag["jpg"], boxes=hboxes,
                        extra={"p": round(p_pause, 3), "hand": hand}, t=t)
        elif self.want_pause and self.clear_votes >= int(self.cfg["clear_k"]):
            self.want_pause = False
            self._event(ex, "resume", "path clear again", frames=tag["jpg"], extra={"p_pause": round(p_pause, 3), "hand": hand}, t=t)
        if not self.want_abort and self.abort_votes >= k:
            self.want_abort = "jev: abort stage (object lost or moved)"
            self.stats["aborts"] += 1
            self._event(ex, "abort stage", "object lost or moved", frames=tag["jpg"], extra={"p": round(p_abort, 3)}, t=t)
        elif choice == "CONTINUE":
            self.n_cont += 1
            ev = int(self.cfg.get("save_continue_every") or 0)
            if ev and self.n_cont % ev == 0:
                self._event(ex, "continue", "all as expected", frames=tag["jpg"], extra={"p": probs.get("CONTINUE")}, t=t)
        try:
            self.ctx.status = "policy running · Jev: " + ("HOLD (hand in path)" if self.want_pause else
                                                          "ABORT stage" if self.want_abort else "continue")
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ decision point (synchronous)
    def _decide(self, ex, verdict: dict, att: dict) -> dict:
        self.stats["decisions"] += 1
        hist = [{"attempt": x["n"], "result": "ok" if x["success"] else "failed", "reason": x["reason"][:120],
                 "jev_next": (x.get("jev_next") or {}).get("action")} for x in self.attempts[:-1]]
        q = dict(DECIDE_Q)
        if self.task == "P4a":
            q["ball"] = {"type": "box", "instructions": "the small white ceramic ball in `cameras.top`"}
        state, assets, jpg = self._request(ex, q, {"failure": att["reason"] or "the robot's own check failed",
                                                   "withheld_branch": [w["id"] for w in att["withheld_fired"]],
                                                   "history": hist})
        t_obs = float(ex.t) - 1 / 30
        res = self.jev.ask(state, q, assets)
        lat = float(res.get("latency_ms", 0.0)) / 1000.0
        ex.settle(max(lat, 1 / 30))  # the robot waits for the answer (sim clock = the call's wall latency)
        rec = {"kind": "decide", "t_obs": round(t_obs, 3), "t_apply": round(float(ex.t), 3), "ok": res.get("ok"),
               "latency_ms": round(res.get("latency_ms", 0.0), 1), "failure": att["reason"]}
        act = {"action": "RETRY_STAGE", "p": None, "why": "jev unavailable: fail open to one retry"}
        boxes = {}
        if res.get("ok"):
            ans = res.get("answers") or {}
            a = ans.get("next") or {}
            probs = a.get("probabilities") or {}
            ch = a.get("choice") or "RETRY_STAGE"
            p = float(probs.get(ch, a.get("confidence") or 0.0))
            if ch == "GIVE_UP" and p < float(self.cfg["give_up_gate"]):
                rest = {k: float(v) for k, v in probs.items() if k != "GIVE_UP"}
                ch = max(rest, key=rest.get) if rest else "RETRY_STAGE"
                p = rest.get(ch, 0.0)
            act = {"action": ch, "p": round(p, 3), "probs": probs, "hand": _noul(ans.get("hand"))}
            b = (ans.get("ball") or {}).get("box")
            if b:
                boxes.setdefault("top", []).append({"label": "ball", "box_frac": b, "score": (ans.get("ball") or {}).get("confidence")})
            hb = (ans.get("hand_box") or {}).get("box")
            if hb and act["hand"] is not None and act["hand"] >= self.cfg["hand_gate"]:
                boxes.setdefault("top", []).append({"label": "hand", "box_frac": hb, "score": (ans.get("hand_box") or {}).get("confidence")})
            rec.update(choice=ch, probs=probs, hand=act["hand"], boxes=boxes, usage=res.get("usage"))
        else:
            rec["error"] = res.get("error")
        self.calls.append(rec)
        why = {"RETRY_STAGE": "step failed, scene looks fine", "REGRASP": "object dropped, pick again",
               "REPLAN_TO_OBSERVED": "object moved, look again", "WAIT_CLEAR": "hand in work area, wait",
               "GIVE_UP": "cannot succeed, stop"}.get(act["action"], act["action"])
        self._event(ex, act["action"].lower().replace("_", " "), why, frames=jpg, boxes=boxes,
                    extra={"p": act.get("p"), "failure": att["reason"][:160]})
        return act

    def _accept(self, wid: str, reason: str, sensors: dict | None = None) -> bool:
        """Inline judgement (sync, latency-faithful) when the mainline's own post-motion check flags a branch it has no
        handling for (door_topup): Jev looks at the door; GO_ON (P >= accept_gate) continues as if the stroke had been
        complete (no corrective motion), else the attempt fails the mainline's way. Fails CLOSED."""
        if wid not in (self.cfg.get("accept_ids") or ()) or self.ex is None:
            return False
        ex = self.ex
        self.stats["accept_asks"] = self.stats.get("accept_asks", 0) + 1
        kind = accept_kind(wid, reason)
        q = accept_q(kind)
        state, assets, jpg = self._request(ex, q, {"check": reason[:200]})
        if sensors:  # extra readings the routine itself already takes (e.g. the furnace door lift sensor)
            state["sensors"] = {**(state.get("sensors") or {}), **sensors}
        t_obs = float(ex.t) - 1 / 30
        res = self.jev.ask(state, q, assets)
        ex.settle(max(float(res.get("latency_ms", 0.0)) / 1000.0, 1 / 30))
        ok, p = False, None
        if res.get("ok"):
            a = (res.get("answers") or {}).get("go_on") or {}
            probs = a.get("probabilities") or {}
            p = float(probs.get("GO_ON", 0.0))
            ok = a.get("choice") == "GO_ON" and p >= float(self.cfg["accept_gate"])
        self.calls.append({"kind": "accept", "id": wid, "t_obs": round(t_obs, 3), "t_apply": round(float(ex.t), 3),
                           "ok": res.get("ok"), "latency_ms": round(res.get("latency_ms", 0.0), 1), "p_go_on": p,
                           "go_on": ok, **({"sensors": sensors} if sensors else {}),
                           **({} if res.get("ok") else {"error": res.get("error")})})
        if ok:
            self.stats["accepted"] = self.stats.get("accepted", 0) + 1
        self._event(ex, "go on" if ok else "stop", {"door_open": "door up enough: no top-up needed", "door_close": "door down: no top-up needed",
                                                   "ball": "ball between the pads: close"}[kind]
                    if ok else {"door_open": "door not up enough", "door_close": "door not down", "ball": "ball not between the pads"}[kind],
                    frames=jpg, extra={"p": p, "check": reason[:160]})
        return ok

    def _hold_until_clear(self, ex, reason: str, min_s: float = 0.0) -> float:
        """Arms hold still (no command), Jev asked every period until no hand (sync, latency-faithful), <= max_hold_s;
        at least min_s (a look-again wait: whatever moved the object must have finished)."""
        t0 = float(ex.t)
        clear = 0
        self._event(ex, "wait", reason[:60], frames=None)
        while float(ex.t) - t0 < float(self.cfg["max_hold_s"]):
            state, assets, jpg = self._request(ex, {"hand": MONITOR_Q["hand"]})
            res = self.jev.ask(state, {"hand": MONITOR_Q["hand"]}, assets)
            ex.settle(max(float(self.cfg["period_s"]), float(res.get("latency_ms", 0.0)) / 1000.0))
            h = _noul((res.get("answers") or {}).get("hand")) if res.get("ok") else 0.0
            self.calls.append({"kind": "hold", "t_apply": round(float(ex.t), 3), "ok": res.get("ok"), "hand": h,
                               "latency_ms": round(res.get("latency_ms", 0.0), 1)})
            clear = clear + 1 if (h is None or h < self.cfg["clear_gate"]) else 0
            if clear >= int(self.cfg["clear_k"]) and float(ex.t) - t0 >= min_s:
                break
        held = float(ex.t) - t0
        self.stats["pause_s"] += held
        return held

    # ------------------------------------------------------------------ executor wrap: PAUSE / ABORT inside a motion
    def _wrap_executor(self, ex) -> None:
        if getattr(ex, "_jev_wrapped", False):
            return
        ex._jev_wrapped = True
        orig_follow, orig_many = ex.follow, ex.follow_many
        sup = self

        def follow(side, traj, *, timeout_pad: float = 2.0, on_frame=None):
            def of(f):
                why = on_frame(f) if on_frame is not None else None
                if why:
                    return why
                if sup.want_abort:
                    return sup.want_abort
                if sup.want_pause:
                    return "jev:pause"
                return None

            r = orig_follow(side, traj, timeout_pad=timeout_pad, on_frame=of)
            t_start = r.t_start
            rem = traj
            while not r.ok and r.reason == "jev:pause" and sup.active:
                done_rel = max(0.0, float(r.t_end) - float(r.t_start))
                held = sup._hold_in_motion(ex)
                rem = _remaining(rem, done_rel, np.asarray(getattr(sup.bench.refresh(), side).q, float))
                sup._event(ex, "resume", f"held {held:.1f} s, finish path", frames=None)
                if rem is None:
                    from lab_autonomy.executor import StepResult
                    r = StepResult(True, "", t_start, ex.t)
                    break
                r = orig_follow(side, rem, timeout_pad=timeout_pad + 1.0, on_frame=of)
            if not r.ok and r.reason == sup.want_abort and sup.want_abort:
                sup.want_abort, sup.abort_votes = "", 0  # consumed: this step fails, the routine's own failure path runs
            return r

        def follow_many(trajs, on_frame=None, *, grippers=None, timeout_pad: float = 2.0):
            def of(f):
                why = on_frame(f) if on_frame is not None else None
                if why:
                    return why
                if sup.want_abort:
                    return sup.want_abort
                if sup.want_pause:
                    sup.stats["pause_skipped_dual"] += 1  # a synchronized two-arm move is not split (no resume)
                return None

            r = orig_many(trajs, on_frame=of, grippers=grippers, timeout_pad=timeout_pad)
            if not r.ok and r.reason == sup.want_abort and sup.want_abort:
                sup.want_abort, sup.abort_votes = "", 0
            return r

        ex.follow, ex.follow_many = follow, follow_many

    def _hold_in_motion(self, ex) -> float:
        """The arm was stopped by a PAUSE: hold (frames keep stepping, the monitor keeps asking) until clear or the cap."""
        t0 = float(ex.t)
        while self.want_pause and float(ex.t) - t0 < float(self.cfg["max_hold_s"]) and self.active:
            ex.frame()
        if self.want_pause:
            self.want_pause = False
            self._event(ex, "resume", "hold cap reached", frames=None)
        held = float(ex.t) - t0
        self.stats["pause_s"] += held
        return held

    # ------------------------------------------------------------------ outputs
    def _event(self, ex, action: str, reason: str, *, frames: dict | None, boxes: dict | None = None,
               extra: dict | None = None, t: float | None = None) -> None:
        t = float(ex.t) if t is None else float(t)
        ev = {"t_sim": round(t, 3), "t_video": round(t - (self.t_first or 0.0), 3),
              "t_policy": round(t - (self.ctx.t0 or t), 3) if self.ctx is not None and self.ctx.t0 is not None else None,
              "action": action, "reason": reason, "frames": [], **(extra or {})}
        if frames:
            d = self.out / "jev_frames"
            try:
                d.mkdir(parents=True, exist_ok=True)
                import base64

                from PIL import Image
                import io

                for cam, b64 in frames.items():
                    self.n_img += 1
                    name = f"{self.n_img:04d}_{cam}.jpg"
                    raw = base64.b64decode(b64)
                    (d / name).write_bytes(raw)
                    w, h = Image.open(io.BytesIO(raw)).size
                    bx = []
                    for b in (boxes or {}).get(cam, []):
                        f = b["box_frac"]
                        bx.append({"label": b["label"], "xyxy": [round(f["left"] * w, 1), round(f["top"] * h, 1),
                                                                 round(f["right"] * w, 1), round(f["bottom"] * h, 1)],
                                   "score": b.get("score")})
                    ev["frames"].append({"cam": cam, "image": f"jev_frames/{name}", "size": [w, h], "boxes": bx})
            except Exception as e:  # noqa: BLE001
                log.warning("saving jev frames failed: %r", e)
        self.events.append(ev)

    def _save(self) -> None:
        try:
            self.out.mkdir(parents=True, exist_ok=True)
            (self.out / "jev_events.json").write_text(json.dumps(self.events, indent=1))
            with open(self.out / "jev_calls.jsonl", "w") as f:
                for c in self.calls:
                    f.write(json.dumps(c) + "\n")
        except Exception as e:  # noqa: BLE001
            log.warning("saving jev outputs failed: %r", e)


_BOX: dict = {}


def _box() -> dict:
    """Which machine ran the row (pairing is per box class: Tokyo L40S vs bench Blackwell): the launcher's ssh alias
    (JEV_BOX, set by jev_box.sh) or the hostname, and the GPU name."""
    if not _BOX:
        import socket
        import subprocess

        gpu = None
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                                 text=True, timeout=20).stdout.strip().splitlines()[0]
        except Exception:  # noqa: BLE001
            pass
        _BOX.update(host=os.environ.get("JEV_BOX") or socket.gethostname(), gpu=gpu)
    return dict(_BOX)


def _reason(verdict: dict, stask) -> str:
    """The routine's own failure reason: verdict["reason"] (T1/T2), else the failed step (T3 run_steps verdicts carry
    steps{name: {ok, reason}}), else its last failed step note (as the harness's robot_reason does)."""
    r = verdict.get("reason")
    if r:
        return str(r)
    steps = verdict.get("steps") or {}
    if isinstance(steps, dict):
        bad = [(k, v) for k, v in steps.items() if isinstance(v, dict) and not v.get("ok")]
        if bad:
            return f"{bad[-1][0]}: {bad[-1][1].get('reason')}"
    try:
        fails = [e for e in (getattr(stask, "events", None) or []) if e.get("ok") is False and e.get("reason")]
        if fails:
            return f"{fails[-1].get('name') or fails[-1].get('event')}: {fails[-1].get('reason')}"
    except Exception:  # noqa: BLE001
        pass
    return ""


def _noul(a) -> float | None:
    if not isinstance(a, dict):
        return None
    for k in ("value", "noul", "probability", "p"):
        if isinstance(a.get(k), (int, float)):
            return float(a[k])
    return None


def _remaining(traj, done_rel: float, q_now: np.ndarray):
    """The rest of a stopped trajectory's joint path from where the arm is, re-timed rest-to-rest at the contact caps
    (the same path, so its collision checks hold). None when < 1 mrad is left."""
    from lab_autonomy.transfer import CAPS, smooth_path_time

    tt = np.asarray(traj.times, float)
    P = np.asarray(traj.positions, float)
    rest = P[tt > done_rel + 1e-6]
    if len(rest) == 0 or float(np.max(np.abs(rest[-1] - q_now))) < 1e-3:
        return None
    path = np.vstack([q_now[None, :P.shape[1]], rest])
    return smooth_path_time(path, CAPS.vmax_slow, CAPS.amax_slow)
