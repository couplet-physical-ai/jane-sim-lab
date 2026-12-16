"""Jane (formerly "Crystallize", then "Rooster"): the L2 -> L3 loop on the bake-off harness (thread robo-novel). The L3 agent is the "crystallizer".

Layers (the operator's sketch, Nov 16 2026):
  L0  the executor / servo loop (unchanged, robots/lab_autonomy executor)
  L1  the fast layer: the scripted mainline (edge-case branches withheld, learning/vla/jev/mainline_*.py) PLUS a
      versioned *library* of crystallized skills: tiny distilled judges (calibrated networks / rules that give the same
      typed answers Jev gives) and typed reflexes (agent-written recovery code). No LLM, milliseconds per decision.
  L2  the agentic LLM layer: TypeSafe Jev (the frozen Scripted + Jev supervisor, learning/vla/jev/supervisor.py), asked
      only when L1 has no confident answer ("escalation").
  L3  offline, between rounds: an LLM agent mines the L2 log (every escalation: inputs, Jev's typed answer, the action,
      the outcome), writes / retrains library entries, verifies them in sim on training seeds and adopts them only
      when they do not regress (learning/novel/loop.py + the agent briefs in learning/novel/agents/).

This module is the runtime: an episode hook that subclasses the frozen JevSupervisor and puts the library in front of
every Jev question. Same inputs as Scripted + Jev (robot cameras, robot sensors, the routine's own captions, failure
reasons and its own instrument readings); never simulator ground truth, chaos definitions or the referee.

    "hooks": ["learning.novel.crystal:make_hook"],
    "jev": {"mode": "jev", ...frozen Jev cfg...},
    "crystal": {"library": "learning.novel.library.r0", "l2": "on" | "off", "log_frames": true}

l2 "on":  L1 first; a question L1 is not confident about goes to Jev (escalation). Round 0 with the empty library is
          exactly Scripted + Jev.
l2 "off": no LLM at all. L1's own best answer is used; where the library has nothing, the default is the mainline's own
          behaviour (no pause, accept = fail closed, decision point = give up).

Accounting (hook_results["crystal"]): every question by kind (monitor / accept / decide / hold) and by who answered
(l1 / l2), and the EDGE-CASE EVENTS (decision points, accept asks, pause onsets, abort onsets) by who resolved them.
"share handled without the LLM" = events resolved by L1 / all events.
"""
from __future__ import annotations

import base64
import importlib
import io
import json
import logging
import time
from collections import Counter
from pathlib import Path

import numpy as np

from learning.vla.jev import supervisor as S

log = logging.getLogger("novel.crystal")

CDEFAULTS = {
    "library": "learning.novel.library.r0",
    "l2": "on",
    "log_frames": True,       # save the downsampled frames of every L2 question (the L3 training data)
    "log_side": 256,          # max side of the logged JPEGs
    "log_l1_every": 6,        # also log every n-th L1 monitor answer (with frames) for audits / active learning
}


def make_hook(spec: dict):
    return CrystalSupervisor(spec)


class Library:
    """The empty library (round 0). A round's library subclasses this; every method returns None for "no answer"."""

    version = "r0"

    def __init__(self, sup: "CrystalSupervisor"):
        self.sup = sup

    # judges: same typed answers as the Jev questions they stand in for, plus "confident": bool
    def monitor(self, frames: dict, sensors: dict, stage: str) -> dict | None:
        """-> {"probs": {CONTINUE, PAUSE, ABORT_STAGE}, "hand": p, "confident": bool} or None."""
        return None

    def hold(self, frames: dict, sensors: dict, stage: str) -> dict | None:
        """Hand still in the work area? -> {"hand": p, "confident": bool} or None (default: monitor()'s hand)."""
        m = self.monitor(frames, sensors, stage)
        return None if m is None else {"hand": m.get("hand"), "confident": m.get("confident", False)}

    def accept(self, wid: str, reason: str, sensors: dict, frames: dict, stage: str) -> dict | None:
        """Inline check -> {"go_on": bool, "p": float, "confident": bool, "rule": str} or None."""
        return None

    def decide(self, task: str, verdict: dict, att: dict, history: list, sensors: dict, frames: dict, stage: str) -> dict | None:
        """Decision point -> {"action": RETRY_STAGE|REGRASP|REPLAN_TO_OBSERVED|WAIT_CLEAR|GIVE_UP, "confident": bool,
        "reflex": id, "run": optional callable(sup, ex) executed before the retry (a recovery motion)} or None."""
        return None

    def default_decide(self, task: str, verdict: dict, att: dict) -> dict:
        """L2 off and no reflex: the mainline's own behaviour."""
        return {"action": "GIVE_UP", "reflex": "default:give_up"}


def load_library(name: str, sup) -> Library:
    mod = importlib.import_module(name)
    return mod.make(sup) if hasattr(mod, "make") else Library(sup)


class CrystalSupervisor(S.JevSupervisor):
    name = "crystal"

    def __init__(self, spec: dict):
        spec = dict(spec)
        self.ccfg = {**CDEFAULTS, **(spec.get("crystal") or {})}
        jcfg = dict(spec.get("jev") or {})
        jcfg.setdefault("mode", "jev")
        # Jev client only when L2 may be asked; L2 off never builds a client (no key needed, no call possible)
        if self.ccfg["l2"] == "off":
            jcfg["mode"] = "jev_offline"
        spec["jev"] = jcfg
        super().__init__(spec)
        if self.ccfg["l2"] == "off":
            self.mode = "jev"  # the supervised loop runs (decision points, accept), but self.jev is None
            self.cfg["mode"] = "jev"
        self.lib = load_library(self.ccfg["library"], self)
        self.q = Counter()        # questions by f"{kind}:{l1|l2}"
        self.ev = Counter()       # edge-case events by f"{kind}:{l1|l2}"
        self.l1_ms: list[float] = []
        self.t_last_l1 = -1e9
        self.n_logged = 0
        self.n_l1_mon = 0

    # ------------------------------------------------------------------ helpers
    def _l2(self) -> bool:
        return self.ccfg["l2"] == "on" and self.jev is not None

    def _caption(self, ex) -> str:
        try:
            return (ex.capture.overlay or {}).get("caption", "") if ex.capture is not None else ""
        except Exception:  # noqa: BLE001
            return ""

    def _log_frames(self, frames: dict, tag: str) -> list[str]:
        """Downsampled JPEGs of the frames a question was asked on -> paths (crystal_frames/), the L3 dataset."""
        if not self.ccfg["log_frames"] or not frames:
            return []
        out = []
        try:
            from PIL import Image

            d = self.out / "crystal_frames"
            d.mkdir(parents=True, exist_ok=True)
            for cam, rgb in frames.items():
                im = Image.fromarray(np.asarray(rgb)[..., :3].astype(np.uint8))
                s = float(self.ccfg["log_side"]) / max(im.size)
                if s < 1:
                    im = im.resize((max(1, int(im.size[0] * s)), max(1, int(im.size[1] * s))))
                self.n_logged += 1
                name = f"{self.n_logged:05d}_{tag}_{cam}.jpg"
                im.save(d / name, quality=88)
                out.append(f"crystal_frames/{name}")
        except Exception as e:  # noqa: BLE001
            log.warning("crystal frame log failed: %r", e)
        return out

    def _timed(self, fn, *a, **k):
        t0 = time.perf_counter()
        try:
            r = fn(*a, **k)
        except Exception as e:  # noqa: BLE001 - a library error is "no answer"
            log.warning("library %s failed: %r", getattr(fn, "__name__", fn), e)
            r = None
        self.l1_ms.append(1e3 * (time.perf_counter() - t0))
        return r

    # ------------------------------------------------------------------ monitor
    def _monitor(self, ex, t: float) -> None:
        if self.aj is not None:
            for tag, res in self.aj.poll():
                self.pending.append((tag, res))
        keep = []
        for tag, res in self.pending:
            if t >= tag["t_obs"] + res.get("latency_ms", 0.0) / 1000.0:
                self._apply(ex, tag, res, t)
            else:
                keep.append((tag, res))
        self.pending = keep
        if t - self.t_last_submit < float(self.cfg["period_s"]) or (self.aj is not None and self.aj.busy()) or self.pending:
            return
        frames = self._frames()
        sensors = self._sensors()
        stage = self._caption(ex) or "(starting)"
        j = self._timed(self.lib.monitor, frames, sensors, stage)
        if j is not None and (j.get("confident") or not self._l2()):
            self.t_last_submit = t
            self.q["monitor:l1"] += 1
            self.n_l1_mon += 1
            probs = {k: float(v) for k, v in (j.get("probs") or {"CONTINUE": 1.0}).items()}
            ch = max(probs, key=probs.get)
            res = {"ok": True, "latency_ms": float(self.l1_ms[-1]),
                   "answers": {"action": {"choice": ch, "probabilities": probs, "confidence": probs[ch]},
                               "hand": {"value": j.get("hand")}}}
            every = int(self.ccfg["log_l1_every"] or 0)
            fr = self._log_frames(frames, "m1") if every and self.n_l1_mon % every == 0 else []
            tag = {"kind": "monitor", "src": "l1", "t_obs": t - 1 / 30, "t_submit": t, "jpg": None, "stage": stage,
                   "sensors": sensors, "log": fr}
            self._apply(ex, tag, res, t)
            return
        if not self._l2():  # L2 off and no library answer: nothing to ask (the mainline's own behaviour)
            self.t_last_submit = t
            return
        state, assets, jpg = self._request(ex, S.MONITOR_Q)
        fr = self._log_frames(frames, "m2")
        tag = {"kind": "monitor", "src": "l2", "t_obs": t - 1 / 30, "t_submit": t, "jpg": jpg, "stage": state["stage"],
               "sensors": state["sensors"], "log": fr, "l1": j}
        if self.aj.submit(tag, state, S.MONITOR_Q, assets):
            self.t_last_submit = t
            self.q["monitor:l2"] += 1

    def _apply(self, ex, tag: dict, res: dict, t: float) -> None:
        n0 = len(self.calls)
        was_pause, was_abort = self.want_pause, bool(self.want_abort)
        src = tag.get("src", "l2")
        if src == "l1" and tag.get("jpg") is None:
            tag = {**tag, "jpg": {}}
        super()._apply(ex, tag, res, t)
        if len(self.calls) > n0:
            self.calls[-1].update(src=src, log=tag.get("log") or [], **({"l1": tag["l1"]} if tag.get("l1") else {}))
        if self.want_pause and not was_pause:
            self.ev[f"pause:{src}"] += 1
        if self.want_abort and not was_abort:
            self.ev[f"abort:{src}"] += 1

    # ------------------------------------------------------------------ decision point
    def _decide(self, ex, verdict: dict, att: dict) -> dict:
        hist = [{"attempt": x["n"], "result": "ok" if x["success"] else "failed", "reason": x["reason"][:120],
                 "jev_next": (x.get("jev_next") or {}).get("action")} for x in self.attempts[:-1]]
        frames = self._frames()
        sensors = self._sensors()
        stage = self._caption(ex)
        r = self._timed(self.lib.decide, self.task, verdict, att, hist, sensors, frames, stage)
        if r is not None and (r.get("confident", True) or not self._l2()):
            self.stats["decisions"] += 1
            self.q["decide:l1"] += 1
            self.ev["decide:l1"] += 1
            act = {"action": r["action"], "p": r.get("p"), "reflex": r.get("reflex"), "src": "l1"}
            fr = self._log_frames(frames, "d1")
            self.calls.append({"kind": "decide", "src": "l1", "t_apply": round(float(ex.t), 3), "ok": True,
                               "failure": att["reason"], "choice": act["action"], "reflex": r.get("reflex"),
                               "latency_ms": round(self.l1_ms[-1], 2), "log": fr, "sensors": sensors, "stage": stage})
            self._event(ex, act["action"].lower().replace("_", " "), f"L1 reflex {r.get('reflex')}", frames=None,
                        extra={"failure": att["reason"][:160], "src": "l1"})
            # a reflex's recovery code runs AFTER the back-off (arms open, up, parked), right before the next attempt;
            # "pre" runs now (before the back-off), "skip_back_off" keeps the arms where they are
            if callable(r.get("pre")):
                self._run_reflex(r["pre"], ex, att, "reflex_pre")
            self._pending_reflex = (r.get("run"), att) if callable(r.get("run")) else None
            self._skip_back_off = bool(r.get("skip_back_off"))
            return act
        if not self._l2():
            d = self.lib.default_decide(self.task, verdict, att)
            self.ev["decide:l1"] += 1
            self.q["decide:l1"] += 1
            self.calls.append({"kind": "decide", "src": "l1", "t_apply": round(float(ex.t), 3), "ok": True,
                               "failure": att["reason"], "choice": d["action"], "reflex": d.get("reflex")})
            return {"action": d["action"], "p": None, "reflex": d.get("reflex"), "src": "l1"}
        self.q["decide:l2"] += 1
        self.ev["decide:l2"] += 1
        n0 = len(self.calls)
        act = super()._decide(ex, verdict, att)
        fr = self._log_frames(frames, "d2")
        if len(self.calls) > n0:
            self.calls[-1].update(src="l2", log=fr, sensors=sensors, stage=stage, history=hist,
                                  withheld=[w["id"] for w in att.get("withheld_fired") or []],
                                  **({"l1": r} if r else {}))
        act["src"] = "l2"
        return act

    def _run_reflex(self, fn, ex, att: dict, key: str) -> None:
        try:
            out = fn(self, ex)
            att[key] = out if isinstance(out, (dict, str, list, bool, int, float)) or out is None else str(out)
        except Exception as e:  # noqa: BLE001 - a broken reflex is a plain retry
            log.warning("reflex %s failed: %r", key, e)
            att[key] = f"error {e!r}"

    def _back_off(self, ex) -> None:
        if getattr(self, "_skip_back_off", False):
            self._skip_back_off = False
        else:
            super()._back_off(ex)
        pr = getattr(self, "_pending_reflex", None)
        self._pending_reflex = None
        if pr is not None:
            self._run_reflex(pr[0], ex, pr[1], "reflex_run")

    # ------------------------------------------------------------------ inline accept
    def _accept(self, wid: str, reason: str, sensors: dict | None = None) -> bool:
        if wid not in (self.cfg.get("accept_ids") or ()) or self.ex is None:
            return False
        ex = self.ex
        frames = self._frames()
        sens = {**self._sensors(), **(sensors or {})}
        stage = self._caption(ex)
        r = self._timed(self.lib.accept, wid, reason, sens, frames, stage)
        if r is not None and (r.get("confident", True) or not self._l2()):
            self.stats["accept_asks"] = self.stats.get("accept_asks", 0) + 1
            ok = bool(r.get("go_on"))
            if ok:
                self.stats["accepted"] = self.stats.get("accepted", 0) + 1
            self.q["accept:l1"] += 1
            self.ev["accept:l1"] += 1
            fr = self._log_frames(frames, "a1")
            self.calls.append({"kind": "accept", "src": "l1", "id": wid, "t_apply": round(float(ex.t), 3), "ok": True,
                               "go_on": ok, "p_go_on": r.get("p"), "rule": r.get("rule"), "check": reason[:200],
                               "latency_ms": round(self.l1_ms[-1], 2), "log": fr, "sensors": sens})
            if callable(r.get("run")):  # a corrective motion written by the L3 agent (e.g. a top-up), then go on
                try:
                    ok = bool(r["run"](self, ex)) and ok
                except Exception as e:  # noqa: BLE001
                    log.warning("accept reflex run failed: %r", e)
                    ok = False
            return ok
        if not self._l2():
            self.q["accept:l1"] += 1
            self.ev["accept:l1"] += 1
            self.calls.append({"kind": "accept", "src": "l1", "id": wid, "ok": True, "go_on": False, "rule": "default:fail_closed",
                               "check": reason[:200]})
            return False
        self.q["accept:l2"] += 1
        self.ev["accept:l2"] += 1
        n0 = len(self.calls)
        ok = super()._accept(wid, reason, sensors)
        fr = self._log_frames(frames, "a2")
        if len(self.calls) > n0:
            self.calls[-1].update(src="l2", log=fr, check=reason[:200], all_sensors=sens, stage=stage,
                                  **({"l1": r} if r else {}))
        return ok

    # ------------------------------------------------------------------ hold (wait until the hand leaves)
    def _hold_until_clear(self, ex, reason: str, min_s: float = 0.0) -> float:
        t0 = float(ex.t)
        clear = 0
        self._event(ex, "wait", reason[:60], frames=None)
        while float(ex.t) - t0 < float(self.cfg["max_hold_s"]):
            frames = self._frames()
            sensors = self._sensors()
            stage = self._caption(ex)
            j = self._timed(self.lib.hold, frames, sensors, stage)
            if j is not None and (j.get("confident") or not self._l2()):
                h = j.get("hand")
                ex.settle(float(self.cfg["period_s"]))
                self.q["hold:l1"] += 1
                self.calls.append({"kind": "hold", "src": "l1", "t_apply": round(float(ex.t), 3), "ok": True, "hand": h})
            elif self._l2():
                state, assets, jpg = self._request(ex, {"hand": S.MONITOR_Q["hand"]})
                res = self.jev.ask(state, {"hand": S.MONITOR_Q["hand"]}, assets)
                ex.settle(max(float(self.cfg["period_s"]), float(res.get("latency_ms", 0.0)) / 1000.0))
                h = S._noul((res.get("answers") or {}).get("hand")) if res.get("ok") else 0.0
                self.q["hold:l2"] += 1
                fr = self._log_frames(frames, "h2")
                self.calls.append({"kind": "hold", "src": "l2", "t_apply": round(float(ex.t), 3), "ok": res.get("ok"),
                                   "hand": h, "latency_ms": round(res.get("latency_ms", 0.0), 1), "log": fr,
                                   "sensors": sensors, "stage": stage, **({"l1": j} if j else {})})
            else:  # no judge, no LLM: wait out the minimum, then go
                ex.settle(float(self.cfg["period_s"]))
                h = 0.0
            clear = clear + 1 if (h is None or h < self.cfg["clear_gate"]) else 0
            if clear >= int(self.cfg["clear_k"]) and float(ex.t) - t0 >= min_s:
                break
        held = float(ex.t) - t0
        self.stats["pause_s"] += held
        return held

    # ------------------------------------------------------------------ outputs
    def after_policy(self, ctx, ex, stask) -> dict:
        for c in self.calls:
            c.setdefault("latency_ms", 0.0)
        out = super().after_policy(ctx, ex, stask)
        lat2 = [c["latency_ms"] for c in self.calls if c.get("ok") and c.get("src", "l2") == "l2"]
        out["latency_ms_p50"] = round(float(np.median(lat2)), 1) if lat2 else None
        out["latency_ms_p95"] = round(float(np.percentile(lat2, 95)), 1) if lat2 else None
        ev_l1 = sum(v for k, v in self.ev.items() if k.endswith(":l1"))
        ev_all = sum(self.ev.values())
        q_l2 = sum(v for k, v in self.q.items() if k.endswith(":l2"))
        out.update(paradigm="crystal", library=getattr(self.lib, "version", self.ccfg["library"]), l2=self.ccfg["l2"],
                   questions=dict(self.q), events=dict(self.ev), events_l1=ev_l1, events_all=ev_all,
                   llm_calls=q_l2, sim_s=round(float(ex.t) - float(self.ctx.t0 or 0.0), 2) if self.ctx else None,
                   l1_ms_p50=round(float(np.median(self.l1_ms)), 3) if self.l1_ms else None,
                   l1_ms_p95=round(float(np.percentile(self.l1_ms, 95)), 3) if self.l1_ms else None)
        return out
