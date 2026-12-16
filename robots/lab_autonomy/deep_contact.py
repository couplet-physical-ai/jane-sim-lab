"""Deep FIRST contacts of the props (OPT-IN, off by default; MEASUREMENT ONLY): jane-hegemon R21's lane audit.

Why (jane-hegemon briefs/set-session3.md R21, Nov 28): on the GPU pipeline swept CCD engages only above ~2.6-3.1 mm of
motion per 480 Hz step and speculative CCD has no effect, so an approach faster than (pair distance = the sum of both
shapes' contact offsets) x 480 Hz is FIRST seen by PhysX already inside the other shape. A contact offset has a lower
bound (speed x 1/480 s) as well as R19's upper one (the clearance it works through); where both cannot hold, every run
is audited for deep first contacts. This module counts them, per episode, report-only.

With ``LAB_DEEP_CONTACT_AUDIT=1`` in the SERVER's environment:
- before play: PhysxContactReportAPI (threshold 0) on every rigid body that is not a robot arm link (the props, the
  setting's articulated parts), and ``/physics/disableContactProcessing`` False (as the contact trace and the wipe
  referee do). Reporting only: no schema that changes contact behaviour, nothing limited;
- after EVERY physics step: PhysX's contact report. A pair (two bodies, or a body and a static collider) that has
  contact points this step and had none the step before is a FIRST contact; its smallest point separation is its
  first depth. A first contact below DEEP_M (-0.5 mm) is FIRST-DEEP. A pair already in contact whose smallest
  separation crosses below DEEP_M (it was at or above it the step before) is a LATER-DEEP onset (Hegemon's 20:0xZ
  addition: a box-box edge-edge contact can take a wrong-signed normal, sink shallow for a few ticks, then switch to a
  face at -2.7 mm and throw the box; the kit is ~7,000 boxes). Robot-on-robot pairs are not prop pairs and are skipped;
  pairs are counted by kind: robot-prop, prop-prop, prop-setting (a prop on a static collider). NB the finger pads are
  compliant contacts (k 3e4 N/m per point): a firm squeeze presses a held part ~0.4 mm into a pad by design, so
  robot-prop later-deep onsets include squeezes past 0.5 mm; prop-prop / prop-setting ones have no such cause;
- answers op ``world.deep_contacts``: ``{"on": true, "v": 2, "steps", "first_contacts", "deep" (= first-deep),
  "deepest_mm", "deepest_pair", "later_deep", "later_deepest_mm", "later_deepest_pair", "by_kind": {kind: {first,
  first_deep, first_deepest_mm, later_deep, later_deepest_mm, deep_steps}}, "events": [[t_s, step, a, b, sep_mm], ...]
  (the first EVENTS_MAX first-deep ones), "later_events": [[t_s, step, a, b, sep_mm, prev_sep_mm], ...] (the first
  EVENTS_MAX later-deep onsets), "by_pair": {a|b: [n_first_deep, deepest_mm, n_later_deep, later_deepest_mm]},
  "cost_ms_per_step"}``; and logs one ``DEEP_CONTACT_AUDIT {json}`` line (the same summary without the lists,
  cumulative) every LOG_EVERY_STEPS physics steps, one ``DEEP_FIRST_CONTACT {json}`` line per first-deep event and one
  ``DEEP_LATER_CONTACT {json}`` line per later-deep onset (the first EVENTS_MAX of each), so the lane's box-side
  server-log digest carries them even when the episode client never asks.
v3 (jane-hegemon jh-l12-flagrule, the L12 lane rule "deep-contact FLAG vs INVALID", overseer 07:23Z Nov 29), same
switch, MEASUREMENT ONLY (nothing read but the contact report itself, plus USD geometry of the flagged pair at a flag):
- every pair-step is also checked for the rule's two halves, UNCAPPED counters: ``depth_steps`` (a pair below
  FLAG_DEPTH_M, -5 mm), ``drop_steps`` (a pair already in contact the step before whose smallest separation fell by
  more than FLAG_DROP_M, 3 mm, in one step), ``max_drop_mm`` / ``max_drop_pair``, ``min_sep_mm`` / ``min_sep_pair``
  (the deepest reading of any pair in any step), and per pair ``pair_min`` {a|b: [min_sep_mm, max_drop_mm]} for EVERY
  prop pair (not only the deep ones);
- a FLAG onset = a pair that is flagged this step (depth or drop) and was not the step before: ``flags`` (uncapped),
  by kind, and ``flag_events`` (the first FLAG_EVENTS_MAX) with what the lane rule needs to judge it: t, step, both
  bodies' FULL paths and the colliders of the deepest point, kind, sep / prev sep / drop, why (depth / drop), the
  contact normal and point of the deepest point (stage frame, PhysX's convention: from the second shape to the
  first), the point count, the implied closing speed of a first contact, the robot links touching each body that step
  (``touch``, ``held_by`` = a side with both fingers on it), the static side's oriented box (USD; static colliders never
  move) and the dynamic side's local bound half sizes (USD, its own frame), and the pair over the next WINDOW_S
  (``win``: min / end separation, steps in contact, largest drop), so the rule's +-0.1 s window can be judged; one
  ``DEEP_FLAG {json}`` log line per onset (the first FLAG_EVENTS_MAX).
- (Hegemon 08:15Z, overseer ruling, READ-OUT ONLY) the COMMANDED gripper torque: every server tick's ArmCommand
  ``gripper_torque`` per arm (Anvil ``gripper_feedforward_torque``: what the episode's gripper.command requests set, the
  controller's default otherwise), as ``gripper_cmd`` {side: {max_nm, max_t, ticks, ticks_over_3, ticks_over_7,
  first_over_3_t, first_over_7_t}} (3.0 N m = the vendor client's documented cap, 7.0 = the motor's peak). Nothing is
  limited or clamped: the plugin's on_tick only reads the commands the server already built.
With ``LAB_DEEP_CONTACT_AUDIT=1`` in the CLIENT's environment, learning/eval/episode.py asks once at the episode's end
and writes the answer into result.json ``deep_contact_audit`` (report-only: no score, no validity reads it).
Off (the default): nothing is touched, no setting, no schema, no per-step work; the op answers ``{"on": false}``.

``implied_mps`` of an event = |sep| x the physics rate: a lower bound of the pair's closing speed (it travelled at least
that far inside in one step; plus the pair distance it crossed unseen).
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

log = logging.getLogger("lab_robots.deep_contact")

OP = "world.deep_contacts"
ENV = "LAB_DEEP_CONTACT_AUDIT"
ARMS = ("/World/Bench/left_arm", "/World/Bench/right_arm")
DEEP_M = -0.0005
EVENTS_MAX = 50
LOG_EVERY_STEPS = 480
FLAG_DEPTH_M = -0.005       # v3: the lane rule's depth half (any pair below -5 mm)
FLAG_DROP_M = 0.003         # v3: its drop half (a pair in contact falling more than 3 mm in one step)
FLAG_EVENTS_MAX = 100       # v3: flag onsets kept with their evidence (the counters are uncapped)
WINDOW_S = 0.1              # v3: the rule's window after a flag onset (the pair followed this long)


def enabled(env=None) -> bool:
    return (os.environ if env is None else env).get(ENV) == "1"


def _v3(v) -> list | None:
    try:
        return [round(float(v[0]), 6), round(float(v[1]), 6), round(float(v[2]), 6)]
    except Exception:  # noqa: BLE001 - a point without the field (fake reports)
        return None


def _side(path: str) -> str | None:
    p = str(path)
    return "left" if "/left_arm/" in p + "/" else "right" if "/right_arm/" in p + "/" else None


def _short(path: str) -> str:
    """The last two path components (prop / collider names are unique enough to read; full paths are long)."""
    parts = [p for p in str(path).split("/") if p]
    return "/".join(parts[-2:]) if len(parts) >= 2 else str(path)


class DeepContactAudit:
    """First-contact depths of every prop pair, per physics step; a cumulative per-episode summary."""

    def __init__(self, be=None, hz: float | None = None, robot=(), props=None):
        self.be = be
        self.hz = hz
        self.robot: set[str] = set(robot)
        self.props: set[str] | None = set(props) if props is not None else None   # the reporting bodies (not the robot)
        self.prev: dict[tuple, float] = {}
        self.steps = 0
        self.first = 0
        self.deep = 0
        self.deepest = 0.0
        self.deepest_pair: list | None = None
        self.later = 0
        self.later_deepest = 0.0
        self.later_deepest_pair: list | None = None
        self.events: list = []
        self.later_events: list = []
        self.by_pair: dict[str, list] = {}
        self.by_kind: dict[str, dict] = {}
        self.cost_s = 0.0
        self.errors = 0
        self.prepared: dict = {}
        # v3 (the lane rule's FLAG halves; uncapped counters)
        self.flags = 0
        self.depth_steps = 0
        self.drop_steps = 0
        self.max_drop = 0.0
        self.max_drop_pair: list | None = None
        self.min_sep = 0.0
        self.min_sep_pair: list | None = None
        self.pair_min: dict[str, list] = {}
        self.flag_events: list = []
        self.flag_prev: set = set()
        self.windows: dict[tuple, list] = {}
        self.geom_errors = 0
        self._geom: dict = {}
        self.grip: dict[str, dict] = {}   # v3: the commanded gripper torque per arm (read-out only)

    # before play
    def prepare(self) -> None:
        from pxr import PhysxSchema, Usd, UsdPhysics

        st = self.be.stage
        for root in ARMS:
            r = st.GetPrimAtPath(root)
            if r.IsValid():
                self.robot |= {str(p.GetPath()) for p in Usd.PrimRange(r) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        added = bodies = 0
        self.props = set()
        for p in st.Traverse():
            if not p.HasAPI(UsdPhysics.RigidBodyAPI) or str(p.GetPath()) in self.robot:
                continue
            bodies += 1
            self.props.add(str(p.GetPath()))
            if not p.HasAPI(PhysxSchema.PhysxContactReportAPI):
                PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr().Set(0.0)
                added += 1
        import carb

        s = carb.settings.get_settings()
        before = s.get("/physics/disableContactProcessing")
        s.set_bool("/physics/disableContactProcessing", False)
        self.prepared = {"v": 2, "bodies": bodies, "report_api_added": added, "robot_links": len(self.robot),
                         "deep_mm": DEEP_M * 1e3, "disableContactProcessing_was": before}
        log.info("deep contact audit on: %s", self.prepared)

    def _hz(self) -> float:
        if self.hz:
            return float(self.hz)
        h = getattr(self.be, "physics_dt", None) or getattr(self.be, "dt", None)
        return 1.0 / float(h) if h else 480.0

    def _now(self) -> float:
        try:
            return float(self.be.now())
        except Exception:  # noqa: BLE001
            return float("nan")

    def step(self) -> None:
        """After each physics step: that step's contact report."""
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools

        t0 = time.perf_counter()
        headers, data = get_physx_simulation_interface().get_contact_report()
        self.add(headers or (), data, PhysicsSchemaTools.intToSdfPath)
        self.cost_s += time.perf_counter() - t0
        if self.steps % LOG_EVERY_STEPS == 0:
            log.info("DEEP_CONTACT_AUDIT %s", json.dumps(self.summary(events=False), separators=(",", ":")))

    def add(self, headers, data, to_path) -> None:
        """One step's report (pure: ``to_path`` maps the report's ints to paths)."""
        self.steps += 1
        cur: dict[tuple, float] = {}
        best: dict[tuple, tuple] = {}     # v3: the deepest point of each pair (header, point index, actor0, actor1, n)
        touch: dict[str, set] = {}        # v3: the robot links touching each body this step
        for hd in headers:
            n = int(hd.num_contact_data)
            if n <= 0:
                continue
            a0, a1 = str(to_path(hd.actor0)), str(to_path(hd.actor1))
            if self.props is not None and a0 not in self.props and a1 not in self.props:
                continue   # no prop on either side (robot on robot, robot on the setting): not a prop pair
            if a0 in self.robot and a1 in self.robot:
                continue
            key = (a0, a1) if a0 <= a1 else (a1, a0)
            o = int(hd.contact_data_offset)
            i_min = min(range(o, o + n), key=lambda i: float(data[i].separation))
            sep = float(data[i_min].separation)
            if key not in cur or sep < cur[key]:
                best[key] = (hd, i_min, a0, a1, n + (best[key][4] if key in best else 0))
            elif key in best:
                best[key] = (*best[key][:4], best[key][4] + n)
            cur[key] = min(sep, cur.get(key, sep))
            if a0 in self.robot or a1 in self.robot:
                r, p = (a0, a1) if a0 in self.robot else (a1, a0)
                touch.setdefault(p, set()).add(r)
        flagged_now: set = set()
        for key, sep in cur.items():
            self._flag_step(key, sep, best.get(key), touch, to_path, data, flagged_now)
        self._windows_step(cur)
        self.flag_prev = flagged_now
        for key, sep in cur.items():
            kind = self.kind(key)
            k = self.by_kind.setdefault(kind, {"first": 0, "first_deep": 0, "first_deepest_mm": 0.0, "later_deep": 0,
                                               "later_deepest_mm": 0.0, "deep_steps": 0})
            if sep < DEEP_M:
                k["deep_steps"] += 1
            prev = self.prev.get(key)
            a, b = _short(key[0]), _short(key[1])
            if prev is None:   # a FIRST contact
                self.first += 1
                k["first"] += 1
                if sep >= DEEP_M:
                    continue
                self.deep += 1
                k["first_deep"] += 1
                k["first_deepest_mm"] = min(k["first_deepest_mm"], round(sep * 1e3, 4))
                bp = self.by_pair.setdefault(f"{a}|{b}", [0, 0.0, 0, 0.0])
                bp[0] += 1
                bp[1] = min(bp[1], round(sep * 1e3, 4))
                if sep < self.deepest:
                    self.deepest, self.deepest_pair = sep, [a, b]
                if len(self.events) < EVENTS_MAX:
                    ev = [round(self._now(), 4), self.steps, a, b, round(sep * 1e3, 4)]
                    self.events.append(ev)
                    log.info("DEEP_FIRST_CONTACT %s", json.dumps({"t": ev[0], "step": ev[1], "a": a, "b": b, "kind": kind,
                                                                   "sep_mm": ev[4], "implied_mps": round(-sep * self._hz(), 3)},
                                                                  separators=(",", ":")))
                continue
            if sep >= DEEP_M:   # a persisting contact, not deep
                continue
            k["later_deepest_mm"] = min(k["later_deepest_mm"], round(sep * 1e3, 4))
            if sep < self.later_deepest:
                self.later_deepest, self.later_deepest_pair = sep, [a, b]
            bp = self.by_pair.setdefault(f"{a}|{b}", [0, 0.0, 0, 0.0])
            bp[3] = min(bp[3], round(sep * 1e3, 4))
            if prev < DEEP_M:   # already deep the step before: not a new onset
                continue
            self.later += 1
            k["later_deep"] += 1
            bp[2] += 1
            if len(self.later_events) < EVENTS_MAX:
                ev = [round(self._now(), 4), self.steps, a, b, round(sep * 1e3, 4), round(prev * 1e3, 4)]
                self.later_events.append(ev)
                log.info("DEEP_LATER_CONTACT %s", json.dumps({"t": ev[0], "step": ev[1], "a": a, "b": b, "kind": kind,
                                                               "sep_mm": ev[4], "prev_sep_mm": ev[5]}, separators=(",", ":")))
        self.prev = cur

    def grip_commands(self, commands, t: float | None = None) -> None:
        """One server tick's commands (side -> ArmCommand): the commanded gripper torque, read only."""
        for side, c in (commands or {}).items():
            tq = getattr(c, "gripper_torque", None)
            if tq is None:
                continue
            tq = abs(float(tq))
            t = self._now() if t is None else t
            g = self.grip.setdefault(str(side), {"max_nm": 0.0, "max_t": None, "ticks": 0, "ticks_over_3": 0,
                                                 "ticks_over_7": 0, "first_over_3_t": None, "first_over_7_t": None})
            g["ticks"] += 1
            if tq > g["max_nm"]:
                g["max_nm"], g["max_t"] = round(tq, 4), round(t, 4)
            for lim, k in ((3.0, "3"), (7.0, "7")):
                if tq > lim:
                    g[f"ticks_over_{k}"] += 1
                    if g[f"first_over_{k}_t"] is None:
                        g[f"first_over_{k}_t"] = round(t, 4)

    # v3: the lane rule's FLAG halves -------------------------------------------------------------------------
    def _flag_step(self, key, sep, best, touch, to_path, data, flagged_now: set) -> None:
        prev = self.prev.get(key)
        a, b = _short(key[0]), _short(key[1])
        name = f"{a}|{b}"
        drop = (prev - sep) if prev is not None else None
        pm = self.pair_min.get(name)
        if pm is None:
            pm = self.pair_min[name] = [round(sep * 1e3, 4), 0.0]
        pm[0] = min(pm[0], round(sep * 1e3, 4))
        if drop is not None and drop > 0:
            pm[1] = max(pm[1], round(drop * 1e3, 4))
        if sep < self.min_sep:
            self.min_sep, self.min_sep_pair = sep, [a, b]
        if drop is not None and drop > self.max_drop:
            self.max_drop, self.max_drop_pair = drop, [a, b]
        deep = sep < FLAG_DEPTH_M
        fell = drop is not None and drop > FLAG_DROP_M
        kind = self.kind(key)
        k = self.by_kind.setdefault(kind, {"first": 0, "first_deep": 0, "first_deepest_mm": 0.0, "later_deep": 0,
                                           "later_deepest_mm": 0.0, "deep_steps": 0})
        if deep:
            self.depth_steps += 1
            k["depth_steps"] = int(k.get("depth_steps") or 0) + 1
        if fell:
            self.drop_steps += 1
            k["drop_steps"] = int(k.get("drop_steps") or 0) + 1
        if not (deep or fell):
            return
        flagged_now.add(key)
        if key in self.flag_prev:   # still flagged since its onset: counted in the steps, not a new onset
            return
        self.flags += 1
        k["flags"] = int(k.get("flags") or 0) + 1
        if len(self.flag_events) >= FLAG_EVENTS_MAX:
            return
        rec = {"t": round(self._now(), 4), "step": self.steps, "a": key[0], "b": key[1], "kind": kind,
               "sep_mm": round(sep * 1e3, 4), "prev_sep_mm": round(prev * 1e3, 4) if prev is not None else None,
               "drop_mm": round(drop * 1e3, 4) if drop is not None else None,
               "why": "+".join(w for w, on in (("depth", deep), ("drop", fell)) if on), "first": prev is None}
        if prev is None:
            rec["implied_mps"] = round(-sep * self._hz(), 3)
        if best is not None:
            hd, i, a0, a1, npts = best
            rec["n_points"] = int(npts)
            rec["normal"] = _v3(getattr(data[i], "normal", None))
            rec["point"] = _v3(getattr(data[i], "position", None))
            rec["normal_from"] = a1   # PhysX: the normal points from the second shape to the first
            for side, attr in (("c0", "collider0"), ("c1", "collider1")):
                try:
                    c = getattr(hd, attr, None)
                    rec[side] = str(to_path(c)) if c is not None else None
                except Exception:  # noqa: BLE001
                    rec[side] = None
            rec["a0"], rec["a1"] = a0, a1
        tch = {}
        held = {}
        for body in key:
            if body in self.robot:
                continue
            sides: dict = {}
            for r in touch.get(body, ()):
                sd = _side(r)
                if sd:
                    sides.setdefault(sd, set()).add(r.rsplit("/", 1)[-1])
            if sides:
                tch[body] = {sd: sorted(v) for sd, v in sorted(sides.items())}
                hb = [sd for sd, v in sorted(sides.items()) if sum(1 for x in v if "finger" in x) >= 2]
                if hb:
                    held[body] = hb
        rec["touch"], rec["held_by"] = tch, held
        rec["robot_side"] = next((_side(x) for x in key if x in self.robot), None)
        self._geometry(rec, key)
        n_win = max(1, int(round(WINDOW_S * self._hz())))
        rec["win"] = {"steps": n_win, "min_sep_mm": rec["sep_mm"], "end_sep_mm": None, "contact_steps": 0,
                      "max_drop_mm": rec["drop_mm"] or 0.0, "done": False}
        old = self.windows.get(key)
        if old is not None:   # a new onset of the same pair inside its window: the old window ends here
            old[0]["win"].update(end_sep_mm=round(sep * 1e3, 4), done=True, cut_by_onset=self.steps)
        self.windows[key] = [rec, self.steps + n_win, sep]
        self.flag_events.append(rec)
        log.info("DEEP_FLAG %s", json.dumps({x: rec.get(x) for x in ("t", "step", "a", "b", "kind", "sep_mm", "prev_sep_mm",
                                                                     "drop_mm", "why", "normal", "held_by", "robot_side")},
                                            separators=(",", ":")))

    def _windows_step(self, cur: dict) -> None:
        for key, w in list(self.windows.items()):
            rec, until, last = w
            if rec["step"] == self.steps:
                continue   # the onset step itself
            win = rec["win"]
            sep = cur.get(key)
            if sep is not None:
                win["contact_steps"] += 1
                win["min_sep_mm"] = min(win["min_sep_mm"], round(sep * 1e3, 4))
                if last is not None and last - sep > 0:
                    win["max_drop_mm"] = max(win["max_drop_mm"], round((last - sep) * 1e3, 4))
            w[2] = sep
            if self.steps >= until:
                win["end_sep_mm"] = round(sep * 1e3, 4) if sep is not None else None
                win["done"] = True
                del self.windows[key]

    def _geometry(self, rec: dict, key: tuple) -> None:
        """USD geometry of a flagged pair (only at a flag onset): the static side's oriented box (stage frame; static
        colliders never move) and each dynamic body's local bound half sizes (its own frame). Read only; a failure is
        counted, never raised."""
        st = getattr(self.be, "stage", None) if self.be is not None else None
        if st is None:
            return
        for body in key:
            static = body not in self.robot and (self.props is None or body not in self.props)
            try:
                g = self._geom.get(body)
                if g is None:
                    g = self._geom[body] = _obb(st, body) if static else _local_half(st, body)
                if g:
                    rec.setdefault("static_box" if static else "local_half", {})[body] = g
            except Exception:  # noqa: BLE001 - geometry is evidence only
                self.geom_errors += 1

    def kind(self, key: tuple) -> str:
        if key[0] in self.robot or key[1] in self.robot:
            return "robot-prop"
        if self.props is not None and key[0] in self.props and key[1] in self.props:
            return "prop-prop"
        return "prop-setting"

    def summary(self, events: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {"on": True, "v": 2, "deep_mm": DEEP_M * 1e3, "steps": self.steps,
                               "first_contacts": self.first, "deep": self.deep,
                               "deepest_mm": round(self.deepest * 1e3, 4), "deepest_pair": self.deepest_pair,
                               "implied_mps_max": round(-self.deepest * self._hz(), 3),
                               "later_deep": self.later, "later_deepest_mm": round(self.later_deepest * 1e3, 4),
                               "later_deepest_pair": self.later_deepest_pair,
                               "by_kind": {k: dict(v) for k, v in sorted(self.by_kind.items())},
                               "cost_ms_per_step": round(1e3 * self.cost_s / max(self.steps, 1), 4)}
        if self.errors:
            out["errors"] = self.errors
        # v3: the lane rule's FLAG halves (uncapped counters; the onsets' evidence below)
        out.update({"v": 3, "flag_depth_mm": FLAG_DEPTH_M * 1e3, "flag_drop_mm": FLAG_DROP_M * 1e3, "flags": self.flags,
                    "depth_steps": self.depth_steps, "drop_steps": self.drop_steps,
                    "max_drop_mm": round(self.max_drop * 1e3, 4), "max_drop_pair": self.max_drop_pair,
                    "min_sep_mm": round(self.min_sep * 1e3, 4), "min_sep_pair": self.min_sep_pair,
                    "flag_events_kept": len(self.flag_events),
                    "gripper_cmd": {sd: dict(g) for sd, g in sorted(self.grip.items())}})
        if self.geom_errors:
            out["geom_errors"] = self.geom_errors
        if events:
            out["events"] = list(self.events)
            out["later_events"] = list(self.later_events)
            out["by_pair"] = dict(sorted(self.by_pair.items()))
            out["flag_events"] = [dict(r, win=dict(r["win"])) if isinstance(r.get("win"), dict) else dict(r)
                                  for r in self.flag_events]
            out["pair_min"] = dict(sorted(self.pair_min.items()))
        return out


def _obb(stage, path: str) -> dict | None:
    """The oriented box of a static collider (USD, stage frame): {center, axes (unit, world), half}."""
    from pxr import Usd, UsdGeom

    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        return None
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render,
                                                       UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide], useExtentsHint=False)
    rng = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
    if rng.IsEmpty():
        return None
    M = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    lo, hi = rng.GetMin(), rng.GetMax()
    mid = [(lo[i] + hi[i]) / 2 for i in range(3)]
    c = M.Transform(type(lo)(*mid))
    axes, half = [], []
    for i in range(3):
        r = M.GetRow(i)
        n = (r[0] ** 2 + r[1] ** 2 + r[2] ** 2) ** 0.5
        axes.append([round(r[j] / n, 6) for j in range(3)] if n > 0 else [0.0, 0.0, 0.0])
        half.append(round((hi[i] - lo[i]) / 2 * n, 6))
    return {"center": [round(c[j], 6) for j in range(3)], "axes": axes, "half": half}


def _local_half(stage, path: str) -> list | None:
    """A rigid body's local bound half sizes (its own frame, USD; the body's colliders and looks)."""
    from pxr import Usd, UsdGeom

    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        return None
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render,
                                                       UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide], useExtentsHint=False)
    rng = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
    if rng.IsEmpty():
        return None
    lo, hi = rng.GetMin(), rng.GetMax()
    return [round((hi[i] - lo[i]) / 2, 6) for i in range(3)]


def gate(be) -> DeepContactAudit | None:
    """serve_lab calls this when the stage opens: an audit only with LAB_DEEP_CONTACT_AUDIT=1, else None."""
    return DeepContactAudit(be) if enabled() else None


class DeepContactPlugin:
    """openyam_bench server plugin: the ``world.deep_contacts`` op (``{"on": false}`` when the audit is off)."""

    def __init__(self):
        self.server = None

    def start(self, server) -> None:
        self.server = server
        server.extra_ops[OP] = self._op

    def close(self) -> None:
        au = getattr(getattr(self.server, "backend", None), "_deep_audit", None) if self.server is not None else None
        if au is not None:
            log.info("DEEP_CONTACT_AUDIT %s", json.dumps(au.summary(events=False), separators=(",", ":")))

    def on_tick(self, server, state, commands) -> None:   # the per-step work runs inside the backend's tick
        au = getattr(getattr(server, "backend", None), "_deep_audit", None)
        if au is not None:   # v3 read-out: the commanded gripper torque per arm (nothing else; off: nothing)
            try:
                au.grip_commands(commands)
            except Exception:  # noqa: BLE001 - a reading never stops the server
                au.errors += 1

    async def _op(self, net, conn, **_):
        def go():
            au = getattr(self.server.backend, "_deep_audit", None) if self.server is not None else None
            if au is None:
                return {"on": False}
            s = au.summary()
            log.info("DEEP_CONTACT_AUDIT %s", json.dumps(au.summary(events=False), separators=(",", ":")))
            return s

        return await net._call(go)


def query(bench) -> dict:
    """Client side: one world.deep_contacts call through an openyam_bench client (the contact trace's pattern)."""
    return bench._l.run(bench.aio._t.request(OP))
