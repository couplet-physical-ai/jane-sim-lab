"""Resume-from-state for the scripted teacher: the correction oracle of the DAgger pipeline (learning/data/dagger).

A learned policy runs an episode until learning/data/dagger/monitor.py flags a failure or a near-failure; then this
module takes over from the bench exactly as the policy left it (any arm configuration, objects wherever they are):

    from lab_autonomy import resume as RS
    out = RS.resume("P2", stask, ex)      # {"ok", "stage", "stage_after_back_off", "steps", "reason", ...}

1. ``observe(task, stask, bench)``: the live ground truth the oracle may use (simulator state, never the policy's
   input): every arm's TCP / finger opening, the task object (ball / boat / probe), door lift or slide, power,
   readings taken, all in lab coordinates.
2. ``estimate_stage(task, w)`` (pure, unit-tested on recorded GT): which stage of the teacher's routine the bench is
   in, the global subtask step it maps to (learning/vla/common/vocab.TASK_SUBTASKS), and whether the routine can
   resume from there (``resumable``) or the episode is ``unrecoverable`` (with the reason).
3. ``back_off``: grippers that may hold something the next stage does not need open (a hand closed on nothing stays
   closed), every arm backs straight up 5 cm out of contact and parks at the routine's rest pose (an arm that holds
   the object keeps it, modelled as held).
4. The stage is estimated again after the back-off (the back-off can drop or settle things) and the routine's own
   methods run the remaining stages from there; where the routine perceives (pole / wrist cameras), it perceives again.
   A ``lost`` state is refused before any motion; a policy-only or unknown one is backed off and estimated again.

Controls layer only: no limits are added anywhere, the robots' models and the sim server are untouched. The routine
objects' start-of-run referee bookkeeping (P2/P7 ``bench_start``, P4b/P4c ``taught_refs``, P5 ``_frames0``) is never
re-taken here, so the score still measures station drift from the true episode start.
"""
from __future__ import annotations

import contextlib
import logging
import time
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

log = logging.getLogger("lab_autonomy.resume")

TASKS = ("P4a", "P1", "P2", "P7", "P4b", "P4c", "P5", "P6")

# ------------------------------------------------------------------------------------------------- thresholds (lab, m)
BALL_R = 0.014                 # densetone d25 (28 mm) radius; cfg densetone.diameter / 2 overrides live
HELD_DIST_M = 0.045            # object centre within this of a TCP (the pads hold a ball ~23 mm from the TCP point)
HELD_FINGER_SLACK_IN = 0.007   # finger (m per finger) down to r - 7 mm still counts as closed ON the ball
HELD_FINGER_SLACK_OUT = 0.003  # ... and up to r + 3 mm (pads touching, not yet squeezing)
FLOOR_Z_MAX = 0.30             # an object below this lab height is on the floor: lost
REST_TOL_Z = 0.010             # object resting on a surface: centre within 10 mm of surface + floor + r
DISH_INNER_R = 0.073           # sample_dish inner radius (CartonPick.score / Weigh.score)
DISH_WALL_Z = 0.030            # a ball higher than this above the dish base is not "in" it
BOAT_INNER_HALF = 0.046        # alumina boat: ball centre within +-46 mm of the boat centre (furnace_loop scores)
BOAT_FLOOR_DZ = 0.004          # boat floor above its base
BOAT_STAGING_TOL = 0.06        # boat counts as "on the staging spot" within 60 mm (Unload.score)
TABLE_REACH_M = 0.62           # a loose object farther than this from both arm bases (xy) is out of reach
DOOR_OPEN_MIN = 0.26           # furnace door lift: open enough to work in the mouth (LoadA.score uses > 0.26)
DOOR_SHUT_MAX = 0.004          # furnace door lift: shut (CloseB.score uses <= 0.004)
MOUTH_X = -2.12                # furnace: boat centre behind the door panel's inner face (lab x)
PUSHED_FRONT_X = -2.16         # P4c: boat front pushed at least this deep (teacher pushes to front -2.19; GT needs < -2.12)
BAL_DOOR_OPEN = -0.12          # balance draft door slide: open (Weigh: the door is re-opened when slide > -0.12)
BAL_DOOR_SHUT = -0.002         # balance draft door slide: shut (Weigh.score shut_tol_m)


@dataclass
class Stage:
    """``resumable``: the expert can take over here. ``lost``: the task cannot be completed from here by anyone (the
    monitor's ``unrecoverable`` failure). A stage can be neither: a normal policy-only intermediate (the boat in the
    policy's hand, the probe out of its clip) that the expert does not resume from (it would need the policy's grasp)."""
    task: str
    stage: str
    step: int | None = None       # global subtask step (vocab.TASK_SUBTASKS[task] index) the stage belongs to
    resumable: bool = True
    reason: str = ""
    held_by: str | None = None    # side holding the task object
    keep_held: bool = False       # the resume keeps the object in the hand (no gripper open during the back-off)
    lost: bool = False
    facts: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"task": self.task, "stage": self.stage, "step": self.step, "resumable": self.resumable, "lost": self.lost,
                "reason": self.reason, "held_by": self.held_by, "keep_held": self.keep_held, "facts": self.facts}


def _lost(task: str, reason: str, **facts) -> Stage:
    return Stage(task, "lost", None, False, reason, lost=True, facts=facts)


def _mid(task: str, stage: str, step: int | None, reason: str, held_by: str | None = None, **facts) -> Stage:
    """A policy-only intermediate: not lost, not resumable by the expert."""
    return Stage(task, stage, step, False, reason, held_by=held_by, facts=facts)


def _unknown(task: str, reason: str, **facts) -> Stage:
    return Stage(task, "unknown", None, False, reason, facts=facts)


# ------------------------------------------------------------------------------------------------- pure helpers
def _v(x):
    return None if x is None else np.asarray(x, float)


def held_by(w: dict, p, r: float = BALL_R) -> str | None:
    """The side whose TCP is within HELD_DIST_M of ``p`` with its fingers closed on an object of radius ``r``."""
    p = _v(p)
    if p is None:
        return None
    best = None
    for side, a in (w.get("arms") or {}).items():
        tcp, fq = _v(a.get("tcp")), a.get("finger")
        if tcp is None or fq is None:
            continue
        d = float(np.linalg.norm(tcp - p))
        closed = r - HELD_FINGER_SLACK_IN <= float(fq) <= r + HELD_FINGER_SLACK_OUT
        if d < HELD_DIST_M and (closed or a.get("grasped")) and (best is None or d < best[0]):
            best = (d, side)
    return None if best is None else best[1]


def in_dish(p, dish, r: float = BALL_R) -> bool:
    p, dish = _v(p), _v(dish)
    return bool(p is not None and dish is not None and np.hypot(*(p[:2] - dish[:2])) < DISH_INNER_R - r
                and p[2] < dish[2] + DISH_WALL_Z)


def in_boat(p, boat, r: float = BALL_R) -> bool:
    """Ball resting in the boat: inside its walls, on its floor (boat = the boat's floor centre)."""
    p, boat = _v(p), _v(boat)
    return bool(p is not None and boat is not None and np.all(np.abs(p[:2] - boat[:2]) < BOAT_INNER_HALF)
                and abs(p[2] - (boat[2] + r)) < REST_TOL_Z + BOAT_FLOOR_DZ)


def on_floor(p) -> bool:
    p = _v(p)
    return bool(p is not None and p[2] < FLOOR_Z_MAX)


def within_reach(p, bases: dict | None) -> bool:
    p = _v(p)
    if p is None:
        return False
    if not bases:
        return True
    return any(np.hypot(*(p[:2] - np.asarray(b, float)[:2])) < TABLE_REACH_M for b in bases.values())


# ------------------------------------------------------------------------------------------------- stage estimation
def estimate_stage(task: str, w: dict) -> Stage:
    """Which stage of the teacher's routine the bench is in (pure; ``w`` as ``observe`` returns it)."""
    fn = {"P4a": _est_p4a, "P1": _est_p1, "P2": _est_bal, "P7": _est_bal, "P4b": _est_p4b, "P4c": _est_p4c,
          "P5": _est_p5, "P6": _est_p6}.get(task)
    if fn is None:
        return _unknown(task, f"no resume for task {task}")
    try:
        return fn(task, w)
    except Exception as e:  # noqa: BLE001 - a missing fact = unknown state
        return _unknown(task, f"stage estimate failed: {e!r}")


def _est_p4a(task, w) -> Stage:
    r, b = float(w.get("r", BALL_R)), _v(w.get("ball"))
    if b is None:
        return _unknown(task, "no ball pose")
    f = {"ball": np.round(b, 4).tolist()}
    if on_floor(b):
        return _lost(task, "ball on the floor", **f)
    if in_boat(b, w.get("boat"), r):
        return Stage(task, "done", 2, facts=f)
    side = held_by(w, b, r)
    if side:
        return Stage(task, "carry", 1, held_by=side, keep_held=True, facts=f)
    if in_dish(b, w.get("dish"), r):
        return Stage(task, "pick", 0, facts=f)
    table = float(w.get("table_z", 0.865))
    if abs(b[2] - (table + r)) < REST_TOL_Z:
        if not within_reach(b, w.get("bases")):
            return _lost(task, "ball on the bench out of reach", **f)
        return Stage(task, "pick_loose", 0, facts=f)
    return _unknown(task, "ball neither in the dish, the boat, a hand nor resting on the bench (moving?)", **f)


def _est_p1(task, w) -> Stage:
    r = float(w.get("r", BALL_R))
    balls = {k: _v(p) for k, p in (w.get("carton_balls") or {}).items()}
    if not balls:
        return _unknown(task, "no carton balls")
    dish = w.get("dish")
    inside = sorted(k for k, p in balls.items() if in_dish(p, dish, r) and abs(p[2] - (_v(dish)[2] + 0.002 + r)) < REST_TOL_Z)
    near = {k: held_by(w, p, r) for k, p in balls.items()}
    near = {k: s for k, s in near.items() if s}
    held = {}  # per hand the ball nearest its TCP: the packed neighbours of the gripped ball sit within HELD_DIST_M too
    for side in sorted(set(near.values())):  # (GPU P1 s1: 'two balls held' for 3.7 s of a normal grasp and lift)
        tcp = _v(((w.get("arms") or {}).get(side) or {}).get("tcp"))
        ks = [k for k, s in near.items() if s == side]
        k = ks[0] if tcp is None else min(ks, key=lambda k_: float(np.linalg.norm(balls[k_] - tcp)))
        held[k] = side
    f = {"in_dish": inside, "held": held}
    if len(inside) > 1:
        return _lost(task, f"{len(inside)} balls in the dish", **f)
    if inside and not held:
        return Stage(task, "done", 3, facts=f)
    if len(held) > 1:
        return _mid(task, "two_held", 1, "two balls in the hands", **f)
    if held:
        k, side = next(iter(held.items()))
        if inside:
            return _mid(task, "second_ball", 3, "a ball already in the dish and another one in a hand", held_by=side, **f)
        if side != w.get("hand", "left"):
            return _mid(task, "eye_holds", 1, f"ball held by the {side} arm (the routine's hand is the {w.get('hand', 'left')} arm)", held_by=side, **f)
        return Stage(task, "place", 2, held_by=side, keep_held=True, facts={**f, "ball": k})
    return Stage(task, "pick", 0, facts=f)


def _est_bal(task, w) -> Stage:
    r, b = float(w.get("r", BALL_R)), _v(w.get("ball"))
    slide, read = w.get("door_slide"), bool(w.get("reading"))
    if b is None or slide is None:
        return _unknown(task, "no ball pose / door slide")
    f = {"ball": np.round(b, 4).tolist(), "door_slide": round(float(slide), 4), "reading": read, "on_pan": w.get("on_pan")}
    door_open, door_shut = slide < BAL_DOOR_OPEN, slide > BAL_DOOR_SHUT
    if on_floor(b):
        return _lost(task, "ball on the floor", **f)
    side = held_by(w, b, r)
    if side:
        if read:
            return _mid(task, "carry_to_dish", 5, "ball in a hand after the reading (no resume into the dish carry)", held_by=side, **f)
        if side != w.get("ball_arm", "right"):
            return _mid(task, "door_arm_holds", 1, f"ball held by the door arm ({side})", held_by=side, **f)
        if not door_open:
            return _mid(task, "held_door_shut", 1, "ball in the hand with the draft door not open", held_by=side, **f)
        return Stage(task, "onto_pan", 2, held_by=side, keep_held=True, facts=f)
    if w.get("on_pan"):
        return Stage(task, "pan_pick" if read else "read", 4 if read else 3, facts=f)
    if in_dish(b, w.get("dish"), r):
        if not read:
            return Stage(task, "open_pick", 1 if door_open else 0, facts=f)
        if door_shut:
            return Stage(task, "done", 7, facts=f)
        return Stage(task, "close", 6, facts=f)
    return _unknown(task, "ball neither in the dish, on the pan nor in the ball arm", **f)


def _boat_facts(w) -> dict:
    out = {}
    for k in ("boat", "ball", "door_lift", "power", "boat_yaw_deg"):
        v = w.get(k)
        out[k] = np.round(v, 4).tolist() if isinstance(v, (list, tuple, np.ndarray)) else v
    return out


def _boat_state(w) -> str:
    """'staging' (on the bench at the staging spot) | 'hearth' (in the furnace on the hearth) | 'held' | 'floor' |
    'other'. Lab coordinates; geometry from the task config (w['staging'], w['hearth_z'], w['surface_z'])."""
    b = _v(w.get("boat"))
    if b is None:
        return "unknown"
    if on_floor(b):
        return "floor"
    sx, sy = w.get("staging", (-2.24, 0.368))
    if abs(b[0] - sx) < BOAT_STAGING_TOL and abs(b[1] - sy) < BOAT_STAGING_TOL and abs(b[2] - float(w.get("surface_z", 0.865))) < REST_TOL_Z:
        return "staging"
    if abs(b[2] - float(w.get("hearth_z", 1.225))) < REST_TOL_Z:
        return "hearth"
    size = float(w.get("boat_size", 0.100))
    for side, a in (w.get("arms") or {}).items():  # off every support with a TCP at its wall: in a hand
        tcp = _v(a.get("tcp"))
        if tcp is not None and np.linalg.norm(tcp - b) < 0.5 * size + HELD_DIST_M:
            return "held"
    return "other"


BOAT_TILT_DZ = 0.025  # m: a tilted boat (the pitched wall pinch while it is carried / set down) lets the ball roll to its
                     # low wall, its centre up to ~5 mm under the floor centre at 30 deg: GPU P4b s1 shadow read 'ball out
                     # of the boat' in 3 flickers of the set-down. A ball out of the boat lies >= 64 mm off in xy or far below


def _ball_in_boat(w) -> bool:
    b, d = _v(w.get("boat")), _v(w.get("ball"))
    return bool(b is not None and d is not None and np.all(np.abs(d[:2] - b[:2]) < BOAT_INNER_HALF) and d[2] > b[2] - BOAT_TILT_DZ)


def _boat_common(task, w, f, st) -> Stage | None:
    if st == "floor" or on_floor(w.get("ball")):
        return _lost(task, "boat / ball on the floor", **f)
    if not _ball_in_boat(w):
        return _lost(task, f"ball out of the boat (boat {st})", **f)
    if st == "held":
        return _mid(task, "boat_in_hand", None, "boat in a hand (the expert does not resume the policy's boat grasp)", **f)
    return None


def _est_p4b(task, w) -> Stage:
    f, st, lift = _boat_facts(w), _boat_state(w), w.get("door_lift")
    if lift is None or st == "unknown":
        return _unknown(task, "no door lift / boat pose", **f)
    c = _boat_common(task, w, f, st)
    if c is not None:
        if c.stage == "boat_in_hand":
            c.step = 2 if lift > DOOR_OPEN_MIN else 1
        return c
    b = _v(w["boat"])
    if st == "hearth" and b[0] < MOUTH_X:
        return Stage(task, "done", 3, facts=f) if lift > DOOR_OPEN_MIN else _lost(task, "boat in the mouth but the door came down on it", **f)
    if st == "hearth":
        return _mid(task, "on_lip", 2, "boat set down short of the mouth", **f)
    if st == "staging":
        return Stage(task, "load" if lift > DOOR_OPEN_MIN else "open", 1 if lift > DOOR_OPEN_MIN else 0, facts=f)
    return _mid(task, "boat_off_spot", None, f"boat {st} (only a boat on the staging spot or home in the mouth is resumable)", **f)


def _est_p4c(task, w) -> Stage:
    f, st, lift, power = _boat_facts(w), _boat_state(w), w.get("door_lift"), w.get("power")
    if lift is None or st == "unknown":
        return _unknown(task, "no door lift / boat pose", **f)
    c = _boat_common(task, w, f, st)
    if c is not None:
        return c
    if st != "hearth":
        return _lost(task, f"boat {st}: out of the furnace", **f)
    front = float(_v(w["boat"])[0]) + 0.5 * float(w.get("boat_size", 0.100))
    f["boat_front_x"] = round(front, 4)
    pushed = front < PUSHED_FRONT_X
    if lift > DOOR_OPEN_MIN:
        return Stage(task, "close" if pushed else "push", 1 if pushed else 0, facts=f)
    if lift <= DOOR_SHUT_MAX:
        if not pushed and front >= MOUTH_X:
            return _lost(task, "door shut before the boat was pushed home", **f)
        return Stage(task, "done", 3, facts=f) if power else Stage(task, "power", 2, facts=f)
    if pushed:  # the door on its way down: close_door_any finishes it from where it is
        return Stage(task, "close", 1, facts=f)
    return _mid(task, "door_half_way", 0, f"door half way ({lift:.3f} m) with the boat not home", **f)


def _est_p5(task, w) -> Stage:
    f, st, lift = _boat_facts(w), _boat_state(w), w.get("door_lift")
    if lift is None or st == "unknown":
        return _unknown(task, "no door lift / boat pose", **f)
    c = _boat_common(task, w, f, st)
    if c is not None:
        if c.stage == "boat_in_hand":
            c.step = 2
        return c
    if st == "staging":
        return Stage(task, "done", 3, facts=f)
    if st == "hearth":
        x = float(_v(w["boat"])[0])
        at_lip = x >= float(w.get("x_lip", -2.135)) - 0.01
        if lift < float(w.get("door_min", 0.25)):
            return Stage(task, "open", 0, facts=f) if not at_lip else _mid(task, "lip_door_down", 1, "boat at the lip under a lowered door", **f)
        return Stage(task, "place" if at_lip else "pull", 2 if at_lip else 1, facts=f)
    return _mid(task, "boat_off_spot", 2, f"boat {st}", **f)


def _est_p6(task, w) -> Stage:
    r, b = float(w.get("r", BALL_R)), _v(w.get("ball"))
    clip, read = w.get("probe_in_clip"), bool(w.get("reading"))
    f = {"probe_in_clip": clip, "reading": read, "ball": None if b is None else np.round(b, 4).tolist()}
    if clip is None:
        return _unknown(task, "no probe state", **f)
    if on_floor(w.get("probe_tip")) or on_floor(b):
        return _lost(task, "probe / ball on the floor", **f)
    if not clip:
        return _mid(task, "touch" if not read else "return", 1 if not read else 2,
                    "probe out of its clip (the expert does not resume the policy's probe grasp)", **f)
    if read:
        return Stage(task, "done", 3, facts=f)
    if b is None or not in_dish(b, w.get("dish"), r):
        return _lost(task, "ball not in its dish", **f)
    return Stage(task, "probe", 0, facts=f)

# ------------------------------------------------------------------------------------------------- task geometry
def task_geom(task: str, cfg: dict, params: dict | None = None) -> dict:
    """Constants of the stage estimate from the routine's config (lab frame); ``params`` = the episode's DR sample
    (randomize.sample) for the DR'd positions an offline estimate needs (the live estimate reads them from the sim)."""
    g: dict = {"r": float(cfg.get("densetone", {}).get("diameter", 2 * BALL_R)) / 2}
    p = params or {}
    if task == "P4a":
        g["table_z"] = float(cfg.get("place", {}).get("surface_z", 0.865))
        if p.get("dish"):
            g["dish"] = [*p["dish"]["xy"], float(p["dish"].get("z", 0.865))]
        if p.get("boat"):
            g["boat"] = [*p["boat"]["xy"], float(p["boat"].get("z", 0.865)) + BOAT_FLOOR_DZ]
    elif task in ("P2", "P7"):
        c = (p.get("dish") or {}).get("xy") or cfg["place"]["center"]
        g["dish"] = [float(c[0]), float(c[1]), float((p.get("dish") or {}).get("z", cfg["place"]["surface_z"]))]
        g["ball_arm"] = cfg.get("balance", {}).get("ball_arm", "right")
    elif task in ("P4b", "P4c", "P5"):
        bc, fc = cfg.get("boat", {}), cfg.get("furnace", {})
        g.update(boat_size=float(bc.get("size", 0.100)), hearth_z=float(fc.get("hearth_z", 1.225)),
                 staging=list(bc.get("staging_center", (-2.24, 0.368))), surface_z=float(bc.get("surface_z", 0.865)))
        if task == "P5":
            u = cfg.get("unload", {})
            g.update(staging=list(u.get("staging_center", g["staging"])), surface_z=float(u.get("surface_z", g["surface_z"])),
                     door_min=float(u.get("door_min", 0.25)), x_lip=float(u.get("x_lip", -2.135)))
    elif task == "P6":
        h = cfg.get("hemi", {})
        dc = h.get("dish_center")
        if dc is not None:
            g["dish"] = [float(dc[0]), float(dc[1]), float(cfg.get("dish", {}).get("surface_z", 1.108))]
    elif task == "P1":
        g["hand"] = "left"
        if p.get("dish"):
            g["dish"] = [*p["dish"]["xy"], float(p["dish"].get("z", 0.777))]
    return g


# ------------------------------------------------------------------------------------------------- live ground truth
def _lab(stask, p_world) -> np.ndarray:
    return (stask.stage_T_world @ np.array([*np.asarray(p_world, float)[:3], 1.0]))[:3]


def _req(bench, op, **kw):
    return bench._l.run(bench.aio._t.request(op, **kw))


def _prop_lab(stask, bench, name: str, props: dict | None = None):
    """A prop's position (lab); ``props`` = {name: bench-world position} from one world.list() (one server call for all)."""
    try:
        if props is not None and name in props:
            return _lab(stask, props[name])
        return _lab(stask, bench.world[name].pose.position)
    except Exception:  # noqa: BLE001
        return None


def _boat_floor_lab(stask, bench, mid: str, machines: list | None = None, props: dict | None = None):
    """The boat's floor centre (lab): the mean of its live ball-site frames (machine.list aff_ball_*), as the referee's
    BallToBoxGT and FurnaceLoad.gt_boat; else its prop origin + the floor height. ``machines`` = a machine.list reply."""
    try:
        m = next(x for x in (machines if machines is not None else _req(bench, "machine.list")) if x["id"] == mid)
        P_ = [np.array(a["T_world"])[:3, 3] for k, a in m["affordances"].items() if "aff_ball_" in k]
        if P_:
            return _lab(stask, np.mean(P_, axis=0))
    except Exception:  # noqa: BLE001
        pass
    p = _prop_lab(stask, bench, mid, props)
    return None if p is None else p + np.array([0.0, 0.0, BOAT_FLOOR_DZ])


def arm_bases_lab(stask) -> dict:
    try:
        d = stask.bench.description
        return {s: np.round(_lab(stask, np.asarray(d.arms[s].base_pose, float)[:3]), 4).tolist() for s in d.arms}
    except Exception:  # noqa: BLE001
        return {}


def _mach(stask, machines: list | None, cfg_attr: str, key: str = "machine") -> dict | None:
    """The routine's machine dict out of a machine.list reply the caller already has (None: the routine reads it)."""
    if machines is None:
        return None
    try:
        mid = getattr(stask, cfg_attr)[key]
        return next((m for m in machines if m["id"] == mid), None)
    except Exception:  # noqa: BLE001
        return None


def _gt_balls_from(stask, m: dict) -> dict:
    """CartonPick.gt_balls from a machine dict already read (the same affordances, the same carton bookkeeping)."""
    out = {}
    for k, a in m["affordances"].items():
        if k.startswith("balls/") and k.endswith("aff_grasp"):
            out[k.split("/")[1]] = stask.to_lab(np.array(a["T_world"])[:3, 3])[0]
        elif k.startswith("carton/"):
            stask._gt_carton = stask.to_lab(np.array(a["T_world"])[:3, 3])[0]
    if getattr(stask, "_gt_carton0", None) is None and getattr(stask, "_gt_carton", None) is not None:
        stask._gt_carton0 = stask._gt_carton
    return out


def observe(task: str, stask, bench, *, st=None, props: dict | None = None, machines: list | None = None) -> dict:
    """Live ground truth for ``estimate_stage`` (lab frame). Simulator state: the correction oracle's, never the policy's.
    Every prop read / machine.list is one sim-thread call (~0.1-0.3 s on a loaded GPU box): a caller sampling at 15 Hz
    passes what it already read (``st`` = bench.refresh(), ``props`` = {name: bench-world position} of one
    world.list(), ``machines`` = a machine.list reply)."""
    cfg = stask.cfg
    w: dict = {"task": task, "r": float(cfg["densetone"]["diameter"]) / 2 if "densetone" in cfg else BALL_R, "arms": {}}
    w.update({k: v for k, v in task_geom(task, cfg).items() if k not in w})
    st = st if st is not None else bench.refresh()
    for side in ("left", "right"):
        a = getattr(st, side)
        try:
            tcp = stask.models[side].tcp_pose(np.asarray(a.q, float)).position
        except Exception:  # noqa: BLE001
            tcp = np.asarray(a.tcp.position, float)
        w["arms"][side] = {"tcp": np.round(_lab(stask, tcp), 4).tolist(), "finger": round(float(a.gripper.position), 4),
                           "grasped": bool(getattr(a.gripper, "grasped", False))}
    w["bases"] = arm_bases_lab(stask)
    prop = cfg.get("densetone", {}).get("prop", "densetone")
    if task != "P1":
        b = _prop_lab(stask, bench, prop, props)
        w["ball"] = None if b is None else np.round(b, 4).tolist()
    if task == "P4a":
        d = _prop_lab(stask, bench, "sample_dish", props)
        if d is not None:
            w["dish"] = np.round(d, 4).tolist()
        b = _boat_floor_lab(stask, bench, ((cfg.get("place") or {}).get("gt_inside") or {}).get("machine", "alumina_boat_crucible"),
                            machines, props)
        if b is not None:
            w["boat"] = np.round(b, 4).tolist()
    elif task == "P1":
        try:
            mc = _mach(stask, machines, "cc")
            balls = _gt_balls_from(stask, mc) if mc is not None else stask.gt_balls()
            w["carton_balls"] = {k: np.round(np.asarray(v, float), 4).tolist() for k, v in balls.items()}
            c = getattr(stask, "_gt_carton", None)
            w["carton"] = None if c is None else np.round(c, 4).tolist()
        except Exception as e:  # noqa: BLE001
            w["error"] = repr(e)
        d = _prop_lab(stask, bench, "sample_dish", props)
        w["dish"] = None if d is None else np.round(d, 4).tolist()
        w["hand"] = getattr(stask, "HAND", "left")
    elif task in ("P2", "P7"):
        w["door_slide"] = round(float(stask.joint(f"{stask.DOOR}_slide", _mach(stask, machines, "bc"))), 4)
        w["reading"] = (getattr(stask, "readings", None) or {}).get("mass_g") is not None
        d = _prop_lab(stask, bench, "sample_dish", props)
        if d is None:
            c = stask.cfg["place"]["center"]
            d = np.array([c[0], c[1], stask.cfg["place"].get("surface_z", 0.85)], float)
        w["dish"] = np.round(d, 4).tolist()
        w["ball_arm"] = stask.ball_arm
        try:  # the pan centre (Weigh.score: pan centre at balance (-0.028, 0), its top pan_top)
            w["pan"] = np.round(_lab(stask, stask.geom.B(-0.028, 0.0, stask.pan_top + stask.r)), 4).tolist()
        except Exception:  # noqa: BLE001
            pass
        if w.get("ball") is not None:
            pB = stask.geom.to_B((stask.world_T_stage @ np.array([*w["ball"], 1.0]))[:3])
            w["on_pan"] = bool(abs(pB[2] - (stask.pan_top + stask.r)) < 0.004 and np.hypot(pB[0] + 0.028, pB[1]) < 0.06)  # Weigh.score
    elif task in ("P4b", "P4c", "P5"):
        mf = _mach(stask, machines, "fc")
        w["door_lift"] = round(float(stask.joint("door_lift", mf)), 4)
        try:
            w["power"] = bool(stask.state(mf).get("power"))
        except Exception:  # noqa: BLE001
            w["power"] = None
        mb = _mach(stask, machines, "bc", "prop")
        if mb is not None:  # FurnaceLoad.gt_boat from the reply already read
            P_ = [np.array(a["T_world"])[:3, 3] for k, a in mb["affordances"].items() if "aff_ball_" in k]
            gb = np.round(np.mean(P_, axis=0), 4).tolist() if P_ else stask.gt_boat()
        else:
            gb = stask.gt_boat()
        w["boat"] = None if gb is None else np.round(_lab(stask, gb), 4).tolist()
    elif task == "P6":
        m = _mach(stask, machines, "pc") or stask.probe_machine()
        s = stask.state(m)
        w["probe_in_clip"] = bool(s.get("probe_in_clip"))
        try:
            for k, a in (("probe_handle", "probe/aff_handle"), ("probe_tip", "probe/aff_tip")):
                w[k] = np.round(_lab(stask, stask.aff(a, m)[:3, 3]), 4).tolist()
        except Exception:  # noqa: BLE001
            pass
        w["reading"] = getattr(stask, "reading", None) is not None
        d = _prop_lab(stask, bench, "sample_dish", props)
        if d is not None:
            w["dish"] = np.round(d, 4).tolist()
    return w


# ------------------------------------------------------------------------------------------------- motions
def _prep(stask, ex) -> None:
    """The routine object as its run() would leave it before the first motion (a learned episode never ran it)."""
    from .transfer import Scene

    stask.ex = ex
    if getattr(stask, "events", None) is None:
        stask.events = []
    if getattr(stask, "scene", None) is None:
        stask.scene = Scene()
    if not hasattr(stask, "bad_spots"):
        stask.bad_spots = []


def _home(stask, side: str) -> np.ndarray:
    h = getattr(stask, "home", None)
    if h is None:
        h = stask.desc.arms[side].home
    return np.asarray(h, float)


def _ck(stask, side: str, *, holding: bool = False, finger_q: float | None = None) -> dict:
    kw = {"holding": holding, "avoid_balls": False}
    if finger_q is not None and not holding:
        kw["finger_q"] = max(float(finger_q), 0.0)
    return stask._ck(side, **kw)


EMPTY_CLOSED_Q = 0.002  # finger (m per finger) below this = closed on nothing (a 28 mm ball holds it at ~12 mm)
COOL_THETA = 0.90     # winding thermal state (capacity.Monitor, 1 = continuous limit) the back-off waits below
COOL_MAX_S = 30.0     # ... for at most this long (sim s, arms holding still)


def cool_down(ex, max_s: float = COOL_MAX_S) -> float:
    """A policy that worked a joint hard leaves its winding warm and the executor's capacity monitor would trip the
    expert's first motion: wait (arms holding) until every joint is below COOL_THETA. Returns the seconds waited."""
    waited = 0.0
    while waited < max_s:
        th = [np.max(m.theta) for m in getattr(ex, "monitors", {}).values() if getattr(m, "theta", None) is not None]
        if not th or max(th) < COOL_THETA:
            break
        ex.settle(1.0)
        waited += 1.0
    return waited


def back_off(stask, ex, *, keep: str | None = None, open_q: float = 0.040, up: float = 0.05) -> list[dict]:
    """Grippers open (except ``keep``'s), each arm backs 5 cm straight up out of contact, then parks at the routine's rest
    pose (``keep`` parks holding its object). Each motion is the routine's own planner + executor (capacity checks)."""
    _prep(stask, ex)
    log_ = []
    opened: dict = {}  # side -> its finger opening before the back-off opened it
    w = cool_down(ex)
    if w:
        log_.append({"move": "cool_down", "s": w, "t": round(float(ex.t), 3)})
    st = stask.bench.refresh()
    for side in ("left", "right"):
        if side == keep:
            continue
        g = getattr(st, side).gripper
        # open what may hold something; a hand closed on nothing (a push / press pose, a missed grasp) stays closed: it
        # holds nothing to release, and opening it inside a confined space (the furnace mouth behind the boat wall)
        # would shove what is around it. The routines open their own fingers when their next step needs it.
        if EMPTY_CLOSED_Q <= float(g.position) < open_q - 0.003 or getattr(g, "grasped", False):
            opened[side] = float(g.position)
            r = ex.gripper(side, open_q, max_time=0.8)
            log_.append({"side": side, "move": "open", "ok": bool(r.ok), "t": round(float(ex.t), 3)})
    if log_:
        ex.settle(0.2)
    for side in ("left", "right"):
        q = np.asarray(getattr(stask.bench.refresh(), side).q, float)
        if np.max(np.abs(q - _home(stask, side))) < 0.02:
            continue
        holding = side == keep
        fq = float(getattr(stask.bench.refresh(), side).gripper.position)
        if not holding and in_furnace_mouth(stask, side, q):
            log_ += mouth_escape(stask, side, fq)
        else:
            try:
                tcp = stask.models[side].tcp_pose(q)
                ck = {**_ck(stask, side, holding=holding, finger_q=fq), "ignore_env": "fingers"}
                r = stask.linear(side, tcp.translated(dz=up), holding=holding, label=f"resume: back {side} out", ck=ck)
                log_.append({"side": side, "move": "up", "ok": bool(r.ok), "reason": r.reason, "t": round(float(ex.t), 3),
                             **({} if r.ok else {"status": getattr(stask.planners[side], "last_status", "")})})
            except Exception as e:  # noqa: BLE001 - a blocked line: the park plan escapes on its own
                log_.append({"side": side, "move": "up", "ok": False, "reason": repr(e)})
        p = park(stask, side, holding=holding)
        log_.append({**p, "t": round(float(ex.t), 3)})
        if not p["ok"] and side in opened:
            # the opened fingers can be what reads 'in collision' (GPU P4b s1 36_p4b_load: the door arm, let go at
            # 0.021, opened to 0.040 against the door's top; every straight line out met the wrist's pi wrap): back to
            # the opening the policy left, then park again
            r = ex.gripper(side, opened.pop(side), max_time=0.8)
            log_.append({"side": side, "move": "fingers back", "ok": bool(r.ok), "t": round(float(ex.t), 3)})
            p = park(stask, side, holding=holding)
            log_.append({**p, "t": round(float(ex.t), 3)})
        if not p["ok"]:
            log_.append(joint_escape(stask, ex, side, holding=holding))
            if log_[-1]["ok"]:
                log_.append({**park(stask, side, holding=holding), "t": round(float(ex.t), 3)})
    return log_


ESCAPE_RADII = (0.05, 0.10, 0.20, 0.35)  # rad (max per joint) of the joint-space nudges tried, nearest first
ESCAPE_SAMPLES = 256                    # random nudges per radius (seeded by the routine's event count)
ESCAPE_TRIES = 24                       # nearest free ones whose straight joint segment is checked
ESCAPE_STEP = 0.01                      # rad between the segment's checked configurations
ESCAPE_MOVES = 3                        # nudges at most (each from where the arm settled)


def _park_ck(stask, side: str, holding: bool) -> dict:
    if hasattr(stask, "_ck_now") and not holding:
        return stask._ck_now(side)
    fq = float(getattr(stask.bench.refresh(), side).gripper.position)
    return _ck(stask, side, holding=holding, finger_q=fq)


def joint_escape(stask, ex, side: str, *, holding: bool = False) -> dict:
    """An arm the park cannot move: its start reads in collision at the planner's margin and every straight TCP line out
    meets the wrist's singularity ('joint jump 3.14 rad': the pi wrap) or IK's edge, so neither the routine's back-out
    nor the mouth escape exists. Joint space has no singularity: the nearest configuration (random nudges, growing
    radius) that is free under the park's collision context and reached by a straight joint segment that never goes
    deeper into contact than the start (clearance >= the start's, all terms), at the contact caps; up to ESCAPE_MOVES
    such moves while the arm, settled, still reads in collision (the door's live lift re-read each time). Then the
    caller parks."""
    try:
        from .capacity import check_trajectory

        chk = stask.checkers[side]
        rng = np.random.default_rng(len(getattr(stask, "events", None) or ()))
        moves: list = []
        tried = 0
        for _ in range(ESCAPE_MOVES):
            ck = _park_ck(stask, side, holding)
            q0 = np.asarray(getattr(stask.bench.refresh(), side).q, float)
            c0 = float(chk.clearance(q0, **ck))
            if not chk.in_collision(q0, **ck):
                break
            q1 = None
            for rad in ESCAPE_RADII:
                Q = q0 + rng.uniform(-rad, rad, (ESCAPE_SAMPLES, 6))
                free = ~np.asarray(chk.in_collision_batch(Q, **ck), bool)
                if not free.any():
                    continue
                cand = Q[free][np.argsort(np.max(np.abs(Q[free] - q0), axis=1))]
                for q_ in cand[:ESCAPE_TRIES]:
                    tried += 1
                    n = int(np.ceil(np.max(np.abs(q_ - q0)) / ESCAPE_STEP)) + 1
                    seg = q0[None] + np.linspace(0.0, 1.0, n)[:, None] * (q_ - q0)[None]
                    if float(np.min(chk.clearance_batch(seg, **ck))) < min(c0, float(chk.margin)) - 1e-4:
                        continue
                    traj = stask.time_path(side, [q0, q_], slow=True)
                    rep = check_trajectory(stask.models[side], traj, payload_mass=getattr(stask, "mass", 0.0) if holding else 0.0,
                                           theta0=ex.monitors[side].theta if getattr(ex, "monitors", None) else None)
                    if rep.ok:
                        q1 = q_
                        break
                if q1 is not None:
                    break
            if q1 is None:
                moves.append({"clearance0_mm": round(1e3 * c0, 1), "reason": "no free nudge within %.2f rad" % ESCAPE_RADII[-1]})
                break
            r = ex.follow(side, traj)
            ex.settle(0.2)
            q2 = np.asarray(getattr(stask.bench.refresh(), side).q, float)
            ck2 = _park_ck(stask, side, holding)
            moves.append({"ok": bool(r.ok), "reason": r.reason, "rad": rad, "dq": round(float(np.max(np.abs(q1 - q0))), 3),
                          "clearance0_mm": round(1e3 * c0, 1), "clearance_q1_mm": round(1e3 * float(chk.clearance(q1, **ck)), 1),
                          "clearance_after_mm": round(1e3 * float(chk.clearance(q2, **ck2)), 1),
                          "terms_after_mm": {k: round(1e3 * float(v[0]), 1) for k, v in chk.terms_batch(q2[None], **ck2).items()},
                          "track_err_rad": round(float(np.max(np.abs(q2 - q1))), 4)})
            if not r.ok:
                break
        q_end = np.asarray(getattr(stask.bench.refresh(), side).q, float)
        ok = bool(moves) and not chk.in_collision(q_end, **_park_ck(stask, side, holding))
        return {"side": side, "move": "joint escape", "ok": ok, "tried": tried, "moves": moves, "t": round(float(ex.t), 3)}
    except Exception as e:  # noqa: BLE001
        return {"side": side, "move": "joint escape", "ok": False, "reason": repr(e)[:200]}


MOUTH_DX = 0.03  # m lab x: a TCP deeper than the furnace's entrance lip + this is at / in the mouth (cfg furnace.lip_x)


def in_furnace_mouth(stask, side: str, q) -> bool:
    """The arm's TCP in the furnace mouth (FurnaceLoad tasks: P4b / P4c / P5): under the door, over the hearth, inside
    the lip. From there the 8 mm planner margin reads 'in collision' (the routine works there at its 1 mm set-down
    margin) and a 5 cm lift meets the mouth's top: GPU P4c s1, the push hand stuck behind the boat wall."""
    fc = getattr(stask, "fc", None)
    if not isinstance(fc, dict) or not hasattr(stask, "hand_out_of_mouth"):
        return False
    try:
        p = _lab(stask, stask.models[side].tcp_pose(np.asarray(q, float)).position)
    except Exception:  # noqa: BLE001
        return False
    y0, y1 = fc.get("door_y", (0.78, 1.33))
    hz = float(fc.get("hearth_z", 1.225))
    return bool(p[0] < float(fc.get("lip_x", -2.068)) + MOUTH_DX and y0 < p[1] < y1 and hz - 0.05 < p[2] < hz + 0.40)


def mouth_escape(stask, side: str, fq: float) -> list[dict]:
    """Out of the furnace mouth the way the routine's own hand gets out (FurnaceLoad.push_boat / hand_out_of_mouth):
    at its 1 mm set-down margin, fingertips up 2 (else 1) cm off the hearth / out of the boat, then straight out toward
    the room 10 / 8 / 6 / 4 cm with the fingers counted. The park follows (park(): the routine's park_side)."""
    from openyam_bench.geometry import Pose

    from .furnace import SET_DOWN_MARGIN, _Margin, _tz_world

    out = []
    ck = {**stask._ck(side, avoid_balls=False, finger_q=max(float(fq), 0.0)), "ignore_env": "fingers"}
    try:
        with _Margin(stask.checkers[side], SET_DOWN_MARGIN):
            for dz in (0.02, 0.01):
                g = stask.models[side].tcp_pose(np.asarray(getattr(stask.bench.refresh(), side).q, float)).matrix
                r = stask.linear(side, Pose.from_matrix(_tz_world(g, dz)), label=f"resume: {side} fingers up in the mouth", ck=ck, stroke=True)
                out.append({"side": side, "move": f"mouth up {dz}", "ok": bool(r.ok), "reason": r.reason, "t": round(float(stask.ex.t), 3)})
                if r.ok:
                    break
        ok = bool(stask.hand_out_of_mouth(side, ck))
        out.append({"side": side, "move": "out of the mouth", "ok": ok, "t": round(float(stask.ex.t), 3)})
    except Exception as e:  # noqa: BLE001
        out.append({"side": side, "move": "out of the mouth", "ok": False, "reason": repr(e)})
    return out


def park(stask, side: str, *, holding: bool = False) -> dict:
    q = np.asarray(getattr(stask.bench.refresh(), side).q, float)
    if np.max(np.abs(q - _home(stask, side))) < 0.02:
        return {"side": side, "move": "park", "ok": True, "reason": "at rest"}
    fq = float(getattr(stask.bench.refresh(), side).gripper.position)
    try:
        if hasattr(stask, "park_side") and not holding:  # FurnaceLoad: fingers modelled as they are, door spheres
            stask.park_side(side)  # 8 mm margin, 4 mm if the start reads in collision
            q = np.asarray(getattr(stask.bench.refresh(), side).q, float)
            ok = bool(np.max(np.abs(q - _home(stask, side))) < 0.05)
            why = "" if ok else f"park_side did not reach rest ({getattr(stask.planners[side], 'last_status', '')})"
            if not ok and hasattr(stask, "_ck_now"):  # still close to the furnace: the 3 mm the routine's own way out keeps
                from .furnace import _Margin

                with _Margin(stask.checkers[side], 0.003):
                    r = stask.plan_and_go(side, _home(stask, side), label=f"resume: park {side} (3 mm)", ck=stask._ck_now(side), timeout=10.0)
                ok, why = bool(r.ok), ("" if r.ok else f"{why}; 3 mm: {r.reason}")
            return {"side": side, "move": "park", "ok": ok, "reason": why}
        r = stask.plan_and_go(side, _home(stask, side), holding=holding, label=f"resume: park {side}",
                              ck=_ck(stask, side, holding=holding, finger_q=fq), timeout=10.0)
        return {"side": side, "move": "park", "ok": bool(r.ok), "reason": r.reason}
    except Exception as e:  # noqa: BLE001
        return {"side": side, "move": "park", "ok": False, "reason": repr(e)}


@contextlib.contextmanager
def _station_at(stask, key: str, xy_world):
    """The routine's station prior moved to where the object is (the oracle knows; the routine then perceives there)."""
    stn = stask.stations[key]
    old = np.asarray(stn.center, float).copy()
    stn.center = np.array([float(xy_world[0]), float(xy_world[1]), *old[2:]], float)
    try:
        yield
    finally:
        stn.center = old


def _ok(r) -> bool:
    return bool(getattr(r, "ok", r))


# ------------------------------------------------------------------------------------------------- per-task resumers
def _res_p4a(stask, ex, s: Stage, w: dict) -> dict:
    """Transfer.run is re-entrant: park, pole camera, pick from the pick station, place, verify (with retries)."""
    if s.stage == "done":
        return {"ok": True, "ran": []}
    if s.stage == "pick":
        return {"ok": bool(stask.run(ex).get("success")), "ran": ["Transfer.run"]}
    if s.stage == "pick_loose":
        bw = stask.world_T_stage @ np.array([*w["ball"], 1.0])
        with _station_at(stask, "pick", bw[:2]):
            v = stask.run(ex)
        return {"ok": bool(v.get("success")), "ran": ["Transfer.run (pick station prior at the loose ball)"], "verdict": v}
    if s.stage == "carry":  # held: pole camera for a free spot, then the routine's place + verify
        side = s.held_by
        sc = stask.observe_top()
        if not sc.spots or "place" not in sc.hmaps:
            return {"ok": False, "ran": ["observe_top"], "reason": "no free spot in the boat"}
        spot = sc.spots[0]
        floor = spot.get("floor_z", sc.floor_z.get("place", stask.stations["place"].surface_z + 0.004))
        stask.place_before = [b.center[:2].copy() for b in sc.balls if b.extra.get("station") == "place"]
        stask.place_hmap_before = sc.hmaps.get("place")
        r = stask.place(side, spot, floor, sc.hmaps["place"])
        park(stask, side)
        ok, _ = stask.verify(spot, floor) if r.ok else (False, None)
        return {"ok": bool(ok), "ran": ["observe_top", "place", "park", "verify"], "reason": r.reason}
    return {"ok": False, "ran": [], "reason": f"stage {s.stage}"}


def _res_p1(stask, ex, s: Stage, w: dict) -> dict:
    if s.stage == "done":
        return {"ok": True, "ran": []}
    if s.stage == "pick":  # CartonPick.run: looks (dish + carton), grasp selection, pick, inspect, place, verify
        v = stask.run(ex)
        return {"ok": bool(v.get("success")), "ran": ["CartonPick.run"], "verdict": {k: v.get(k) for k in ("success", "steps")}}
    if s.stage == "place":  # the dish look, then the routine's place + verify (the ball stays in the hand)
        from .transfer import JointGoal

        hand, eye = stask.HAND, stask.EYE
        ran: list = []
        seen = partial = None
        # the ball in the hand fills its own wrist camera's view of the dish (GPU P1 s1: 'dish free spot not perceived'):
        # the eye arm's wrist camera looks first, the hand's only if the eye cannot reach a look at the dish
        for side in (eye, hand):
            q_d, _ = stask.look_q(side, stask.dish_target_b(), (0.30, 0.26, 0.34, 0.38), stask.q(side))
            if q_d is None:
                ran.append(f"dish look ({side}): no IK")
                continue
            goal = JointGoal(q=q_d, holding=side == hand, label=f"resume: look at the dish ({side})")
            r = stask._both(goal if side == hand else None, goal if side == eye else None, label=f"resume: dish look ({side})")
            ran.append(f"dish look ({side})")
            if not r.ok:
                continue
            ex.settle(0.15)
            sc = stask._update_scene(stask.read_fresh(f"wrist_{side[0]}"), f"wrist_{side[0]}")
            if "place" in sc.hmaps and sc.spots:
                seen = sc
                break
            partial = sc if "place" in sc.planes else partial
            ran.append(f"dish look ({side}): no free spot")
        if seen is not None:
            stask.dish_scene, stask.dish_hmap_before = seen, seen.hmaps["place"]
        else:
            # the eye arm does not reach a look at the dish from this cell pose (CartonPick.look; GPU P1 s1 'no IK') and the
            # held ball + fingers hide the middle of the dish from the hand's own camera, so its walls never close round
            # the unseen band (no enclosed free floor; 10_p1_delay2). The stage says the dish is empty: the oracle's free
            # spot is the GT dish centre, on the floor the partial view measured (else the GT dish's); verify_dish then
            # checks by sphere fit (no empty-dish map to compare with)
            sc, spot = _p1_oracle_dish(stask, w, partial)
            if sc is None:
                return {"ok": False, "ran": ran, "reason": "dish free spot not perceived (no GT dish)"}
            stask.dish_scene, stask.dish_hmap_before = sc, None
            # verify_dish's sphere fits only count inside the GT dish (its own mask needs the empty-dish map: carton balls
            # in the same wrist view rest at floor height too)
            stask.dish_floor_mask = lambda floor, _m=_disc_mask(sc.hmaps["place"], spot["xy"], DISH_INNER_R - float(stask.r)): _m
            ran.append(f"dish spot from GT ({'partial view floor' if partial is not None and 'place' in partial.floor_z else 'GT floor'})")
        if not np.allclose(stask.q(eye), np.asarray(stask.desc.arms[eye].home, float), atol=0.02):
            stask._both(None, JointGoal(q=np.asarray(stask.desc.arms[eye].home, float), label="resume: eye back"), label="resume: eye back")
            ran.append("eye back")
        ok = _ok(stask.place_in_dish())
        ran.append("place_in_dish")
        ok = ok and _ok(stask.verify_dish())
        ran.append("verify_dish")
        return {"ok": ok, "ran": ran}
    return {"ok": False, "ran": [], "reason": f"stage {s.stage}"}


P1_DISH_FLOOR_DZ = 0.002  # sample_dish floor above its origin (_est_p1: a resting ball's centre at dish z + 0.002 + r)


def _disc_mask(hm, c_xy, r: float) -> np.ndarray:
    """Cells of height map ``hm`` within ``r`` (+ 2 cells) of ``c_xy`` (the grid verify_dish's look maps on)."""
    ii, jj = np.indices(hm.z.shape)
    xy = np.asarray(hm.origin, float) + np.stack([ii, jj], -1) * float(hm.res)
    return np.linalg.norm(xy - np.asarray(c_xy, float)[:2], axis=-1) < r + 2 * float(hm.res)


def _p1_oracle_dish(stask, w: dict, partial):
    """(scene, spot) for CartonPick.place_in_dish from GT: one free spot at the dish centre (bench frame), the height
    map of the partial view (or an unobserved one: the release height then comes from the floor alone)."""
    from .perception import HeightMap
    from .transfer import Scene

    d = w.get("dish")
    if d is None:
        return None, None
    c = np.asarray(stask.to_bench(np.asarray(d, float)), float)
    sc = partial if partial is not None else Scene()
    floor = float(sc.floor_z.get("place", c[2] + P1_DISH_FLOOR_DZ))
    if "place" not in sc.hmaps:
        stn = stask.stations["place"]
        hs = np.asarray(stn.half_size, float) * np.ones(2)
        n = (np.ceil(2 * hs / 0.002).astype(int) + 1).tolist()
        sc.hmaps["place"] = HeightMap(np.full(n, np.nan), np.asarray(stn.center[:2], float) - hs, 0.002)
    sc.floor_z["place"] = floor
    spot = {"xy": c[:2], "clearance": DISH_INNER_R - float(stask.r), "cells": 0, "floor_z": floor, "oracle": True}
    sc.spots = [spot]
    return sc, spot


def _bal_finish(stask, ran: list) -> bool:
    """Weigh.run after the pan placement: park, read, ball back to the dish (door shut by the routine), park, check."""
    ok = stask.park_both()
    ran.append("park_both")
    if ok:
        mass = stask.read_mass() if (getattr(stask, "readings", None) or {}).get("mass_g") is None else stask.readings["mass_g"]
        ran.append("read_mass")
        ok = mass is not None
    if ok:
        ok = stask.ball_back_to_dish()
        ran.append("ball_back_to_dish")
    return ok


def _res_bal(stask, ex, s: Stage, w: dict) -> dict:
    from .balance import PlanFail

    ran: list = []
    if getattr(stask, "readings", None) is None:
        stask.readings = {}
    if getattr(stask, "v", None) is None:
        stask.v = {"success": False, "steps": {}, "reason": ""}
    if getattr(stask, "ball", None) is None:  # the dish detection ball_back_to_dish aims at (the routine's own pick)
        d = w.get("dish")  # the GT dish (DR moves it off the config's centre)
        c = (d[0], d[1]) if d is not None else stask.cfg["place"]["center"]
        stask.ball = SimpleNamespace(center=stask.world_T_stage @ np.array([c[0], c[1], stask.cfg["place"]["surface_z"], 1.0]))
    try:
        if s.stage == "done":
            return {"ok": True, "ran": ran}
        if s.stage == "open_pick":
            if float(w.get("door_slide", 0.0)) < BAL_DOOR_SHUT:  # the routine opens the door itself: shut it first
                ok = stask.close_door(stask.door_arm, other_to=stask.home, label="resume: close the door")
                ran.append("close_door")
                if not ok:
                    return {"ok": False, "ran": ran, "reason": "could not shut the door for the restart"}
            ok = stask.step("balance ready (on, zero)", stask.ensure_ready())
            ok = ok and stask.open_door_with_pick()
            ok = ok and stask.ball_onto_pan()
            ran += ["ensure_ready", "open_door_with_pick", "ball_onto_pan"]
            ok = ok and _bal_finish(stask, ran)
        elif s.stage == "onto_pan":
            side = s.held_by
            T = stask.models[side].tcp_pose(stask.q(side)).matrix
            bw = stask.world_T_stage @ np.array([*w["ball"], 1.0])
            stask.bih = (bw[:3] - T[:3, 3]) @ T[:3, :3]  # the oracle's hand-ball offset (the routine measures it)
            ok = stask.ball_onto_pan()
            ran.append("ball_onto_pan")
            ok = ok and _bal_finish(stask, ran)
        elif s.stage in ("read", "pan_pick"):
            # where the ball rests on the pan: the routine aims its pan grasp at its own release spot; the oracle knows
            # where the ball is (a missed grasp pushes it along the pan: GPU P2 s1, 40 mm)
            bw = stask.world_T_stage @ np.array([*w["ball"], 1.0])
            stask.pan_plan = {**(getattr(stask, "pan_plan", None) or {}), "ball_B": np.asarray(stask.geom.to_B(bw[:3]), float)}
            ok = _bal_finish(stask, ran)
        elif s.stage == "close":
            ok = stask.close_door(stask.door_arm, other_to=stask.home, label="resume: close the door")
            ran.append("close_door")
        else:
            return {"ok": False, "ran": ran, "reason": f"stage {s.stage}"}
        stask.park_both()
        ran.append("park_both")
        return {"ok": bool(ok), "ran": ran}
    except PlanFail as e:
        return {"ok": False, "ran": ran, "reason": f"plan: {e}"}


def _res_p4b(stask, ex, s: Stage, w: dict) -> dict:
    from .executor import StepResult
    from .transfer import JointGoal

    if s.stage == "done":
        stask.park()
        return {"ok": True, "ran": ["park"]}
    stask.fc["push_to_x"] = None  # LoadA: the push happens from cart B
    v = {"steps": {}}
    ran = []
    ok = True
    if s.stage == "open":
        q_look = stask.boat_look_q()
        look = JointGoal(q_look, ck=stask._ck(stask.boat_arm, avoid_balls=False), label="boat arm to its look pose", timeout=12.0) if q_look is not None else None
        ok = stask._step(v, "open door", stask.move_door(stask.fc["door_open_lift"], "open the door", with_pre=look))
        ran.append("move_door")
    if ok:
        park_ = JointGoal(np.asarray(stask.home, float), ck=stask._ck(stask.door_arm, avoid_balls=False), label="door arm parks", timeout=10.0)
        ok = stask._step(v, "boat into the mouth", stask.load_boat(with_pre=park_))
        ran.append("load_boat")
    stask.park()
    ran.append("park")
    if ok:
        ok = stask._step(v, "boat seen in the mouth", StepResult(stask.verify_in_mouth(v), ""))
        ran.append("verify_in_mouth")
    return {"ok": bool(ok), "ran": ran, "steps": v["steps"]}


def _res_p4c(stask, ex, s: Stage, w: dict) -> dict:
    from .executor import StepResult

    v = {"steps": {}}
    ran: list = []
    ok = True
    if s.stage == "push":
        seen = stask.observe_boat_in_mouth(np.array(stask.fc.get("handover_xy", [-2.16, 1.003])))
        xy = seen["xy"] if seen is not None else np.array(w["boat"][:2])
        ok = stask._step(v, "push boat home", stask.push_boat(xy, float(stask.fc["push_to_x"])))
        stask.park_side(stask.boat_arm)
        ran += ["observe_boat_in_mouth", "push_boat", "park_side"]
    if ok and s.stage in ("push", "close"):
        ok = stask._step(v, "close door", stask.close_door_any())
        ran.append("close_door_any")
    if ok and s.stage in ("push", "close", "power") and not bool(stask.state()["power"]):
        r = stask.press("rocker/aff_on", stask.fc.get("rocker_depth", 0.011), hold=1.0, label="rocker I")
        ok = stask._step(v, "power on", StepResult(r.ok and bool(stask.state()["power"]), r.reason))
        ran.append("press rocker")
    stask.park()
    ran.append("park")
    return {"ok": bool(ok), "ran": ran, "steps": v["steps"]}


def _res_p5(stask, ex, s: Stage, w: dict) -> dict:
    """Unload.run is re-entrant: a door already up is not lifted again, a boat at the lip is not pulled again, the
    station check compares with the episode's start frames (taken by the referee before the policy ran)."""
    if s.stage == "done":
        stask.park()
        return {"ok": True, "ran": ["park"]}
    if not hasattr(stask, "_frames0"):
        stask._frames0 = {}
    v = stask.run(ex)
    return {"ok": bool(v.get("success")), "ran": ["Unload.run"], "steps": v.get("steps")}


def _res_p6(stask, ex, s: Stage, w: dict) -> dict:
    if s.stage == "done":
        return {"ok": True, "ran": []}
    v = stask.run(ex)  # TCProbe.run: look, find the ball, take the probe, touch until settled, back in the clip, park
    return {"ok": bool(v.get("success")), "ran": ["TCProbe.run"], "steps": v.get("steps")}


RESUMERS = {"P4a": _res_p4a, "P1": _res_p1, "P2": _res_bal, "P7": _res_bal, "P4b": _res_p4b, "P4c": _res_p4c,
            "P5": _res_p5, "P6": _res_p6}

# what is resumable per task, by stage (the README's coverage table is generated from this)
COVERAGE = {
    "P4a": {"pick": "Transfer.run", "pick_loose": "Transfer.run, pick prior moved to the ball", "carry": "observe_top + place + verify",
            "done": "-"},
    "P1": {"pick": "CartonPick.run (another ball if one was dropped)", "place": "dish look (eye arm, else hand; else the GT dish centre) + place_in_dish + verify_dish", "done": "-"},
    "P2": {"open_pick": "[close_door] + ensure_ready + open_door_with_pick + ball_onto_pan + park/read/back",
           "onto_pan": "ball_onto_pan (hand-ball offset from GT) + park/read/back", "read": "park_both + read_mass + ball_back_to_dish",
           "pan_pick": "ball_back_to_dish", "close": "close_door", "done": "-"},
    "P4b": {"open": "move_door + load_boat + verify", "load": "load_boat + verify", "done": "-"},
    "P4c": {"push": "push_boat + close_door_any + rocker", "close": "close_door_any + rocker", "power": "rocker", "done": "-"},
    "P5": {"open": "Unload.run", "pull": "Unload.run (door kept)", "place": "Unload.run (no pull)", "done": "-"},
    "P6": {"probe": "TCProbe.run", "done": "-"},
}
COVERAGE["P7"] = COVERAGE["P2"]


MAX_ROUNDS = 2  # the resumer runs again (from a fresh back-off + estimate) when GT says the task is not done after it
                # (GPU P2 s1 25_p2_delay: the pan grasp squeezed the ball out, the routine carried an empty hand to the dish)


def resume(task: str, stask, ex, *, w: dict | None = None, observe_fn=None) -> dict:
    """The expert takes over: estimate, back off, estimate again, run the remaining stages; if the simulator's ground
    truth then says the task is not done and the state is resumable, once more from there (MAX_ROUNDS). ``ok`` = the
    task is done by GT at the end (``routine_ok``: the routine's own verdict of its last round). Never raises."""
    t_wall = time.monotonic()
    obs = observe_fn or (lambda: observe(task, stask, stask.bench))
    out: dict = {"task": task, "ok": False, "t_start": round(float(ex.t), 3), "rounds": []}
    try:
        _prep(stask, ex)
        w0 = w or obs()
        s0 = estimate_stage(task, w0)
        out["stage"] = s0.as_dict()
        out["observed"] = w0
        if s0.lost:
            out.update(unrecoverable=True, reason=s0.reason)
            return out
        s_prev, res = s0, None
        for rnd in range(MAX_ROUNDS):
            # a policy-only / unknown state is backed off too (open, up, park): what it leaves behind may be resumable
            t_b = float(ex.t)
            bo = back_off(stask, ex, keep=s_prev.held_by if (s_prev.resumable and s_prev.keep_held) else None)
            ex.settle(0.3)
            w1 = obs()
            s1 = estimate_stage(task, w1)
            if rnd == 0:
                out["back_off"] = bo
                out["back_off_s"] = round(float(ex.t) - t_b, 3)  # sim s: cool-down + open + up + park + the 0.3 s settle
                out["t_resumer"] = round(float(ex.t), 3)
                out["stage_after_back_off"] = s1.as_dict()
                if not s1.resumable:
                    out.update(unrecoverable=True, reason=f"after the back-off: {s1.reason}")
                    return out
            elif s1.stage == "done" or not s1.resumable:  # the back-off finished it (a ball let go over its goal) / nothing to resume
                s_prev = s1
                out["rounds"].append({"round": rnd, "back_off": bo, "stage": s1.stage, "reason": "" if s1.stage == "done" else f"not resumable: {s1.reason}"})
                break
            res = RESUMERS[task](stask, ex, s1, w1)
            s_prev = estimate_stage(task, obs())
            out["rounds"].append({"round": rnd, "stage": s1.stage, "routine_ok": bool(res.get("ok")), "ran": res.get("ran"),
                                  "reason": res.get("reason", ""), "stage_after": s_prev.stage, "t_end": round(float(ex.t), 3),
                                  **({"back_off": bo} if rnd else {})})
            if s_prev.stage == "done" or s_prev.lost:
                break
        out.update(ok=s_prev.stage == "done", routine_ok=bool(res and res.get("ok")), final_stage=s_prev.as_dict(),
                   result={k: v for k, v in (res or {}).items() if k != "ok"}, unrecoverable=False)
        out["reason"] = "" if out["ok"] else ((res or {}).get("reason") or f"GT stage at the end: {s_prev.stage} ({s_prev.reason})")
    except Exception as e:  # noqa: BLE001 - the expert failed: recorded, the episode is scored as it stands
        log.exception("resume failed")
        out.update(ok=False, error=repr(e), reason=f"resume crashed: {e!r}")
    finally:
        out["t_end"] = round(float(ex.t), 3)
        out["wall_s"] = round(time.monotonic() - t_wall, 1)
    return out
