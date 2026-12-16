"""chaos v2 family "compound": 2 perturbations of different families at once, as a real lab produces them together
(vla-bench compound worker). A HELD-OUT family: every compound is ``train_ok=False`` (the parts may be seen in
training on their own; the combinations never are).

Each compound is a ``learning.chaos.v2.Compound`` (the parts' server overrides merge, their stage layers chain, each part
keeps its own rng stream ``scenario_rng("v2:<compound>:<part>", seed)`` for its setup draws, its own hooks and its own
per-frame tick). Scene / physics parts draw their stage in ``server_overrides`` from ``scenario_rng("v2:<part>", seed)``
exactly as on their own. ``tasks`` = the intersection of the parts' tasks (never wider); ``severity`` = the max of the
parts'.

Composition rules (checked at registration by ``check_parts`` and offline by test_compound.py):
  - at most ONE part per exclusive channel: sensing (one ``chaos.sensing_set`` config per server: a second set replaces
    the first), hand (one chaos hand body /World/Chaos/hand), temporal (the stall hook wraps ``ex.frame``; the restart
    hook pre-rolls the task in ``before_policy``);
  - scene / physics parts never set the same override key or author the same prim (test_compound.py checks the real
    overrides and layers of every compound on every task);
  - a restart (temporal) part combines only with parts that leave its pre-roll as the plain task: a SCHEDULED sensing
    part (light schedule / camera windows count from its arm tick) or a world part that is the same world before and
    after the reboot (a heavier boat). Never a hand (its triggers read the start world, which the pre-roll changes)
    nor a whole-episode image effect (it would act on the teacher's pre-roll). In such a compound the parts' ticks
    are HELD until every ``before_policy`` hook has run (``PolicyStart``, the last hook: after the restart pre-roll),
    so the schedule arms at the policy start: the pre-roll runs in the unperturbed world, and the schedule's timing
    never depends on the pre-roll's duration (episode.py ticks the scenario already in the 0.5 s start settle, before
    the pre-roll; GPU validity v2cw2_a P7 s900021 armed the dimmer there and its first step fell inside the 35 s
    pre-roll: fixed, see validity/compound.md).

``CompoundV2`` adds three forwards the framework's ``Compound`` lacks (see "Framework" below): the parts' tick records
are returned (episode.py writes them as ``chaos_tick`` events), ``plan["parts"][<part>]`` carries each part's LIVE plan
at the score (the hand's fire / strike records, the sensing server log, the stalls fired, the restart pre-roll),
and ``ws_snap0`` (the restart's wrong-station start snapshot) is forwarded from the part that set it.

Framework (proposed upstream change to ``Compound`` in __init__.py; this module does not edit it): ``tick`` should
return ``{part: info}`` of the parts' non-empty tick returns; ``before_score`` should refresh
``plan["parts"][p] = {**setup_info, **part.plan}`` (in a ``finally``); and a ``ws_snap0`` property should return the
first part's non-None ``ws_snap0``. Without them a compound runs identically but result.json misses the parts' firing
records and a restart part's wrong-station reference.
"""
from __future__ import annotations

import numpy as np

from . import SCENARIOS, Compound, register

# exclusive server / executor channels per family (module doc)
CHANNEL = {"sensing": "chaos.sensing_set config", "hand": "chaos hand body /World/Chaos/hand",
           "temporal": "executor hook (ex.frame wrap / before_policy pre-roll)"}
# sensing parts whose every effect is scheduled from the policy start (nothing acts before the first tick)
SCHEDULED_SENSING = ("light_dim_steps", "light_flicker", "camera_dropouts", "frozen_frames")
RESTART_OK_WORLD = ("boat_heavy",)  # world parts that are the same world before and after a reboot (module doc)


def _py(x):
    if isinstance(x, dict):
        return {str(k): _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_py(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def part_tasks(parts: list[str]) -> tuple:
    """The intersection of the parts' tasks, in the parts' first task order."""
    first = SCENARIOS[parts[0]].tasks
    return tuple(t for t in first if all(t in SCENARIOS[p].tasks for p in parts))


def check_parts(name: str, parts: list[str]) -> None:
    """The composition rules of the module doc (raises ValueError)."""
    if not 2 <= len(parts) <= 3 or len(set(parts)) != len(parts):
        raise ValueError(f"{name}: 2-3 distinct parts, got {parts}")
    fams = [SCENARIOS[p].family for p in parts]
    if "compound" in fams:
        raise ValueError(f"{name}: a compound of compounds")
    if len(set(fams)) < 2:
        raise ValueError(f"{name}: parts must mix families, got {fams}")
    for fam in CHANNEL:
        if fams.count(fam) > 1:
            raise ValueError(f"{name}: two {fam} parts share one {CHANNEL[fam]}")
    restart = [p for p in parts if type(SCENARIOS[p]).__name__ == "Restart"]
    if restart:
        bad = [p for p in parts if p not in restart and p not in SCHEDULED_SENSING and p not in RESTART_OK_WORLD]
        if bad:
            raise ValueError(f"{name}: {bad} would act on the restart pre-roll (module doc)")


class PolicyStart:
    """The compound's last ``before_policy`` hook (after a restart part's pre-roll): the parts tick from here on."""

    name = "chaos_v2_compound_policy_start"

    def __init__(self, sc: "CompoundV2"):
        self.sc = sc

    def before_policy(self, ctx, ex, stask):
        self.sc._live = True
        if isinstance(self.sc.plan, dict):
            self.sc.plan["parts_tick_from_t_sim"] = round(float(getattr(ex, "t", 0.0)), 4)
        return None


class CompoundV2(Compound):
    """``Compound`` + the parts' tick records, their live plans at the score and ``ws_snap0`` (module doc); with a
    restart part the parts' ticks are held until the policy starts (``PolicyStart``)."""

    def __init__(self, name: str, parts: list[str], description: str, exclude: dict | None = None, **kw):
        check_parts(name, parts)
        self.excluded = dict(exclude or {})  # task -> why the compound cannot be valid there (validity/compound.md)
        tasks = tuple(t for t in part_tasks(parts) if t not in self.excluded)
        if not tasks:
            raise ValueError(f"{name}: the parts share no task")
        kw.setdefault("severity", max(SCENARIOS[p].severity for p in parts))
        kw.setdefault("params", {"parts": {p: SCENARIOS[p].params for p in parts}})
        super().__init__(name, parts=parts, description=description, tasks=tasks, train_ok=False, **kw)
        self._ws_snap0 = None
        self._live = False

    def gated(self) -> bool:
        """Parts tick only from the policy start (a restart part pre-rolls the task in before_policy)."""
        return any(type(SCENARIOS[p]).__name__ == "Restart" for p in self._parts)

    def reset(self) -> None:
        super().reset()
        self._live = False

    def hooks(self, spec):
        hs = super().hooks(spec)
        return hs + [PolicyStart(self)] if self.gated() else hs

    def tick(self, bench, t_sim):
        if self.gated() and not self._live:
            return None
        out = {}
        for s in self._bind():
            r = s.tick(bench, t_sim)
            if r:
                out[s.name] = r
        return out or None

    def refresh_plan(self) -> None:
        parts = self.plan.setdefault("parts", {}) if isinstance(self.plan, dict) else {}
        for s in self.subs:
            parts[s.name] = {**(parts.get(s.name) or {}), **_py(s.plan or {})}

    def before_score(self, task):
        try:
            super().before_score(task)
        finally:
            self.refresh_plan()

    @property
    def ws_snap0(self):
        for s in self.subs:
            v = getattr(s, "ws_snap0", None)
            if v is not None:
                return v
        return self._ws_snap0

    @ws_snap0.setter
    def ws_snap0(self, v):
        self._ws_snap0 = v


def _c(name: str, parts: list[str], story: str, numbers: str, exclude: dict | None = None) -> CompoundV2:
    return CompoundV2(name, parts, f"{story} Parts: {numbers}", exclude=exclude)


COMPOUNDS = (
    _c("cmp_glare_knock", ["glare_lamp", "hand_knock_carried"],
       "A work lamp left on beside the cell while a colleague reaching past swats the carried object.",
       "v2:glare_lamp (an LED spot 0.8-1.1 m from the workspace, 55-70 deg up, 16-24 deg half-cone, aimed at a drawn point "
       "of the top image's centre region at 300-1000x the high-bay's illuminance there: that region blows out in the top "
       "and wrist views; whole episode) + v2:hand_knock_carried (the chaos hand jabs the carried object when it is first "
       "lifted 2 cm, fallback U(8, 11) s P4a / U(25, 45) s T2/T3: flat fingers through its predicted position at a "
       "0.3-0.6 m/s min-jerk peak, 4-8 cm past contact)."),
    _c("cmp_flicker_push", ["light_flicker", "hand_push_target"],
       "A failing light driver flickers while someone pushes the target before the robot has it.",
       "v2:light_flicker (bursts of 2-4 s in which the high-bay flickers at 4-10 Hz down to 5-25 % for 35-60 % of each "
       "period, the first 1-5 s in, then every 8-20 s) + v2:hand_push_target (at U(0, 0.4) s P4a / U(2, 5) s T2/T3 the "
       "hand pushes the target, held back while it is lifted / within 6 cm of a TCP, 3-8 cm at a 0.15-0.45 m/s peak). "
       "Not on P4b (see exclude).",
       # P4b: hand_push_target's direction fan-out only checks the hand's path, not that the pushed boat stays on the
       # bench: dev seed 900028 (v2cw2_a) pushed the boat (staged 8 mm over bench_mobile_3's front edge) off the bench
       # onto the floor -> the task is impossible for every policy. Dropped for validity (hand.py is not this module's).
       exclude={"P4b": "hand_push_target can push the boat off the bench's front edge (dev seed 900028: boat on the floor)"}),
    _c("cmp_clutter_dropouts", ["extra_objects", "camera_dropouts"],
       "A crowded bench and a flaky camera cable.",
       "v2:extra_objects (2-4 lab objects: kimwipes box, wash bottle, 4 in crucible, ceramic foam, furnace tray, at "
       "collision-free spots within 0.30 m of the target or its path, P1 0.40 m, P6 0.45 m, >= 12 mm from everything) "
       "+ v2:camera_dropouts (one camera, drawn per window, delivers black frames and no depth for 0.5-2.0 s, the first "
       "1-4 s in, then one every 3-8 s, whole episode)."),
    _c("cmp_leftovers_occluded", ["leftovers", "occlusion_top"],
       "The previous user left their things behind, and their sleeve / a cable / a glove hangs in front of the top camera.",
       "v2:leftovers (P4a a ball already in the boat; P1 a non-carton ball in the dish; P2/P7 a 24.5-27.5 g ball on the "
       "pan after zeroing, the display shows it; P4b/P4c/P5 a 4 in stainless crucible on the hearth; P6 the probe lying "
       "on the bench) + v2:occlusion_top (a render-only object 8-14 cm from the top lens covering 20-40 % of the top "
       "image from its left or right edge, tilted +-15 deg; Praxis's top view the same; whole episode)."),
    _c("cmp_greasy_gloves", ["lens_smudge", "ball_friction_extreme"],
       "Someone handled the sample and a wrist camera with greasy (or tacky) gloves.",
       "v2:lens_smudge (2-4 blobs of 12-25 % of the image width on one wrist lens, drawn: blurred 3 % of the width and "
       "veiled 30-45 % toward white; whole episode) + v2:ball_friction_extreme (the ball's static friction 0.05-0.08, "
       "combine min, or 1.0-1.3, combine max, drawn per seed; P1 the carton's balls)."),
    _c("cmp_compute_overload", ["frozen_frames", "stall_jitter"],
       "The robot computer is overloaded: camera frames freeze and the control loop stutters.",
       "v2:frozen_frames (one camera, drawn per window, keeps returning its frame for 1.0-2.0 s, the first 2-5 s in, "
       "then every 4-10 s) + v2:stall_jitter (control stalls of 67-133 ms every 0.5-2.0 s, from 1 s to 3x the teacher's "
       "typical episode time + 30 s: the command held, the trajectory clock paused)."),
    _c("cmp_cart_bumped", ["cart_parked_badly", "extrinsic_bump"],
       "The cart was rolled in carelessly: parked off its mark, and the cameras knocked in their mounts on the way in.",
       "v2:cart_parked_badly (50-80 mm off its mark and turned 5-8 deg, in the per-task collision-free directions) + "
       "v2:extrinsic_bump (the top camera 1-3 cm and 2-5 deg off its calibrated pose, one wrist camera rotated 3-8 deg "
       "in its mount; frames report the calibrated poses; whole episode)."),
    _c("cmp_brownout_restart", ["light_dim_steps", "restart_late"],
       "A mains brown-out: the lights drop and step, and the robot controller reboots late in the task.",
       "v2:restart_late (setup: the scripted teacher pre-rolls the task to a late nothing-held boundary drawn per seed: "
       "P2/P7 reading taken with the ball on the pan or the ball back in its dish, P4c door lowered shut, P5 boat at the "
       "furnace lip; both arms return to the start pose; then the policy runs the whole task) + v2:light_dim_steps "
       "(armed at the policy start, after the pre-roll, which runs in normal light: every lab light drops to 10-15 % "
       "and 2700-3000 K 2-5 s into the policy, then steps to 35-50 % for 4-10 s every 15-30 s)."),
    _c("cmp_heavy_restart", ["boat_heavy", "restart_early"],
       "A boat filled with powder (twice the weight) and a controller reboot early in the task.",
       "v2:boat_heavy (the alumina boat 0.62 kg instead of 0.31 kg, inertia x2, the whole episode incl. the pre-roll) + "
       "v2:restart_early (setup: the teacher pre-rolls to the first nothing-held boundary: P4b door lifted, P4c boat "
       "pushed home, P5 door lifted; both arms return to the start pose; then the policy runs the whole task)."),
    _c("cmp_wet_bench_stalls", ["surface_slippery", "stall_long"],
       "Spilled solvent makes the bench slippery while the controller's network link hiccups.",
       "v2:surface_slippery (the task's work surfaces, + the hearth and lip P4c P5, the MP-1 top P6, at static "
       "friction 0.10-0.15, dynamic 0.9x, combine min) + v2:stall_long (2-4 control freezes of 0.80-1.50 s, one per "
       "equal slot of [1 s, 0.8x the teacher's typical episode time]: the command held, the trajectory clock paused)."),
)
register(*COMPOUNDS)
