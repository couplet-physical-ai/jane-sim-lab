"""Shared behaviour + validation scenario for the 2-door locking steel cabinets (cabinet_tall_1/2,
cabinet_short_1). Pure Python, no Isaac import. The cabinet is not a machine: the behaviour only
publishes `exowatt:latched` (True while handle_turn < UNLATCH_RAD, i.e. the lock-bar tips are still in
the keeper pockets). All mechanics (cam, bars, stops, door overlap) are physical in the USD.

validation_scenario(ctx) runs the real operating sequence with forces at the affordance frames:
  1 pull door_r by the lever (lever down)            -> door_r stays shut (lock bars hold)
  2 pull door_l by its free edge                     -> door_l stays shut (door_r overlap lip holds)
  3 turn the lever to the hinge side                 -> handle reaches its +90 deg stop, bars retract
  4 hold the lever turned + pull door_r              -> door_r swings open
  5 release the lever                                -> lever falls back (own weight), door stays open
  6 pull door_l by its edge                          -> door_l swings open
  7 push door_l closed                               -> back on its frame stop
  8 hold lever turned + push door_r closed           -> back on its frame stop
  9 release the lever, pull door_r again             -> relatched, door stays shut
"""
from __future__ import annotations

import math

UNLATCH_RAD = math.radians(72.0)   # bar tips clear the keeper lips (12 mm of 15 mm stroke)


class Behavior:
    def __init__(self, stage, root_path):
        self.stage = stage
        self.root_path = root_path
        self.harness = None
        self._attr = stage.GetPrimAtPath(root_path).GetAttribute("exowatt:latched")

    def step(self, dt):
        h = self.harness
        if h is None or not self._attr:
            return
        try:
            q = h.joint_pos("handle_turn")
        except Exception:  # noqa: BLE001
            return
        latched = bool(q < UNLATCH_RAD)
        if self._attr.Get() != latched:
            self._attr.Set(latched)


JOINTS = ("door_l_hinge", "door_r_hinge", "handle_turn", "bar_top_slide", "bar_bot_slide")


def _sample(ctx):
    for j in JOINTS:          # the harness unwraps revolute angles between successive reads: read often
        ctx.joint_pos(j)


def _alt(ctx, a, fa, b, fb, seconds):
    """Two hands at once: alternate one-step presses on two affordances."""
    n = max(1, int(round(seconds / ctx.dt / 2)))
    for k in range(n):
        ctx.press(a, fa, ctx.dt)
        ctx.press(b, fb, ctx.dt)
        if k % 6 == 0:
            _sample(ctx)


def _press(ctx, aff, f, seconds):
    t = 0.0
    while t < seconds - 1e-9:
        dt = min(0.05, seconds - t)
        ctx.press(aff, f, dt)
        _sample(ctx)
        t += dt


def _wait(ctx, seconds):
    t = 0.0
    while t < seconds - 1e-9:
        ctx.step(min(0.05, seconds - t))
        _sample(ctx)
        t += 0.05


def validation_scenario(ctx):
    q = ctx.joint_pos
    deg = math.degrees
    out = {}

    def rec(name, ok, **kw):
        out[name] = dict({"pass": bool(ok)}, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in kw.items()})
        ctx.log(f"{name}: {'PASS' if ok else 'FAIL'} {kw}")

    _wait(ctx, 0.5)
    _press(ctx, "door_r_pull", 30.0, 1.0)
    rec("1_latched_door_r_holds_30N", abs(q("door_r_hinge")) < math.radians(1.0),
        door_r_deg=deg(q("door_r_hinge")), handle_deg=deg(q("handle_turn")))
    _press(ctx, "door_l_edge", 30.0, 1.0)
    rec("2_door_l_held_by_door_r_lip_30N", abs(q("door_l_hinge")) < math.radians(1.0),
        door_l_deg=deg(q("door_l_hinge")))
    _press(ctx, "lever", 4.0, 1.0)
    rec("3_lever_turns_to_open_stop_and_cam_retracts_bars",
        q("handle_turn") > math.radians(85) and q("bar_top_slide") < -0.013 and q("bar_bot_slide") > 0.013,
        handle_deg=deg(q("handle_turn")), bar_top_mm=q("bar_top_slide") * 1000, bar_bot_mm=q("bar_bot_slide") * 1000,
        latched_attr=ctx.attr("latched"))
    _alt(ctx, "lever", 4.0, "door_r_pull", 25.0, 2.0)
    rec("4_door_r_opens_with_lever_held", q("door_r_hinge") > math.radians(60), door_r_deg=deg(q("door_r_hinge")),
        handle_deg=deg(q("handle_turn")))
    _wait(ctx, 3.0)
    rec("5_lever_released_falls_back", q("handle_turn") < math.radians(5), handle_deg=deg(q("handle_turn")),
        door_r_deg=deg(q("door_r_hinge")))
    _press(ctx, "door_l_edge", 25.0, 2.0)
    rec("6_door_l_opens_after_door_r", q("door_l_hinge") < -math.radians(60), door_l_deg=deg(q("door_l_hinge")))
    _press(ctx, "door_l_edge", -25.0, 2.0)
    _press(ctx, "door_l_edge", -5.0, 1.0)
    _wait(ctx, 0.5)
    rec("7_door_l_closes_on_frame_stop", abs(q("door_l_hinge")) < math.radians(2.0), door_l_deg=deg(q("door_l_hinge")))
    _alt(ctx, "lever", 4.0, "door_r_pull", -25.0, 3.0)
    _alt(ctx, "lever", 4.0, "door_r_pull", -10.0, 0.5)
    rec("8_door_r_closes_with_lever_held", abs(q("door_r_hinge")) < math.radians(2.0),
        door_r_deg=deg(q("door_r_hinge")), handle_deg=deg(q("handle_turn")))
    _press(ctx, "lever", -3.0, 0.5)
    _wait(ctx, 1.0)
    _press(ctx, "door_r_pull", 30.0, 1.0)
    rec("9_relatched_door_r_holds_30N", abs(q("door_r_hinge")) < math.radians(1.0) and q("handle_turn") < math.radians(5),
        door_r_deg=deg(q("door_r_hinge")), handle_deg=deg(q("handle_turn")), bar_top_mm=q("bar_top_slide") * 1000,
        latched_attr=ctx.attr("latched"))
    return out

