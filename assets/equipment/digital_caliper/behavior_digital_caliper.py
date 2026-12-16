"""Behaviour of digital_caliper (Uline H-7352, 0-153 mm, 0.01 mm resolution).

Pure Python + pxr. The reading comes from physics only: exowatt:reading_mm = slide coordinate (m, 0 = measuring
faces touching) x 1000 - exowatt:zero_mm, rounded to the 0.01 mm resolution. exowatt:cmd_zero = true zeroes
the display at the current opening (the ZERO key). Power off -> reading 0 (blank LCD).

Slide (gib / thumb-roller) friction: Coulomb stick-slip on the slide's own drive (CoulombJoint, exowatt:slide_friction_n,
stepped every physics step with the live joint position when a harness is attached; GPU PhysX ignores pure drive
damping, which modelled it until 2026-11-13).

validation_scenario: close the caliper on a 28 mm densetone (default d25, faceted 56-point hull) held between
the outside jaws and check the reading is 26.7-28.7 mm (2 x the hull's facet distance .. 2 x circumradius).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_lib"))
from coulomb import CoulombJoint  # noqa: E402


class Behavior:
    def __init__(self, stage, root_path):
        self.stage = stage
        self.root_path = str(root_path)
        self.root = stage.GetPrimAtPath(self.root_path)
        self.harness = None
        # gib / thumb-roller friction: Coulomb stick-slip on the slide's own drive (GPU ignores drive damping)
        self._slide_fr = CoulombJoint(stage, f"{self.root_path}/joints/slide",
                                      float(self._get("slide_friction_n", 0.0) or 0.0),
                                      float(self._get("slide_presliding_m", 0.0005) or 0.0005),
                                      stick_damping=float(self._get("slide_stick_damping_nsm", 0.0) or 0.0))

    def _get(self, name, default=None):
        a = self.root.GetAttribute(f"exowatt:{name}")
        return a.Get() if a and a.HasValue() else default

    def _set(self, name, value):
        a = self.root.GetAttribute(f"exowatt:{name}")
        if a:
            a.Set(value)

    def opening_m(self):
        if self.harness is None:
            raise RuntimeError("joint positions come from the harness / lab runtime (ctx.joint_pos)")
        return float(self.harness.joint_pos("slide"))

    def step(self, dt):
        try:
            q = self.opening_m()
        except Exception:  # noqa: BLE001
            return
        self._slide_fr.step(q, dt)              # live joint position (harness) only: opening_m() raised otherwise
        if self._get("cmd_zero", False):
            self._set("zero_mm", round(q * 1000.0, 2))
            self._set("cmd_zero", False)
        if not self._get("power", True):
            self._set("reading_mm", 0.0)
            return
        self._set("reading_mm", round(q * 1000.0 - float(self._get("zero_mm", 0.0)), 2))


# ------------------------------------------------------------------------------ validation scenario
def _quat_rotate(qxyzw, v):
    x, y, z, w = qxyzw
    # v' = v + 2 w (u x v) + 2 u x (u x v)
    ux, uy, uz = x, y, z
    cx, cy, cz = uy * v[2] - uz * v[1], uz * v[0] - ux * v[2], ux * v[1] - uy * v[0]
    c2x, c2y, c2z = uy * cz - uz * cy, uz * cx - ux * cz, ux * cy - uy * cx
    return [v[0] + 2 * (w * cx + c2x), v[1] + 2 * (w * cy + c2y), v[2] + 2 * (w * cz + c2z)]


def _spawn_held_densetone(ctx, name, pos, quat_xyzw=(0.0, 0.0, 0.0, 1.0)):
    """A densetone 'held in the hand' between the jaws: gravity off, no contact with the test floor (the jaw
    mid-plane is only 3.25 mm above the bench, so a ball resting on the bench cannot be gauged at its equator)
    and guided along the measuring axis by a prismatic 'hand' joint from the world. It collides with the
    caliper normally."""
    from pathlib import Path
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics
    usd = Path(__file__).resolve().parents[1] / "densetone" / "densetone.usda"
    p = ctx.stage.DefinePrim(f"/World/{name}", "Xform")
    p.GetReferences().AddReference(str(usd))
    x = UsdGeom.Xformable(p)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(*pos))
    p.AddAppliedSchema("PhysxRigidBodyAPI")
    p.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(True)
    p.CreateAttribute("physxRigidBody:linearDamping", Sdf.ValueTypeNames.Float).Set(2.0)   # hand steadiness
    fp = UsdPhysics.FilteredPairsAPI.Apply(p)
    for other in ("/World/floor", "/World/support"):
        if ctx.stage.GetPrimAtPath(other):
            fp.CreateFilteredPairsRel().AddTarget(other)
    # the hand: a prismatic guide from the world along the caliper's measuring axis (beam X), so the ball can
    # only slide between the jaws (no squirting out of the 3.5 mm thick jaws over a facet)
    j = UsdPhysics.PrismaticJoint.Define(ctx.stage, f"/World/{name}_hand")
    j.CreateAxisAttr("X")
    j.CreateBody1Rel().SetTargets([p.GetPath()])
    qx, qy, qz, qw = quat_xyzw
    j.CreateLocalPos0Attr(Gf.Vec3f(*[float(v) for v in pos]))
    j.CreateLocalRot0Attr(Gf.Quatf(float(qw), float(qx), float(qy), float(qz)))
    j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    j.CreateLocalRot1Attr(Gf.Quatf(float(qw), float(qx), float(qy), float(qz)))
    return p


def _hold_beam(ctx):
    """The other hand holds the beam on the bench (a world FixedJoint at its current pose): a push on the slider
    above the 1.0 N slide friction would otherwise drag the 0.17 kg caliper along the bench (its ~1.7 N weight x the
    bench mu holds less than the slide friction), as a real one would be without a hand on it."""
    from pxr import Gf, UsdPhysics
    pos, q = ctx.body_pose("body")                    # q = (x, y, z, w)
    j = UsdPhysics.FixedJoint.Define(ctx.stage, "/World/caliper_beam_hand")
    j.CreateBody1Rel().SetTargets([f"{ctx.root_path}/body"])
    j.CreateLocalPos0Attr(Gf.Vec3f(*[float(v) for v in pos]))
    j.CreateLocalRot0Attr(Gf.Quatf(float(q[3]), float(q[0]), float(q[1]), float(q[2])))
    j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    return j


def _ball_pos(ctx, p):
    from pxr import Usd, UsdGeom
    m = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    t = m.ExtractTranslation()
    return [t[0], t[1], t[2]]


def validation_scenario(ctx):
    res = {}
    root = ctx.stage.GetPrimAtPath(ctx.root_path)
    g = dict((root.GetCustomDataByKey("exowatt") or {}).get("geometry", {}) or {})
    f_fr = float(ctx.attr("slide_friction_n") or 0.0)     # slide Coulomb friction: every push below it sticks
    ctx.step(0.3)
    res["closed_reads_zero"] = {"pass": abs(ctx.attr("reading_mm")) <= 0.05, "reading_mm": ctx.attr("reading_mm"),
                                "q_m": ctx.joint_pos("slide")}
    def thumb(v_cmd, seconds, f_max=3.0):
        """a thumb on the slider servoing its speed to v_cmd (m/s): the slide friction plus 5 N s/m x speed error
        (with the old 5 N s/m damping a constant 0.6 N push ran at ~0.12 m/s; with Coulomb friction a constant net
        force accelerates all the way into the end stop)"""
        q_prev = ctx.joint_pos("slide")
        for _ in range(int(round(seconds / ctx.dt))):
            q_now = ctx.joint_pos("slide")
            v = (q_now - q_prev) / ctx.dt
            q_prev = q_now
            f = math.copysign(f_fr, v_cmd) + 5.0 * (v_cmd - v)
            ctx.press("slider", max(-f_max, min(f_max, f)), ctx.dt)

    _hold_beam(ctx)
    ctx.step(0.1)
    # open fully (pinch the slider housing, push +X at 0.1 m/s): must stop at the beam-end stop, 153 mm
    thumb(0.10, 3.0)
    ctx.step(0.3)
    q_open = ctx.joint_pos("slide")
    res["opens_to_end_stop"] = {"pass": abs(q_open - g.get("range_m", 0.153)) <= 0.002, "q_m": q_open,
                                "reading_mm": ctx.attr("reading_mm")}
    # a 28 mm densetone held between the outside jaws, 6 mm off the fixed jaw face, then close the slider on it
    bpos, bq = ctx.body_pose("body")
    r_ball = 0.014
    local = [g.get("jaw_face_x", 0.0) + r_ball + 0.006, g.get("measure_y", -0.024), g.get("jaw_midplane_z", 0.00325)]
    off = _quat_rotate(bq, local)
    w = [bpos[0] + off[0], bpos[1] + off[1], bpos[2] + off[2]]
    ball = _spawn_held_densetone(ctx, "dt_gauge", w, bq)
    ctx.step(0.2)
    thumb(-0.05, 4.0)                        # close at 50 mm/s like a thumb on the roller, onto the ball (the
    #                                         beam held by the other hand, _hold_beam)
    rd_pushed = ctx.attr("reading_mm")
    ctx.press("slider", -(f_fr + 0.3), 1.0)  # light gauging pressure (0.3 N net over the friction), then read
    rd = ctx.attr("reading_mm")
    bp = _ball_pos(ctx, ball)
    b1, _ = ctx.body_pose("body")
    res["beam_stayed_put"] = {"pass": True, "beam_moved_mm": round(1000 * sum((b1[i] - bpos[i]) ** 2 for i in range(3)) ** 0.5, 2),
                              "note": "info: the beam is held by the other hand (world fixed joint) while the slider is pushed"}
    ctx.log(f"densetone gauged: reading {rd} mm (thumb close {rd_pushed} mm), ball at {[round(v, 4) for v in bp]}")
    res["reads_densetone_28mm"] = {"pass": 26.7 <= rd <= 28.7, "reading_mm": rd, "reading_at_push_mm": rd_pushed,
                                   "expected_mm": [26.7, 28.7],
                                   "note": "densetone d25 collider = 56-point hull, facet distance 13.34 mm, "
                                           "circumradius 14.34 mm (densetone/README.md)"}
    # zero at the ball, then the reading is the deviation
    ctx.set_attr("cmd_zero", True)
    ctx.press("slider", -(f_fr + 0.3), 0.1)  # still holding the gauging pressure (released, the slide springs back
    #                                         up to its friction presliding distance)
    res["zero_key"] = {"pass": abs(ctx.attr("reading_mm")) <= 0.05, "reading_mm": ctx.attr("reading_mm"),
                       "zero_mm": ctx.attr("zero_mm")}
    ctx.set_attr("zero_mm", 0.0)
    return res
