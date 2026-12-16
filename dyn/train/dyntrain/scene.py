"""MJCF scenes for R1 / R2 built from a RungSpec. One MJCF serves CPU MuJoCo and MJX.

Robot: a NAMED STAND-IN for the CPU start, a Cartesian stage (slide joints, PD position servos) carrying a blocker (R1) or
a mounted cup (R2, H2-style tool as end-effector). No joint ranges, no ctrl / force ranges (D103): the stage is free.
The recorded 6-joint arm replaces it on the GPU trainer (swap this file; the task code reads generic joint state).

Collision groups: statics (table, floor) contype 1 / conaffinity 2; ball 2 / 5; tool 4 / 2 -> ball hits everything,
the tool never touches the table (it hovers; a blocker sliding on the table would add a friction it does not need).
"""
import math
from .spec import RungSpec, Z_T, FLOOR_Z


def damp_ratio_for_restitution(e: float) -> float:
    """MuJoCo solref (timeconst, dampratio): a damped spring contact; e = exp(-z*pi/sqrt(1-z^2)) -> z."""
    l = -math.log(max(min(e, 0.999), 1e-3))
    return l / math.sqrt(math.pi ** 2 + l ** 2)


def solref_direct(t_c: float, e: float, d: float = 0.999):
    """sim-fidelity.md recipe: a linear spring-damper contact lasting t_c with restitution e (direct mode, mass-normalized)."""
    l = -math.log(max(min(e, 0.999), 1e-3))
    z = l / math.sqrt(math.pi ** 2 + l ** 2)
    wn = math.pi / (t_c * math.sqrt(1 - z * z))
    return -wn * wn / d, -2 * z * wn / d


SOLIMP = "0.999 0.999 0.001 0.5 2"
# Ball contacts (sim-fidelity.md, binding): every ball contact spans >= 8 solver steps (bouncy) / >= 16 (lossy); never
# the engine default (solref 0.02 1 = no bounce). (pair, t_c s, e, friction, condim); values marked (u) unverified.
CONTACTS = {
    "r1": {"table": (0.004, None, None, 6), "tool": (0.008, 0.03, 0.8, 3), "floor": (0.004, 0.5, 0.8, 3)},
    # r2 cup: condim 6 (rolling resistance of the foam lining, same rolling coefficient as the foam ball; working value,
    # unverified): with condim 3 a caught ball circled the cup bottom at ~0.1 m/s and never met the 0.05 m/s hold rule
    "r2": {"table": (0.006, None, None, 3), "tool": (0.008, 0.20, 0.8, 6), "floor": (0.004, 0.5, 0.8, 3)},
}


def steps_per_contact(spec):
    return {k: round(v[0] / spec.phys_dt, 1) for k, v in CONTACTS[spec.family[:2]].items()}


STAGE_HOME = {"r1": (0.375, 0.0, Z_T), "r2": (0.40, 0.0, Z_T + 0.22)}
STAGE_KP = 400.0
STAGE_MASS = 0.25
PAD_DAMP = 6.0   # damped foam pad on the R1 blocker, over-damped contact: rebound ~3 % (working value, unverified)


def build_mjcf(spec: RungSpec) -> str:
    b = spec.ball
    rung = spec.family[:2]
    roll = b.rolling * b.radius            # MuJoCo rolling friction has units of length
    hx, hy, hz = STAGE_HOME[rung]
    axes = ["x", "y"] if rung == "r1" else ["x", "y", "z"]
    mtot = STAGE_MASS * (len(axes) + 1)
    kv = 2.0 * math.sqrt(STAGE_KP * mtot)  # critically damped servo
    tool_names = []
    if rung == "r1":
        tool = (f'<geom name="tool" type="box" size="0.012 0.05 0.02" pos="0 0 {0.0215:.4f}" mass="{STAGE_MASS}" '
                f'contype="0" conaffinity="0" rgba=".2 .4 .8 1"/>')
        tool_names.append("tool")
    else:
        walls = []
        n, R, h = 16, 0.079, 0.045
        for i in range(n):
            a = 2 * math.pi * i / n
            walls.append(
                f'<geom name="wall{i}" type="box" size="0.004 {R * math.tan(math.pi / n) + 0.002:.4f} {h}" '
                f'pos="{R * math.cos(a):.4f} {R * math.sin(a):.4f} {h + 0.005:.4f}" euler="0 0 {a:.4f}" mass="0.01" '
                f'contype="0" conaffinity="0" rgba=".2 .4 .8 1"/>')
            tool_names.append(f"wall{i}")
        # cup floor: a regular OCTAGON from two boxes (0 and 45 deg; apothem 0.0698, circumradius 0.0755, inside the
        # walls' inner face at 0.075). Until 00:5xZ Dec 2 it was a cylinder (r 0.079, half-height 5 mm): MJX's
        # sphere-cylinder collision let the ball through the floor and kept a resting ball jittering at 0.01-0.04 m/s
        # (tools/cup_drop_agree.py: 24 drops, CPU 20 held vs MJX 10, 5 through the floor; with the box floor both 20,
        # the same drops). That was the R2 jitted-env defect (expert 0.61 CPU vs 0.09 jitted, air off).
        a_oct = 0.0755 * math.cos(math.pi / 8)
        tool = (f'<geom name="tool" type="box" size="{a_oct:.4f} {a_oct:.4f} 0.005" pos="0 0 0" mass="{STAGE_MASS / 2}" '
                f'contype="0" conaffinity="0" rgba=".2 .4 .8 1"/>'
                f'<geom name="tool2" type="box" size="{a_oct:.4f} {a_oct:.4f} 0.005" pos="0 0 0" euler="0 0 {math.pi / 4:.5f}" '
                f'mass="{STAGE_MASS / 2}" contype="0" conaffinity="0" rgba=".2 .4 .8 1"/>' + "".join(walls))
        tool_names += ["tool", "tool2"]
    open_b, close_b, acts = "", "", ""
    for ax in axes:
        vec = {"x": "1 0 0", "y": "0 1 0", "z": "0 0 1"}[ax]
        open_b += (f'<body name="stage_{ax}" gravcomp="1"><inertial pos="0 0 0" mass="{STAGE_MASS}" diaginertia="1e-3 1e-3 1e-3"/>'
                   f'<joint name="s{ax}" type="slide" axis="{vec}" armature="0.01"/>')
        close_b += "</body>"
        acts += f'<position name="a{ax}" joint="s{ax}" kp="{STAGE_KP}" kv="{kv:.3f}"/>'
    C = CONTACTS[rung]
    pairs = []

    def pair(g, key, e=None, mu=None):
        t_c, e0, mu0, condim = C[key]
        e = e if e is not None else e0
        mu = mu if mu is not None else mu0
        k, bb = solref_direct(t_c, e)
        fr = f"{mu} {mu} 0.005 {roll:.2e} {roll:.2e}"
        pairs.append(f'<pair name="ball_{g}" geom1="ball" geom2="{g}" condim="{condim}" friction="{fr}" '
                     f'solref="{k:.4e} {bb:.4e}" solimp="{SOLIMP}"/>')
    pair("table", "table", e=b.restitution_table, mu=b.friction)
    pair("floor", "floor")
    for g in tool_names:
        pair(g, "tool")
    air = spec.air
    opt_air = 'density="1.225" viscosity="1.8e-5"' if air else 'density="0" viscosity="0"'
    # MJX has no implicitfast with fluid drag; Euler with air (sim-fidelity 4.1: Euler and implicitfast gave identical
    # ball rows at 7.7-15 kHz), the same integrator on both backends so the CPU / MJX equivalence check holds.
    integ = "Euler" if air else "implicitfast"
    # Magnus coefficient 0.65 (21:4xZ Dec 1, jh-l13-dyn-train2 probe, MuJoCo 4.1.0, 70 mm ball, v 3 m/s, w 50 rad/s):
    # the ellipsoid model adds a spin-dependent force +0.5 rho V (v x w) whatever the coefficients (the added-mass
    # term), and its Magnus term is c rho V (w x v). At c = 0.3 the net pushed a TOPSPIN ball UP (+0.2 rho V |w x v|):
    # the wrong sign for a real ball. c = 0.65 gives the net +0.15 rho V (w x v) (topspin dips), the force jaxenv.py
    # applies (named working value, unverified against measured lift; R2 spin <= 10 rev/s).
    fluid = 'fluidshape="ellipsoid" fluidcoef="0.235 0.25 0.0 1.0 0.65"' if air else ""
    inertia = (2.0 / 3.0 if b.hollow else 2.0 / 5.0) * b.mass * b.radius ** 2
    return f"""<mujoco model="{spec.family}">
  <option timestep="{spec.phys_dt}" gravity="0 0 -9.81" {opt_air} integrator="{integ}" cone="elliptic"/>
  <worldbody>
    <geom name="floor" type="plane" size="6 6 0.1" pos="0 0 {FLOOR_Z}" contype="0" conaffinity="0"/>
    <geom name="table" type="box" size="0.65 0.8 0.02" pos="0.35 0 {Z_T - 0.02}" contype="0" conaffinity="0" rgba=".55 .5 .45 1"/>
    <body name="ball" pos="0.9 0 {Z_T + b.radius}">
      <freejoint name="ball"/>
      <inertial pos="0 0 0" mass="{b.mass}" diaginertia="{inertia:.3e} {inertia:.3e} {inertia:.3e}"/>
      <geom name="ball" type="sphere" size="{b.radius}" contype="0" conaffinity="0" {fluid} rgba="1 .5 .1 1"/>
    </body>
    <body name="stage" pos="{hx} {hy} {hz}">
      {open_b}
        <body name="tool_body" gravcomp="1">{tool}</body>
      {close_b}
    </body>
  </worldbody>
  <contact>{"".join(pairs)}</contact>
  <actuator>{acts}</actuator>
</mujoco>"""
