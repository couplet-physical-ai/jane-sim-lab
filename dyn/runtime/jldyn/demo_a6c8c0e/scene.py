"""Dynamics demo scene: the lab's own arm (Orb's MJCF of the P4a station, left YAM-class 6-DoF arm + parallel
gripper, as compiled for the MuJoCo lanes) lifted out of the station onto a clean table, plus a ball and,
for the catch task, a foam-lined cup held as the end-effector tool.

What is kept from the lab model, unchanged: link geometry (visual + convex collision hulls), inertias, joint damping /
armature / friction loss, the position actuators (kp, kv) and the finger mimic coupling. Gravity compensation on the
arm bodies (gravcomp=1) as the lab's MuJoCo backend does. D103: no joint, velocity, torque or workspace bound is
added; the recorded motor ceilings are reference data only (RECORDED_CEILING, reported against the logged torques).
"""
from __future__ import annotations

import os
from pathlib import Path

DYN_ROOT = os.environ.get("DYN_ROOT", str(Path(__file__).resolve().parents[3]))  # the dyn/ directory
JH_ROOT = os.environ.get("JH_ROOT", os.path.join(DYN_ROOT, "work"))  # scratch, recordings, plates, lab build

import re
from pathlib import Path

LAB_SCENE = Path(os.environ.get("DYN_LAB_SCENE", os.path.join(JH_ROOT, "mujoco/build/4ef1f048297e/lab-p4a/build/mujoco/scene.xml")))
ARM = "bench/left_arm/follower_l_"
RECORDED_CEILING = {"joint1": 28.0, "joint2": 28.0, "joint3": 28.0, "joint4": 10.0, "joint5": 10.0, "joint6": 10.0}
TABLE_Z = 0.75          # table top height (m)
ARM_BASE = (0.0, 0.0, TABLE_Z)
TABLE_HALF = (0.75, 0.75)  # half extents in x, y; table spans x in [-0.35, 1.15]
TABLE_CX = 0.40

# balls per ladder.md section 1A: R1 = the lab's dense stone sphere 28 mm / 26 g; R2/R3 slow pace = foam 70 mm / 15 g
BALLS = {"trap": (0.014, 0.026), "catch": (0.035, 0.015)}
CUP = dict(r_in=0.065, h=float(__import__("os").environ.get("JH_CUPH", "0.11")), wall=0.006)
# ball contact: R2/R3 foam ball as first built; R1 dense stone: friction 0.5, rolling resistance coeff 0.005 (MuJoCo
# rolling length = 0.005 r), stiff contact (2 ms), priority 2 so its values govern ball-table and ball-pad pairs
# (since 18:55Z, research/L13/dynamics/sim-fidelity.md): every ball contact is an explicit <pair> with a direct-mode
# spring-damper solref tuned to the target restitution e over a contact time t_c spanning >= 8 solver steps;
# dt 0.25 ms (4 kHz). The ball geom itself has no dynamic contacts (contype 0), so only these pairs act.
# Values marked (u) are unverified working values (ladder.md 1A / sim-fidelity.md table).
BALL_PAIRS = {
    # task: {partner kind: (e, t_c s, friction 5-vector, condim)}
    # catch (since 19:15Z): every pair at t_c 2 ms with dt 0.25 ms = sim-fidelity.md's 4 kHz / 2 ms recommendation
    "catch": {"table": (0.55, 0.002, "0.6 0.6 0.005 0.0001 0.0001", 4),     # foam ball on table (u)
              "floor": (0.55, 0.002, "0.6 0.6 0.005 0.0001 0.0001", 4),
              "cup": (float(__import__("os").environ.get("JH_CUPE", "0.25")), 0.002, "0.9 0.9 0.005 0.0001 0.0001", 4),       # foam ball on the cup's foam lining (u)
              "arm": (0.55, 0.002, "0.6 0.6 0.005 0.0001 0.0001", 4)},
    "trap": {"table": (0.55, 0.002, "0.5 0.5 0.001 0.00007 0.00007", 6),   # dense stone on table (u); rolling c_rr 0.005
             "floor": (0.55, 0.002, "0.5 0.5 0.001 0.00007 0.00007", 6),
             "pad": (0.40, 0.002, "1.0 1.0 0.001 0.0001 0.0001", 4),       # stone on the finger pads (u)
             "arm": (0.40, 0.002, "0.4 0.4 0.001 0.0001 0.0001", 4)},
}
BALL_CONTACT = {"catch": 'contype="0" conaffinity="0" condim="4"', "trap": 'contype="0" conaffinity="0" condim="6"'}


def solref_direct(e, tc, dmax=0.999):
    """sim-fidelity.md: zeta = -ln e / sqrt(pi^2 + ln^2 e); w_n = pi / (t_c sqrt(1 - zeta^2)); k = w_n^2/d; b = 2 zeta w_n/d."""
    import math
    z = -math.log(e) / math.sqrt(math.pi ** 2 + math.log(e) ** 2)
    wn = math.pi / (tc * math.sqrt(1 - z * z))
    return -wn * wn / dmax, -2 * z * wn / dmax


def _lab_parts():
    txt = LAB_SCENE.read_text()
    lines = txt.splitlines()
    a0 = next(i for i, l in enumerate(lines) if l.strip() == "<asset>")
    a1 = next(i for i, l in enumerate(lines) if l.strip() == "</asset>")
    assets = [l for l in lines[a0 + 1:a1] if "skybox" not in l and 'name="grid"' not in l and 'material name="floor"' not in l]
    b0 = next(i for i, l in enumerate(lines) if f'<body name="{ARM}link0"' in l)
    b1 = next(i for i, l in enumerate(lines) if '<body name="bench/right_arm/follower_r_link0"' in l)
    body = lines[b0:b1]
    body[0] = re.sub(r'pos="[^"]*" quat="[^"]*"', 'pos="{} {} {}" quat="1 0 0 0"'.format(*ARM_BASE), body[0])
    body = [l.replace('<body name="bench/left_arm/', '<body gravcomp="1" name="bench/left_arm/') for l in body]
    used = set(re.findall(r'mesh="([^"]+)"', "\n".join(body)))
    assets = [l for l in assets if not l.strip().startswith("<mesh") or re.search(r'name="([^"]+)"', l).group(1) in used]
    act = [l for l in lines if l.strip().startswith("<position") and ARM in l]
    excl = [l for l in lines if l.strip().startswith("<exclude") and ARM in l]
    eq = [l for l in lines if "orb:mimic:" + ARM in l]
    return assets, body, act, excl, eq


def cup_xml(r_in=0.062, h=0.075, wall=0.006, n=20) -> str:
    """Foam-lined cup welded to the hand at the tool point: base disc + n wall staves (rigid; foam = the contact model)."""
    import math
    g = [f'<geom name="cup_base" type="cylinder" size="{r_in + wall:.4f} 0.004" pos="0 0 0.004" material="cup" class="cupc"/>']
    for k in range(n):
        th = 2 * math.pi * k / n
        rr = r_in + wall / 2
        hw = math.pi * rr / n * 1.08
        g.append(f'<geom name="cup_w{k}" type="box" size="{wall / 2:.4f} {hw:.4f} {h / 2:.4f}" '
                 f'pos="{rr * math.cos(th):.4f} {rr * math.sin(th):.4f} {0.008 + h / 2:.4f}" euler="0 0 {th:.5f}" '
                 f'material="cup" class="cupc"/>')
    g.append(f'<geom name="cup_stem" type="cylinder" size="0.012 0.02" pos="0 0 -0.02" material="cupstem" '
             f'contype="0" conaffinity="0" mass="0.02"/>')
    return "\n".join(g)


def _pairs(task, xml_body_geoms):
    out = []
    for gname, kind in xml_body_geoms:
        e, tc, fr, cd = BALL_PAIRS[task][kind]
        k, b = solref_direct(e, tc)
        out.append(f'<pair geom1="ball" geom2="{gname}" condim="{cd}" friction="{fr}" solref="{k:.4g} {b:.4g}" '
                   f'solimp="0.999 0.999 0.001 0.5 2"/>')
    return "\n".join(out)


def build_xml(task: str, dt: float = 0.00025) -> str:
    assets, body, act, excl, eq = _lab_parts()
    tool = ""
    if task == "catch":
        # cup held at the tool point (gripper closed on its stem), opening along the hand's +z (approach axis)
        tool = f'<body name="cup" pos="0 0 0.10" gravcomp="1">\n<inertial pos="0 0 0.02" mass="0.08" diaginertia="8e-5 8e-5 8e-5"/>\n{cup_xml(**CUP)}\n<site name="cup_center" pos="0 0 {0.008 + CUP['h'] - 0.045:.4f}" size="0.005"/>\n</body>'
    # name every arm collision hull so the ball can get explicit contact pairs (pads = the finger hulls)
    cur, partners, k = "", [], 0
    for i, l in enumerate(body):
        mb = re.search(r'<body gravcomp="1" name="([^"]+)"', l)
        if mb:
            cur = mb.group(1)
        if "<geom" in l and 'group="3"' in l:
            nm = f"armc{k}"
            k += 1
            body[i] = l.replace("<geom ", f'<geom name="{nm}" ', 1)
            partners.append((nm, "pad" if "finger" in cur and task == "trap" else "arm"))
    partners += [("tabletop", "table"), ("floor", "floor")]
    if task == "catch":
        partners += [("cup_base", "cup")] + [(f"cup_w{j}", "cup") for j in range(20)]
    pairs = _pairs(task, partners)
    hand_line = next(i for i, l in enumerate(body) if f'<body gravcomp="1" name="{ARM}hand"' in l)
    # insert the tool right after the hand's tcp site
    tcp = next(i for i in range(hand_line, len(body)) if f'name="{ARM}hand_tcp"' in body[i])
    body = body[:tcp + 1] + ([tool] if tool else []) + body[tcp + 1:]
    tx, ty = TABLE_CX, 0.0
    BALL_R, BALL_M = BALLS[task]
    air = 'density="1.225" viscosity="1.8e-5"'
    # the lab's PhysX articulation has self-collision off inside each arm (sim/mujoco/model.py); same here, cup included
    import itertools
    names = re.findall(r'<body gravcomp="1" name="([^"]+)"', "\n".join(body)) + (["cup"] if task == "catch" else [])
    have = {tuple(re.findall(r'body1="([^"]+)" body2="([^"]+)"', l)[0]) for l in excl}
    cupex = "\n".join(f'<exclude body1="{a}" body2="{b}"/>' for a, b in itertools.combinations(names, 2)
                       if (a, b) not in have and (b, a) not in have)
    xml = f"""<mujoco model="jane-dyn-demo-{task}">
  <compiler angle="radian" meshdir="{LAB_SCENE.parent / 'assets'}" autolimits="true"/>
  <option timestep="{dt}" integrator="implicitfast" cone="elliptic" impratio="10" iterations="50" ls_iterations="30"
          {air}/>
  <visual>
    <headlight diffuse="0.22 0.22 0.22" ambient="0.22 0.22 0.22" specular="0 0 0"/>
    <global offwidth="1920" offheight="1080" fovy="40"/>
    <map znear="0.01" zfar="30" shadowclip="3"/>
    <quality shadowsize="4096" offsamples="8"/>
  </visual>
  <default>
    <default class="cupc"><geom friction="0.9 0.01 0.002" solref="0.004 1.0" solimp="0.9 0.97 0.001" condim="6" priority="2"/></default>
  </default>
  <asset>
    <texture name="studio" type="skybox" builtin="flat" rgb1="0.93 0.93 0.92" rgb2="0.93 0.93 0.92" width="64" height="64"/>
    <texture name="floortex" type="2d" builtin="flat" rgb1="0.78 0.79 0.80" width="64" height="64"/>
    <material name="studiofloor" texture="floortex" reflectance="0.0" specular="0.05"/>
    <texture name="tabletex" type="2d" builtin="checker" rgb1="0.80 0.78 0.74" rgb2="0.77 0.75 0.71" width="512" height="512"/>
    <material name="tabletop" texture="tabletex" texrepeat="6 6" texuniform="false" specular="0.1" shininess="0.2"/>
    <material name="tableleg" rgba="0.35 0.35 0.37 1"/>
    <material name="ballmat" rgba="0.95 0.45 0.08 1" specular="0.3" shininess="0.5"/>
    <material name="stonemat" rgba="0.93 0.42 0.10 1" specular="0.15" shininess="0.2"/>
    <material name="cup" rgba="0.12 0.45 0.75 1" specular="0.3" shininess="0.4"/>
    <material name="cupstem" rgba="0.2 0.2 0.22 1"/>
    <material name="launcher" rgba="0.55 0.56 0.58 1"/>
{chr(10).join(assets)}
  </asset>
  <worldbody>
    <light name="key" directional="true" pos="1.2 -1.5 3.0" dir="-0.35 0.45 -1" diffuse="0.50 0.50 0.48" specular="0.2 0.2 0.2" castshadow="true"/>
    <light name="fill" directional="true" pos="-1.0 1.5 2.5" dir="0.3 -0.4 -1" diffuse="0.22 0.22 0.23" specular="0 0 0" castshadow="false"/>
    <geom name="floor" type="plane" size="6 6 0.1" material="studiofloor" contype="1" conaffinity="1"/>
    <body name="table" pos="{tx} {ty} {TABLE_Z}">
      <geom name="tabletop" type="box" size="{TABLE_HALF[0]} {TABLE_HALF[1]} 0.02" pos="0 0 -0.02" material="tabletop"
            friction="0.6 0.005 0.0002" condim="6" solref="0.002 1" priority="1"/>
      <geom type="box" size="0.03 0.03 {(TABLE_Z - 0.04) / 2}" pos="{TABLE_HALF[0] - 0.05} {TABLE_HALF[1] - 0.05} {-(TABLE_Z + 0.0) / 2 - 0.02}" material="tableleg" contype="0" conaffinity="0"/>
      <geom type="box" size="0.03 0.03 {(TABLE_Z - 0.04) / 2}" pos="{-TABLE_HALF[0] + 0.05} {TABLE_HALF[1] - 0.05} {-(TABLE_Z + 0.0) / 2 - 0.02}" material="tableleg" contype="0" conaffinity="0"/>
      <geom type="box" size="0.03 0.03 {(TABLE_Z - 0.04) / 2}" pos="{TABLE_HALF[0] - 0.05} {-TABLE_HALF[1] + 0.05} {-(TABLE_Z + 0.0) / 2 - 0.02}" material="tableleg" contype="0" conaffinity="0"/>
      <geom type="box" size="0.03 0.03 {(TABLE_Z - 0.04) / 2}" pos="{-TABLE_HALF[0] + 0.05} {-TABLE_HALF[1] + 0.05} {-(TABLE_Z + 0.0) / 2 - 0.02}" material="tableleg" contype="0" conaffinity="0"/>
    </body>
{chr(10).join(body)}
    <body name="ball" pos="0.6 0.5 {TABLE_Z + BALL_R + 0.001}">
      <freejoint name="ball"/>
      <geom name="ball" type="sphere" size="{BALL_R}" mass="{BALL_M}" material="{'stonemat' if task == 'trap' else 'ballmat'}" fluidshape="ellipsoid"
            fluidcoef="0.235 0.25 0.0 1.0 0.3" {BALL_CONTACT[task]}/>
    </body>
    <body name="launcher" pos="2.2 0 1.3">
      <geom type="cylinder" size="0.05 0.12" pos="0 0 -0.12" material="launcher" contype="0" conaffinity="0" mass="0"/>
    </body>
    <body name="launcher_stand" pos="2.2 0 1.3">
      <geom type="cylinder" size="0.07 0.05" pos="0 0 -0.11" material="tableleg" contype="0" conaffinity="0" mass="0"/>
      <geom type="cylinder" size="0.015 1.0" pos="0 0 -1.1" material="tableleg" contype="0" conaffinity="0" mass="0"/>
    </body>
    <camera name="wide" mode="fixed" pos="1.15 -2.55 1.55" xyaxes="1 0 0 0 0.24 0.97" fovy="48"/>
    <camera name="close" mode="fixed" pos="0.95 -0.75 1.30" xyaxes="0.62 0.785 0 -0.25 0.2 0.95" fovy="38"/>
    <camera name="top" mode="fixed" pos="0.40 0.0 2.25" xyaxes="0 -1 0 1 0 0" fovy="45"/>
  </worldbody>
  <actuator>
{chr(10).join(act)}
  </actuator>
  <contact>
{pairs}
{chr(10).join(excl)}
{cupex}
  </contact>
  <equality>
{chr(10).join(eq)}
  </equality>
</mujoco>"""
    return xml


def load(task: str, dt: float = 0.00025):
    import mujoco
    return mujoco.MjModel.from_xml_string(build_xml(task, dt))


if __name__ == "__main__":
    import sys
    import mujoco
    import numpy as np
    for task in ("trap", "catch"):
        m = load(task)
        d = mujoco.MjData(m)
        print(task, "nq", m.nq, "nu", m.nu, "nbody", m.nbody, "ngeom", m.ngeom)
        q0 = np.array([0, 0.55, 0.573, 0.2, 0, 0])
        d.qpos[:6] = q0
        mujoco.mj_forward(m, d)
        s = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, ARM + "hand_tcp")
        print(" tcp", d.site_xpos[s], "\n", d.site_xmat[s].reshape(3, 3))
