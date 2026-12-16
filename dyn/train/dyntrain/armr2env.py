"""R2 catch on the RECORDED 6-joint lab arm: the lab arm MJCF as `dyn/demo/scene.py` lifts it (task "catch": the R2 foam
ball, 35 mm / 15 g), with the demo's cup REPLACED by the trainer's R2 cup (octagon floor of two boxes + 16 wall staves,
r_in 75 mm, the same geoms, mass and contact pairs as `scene.py`'s stand-in cup, so `task.py`'s judge applies
unchanged) mounted at the hand's tool point, opening along the hand's +z (approach) axis. The action keeps the stand-in's
meaning (cup target offset from STAGE_HOME["r2"] in x / y / z, low-pass, ACT_SCALE["r2"]); each decision the target
becomes joint targets by Levenberg-Marquardt IK (cup position + cup axis vertical), ramped over the decision (the new
action interface, 7.9.3: DYN_ARM_IK=lm DYN_ARM_IK_WE=10 DYN_ARM_REF=ramp are forced on here).

Ball pairs rewritten to the trainer's R2 values (sim-fidelity rule): table 6 ms with the spec's restitution / friction
(12 steps at 2 kHz), cup 8 ms e 0.2 mu 0.8 condim 6 (16 steps), arm hulls 8 ms e 0.4, floor 4 ms. Air: the demo's
ellipsoid fluid model with the trainer's corrected Magnus coefficient 0.65 (7.8.5). Integrator: the demo's
implicitfast (the stand-in uses Euler for MJX parity; CPU only here). D103: nothing bounded or clamped; motor torque
peaks are logged against the recorded ceilings (reference only).
"""
import os, re
import numpy as np
import mujoco
from mujoco import rollout
from . import task as T
from .spec import RungSpec
from .scene import STAGE_HOME, CONTACTS, solref_direct, SOLIMP
from .vecenv import ACT_SCALE
from . import armenv as A

os.environ["DYN_ARM_IK"] = "lm"
os.environ.setdefault("DYN_ARM_IK_WE", "10")
os.environ["DYN_ARM_REF"] = "ramp"

CUP_IN_HAND = float(os.environ.get("DYN_R2_CUP_IN_HAND", "0.10"))   # cup floor along the hand z (demo: 0.10)
Q_NOM2 = np.array([float(v) for v in os.environ.get("DYN_R2_QNOM", "0,1.21,0.41,0.8,0,0").split(",")])  # demo READY_Q
CUP_AXES = ((2, np.array([0, 0, 1.0])),)          # cup axis (the cup0 site's z) vertical, mouth up
CUP_EULER = os.environ.get("DYN_R2_CUP_EULER", "0 1.5708 0")   # mount rotation of the cup in the hand frame (bracket)


def cup_geoms():
    import math
    walls, names = [], []
    n, R, h = 16, 0.079, 0.045
    for i in range(n):
        a = 2 * math.pi * i / n
        walls.append(f'<geom name="wall{i}" type="box" size="0.004 {R * math.tan(math.pi / n) + 0.002:.4f} {h}" '
                     f'pos="{R * math.cos(a):.4f} {R * math.sin(a):.4f} {h + 0.005:.4f}" euler="0 0 {a:.4f}" mass="0.01" '
                     f'contype="0" conaffinity="0" rgba=".2 .4 .8 1"/>')
        names.append(f"wall{i}")
    a_oct = 0.0755 * math.cos(math.pi / 8)
    g = (f'<geom name="tool" type="box" size="{a_oct:.4f} {a_oct:.4f} 0.005" pos="0 0 0" mass="0.125" '
         f'contype="0" conaffinity="0" rgba=".2 .4 .8 1"/>'
         f'<geom name="tool2" type="box" size="{a_oct:.4f} {a_oct:.4f} 0.005" pos="0 0 0" euler="0 0 {math.pi / 4:.5f}" '
         f'mass="0.125" contype="0" conaffinity="0" rgba=".2 .4 .8 1"/>' + "".join(walls))
    return g, ["tool", "tool2"] + names


def build_arm_r2_xml(spec: RungSpec) -> str:
    import sys
    sys.path.insert(0, os.path.abspath(A.DEMO))
    import scene as demo_scene                      # noqa: E402
    if os.environ.get("DYN_LAB_SCENE"):
        from pathlib import Path
        demo_scene.LAB_SCENE = Path(os.environ["DYN_LAB_SCENE"])
    x = demo_scene.build_xml("catch", spec.phys_dt)
    b = spec.ball
    roll = b.rolling * b.radius
    C = CONTACTS["r2"]
    # drop the demo cup body and its pairs (the trainer's cup replaces it, same body name so the excludes still hold)
    x = re.sub(r'<body name="cup" pos="[^"]*" gravcomp="1">.*?</body>', "@@CUP@@", x, count=1, flags=re.S)
    x = re.sub(r'<pair geom1="ball" geom2="cup_[^"]+"[^>]*/>\n?', "", x)
    geoms, names = cup_geoms()
    cup = (f'<body name="cup" pos="0 0 {CUP_IN_HAND}" euler="{CUP_EULER}" gravcomp="1">{geoms}'
           f'<site name="cup0" pos="0 0 0" size="0.004"/></body>')
    x = x.replace("@@CUP@@", cup)

    def pr(g, t_c, e, mu, condim, name=None):
        k, bb = solref_direct(t_c, e)
        nm = f'name="{name}" ' if name else ""
        return (f'<pair {nm}geom1="ball" geom2="{g}" condim="{condim}" friction="{mu} {mu} 0.005 {roll:.2e} {roll:.2e}" '
                f'solref="{k:.4e} {bb:.4e}" solimp="{SOLIMP}"/>')

    def repl(mo):
        g = mo.group(1)
        if g == "tabletop":
            return pr(g, C["table"][0], b.restitution_table, b.friction, C["table"][3], "ball_table")
        if g == "floor":
            return pr(g, C["floor"][0], C["floor"][1], C["floor"][2], 3)
        return pr(g, 0.008, 0.4, 0.4, 3)
    x = re.sub(r'<pair geom1="ball" geom2="([^"]+)"[^>]*/>', repl, x)
    t_c, e, mu, cd = C["tool"]
    x = x.replace("</contact>", "".join(pr(g, t_c, e, mu, cd) for g in names) + "\n</contact>")
    # the trainer's ball (radius / mass / corrected Magnus coefficient)
    inertia = (2.0 / 3.0 if b.hollow else 2.0 / 5.0) * b.mass * b.radius ** 2
    x = re.sub(r'<geom name="ball" type="sphere" size="[^"]+" mass="[^"]+"',
               f'<geom name="ball" type="sphere" size="{b.radius}" mass="{b.mass}"', x)
    x = x.replace('fluidcoef="0.235 0.25 0.0 1.0 0.3"', 'fluidcoef="0.235 0.25 0.0 1.0 0.65"')
    sens = ['<framepos name="cup_p" objtype="site" objname="cup0"/>',
            '<framelinvel name="cup_v" objtype="site" objname="cup0"/>']
    sens += [f'<actuatorfrc name="tau{j}" actuator="bench/left_arm/follower_l_joint{j + 1}"/>' for j in range(6)]
    x = x.replace("</mujoco>", "<sensor>" + "".join(sens) + "</sensor>\n</mujoco>")
    _ = inertia
    return A.selfcol_xml(x) if A.SELFCOL else x


class ArmR2Env(A.ArmR1Env):
    """Same interface and step as ArmR1Env (ramp + LM), the cup instead of the blocker, 3-D target."""

    def __init__(self, spec: RungSpec, n: int, seed: int, dr_level: float = 0.0, nthread: int = 4, **_):
        assert spec.family.startswith("r2")
        self.ref = "ramp"
        self.ik_iters = int(os.environ.get("DYN_ARM_IK_ITERS", "3"))
        self.ref_tau = 0.06
        self.spec, self.n, self.dr_level, self.rung = spec, n, dr_level, "r2"
        self.D = T.Draw(seed)
        self.m0 = mujoco.MjModel.from_xml_string(build_arm_r2_xml(spec))
        m = self.m0
        self.models = [m] * n
        self.datas = [mujoco.MjData(m) for _ in range(nthread)]
        self.ro = rollout.Rollout(nthread=nthread)
        if os.environ.get("DYN_ARM_ENGINE", "cpu") == "mjx":      # cross-engine score (dyntrain/arm_mjx.py)
            import copy as _c
            from .arm_mjx import MjxArmRollout
            self.ro = MjxArmRollout(_c.copy(m), n)
        self.sp = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.nq, self.nv = m.nq, m.nv
        j = m.joint("ball").id
        self.bq, self.bv = m.jnt_qposadr[j], m.jnt_dofadr[j]
        self.home = np.array(STAGE_HOME["r2"])
        self.be = A._Home(self.home)
        self.nu = 3
        self.scale = ACT_SCALE["r2"]
        self.S = spec.nsub
        self.obs_dim = T.obs_dim(spec)
        self.site = m.site("cup0").id
        self.tool_z_off = A.TABLE_Z
        self.kd = mujoco.MjData(m)
        self.q_ready = self._ik(np.tile(Q_NOM2, (1, 1)), self._world(np.zeros((1, 3))), iters=200)[0]
        d = mujoco.MjData(m)
        d.qpos[:6] = self.q_ready
        d.ctrl[:6] = self.q_ready
        mujoco.mj_forward(m, d)
        self.blk0 = d.site_xpos[self.site].copy()
        s = np.zeros(mujoco.mj_stateSize(m, self.sp))
        mujoco.mj_getState(m, d, s, self.sp)
        self.s0 = s
        self.state = np.tile(s, (n, 1))
        self.qdes = np.tile(self.q_ready, (n, 1))
        self.ts, self.R = None, None
        self.prev_target = np.zeros((n, 3))
        self.tgt_v = np.zeros((n, 3))
        self.attempts = [[] for _ in range(n)]
        self.tau_peak = np.zeros((n, 6))
        self.tau_log = []
        self.reset_envs(np.ones(n, bool))

    def _world(self, off):
        p = np.zeros((len(off), 3))
        p[:] = self.home + off
        p[:, 2] += A.TABLE_Z
        return p

    def _ik(self, q, pos, iters=3, lam=0.03, w=0.3, k_null=0.05):
        return A.ik_blocker(self.m0, self.kd, self.site, q, pos, iters, lam, w, k_null, kind="lm", axes=CUP_AXES,
                            qnom=Q_NOM2)
