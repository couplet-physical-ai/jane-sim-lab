"""R1 on the RECORDED 6-joint lab arm (replaces the Cartesian-stage stand-in): the lab's own arm MJCF as the demo lifts it
(`dyn/demo/scene.py`: Orb's P4a left arm, convex hulls, inertias, joint damping / armature, the recorded position
actuators kp 40/65/65/25/12/12 N m/rad, gravity compensation), with the stand-in's foam blocker (the same 24 x 100 x
40 mm box and contact) MOUNTED on the hand as the tool (hardware variant H2, mounted tools, P-2).

Same interface as VecEnv (observe / step / n / nu / obs_dim / attempts / spec / scale / be.home / ts / R), the same
task.py (launcher, tracker, judge, reward), the same action meaning (blocker target offset from home in the table
plane, low-pass, ACT_SCALE), so the stand-in's policy and the scripted expert run unchanged. Each policy step the
blocker target becomes joint targets by damped-least-squares IK (3 iterations, warm-started from the last joint
target; tool down, blocker square to x), sent to the recorded position servos for the 40 physics sub-steps.

D103: no joint, velocity, torque or workspace bound anywhere. Motor torques are LOGGED per attempt (peak |tau| per
joint from actuatorfrc sensors at physics rate) and reported against the recorded motor torque ceilings
(RECORDED_CEILING, reference data), never enforced.

Contacts (sim-fidelity.md rule, 2 kHz): every ball pair rewritten to the trainer's values: table 4 ms with the stone's
restitution / friction / rolling (8 steps), blocker 8 ms e 0.03 (16 steps), arm hulls 8 ms e 0.4, floor 4 ms.
"""
import os, re, sys
import numpy as np
import mujoco
from mujoco import rollout
from . import task as T
from .spec import RungSpec, run_score
from .scene import STAGE_HOME, CONTACTS, solref_direct, SOLIMP
from .vecenv import ACTION_ALPHA, ACT_SCALE

DEMO = os.environ.get("DYN_DEMO_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "demo"))
TABLE_Z = 0.75
BLK_HZ = 0.0215          # blocker centre above the table (as the stand-in: box half height 0.02 + 1.5 mm)
BLK_IN_HAND = 0.13       # blocker centre along the hand z (approach) axis; fingertips end ~0.103
CEIL = np.array([28.0, 28.0, 28.0, 10.0, 10.0, 10.0])   # recorded motor torque ceilings, N m (reference only)
Q_NOM = np.array([0.0, 0.8, 0.8, 0.0, 0.0, 0.0])
# reference joint ranges (openyam-bench specs/README.md:46, deg), JUDGED, never in the model (D103; RULING 10:2xZ Dec 2):
# an attempt with any arm joint > 0.5 deg past its range at any physics step fails (DYN_ARM_RANGEJUDGE=1, default on).
# The model's joint zero is taken as the spec's zero (assumption, named).
QRANGE_DEG = np.array([[-150.0, 180.0], [0.0, 210.0], [0.0, 230.0], [-95.0, 95.0], [-90.0, 90.0], [-135.0, 105.0]])
QRANGE = np.radians(QRANGE_DEG)
RANGE_TOL = np.radians(0.5)


SELFCOL = os.environ.get("DYN_ARM_SELFCOL", "1") == "1"   # prereg Amendment 17 (06:5xZ Dec 2): ON for dynamics cells


def selfcol_xml(x: str) -> str:
    """Self-collision ON (Amendment 17): drop the <exclude> list (MuJoCo still filters parent / child bodies), keep only
    the gripper's own jaw pair excluded (its closed hulls overlap 6 mm at rest by design), and let the mounted tool's
    geoms (blocker / cup) collide with the arm links, the table and the floor (contype / conaffinity 1). A collision,
    not a limit (D103)."""
    x = re.sub(r'<exclude body1="[^"]+" body2="[^"]+"/>\n?', "", x)
    x = x.replace("</contact>", '<exclude body1="bench/left_arm/follower_l_left_finger" '
                                'body2="bench/left_arm/follower_l_right_finger"/>\n</contact>', 1)
    x = x.replace('contype="0" conaffinity="0" rgba=".2 .4 .8 1"', 'contype="1" conaffinity="1" rgba=".2 .4 .8 1"')
    return x


def build_arm_xml(spec: RungSpec) -> str:
    sys.path.insert(0, os.path.abspath(DEMO))
    import scene as demo_scene                      # noqa: E402  (dyn/demo, the lab arm lift)
    if os.environ.get("DYN_LAB_SCENE"):
        from pathlib import Path
        demo_scene.LAB_SCENE = Path(os.environ["DYN_LAB_SCENE"])
    x = demo_scene.build_xml("trap", spec.phys_dt)
    b = spec.ball
    roll = b.rolling * b.radius
    C = CONTACTS["r1"]

    def pr(g, t_c, e, mu, condim):
        k, bb = solref_direct(t_c, e)
        return (f'<pair geom1="ball" geom2="{g}" condim="{condim}" friction="{mu} {mu} 0.005 {roll:.2e} {roll:.2e}" '
                f'solref="{k:.4e} {bb:.4e}" solimp="{SOLIMP}"/>')

    def repl(mo):
        g = mo.group(1)
        if g == "tabletop":
            return pr(g, C["table"][0], b.restitution_table, b.friction, 6)
        if g == "floor":
            return pr(g, C["floor"][0], C["floor"][1], C["floor"][2], 3)
        return pr(g, 0.008, 0.4, 0.4, 3)
    x = re.sub(r'<pair geom1="ball" geom2="([^"]+)"[^>]*/>', repl, x)
    x = x.replace('<pair geom1="ball" geom2="tabletop"', '<pair name="ball_table" geom1="ball" geom2="tabletop"', 1)
    t_c, e, mu, cd = C["tool"]
    k, bb = solref_direct(t_c, e)
    foam = ""
    if float(os.environ.get("DYN_TOOL_FOAM_K", "0")) > 0:
        # FOAM PAIR (named working value, train6 Dec 2; Hegemon: a material question, reported beside the rigid pair):
        # the blocker's own contacts (table, floor, arm links) get a direct spring-damper solref -K -D, K = E A / t with
        # a stated foam modulus E, the blocker's footprint A and its height t (computed on the card); D from
        # (DYN_TOOL_FOAM_ZETA x 2 sqrt(K m_eff)). priority 1 so the blocker's values win over the table's. Not a limit.
        # MuJoCo's direct solref is per unit of the constraint's effective mass: K (N/m) and D (N s/m) are divided by
        # the arm's effective mass along z at the blocker (DYN_TOOL_FOAM_MEFF, 3.4 kg at the R1 ready pose, computed
        # J M^-1 J^T), damping ratio DYN_TOOL_FOAM_ZETA (default 1)
        Kf = float(os.environ["DYN_TOOL_FOAM_K"])
        me = float(os.environ.get("DYN_TOOL_FOAM_MEFF", "3.4"))
        Df = 2.0 * float(os.environ.get("DYN_TOOL_FOAM_ZETA", "1.0")) * (Kf * me) ** 0.5
        foam = f' priority="1" solref="{-Kf / me:.2f} {-Df / me:.3f}" solimp="0.99 0.99 0.001 0.5 2"'
    blk = (f'<body name="blocker" pos="0 0 {BLK_IN_HAND}" gravcomp="1"><geom name="blocker" type="box" '
           f'size="0.012 0.05 0.02" mass="0.08" contype="0" conaffinity="0" rgba=".2 .4 .8 1"{foam}/>'
           f'<site name="blk" pos="0 0 0" size="0.004"/></body>')
    lines = x.splitlines()
    i = next(i for i, l in enumerate(lines) if 'name="bench/left_arm/follower_l_hand_tcp"' in l)
    lines.insert(i + 1, blk)
    x = "\n".join(lines)
    x = x.replace("</contact>", f'<pair geom1="ball" geom2="blocker" condim="{cd}" friction="{mu} {mu} 0.005 '
                                f'{roll:.2e} {roll:.2e}" solref="{k:.4e} {bb:.4e}" solimp="{SOLIMP}"/>\n</contact>')
    sens = ['<framepos name="blk_p" objtype="site" objname="blk"/>',
            '<framelinvel name="blk_v" objtype="site" objname="blk"/>']
    sens += [f'<actuatorfrc name="tau{j}" actuator="bench/left_arm/follower_l_joint{j + 1}"/>' for j in range(6)]
    x = x.replace("</mujoco>", "<sensor>" + "".join(sens) + "</sensor>\n</mujoco>")
    return selfcol_xml(x) if SELFCOL else x


def ik_blocker(m, d, site, q, pos, iters=3, lam=0.03, w=0.3, k_null=0.05, kind=None, axes=None, qnom=None):
    """Batched DLS on the blocker site: position + hand z down + hand x along +x (6 constraints). Warm-started from
    q (the last joint target); m / d = a private model + data (never the world's). axes: [(site-frame column,
    world direction)] orientation constraints (default: the blocker's z down, x along +x); qnom: null-space posture."""
    Q_NOM = qnom if qnom is not None else globals()["Q_NOM"]
    axes = axes if axes is not None else ((2, np.array([0, 0, -1.0])), (0, np.array([1.0, 0, 0])))
    q = q.copy()
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    zax, xax = np.array([0, 0, -1.0]), np.array([1.0, 0, 0])
    N = len(q)
    WZ = float(os.environ.get("DYN_ARM_IK_WZ", "1.0"))
    for _ in range(iters):
        J = np.zeros((N, 6, 6)); E = np.zeros((N, 6))
        for i in range(N):
            d.qpos[:6] = q[i]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_jacSite(m, d, jp, jr, site)
            Rm = d.site_xmat[site].reshape(3, 3)
            er = sum(np.cross(Rm[:, c], u) for c, u in axes)
            J[i, :3], J[i, 3:] = jp[:, :6], w * jr[:, :6]
            E[i, :3], E[i, 3:] = pos[i] - d.site_xpos[site], w * er
            if WZ != 1.0:      # train8: height priority over reach (DYN_ARM_IK_WZ; controls layer; default 1 = unchanged)
                J[i, 2] *= WZ; E[i, 2] *= WZ
        if (kind or os.environ.get("DYN_ARM_IK", "dls")) == "lm":
            # Levenberg-Marquardt with error-adaptive damping (Sugihara 2011: lambda^2 = |e|^2 + w_n), the posture
            # pull kept in the null space as the DLS path (mu = 0: a posture term in the objective, mu 0.002, cost
            # ~1 cm of placement and 0.2 credit). Large errors give small steps, so an unreachable target no longer winds the
            # joints up (the arm torque tail, 7.8.3: targets drifted to 3.9 / 4.7 rad on joints 2 / 3).
            mu = float(os.environ.get("DYN_ARM_IK_MU", "0.0"))
            l2 = lam ** 2 + float(os.environ.get("DYN_ARM_IK_WE", "1.0")) * (E ** 2).sum(1)
            A = J.transpose(0, 2, 1) @ J + (l2 + mu)[:, None, None] * np.eye(6)
            Ainv = np.linalg.inv(A)
            Jp = Ainv @ J.transpose(0, 2, 1)
            b = (J.transpose(0, 2, 1) @ E[:, :, None])[:, :, 0] + mu * (Q_NOM - q)
            null = (np.eye(6) - Jp @ J) @ (k_null * (Q_NOM - q))[:, :, None]
            q = q + (Ainv @ b[:, :, None])[:, :, 0] + null[:, :, 0]
            continue
        JJt = J @ J.transpose(0, 2, 1) + lam ** 2 * np.eye(6)
        y = np.linalg.solve(JJt, E[:, :, None])
        dq = (J.transpose(0, 2, 1) @ y)[:, :, 0]
        Jp = J.transpose(0, 2, 1) @ np.linalg.inv(JJt)
        null = (np.eye(6) - Jp @ J) @ (k_null * (Q_NOM - q))[:, :, None]
        q = q + dq + null[:, :, 0]
    return q


class _Home:
    def __init__(self, home):
        self.home = home


class ArmR1Env:
    """ref: the joint reference the servos get each decision (the policy's action interface, the controls layer):
      "step" (until 01:xxZ Dec 2): the new IK joint target as a step for all 40 sub-steps (the torque tail: 5-22 % of
             attempts over the recorded ceilings, from target jumps);
      "ramp": the joint target interpolated linearly from the last target to the new one over the decision;
      "smooth": ramp + the task-space target through a critically damped 2nd-order filter (time constant ref_tau)
             in place of the first-order low-pass, so the reference has no velocity steps.
    ik_iters: DLS iterations per decision (3 until then). Neither changes the robot model or limits anything (D103)."""

    def __init__(self, spec: RungSpec, n: int, seed: int, dr_level: float = 0.0, nthread: int = 4, **_):
        assert spec.family.startswith("r1")
        self.ref = os.environ.get("DYN_ARM_REF", "step")
        self.ik_iters = int(os.environ.get("DYN_ARM_IK_ITERS", "3"))
        self.ref_tau = float(os.environ.get("DYN_ARM_REF_TAU", "0.06"))
        self.spec, self.n, self.dr_level, self.rung = spec, n, dr_level, "r1"
        self.D = T.Draw(seed)
        self.m0 = mujoco.MjModel.from_xml_string(build_arm_xml(spec))
        m = self.m0
        self.models = [m] * n            # DR level 0 only on the arm env (no per-env model fields needed)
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
        self.home = np.array(STAGE_HOME["r1"])
        if getattr(spec, "r1_home", ()):     # train9: the L13 band's ready pose (task definition; the obs origin stays STAGE_HOME)
            self.home = np.array([spec.r1_home[0], spec.r1_home[1], STAGE_HOME["r1"][2]])
        self.be = _Home(self.home)
        self.nu = 2
        self.scale = ACT_SCALE["r1"]
        self.S = spec.nsub
        self.obs_dim = T.obs_dim(spec)
        self.site = m.site("blk").id
        self.kd = mujoco.MjData(m)        # private kinematics data for IK
        self.q_ready = self._ik(np.tile(Q_NOM, (1, 1)), self._world(np.zeros((1, 2))), iters=200)[0]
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
        self.prev_target = np.zeros((n, 2))
        self.tgt_v = np.zeros((n, 2))
        self.attempts = [[] for _ in range(n)]
        self.tau_peak = np.zeros((n, 6))
        self.tau_log = []                 # per finished attempt: peak |tau| per joint
        self.reset_envs(np.ones(n, bool))

    # world-frame blocker centre for a target offset (station frame: table top z 0)
    def _fail_scan(self, st):
        """Amendment 17 judge: per env, every 4th physics step, any contact (dist < 0) of an arm link or the mounted
        tool with the table / floor / rig (table_strike) or between two arm / tool bodies (self_contact)."""
        m = self.m0
        if not hasattr(self, "_fk"):
            self._fk = mujoco.MjData(m)
            names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "" for g in range(m.ngeom)]
            self._robot = np.array([("left_arm/" in n) or n in ("cup", "blocker") for n in names])
            self._tool = np.array([n in ("cup", "blocker") for n in names])
            self._ballg = m.geom("ball").id
            self._world_g = np.array([(not r) and g != self._ballg for g, r in enumerate(self._robot)])
            self.fail_flag = np.zeros((self.n, 2), bool)
            self.tool_table = np.zeros(self.n, bool)
            self._linkhit = np.zeros(self.n, bool)
            self.fail_log = []
        if self.fail_flag.shape[0] != self.n:
            self.fail_flag = np.zeros((self.n, 2), bool)
            self.tool_table = np.zeros(self.n, bool)
        fk, nq = self._fk, self.nq
        for i in range(st.shape[0]):
            if self.fail_flag[i].all():
                continue
            for k in range(int(os.environ.get("DYN_FAILSCAN_EVERY", "4")) - 1, st.shape[1], int(os.environ.get("DYN_FAILSCAN_EVERY", "4"))):
                fk.qpos[:] = st[i, k, 1:1 + nq]
                mujoco.mj_fwdPosition(m, fk)
                for c in fk.contact[:fk.ncon]:
                    if c.dist >= 0:
                        continue
                    g1, g2 = c.geom
                    r1, r2 = self._robot[g1], self._robot[g2]
                    if r1 and r2:
                        self.fail_flag[i, 1] = True
                    elif (r1 and self._world_g[g2]) or (r2 and self._world_g[g1]):
                        if self._tool[g1] or self._tool[g2]:
                            self.tool_table[i] = True       # the mounted tool on the table / floor (reported apart)
                            if os.environ.get("DYN_TOOL_TABLE_FAILS", "1") == "1":
                                self.fail_flag[i, 0] = True
                            else:                           # RULING 08:10Z Dec 2: the stop tool may touch; force reported
                                self._tool_force(i, st[i, k], k)
                        else:
                            self.fail_flag[i, 0] = True
                            self._linkhit[i] = True

    def _tool_force(self, i, state, k=None):
        """Normal force of every tool-table / tool-floor contact at this physics state (full dynamics: mj_setState +
        mj_forward + mj_contactForce on a private data); the per-attempt peak is reported (RULINGS 08:10Z Dec 2)."""
        m = self.m0
        if not hasattr(self, "_fd"):
            self._fd = mujoco.MjData(m)
            self._f6 = np.zeros(6)
        if not hasattr(self, "tool_force") or self.tool_force.shape[0] != self.n:
            self.tool_force = np.zeros(self.n)
        fd = self._fd
        mujoco.mj_setState(m, fd, state, self.sp)
        # the state spec (FULLPHYSICS) carries no ctrl: the servo command of that sub-step must be set, or the position
        # servos pull toward q = 0 inside mj_forward and the contact force is wrong (train6 Dec 2: the 7.11 / early-train6
        # ~450 N peaks were that artifact). DYN_TOOLF_CTRL=0 restores the old (wrong) evaluation for comparison.
        if k is not None and getattr(self, "_ctrl_last", None) is not None and os.environ.get("DYN_TOOLF_CTRL", "1") == "1":
            fd.ctrl[:] = self._ctrl_last[i, k]
        mujoco.mj_forward(m, fd)
        for j in range(fd.ncon):
            c = fd.contact[j]
            g1, g2 = c.geom
            if (self._tool[g1] and self._world_g[g2]) or (self._tool[g2] and self._world_g[g1]):
                mujoco.mj_contactForce(m, fd, j, self._f6)
                self.tool_force[i] = max(self.tool_force[i], abs(float(self._f6[0])))

    def _link_hit(self, i):
        return bool(self._linkhit[i])

    def _world(self, off):
        p = np.zeros((len(off), 3))
        p[:, :2] = self.home[:2] + off
        # DYN_TOOL_CLEAR (m): the commanded clearance of the blocker's bottom face above the table top (CONTROLS LAYER /
        # tool placement, train6 Dec 2: e.g. 0.004 = 4 mm; the 28 mm ball cannot pass under). Default 0.0015 = BLK_HZ.
        p[:, 2] = TABLE_Z + 0.020 + float(os.environ.get("DYN_TOOL_CLEAR", "0.0015"))
        lift = float(os.environ.get("DYN_TOOL_LIFT", "0"))
        if lift > 0 and getattr(self, "tool_p", None) is not None and self.tool_p.shape[0] == len(off):
            # APPROACH PROFILE (controls layer, train6 Dec 2): while the blocker is still travelling to its xy target it
            # is commanded up to `lift` higher, and it comes down smoothly as it arrives (lift x (1 - exp(-d / d0)),
            # d = the xy distance from the blocker to its target): the descent slows to zero at the target. Nothing in
            # the model is bounded; the table contact stays as built.
            d0 = float(os.environ.get("DYN_TOOL_LIFT_D", "0.03"))
            d = np.linalg.norm(p[:, :2] - self.tool_p[:, :2], axis=1)
            p[:, 2] += lift * (1.0 - np.exp(-d / d0))
        return p

    def _ik(self, q, pos, iters=3, lam=0.03, w=0.3, k_null=0.05):
        # train8: DYN_ARM_IK_W = the IK's orientation weight (tool level / square; CONTROLS LAYER, default 0.3 = unchanged)
        w = float(os.environ.get("DYN_ARM_IK_W", w))
        return ik_blocker(self.m0, self.kd, self.site, q, pos, iters, lam, w, k_null)


    def _fresh(self):
        n = self.n
        L = T.launcher_draw(self.spec, n, self.D)
        R = T.dr_draw(self.spec, T.DR_FULL, n, self.D, self.dr_level)
        phase = self.D.u((n,), 0.0, 1.0) / R["rate_hz"]
        return T.init_state(np, self.spec, n, L, R, phase), R

    def _set_ball(self, mask, qpos7, qvel6):
        q = qpos7.copy()
        q[:, 2] += TABLE_Z
        self.state[mask, 1 + self.bq:1 + self.bq + 7] = q[mask]
        self.state[mask, 1 + self.nq + self.bv:1 + self.nq + self.bv + 6] = qvel6[mask]

    def reset_envs(self, mask):
        fresh, R = self._fresh()
        self.ts = fresh if self.ts is None else T.merge_reset(np, self.ts, fresh, mask)
        if self.R is None:
            self.R = R
        else:
            for k in self.R:
                self.R[k] = np.where(mask, R[k], self.R[k])
        # each attempt starts from the ready pose (as the stand-in starts at home)
        ball = self.state[:, 1 + self.bq:1 + self.bq + 7].copy()
        self.state[mask] = self.s0
        self.state[:, 1 + self.bq:1 + self.bq + 7] = np.where(mask[:, None], self.state[:, 1 + self.bq:1 + self.bq + 7], ball)
        self.qdes[mask] = self.q_ready
        _, qpos, qvel, _ = T.ball_override(np, self.spec, self.ts, 0.0)
        self._set_ball(mask, qpos, np.zeros_like(qvel))
        self.prev_target[mask] = 0.0
        if hasattr(self, "tgt_v"):
            self.tgt_v[mask] = 0.0
        if not hasattr(self, "tool_p"):
            self.tool_p = np.tile(self.home, (self.n, 1)); self.tool_v = np.zeros((self.n, 3))
        self.tool_p[mask] = self.home
        self.tool_v[mask] = 0.0
        self.tau_peak[mask] = 0.0

    def observe(self):
        return T.observe(np, self.spec, self.ts, self.tool_p, self.tool_v, self.ts["t"]).astype(np.float32)

    def step(self, action):
        n, S, spec = self.n, self.S, self.spec
        action = np.asarray(action, dtype=float)
        dtp = 1.0 / spec.policy_hz
        hold, qpos, qvel, rel_now = T.ball_override(np, spec, self.ts, dtp)
        self._set_ball(hold, qpos, qvel)
        self.ts = {**self.ts, "released": self.ts["released"] | rel_now}
        goal = action * self.scale
        if self.ref == "smooth":      # critically damped 2nd order, exact discretization over the decision period
            wn = 1.0 / self.ref_tau
            e = self.prev_target - goal
            ex = np.exp(-wn * dtp)
            x1 = (e + (self.tgt_v + wn * e) * dtp) * ex
            v1 = (self.tgt_v - wn * (self.tgt_v + wn * e) * dtp) * ex
            target, self.tgt_v = goal + x1, v1
        else:
            alpha = float(os.environ.get("DYN_ARM_ALPHA", ACTION_ALPHA))   # the action low-pass (interface, not a bound)
            target = self.prev_target + alpha * (goal - self.prev_target)
        qprev = self.qdes.copy()
        self.qdes = self._ik(self.qdes, self._world(target), iters=self.ik_iters)
        if os.environ.get("DYN_ARM_RANGECMD", "0") == "1":
            # CONTROLS LAYER (the action interface, RULING 10:3xZ Dec 2): the commanded joint targets stay inside the
            # reference ranges; the model, physics and server carry no range (D103); overshoot is judged above
            self.qdes = np.clip(self.qdes, QRANGE[:, 0], QRANGE[:, 1])
        dsub = np.round(self.R["act_delay_s"] / spec.phys_dt).astype(int)
        late = np.arange(S)[None, :] < dsub[:, None]
        ctrl = np.zeros((n, S, self.m0.nu))
        if self.ref == "step":
            qref = np.broadcast_to(self.qdes[:, None, :], (n, S, 6))
        else:                          # ramp from the last target to the new one, starting when the command lands
            j = np.arange(S)[None, :]
            frac = np.clip((j + 1 - dsub[:, None]) / np.maximum(S - dsub[:, None], 1), 0.0, 1.0)
            qref = qprev[:, None, :] + frac[:, :, None] * (self.qdes - qprev)[:, None, :]
        ctrl[..., :6] = np.where(late[:, :, None], qprev[:, None, :], qref)
        if os.environ.get("DYN_ARM_VFF", "0") == "1" and self.ref != "step":
            # velocity feed-forward through the servo law (the ABI's dq field: ctrl = q_ref + kv dq_ref / kp): the
            # recorded servos' damping otherwise lags a moving reference by kv / kp ~ 70 ms (controls layer, D103)
            if not hasattr(self, "_kvkp"):
                self._kvkp = -self.m0.actuator_biasprm[:6, 2] / self.m0.actuator_gainprm[:6, 0]
            j = np.arange(S)[None, :]
            ramp = (j >= dsub[:, None]) & (j < S)
            dq_ref = (self.qdes - qprev) / (np.maximum(S - dsub, 1)[:, None] * spec.phys_dt)
            ctrl[..., :6] += np.where(ramp[:, :, None], dq_ref[:, None, :] * self._kvkp[None, None, :], 0.0)
        self.prev_target = target
        self._ctrl_last = ctrl
        st, sd = self.ro.rollout(self.models, self.datas, self.state, ctrl)
        if getattr(self, "audit_fn", None) is not None:      # contact audit / frames hook (tools/arm_audit.py)
            self.audit_fn(st)
        self.state = st[:, -1].copy()
        q = st[:, :, 1:1 + self.nq]
        v = st[:, :, 1 + self.nq:1 + self.nq + self.nv]
        bpos = q[..., self.bq:self.bq + 3] - np.array([0, 0, TABLE_Z])
        bvel = v[..., self.bv:self.bv + 3]
        tpos = sd[..., 0:3] - np.array([0, 0, getattr(self, "tool_z_off", TABLE_Z + BLK_HZ)])
        tvel = sd[..., 3:6]
        # motor torque = servo torque (actuatorfrc, every sub-step) + the gravity load the model carries as gravcomp
        # (evaluated once per policy step at its end state: named approximation)
        g = np.zeros((n, 6))
        kd = self.kd
        for i in range(n):
            kd.qpos[:] = q[i, -1]
            kd.qvel[:] = 0.0
            mujoco.mj_forward(self.m0, kd)
            g[i] = kd.qfrc_gravcomp[:6]
        self.tau_peak = np.maximum(self.tau_peak, np.abs(sd[..., 6:12] + g[:, None, :]).max(1))
        K = T.n_slots(spec)
        t0 = self.ts["t"]
        self.ts = T.tracker_capture(np, spec, self.ts, bpos, t0, self.D.n((n, K, 3)), self.D.u((n, K)))
        self.ts, rew, done, credit = T.judge_and_reward(np, spec, self.ts, bpos, bvel, tpos, tvel, action)
        self.tool_p, self.tool_v = tpos[:, -1], tvel[:, -1]
        if SELFCOL and os.environ.get("DYN_ARM_FAILJUDGE", "1") == "1":
            self._fail_scan(st)
        if not hasattr(self, "range_exc") or self.range_exc.shape[0] != n:
            self.range_exc = np.zeros((n, 6))
            self.range_log = []
        qa = q[..., :6]
        exc = np.maximum(QRANGE[:, 0] - qa, qa - QRANGE[:, 1]).max(1)          # [n, 6] rad past the range (<0 inside)
        self.range_exc = np.maximum(self.range_exc, exc)
        info = {"credits": [], "runs": [], "tau_peak": [], "fail": []}
        if done.any():
            for i in np.nonzero(done)[0]:
                c = float(credit[i])
                rx = self.range_exc[i].copy()
                out_rng = bool((rx > RANGE_TOL).any())
                self.range_log.append((np.degrees(rx), float(credit[i]), out_rng))
                self.range_exc[i] = -np.inf
                if out_rng and os.environ.get("DYN_ARM_RANGEJUDGE", "1") == "1":
                    c = 0.0                          # joint-range ruling: the attempt fails (judged, not limited)
                    if os.environ.get("DYN_ARM_FAILREWARD", "1") == "1":
                        rew[i] -= 10.0 * float(credit[i]) + 2.0
                if SELFCOL and hasattr(self, "fail_flag"):
                    why = ("tool_table" if self.tool_table[i] and self.fail_flag[i, 0] and not self._link_hit(i) else
                           "table_strike") if self.fail_flag[i, 0] else ("self_contact" if self.fail_flag[i, 1] else "")
                    if why:
                        c = 0.0                      # Amendment 17: the attempt fails (labelled judge check)
                        if os.environ.get("DYN_ARM_FAILREWARD", "1") == "1":
                            # the fail rule in the TRAINING reward too (the win bonus 10 x credit is taken back, -2):
                            # the reward only shapes training; cards read the credit
                            rew[i] -= 10.0 * float(credit[i]) + 2.0
                    tf = float(self.tool_force[i]) if hasattr(self, "tool_force") and self.tool_force.shape[0] == n else 0.0
                    fj = float(os.environ.get("DYN_TOOL_FORCE_JUDGE", "0"))
                    if fj > 0 and tf > fj and not why:
                        # CONTACT-FORCE RULE (prereg Amendment 17 addition, Dec 2): an arm-driven tool-table peak force
                        # above what the real arm can exert fails the attempt (judged, never limited in the sim)
                        why = "tool_force"
                        c = 0.0
                        if os.environ.get("DYN_ARM_FAILREWARD", "1") == "1":
                            rew[i] -= 10.0 * float(credit[i]) + 2.0
                    # optional training-reward term on the stop tool's peak table force (N); shapes training only
                    rew[i] -= float(os.environ.get("DYN_TOOL_FORCE_PEN", "0")) * tf
                    if not hasattr(self, "tool_force_log"):
                        self.tool_force_log = []
                    self.tool_force_log.append((tf, float(c)))
                    if hasattr(self, "tool_force") and self.tool_force.shape[0] == n:
                        self.tool_force[i] = 0.0
                    self.fail_log.append((why, float(credit[i])))
                    info["fail"].append(why)
                    self.fail_flag[i] = False
                    self.tool_table[i] = False
                    self._linkhit[i] = False
                info["credits"].append(c)
                info.setdefault("raw", []).append(float(credit[i]))     # the task credit before any fail rule
                info["tau_peak"].append(self.tau_peak[i].copy())
                self.tau_log.append((c, self.tau_peak[i].copy()))
                self.attempts[i].append(c)
                if len(self.attempts[i]) == spec.K:
                    info["runs"].append(run_score(self.attempts[i]))
                    self.attempts[i] = []
            self.reset_envs(done)
        return self.observe(), rew.astype(np.float32), done, info


def torque_report(tau_log):
    """Peak |tau| per joint over attempts vs the recorded ceilings (reported, never enforced)."""
    if not tau_log:
        return {}
    P = np.array([t for _, t in tau_log])
    W = np.array([c > 0 for c, _ in tau_log])
    out = {"attempts": len(P), "ceiling_Nm": CEIL.tolist(),
           "peak_p50": np.round(np.percentile(P, 50, 0), 2).tolist(),
           "peak_p99": np.round(np.percentile(P, 99, 0), 2).tolist(),
           "peak_max": np.round(P.max(0), 2).tolist(),
           "share_attempts_over_ceiling_any_joint": round(float((P > CEIL).any(1).mean()), 4),
           "share_successes_over_ceiling_any_joint": round(float((P[W] > CEIL).any(1).mean()), 4) if W.any() else None}
    return out
