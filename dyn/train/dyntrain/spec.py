"""Engine-neutral rung specs for R1 and R2 (research/L13/dynamics/ladder.md section 1A).

Station frame: robot base origin, x forward, y left, z up. Table top at Z_T. Values marked (u) in ladder.md are working
values (unverified) until sim-fidelity.md replaces them. Nothing here is a limit on the robot (D103): the spec holds the
task (ball, launcher, tracker, judge predicate, metric), not bounds on motion.
"""
from dataclasses import dataclass, field, asdict
import hashlib, json

Z_T = 0.0          # table top height in the station frame (the cell's table height; 0 here, the scene puts the floor below)
FLOOR_Z = -0.75    # floor height
G = 9.81

PACE_R1 = {"slow": (0.2, 0.5), "mid": (0.5, 1.0), "real": (1.0, 2.0)}          # roll-in speed, m/s
FLIGHT_R2 = {"slow": (0.6, 0.9), "mid": (0.3, 0.6)}                              # flight time to the catch-box point, s


@dataclass
class Ball:
    radius: float
    mass: float
    hollow: bool
    restitution_table: float   # (u)
    friction: float            # ball-table sliding friction (u)
    rolling: float             # rolling resistance coefficient, dimensionless (u)


STONE = Ball(radius=0.014, mass=0.026, hollow=False, restitution_table=0.3, friction=0.5, rolling=0.005)
FOAM = Ball(radius=0.035, mass=0.015, hollow=False, restitution_table=0.55, friction=0.6, rolling=0.02)
TENNIS = Ball(radius=0.0325, mass=0.057, hollow=True, restitution_table=0.70, friction=0.6, rolling=0.01)


@dataclass
class Tracker:
    """The ball tracker apparatus (ladder.md 1.1 / 1.6, tracker tier): position samples only."""
    rate_hz: float = 200.0      # P-4 nominal (overseer, Dec 1 20:2xZ); the first R1 / R2 runs used 120 Hz / 15 ms / 2.5 mm
    latency_s: float = 0.020
    sigma_m: float = 0.002
    dropout: float = 0.01
    outlier: float = 0.0      # ladder 1.6 proposes 0.2 %; 0 in the 1A first spec
    history: int = 8          # samples the policy sees
    est_window: float = 0.0   # > 0: add a least-squares constant-velocity estimate (p, v, n) over the delivered samples
                              # of the last est_window s to the observation (the estimator input of training-loop 2.3)


@dataclass
class RungSpec:
    family: str               # r1-trap | r1-zone | r2-catch | r2-bounce-catch
    pace: str                 # slow | mid | real
    ball: Ball
    tracker: Tracker = field(default_factory=Tracker)
    K: int = 5                # attempts per run (episode)
    policy_hz: float = 50.0
    phys_dt: float = 0.0005   # 2 kHz: every ball contact spans >= 8 (bouncy) / 16 (lossy) steps (sim-fidelity.md); R4-R6: 8 kHz or the event impact law
    contact_mode: str = "native"   # "native" (explicit pairs, >= 8/16 steps per contact) | "event" (event_law.py for
                                   # ball-face impacts; selectable, NOT for counted R4+ policies before the overseer ruling)
    # R1 geometry
    trap_x: tuple = (0.25, 0.50)
    trap_y: float = 0.25
    zone_c: tuple = (0.40, 0.00)
    zone_r: tuple = (0.05, 0.10)
    still_speed: float = 0.02
    still_time: float = 1.0
    r1_limit: float = 4.0     # attempt limit from release
    r1_jitter: float = 0.3
    # R1 launcher / expert / ready-pose geometry (train9, Dec 2: the L13 band, DYN_R1_BAND=l13). Defaults = the 1A spec
    # exactly (ladder.md 1A); a spec at the defaults serializes (and hashes) as before.
    r1_front_x0: float = 0.90          # front balls released at x0, y0 ~ U[-r1_front_y, r1_front_y]
    r1_front_y: float = 0.20
    r1_side_x: tuple = (0.30, 0.50)    # side balls released at x0 ~ U[r1_side_x], y0 = +-r1_side_y0
    r1_side_y0: float = 0.60
    r1_stop_x: float = 0.45            # the scripted expert's stop line for front balls (x) and side balls (|y|)
    r1_stop_y: float = 0.20
    r1_home: tuple = ()                # the arm's ready / zero-action blocker position (station xy); () = STAGE_HOME
    # R2 geometry
    catch_x: tuple = (0.30, 0.50)
    catch_y: float = 0.20
    catch_z: tuple = (0.15, 0.45)        # above Z_T
    launch_x: tuple = (1.8, 2.5)
    launch_y: float = 0.5
    launch_z: tuple = (0.3, 1.0)         # above Z_T
    bounce_x: tuple = (0.55, 0.75)
    spin_rev_s: tuple = (0.0, 10.0)
    r2_jitter: float = 0.2
    r2_after: float = 2.0                # attempt limit = flight time + this
    held_rel_speed: float = 0.05
    held_time: float = 1.0
    air: bool = False                    # air apparatus off on the first slow specs
    act_delay: tuple = (0.0, 0.0)        # action latency drawn per attempt U[lo, hi] s (the P-13 latency axis); a
                                         # command computed at t applies from t + delay (<= one policy period here)

    @property
    def nsub(self):
        return int(round(1.0 / (self.policy_hz * self.phys_dt)))

    def to_json(self):
        d = asdict(self)
        for k, v in _R1_DEFAULTS.items():      # train9: the new R1 geometry fields only when changed (old hashes kept)
            if k in d and (tuple(d[k]) if isinstance(d[k], (list, tuple)) else d[k]) == v:
                d.pop(k)
        return json.dumps(d, sort_keys=True)

    def sha(self):
        return hashlib.sha256(self.to_json().encode()).hexdigest()[:12]


_R1_DEFAULTS = dict(r1_front_x0=0.90, r1_front_y=0.20, r1_side_x=(0.30, 0.50), r1_side_y0=0.60, r1_stop_x=0.45,
                    r1_stop_y=0.20, r1_home=())

# The L13 arm-stop band (train9, Dec 2; research/L13/dynamics/arm-stop-L13.md): the ball must come to rest in
# x 0.20-0.40 m, |y| <= 0.14 m (station frame, the arm base at the origin): every point of it at most 0.424 m from the
# base, >= 6 cm inside the arm's LEVEL workspace measured with the action interface's IK (edge 0.485 m at the stop
# height, DYN_ARM_IK_WZ=5 DYN_ARM_IK_WE=10). Launcher and expert scaled with the band (the same distances to its entry
# edges as the 1A spec); the ready pose parked behind the band at (0.15, 0). A TASK DEFINITION: nothing in the model,
# the sim or the server is bounded (D103).
R1_BAND_L13 = dict(trap_x=(0.20, 0.40), trap_y=0.14, r1_front_x0=0.80, r1_front_y=0.09, r1_side_x=(0.25, 0.40),
                   r1_side_y0=0.49, r1_stop_x=0.35, r1_stop_y=0.09, r1_home=(0.15, 0.0))


def make_spec(family: str, pace: str = "slow") -> RungSpec:
    if family.startswith("r1"):
        import os
        sp = RungSpec(family=family, pace=pace, ball=STONE)
        if os.environ.get("DYN_R1_BAND", "") == "l13":
            for k, v in R1_BAND_L13.items():
                setattr(sp, k, v)
        return sp
    if family.startswith("r2"):
        # air drag on for the light balls (sim-fidelity.md: foam yes; tennis-size over > 2 m yes)
        return RungSpec(family=family, pace=pace, ball=FOAM if pace == "slow" else TENNIS, air=True)
    raise ValueError(family)


def spec_from_dict(d: dict) -> RungSpec:
    """Rebuild a spec from a manifest's `spec` dict (unknown keys ignored, missing keys = defaults)."""
    import dataclasses
    d = dict(d)
    ball = Ball(**d.pop("ball"))
    tr = d.pop("tracker")
    tfields = {f.name for f in dataclasses.fields(Tracker)}
    tracker = Tracker(**{k: v for k, v in tr.items() if k in tfields})
    rfields = {f.name for f in dataclasses.fields(RungSpec)}
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in rfields}
    return RungSpec(ball=ball, tracker=tracker, **kw)


def run_score(credits):
    """ladder.md 1.4: s = 1/2 mean(c) + 1/2 mean of the worst ceil(K/3) attempts."""
    import math
    c = sorted(credits)
    k = max(1, math.ceil(len(c) / 3))
    return 0.5 * sum(c) / len(c) + 0.5 * sum(c[:k]) / k
