"""flammables_cabinet behaviour: Coulomb guide friction of the two latch rods (rod_top_slide, rod_bot_slide).

The 3-point latch itself is physical (paddle -> PhysX rack-and-pinion -> rods -> keepers, see README). The rods' guide
friction used to be a 40 N s/m drive damping; GPU PhysX ignores pure-damping drives on these maximal-coordinate joints
(lab-world 2026-11-13, tools/isaac/disturb_suite.py), so it is Coulomb stick-slip friction on each rod's own drive now
(assets/equipment/_lib/coulomb.py): at most exowatt:rod_friction_n per rod (0.5 N, estimate: vertical steel rod in
punched guides), presliding exowatt:rod_presliding_m, presliding damping exowatt:rod_stick_damping_nsm
(0.7 x 2 sqrt(k_f m_eff), k_f = 500 N/m, m_eff ~0.3 kg rod + reflected paddle: no ringing on the friction spring while
sticking; switched off while the rod is quiet so the island can sleep, see step()). The paddle's 0.24 N m return
torque at rest (0.4 N m/rad x 0.6 rad preload) still springs both rods back (2 x 0.5 N x 33.3 mm/rad = 0.033 N m of
rod friction at the paddle).

Needs live joint positions: it runs only with a harness (lab-robots' MachinesPlugin, lab-equip validate_isaac,
tools/isaac/mech_test.py / disturb_test.py); without one it does nothing.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_lib"))
from coulomb import CoulombJoint  # noqa: E402

RODS = ("rod_top_slide", "rod_bot_slide")
QUIET_S, QUIET_M = 0.25, 5e-5      # rod quiet (no presliding damping): < 0.05 mm peak-to-peak over 0.25 s


class Behavior:
    def __init__(self, stage, root_path):
        self.stage, self.rp = stage, str(root_path)
        self.root = stage.GetPrimAtPath(self.rp)
        self.harness = None
        F = float(self._get("rod_friction_n", 0.5))
        d = float(self._get("rod_presliding_m", 0.001))
        self.c = float(self._get("rod_stick_damping_nsm", 17.0))
        self.fr = {j: CoulombJoint(stage, f"{self.rp}/joints/{j}", F, d, stick_damping=self.c) for j in RODS}
        self.hist = {j: [] for j in RODS}

    def _get(self, n, d=None):
        a = self.root.GetAttribute(f"exowatt:{n}")
        v = a.Get() if a and a.IsValid() else None
        return d if v is None else v

    def step(self, dt):
        h = self.harness
        if h is None:
            return
        n = max(2, int(round(QUIET_S / dt))) if dt > 0 else 2
        for j, c in self.fr.items():
            q = float(h.joint_pos(j))
            hq = self.hist[j]
            hq.append(q)
            if len(hq) > n:
                del hq[0]
            # presliding damping only while the rod moves: it moves the drive target every step, and every drive-target
            # write wakes the PhysX island, so with it always on the cabinet never sleeps (GPU: 10 mm/s jitter after
            # 3 s at rest, lab-equip rest FAIL 2026-11-13; with 0 rest PASS). Quiet = < QUIET_M peak-to-peak over
            # QUIET_S: the target then stays on the anchor, nothing is written, the island can sleep.
            c.c = 0.0 if len(hq) == n and max(hq) - min(hq) < QUIET_M else self.c
            c.step(q, dt)


def validation_scenario(ctx):
    """paddle pulled: both rods retract (rack-and-pinion, 20 mm at 0.6 rad); released: both spring back"""
    out = {}
    q0 = {j: ctx.joint_pos(j) for j in RODS}
    ctx.press("paddle/aff_paddle", 20.0, 0.8)
    qp = ctx.joint_pos("paddle_pivot")
    qr = {j: ctx.joint_pos(j) for j in RODS}
    out["paddle_retracts_both_rods"] = {"pass": qp > 0.45 and all(v > 0.015 for v in qr.values()),
                                        "paddle_rad": qp, "rods_m": qr, "rods_start_m": q0}
    ctx.step(1.5)
    qe = {j: ctx.joint_pos(j) for j in RODS}
    out["rods_spring_back"] = {"pass": ctx.joint_pos("paddle_pivot") < 0.05 and all(v < 0.002 for v in qe.values()),
                               "paddle_rad": ctx.joint_pos("paddle_pivot"), "rods_m": qe}
    return out
