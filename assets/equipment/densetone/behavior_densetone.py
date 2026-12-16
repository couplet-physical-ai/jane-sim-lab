"""densetone has no runtime behaviour (a passive ball). This module exists for its Isaac validation scenario:
the rolling-onset test that a third-party lab ran on the real balls (tilt a plate under a ball until it
rolls; tan(theta) = 0.216 +/- 0.106 on steel).

Test (equivalent to tilting the support): a horizontal force F = m g tan(theta) at the ball's centre of mass,
ramped slowly, plus normal gravity. The resultant tips the ball over a facet edge exactly when a support
tilted by theta would. The ball cannot slide first: ball-concrete static friction is 0.505 and the ramp
stops at tan 0.45. Twenty trials in golden-angle directions; each trial starts on whatever facet the ball
settled on after the previous one, as in repeated tilt tests.
"""
from __future__ import annotations

import math

import numpy as np

CIC_TAN_MEAN, CIC_TAN_STD = 0.216, 0.106
N_TRIALS = 20


class Behavior:
    def __init__(self, stage, root_path):
        self.stage, self.root_path = stage, root_path

    def step(self, dt):
        pass


def validation_scenario(ctx):
    root = ctx.stage.GetPrimAtPath(ctx.root_path)
    m = float(root.GetAttribute("physics:mass").Get())
    g = 9.81
    ctx.step(0.5)
    onsets = []
    ramp_rate = 0.06          # tan(theta) per second: quasi-static
    chunk = 1.0 / 60.0
    for k in range(N_TRIALS):
        az = k * math.radians(137.508)
        d = np.array([math.cos(az), math.sin(az), 0.0])
        p0 = np.array(ctx.body_pose(ctx.root_path)[0])
        tan_t, onset = 0.0, None
        while tan_t < 0.45:
            com = ctx.body_pose(ctx.root_path)[0]
            ctx.apply_force_at(ctx.root_path, com, (m * g * tan_t * d).tolist(), chunk)
            moved = float(np.linalg.norm((np.array(ctx.body_pose(ctx.root_path)[0]) - p0)[:2]))
            if moved > 0.002:
                onset = tan_t
                break
            tan_t += ramp_rate * chunk
        onsets.append(onset)
        ctx.log(f"  trial {k}: azimuth {math.degrees(az) % 360:.0f} deg, rolling onset tan "
                f"{'none (held to 0.45)' if onset is None else f'{onset:.3f}'}")
        ctx.step(2.0)        # force off: let it settle on a facet
    vals = np.array([o for o in onsets if o is not None])
    mean = float(vals.mean()) if len(vals) else float("nan")
    std = float(vals.std()) if len(vals) else float("nan")
    ok = len(vals) >= 0.8 * N_TRIALS and abs(mean - CIC_TAN_MEAN) <= 0.06
    ctx.log(f"  rolling onset over {len(vals)} trials: tan {mean:.3f} +/- {std:.3f} "
            f"(third-party lab on steel: {CIC_TAN_MEAN} +/- {CIC_TAN_STD})")
    # flat-surface behaviour: after the trials the ball sits still
    p1 = np.array(ctx.body_pose(ctx.root_path)[0])
    ctx.step(2.0)
    drift = float(np.linalg.norm(np.array(ctx.body_pose(ctx.root_path)[0]) - p1))
    return {
        "rolling_onset_matches_cic": dict(**{"pass": ok}, mean_tan=round(mean, 4), std_tan=round(std, 4),
                                          trials=[None if o is None else round(o, 4) for o in onsets],
                                          cic=f"{CIC_TAN_MEAN} +/- {CIC_TAN_STD}"),
        "stays_put_on_flat": dict(**{"pass": drift < 0.001}, drift_m_2s=round(drift, 6)),
    }
