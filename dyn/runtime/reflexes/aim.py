"""Python twin of the compiled `aim` example reflex (crates/jl-dyn-examples): same scalar arithmetic in the same order,
so the Python reference path and the compiled path give the same commands bit for bit through the same ABI.

Keeps the start pose and turns the base joint toward the ball's predicted position `lead_s` ahead (two-pass-free
ballistic least squares with a gravity prior over the last `window_s`). State across ticks: the sample buffer, the
tick count, the last fit.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jldyn.abi import (C_DQ, C_GRIP_Q, C_GRIP_TAU, C_Q, C_TAU, NJ, O_NSAMP, O_SAMPLES, O_T, SAMPLE_W, ST_NEW,  # noqa: E402
                       Reflex)

CAP = 512
G_PRIOR = (0.0, 0.0, -9.81)


def _det3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


class AimReflex(Reflex):
    name = "py:aim@0.1"

    def __init__(self, config: dict):
        super().__init__(config)
        self.q_hold = [float(x) for x in config["q_hold"]]
        self.sigma = float(config.get("sigma_m", 0.002))
        self.lead = float(config.get("lead_s", 0.25))
        self.window = float(config.get("window_s", 0.5))
        self.reset(0)

    def reset(self, episode_seed: int) -> None:
        self.buf = []          # (t_capture, x, y, z), at most CAP kept
        self.ticks = 0
        self.est = None

    def _fit(self):
        t_ref = self.buf[-1][0]
        w = 1.0 / (self.sigma * self.sigma)
        wa = 1.0 / (0.6 * 0.6)
        n = [[0.0] * 3 for _ in range(3)]
        b = [[0.0] * 3 for _ in range(3)]
        count = 0
        for s in self.buf:
            if not s[0] >= t_ref - self.window:
                continue
            tau = s[0] - t_ref
            f = (1.0, tau, 0.5 * tau * tau)
            for i in range(3):
                for j in range(3):
                    n[i][j] += w * f[i] * f[j]
                for k in range(3):
                    b[k][i] += w * f[i] * s[1 + k]
            count += 1
        if count < 6:
            return None
        n[2][2] += wa
        d = _det3(n)
        if abs(d) < 1e-300:
            return None
        x = [[0.0] * 3 for _ in range(3)]
        for k in range(3):
            rhs = list(b[k])
            rhs[2] += wa * G_PRIOR[k]
            for c in range(3):
                m = [row[:] for row in n]
                for r in range(3):
                    m[r][c] = rhs[r]
                x[k][c] = _det3(m) / d
        return t_ref, [x[0][0], x[1][0], x[2][0]], [x[0][1], x[1][1], x[2][1]], [x[0][2], x[1][2], x[2][2]]

    def tick(self, obs, cmd) -> int:
        self.ticks += 1
        t = float(obs[O_T])
        n = int(obs[O_NSAMP])
        for i in range(n):
            o = O_SAMPLES + i * SAMPLE_W
            self.buf.append((float(obs[o]), float(obs[o + 2]), float(obs[o + 3]), float(obs[o + 4])))
        if len(self.buf) > CAP:
            del self.buf[:len(self.buf) - CAP]
        if n > 0 and len(self.buf) >= 8:
            self.est = self._fit()
        cmd[C_Q:C_Q + NJ] = self.q_hold
        cmd[C_DQ:C_DQ + NJ] = 0.0
        cmd[C_TAU:C_TAU + NJ] = 0.0
        cmd[C_GRIP_Q] = 0.0
        cmd[C_GRIP_TAU] = 0.0
        if self.est is not None:
            tr, p, v, a = self.est
            tau = t + self.lead - tr
            px = p[0] + v[0] * tau + 0.5 * a[0] * tau * tau
            py = p[1] + v[1] * tau + 0.5 * a[1] * tau * tau
            cmd[C_Q] = math.atan2(py, px)
        return ST_NEW


class HoldReflex(Reflex):
    name = "py:hold@0.1"

    def tick(self, obs, cmd) -> int:
        return 1


class FaultyReflex(Reflex):
    """Wraps a reflex and misbehaves on chosen ticks: raises, returns NaN, or returns an error code (tests)."""
    name = "py:faulty"

    def __init__(self, inner, plan: dict):
        self.inner, self.plan = inner, plan
        self.k = 0

    def reset(self, s):
        self.inner.reset(s)
        self.k = 0

    def tick(self, obs, cmd):
        k = self.k
        self.k += 1
        what = self.plan.get(k)
        st = self.inner.tick(obs, cmd)
        if what == "raise":
            raise RuntimeError("injected")
        if what == "nan":
            cmd[0] = float("nan")
        if what == "err":
            return -7
        return st
