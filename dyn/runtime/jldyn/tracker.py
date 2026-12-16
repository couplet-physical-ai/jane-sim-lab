"""The ball tracker apparatus (runtime.md section 4): noisy, delayed ball positions at a camera rate, never velocity,
spin or truth. A named stand-in for a high-speed stereo tracker (ladder.md 1.1).

Draw order per capture is fixed: normal(3) noise, then uniform for dropout, then (only when the axis is nonzero)
outlier and jitter draws. With jitter = bias = outliers = 0 this reproduces dyn/demo/stack.py `Sensor` exactly.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .abi import MAX_SAMPLES, O_NSAMP, O_SAMPLES, SAMPLE_W


@dataclass(frozen=True)
class TrackerSpec:
    rate_hz: float = 200.0
    latency_s: float = 0.020
    sigma_m: float = 0.002
    dropout: float = 0.01
    outlier: float = 0.002
    outlier_r_m: float = 0.05
    jitter_s: float = 0.0
    bias_m: float = 0.0

    def with_(self, **kw) -> "TrackerSpec":
        return replace(self, **kw)


PROFILES = {
    "nominal": TrackerSpec(),                                                     # P-4 public nominal
    "demo": TrackerSpec(rate_hz=120.0, latency_s=0.015, sigma_m=0.0025, dropout=0.01, outlier=0.0),
}


class Tracker:
    def __init__(self, spec: TrackerSpec, rng: np.random.Generator):
        self.spec, self.rng = spec, rng
        self.next_capture = 0.0
        self.pending: list[tuple[float, float, np.ndarray]] = []   # (t_arrive, t_capture, noisy position)
        self.overflow = 0
        self.captured = 0
        self.bias = rng.uniform(-spec.bias_m, spec.bias_m, 3) if spec.bias_m > 0 else np.zeros(3)

    def capture(self, t: float, true_pos: np.ndarray) -> None:
        s = self.spec
        if t + 1e-9 >= self.next_capture:
            noise = self.rng.normal(0, s.sigma_m, 3)
            keep = self.rng.random() >= s.dropout
            p = true_pos + noise
            if s.outlier > 0 and self.rng.random() < s.outlier:
                p = p + self.rng.uniform(-s.outlier_r_m, s.outlier_r_m, 3)
            lat = s.latency_s + (self.rng.uniform(-s.jitter_s, s.jitter_s) if s.jitter_s > 0 else 0.0)
            if keep:
                if s.bias_m > 0:
                    p = p + self.bias
                self.pending.append((t + lat, t, p))
                if s.jitter_s > 0:
                    self.pending.sort(key=lambda x: x[0])
                self.captured += 1
            self.next_capture += 1.0 / s.rate_hz

    def deliver(self, t: float, obs: np.ndarray) -> int:
        """Write the samples that have arrived by t (in arrival order, at most MAX_SAMPLES; the rest wait for the next
        tick and are counted) into obs; return how many."""
        n = 0
        sig = self.spec.sigma_m
        while self.pending and self.pending[0][0] <= t + 1e-9 and n < MAX_SAMPLES:
            ta, tc, p = self.pending.pop(0)
            o = O_SAMPLES + n * SAMPLE_W
            obs[o] = tc
            obs[o + 1] = ta
            obs[o + 2:o + 5] = p
            obs[o + 5] = sig
            n += 1
        if self.pending and self.pending[0][0] <= t + 1e-9:
            self.overflow += 1
        obs[O_NSAMP] = n
        return n
