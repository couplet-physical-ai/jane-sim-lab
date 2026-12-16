"""lab_autonomy/rolling_resistance.step_velocity: the rolling-resistance couple law (jh-l13-dyn-reset). No Isaac."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab_autonomy.rolling_resistance import G, step_velocity  # noqa: E402


def test_solid_sphere_deceleration_is_five_sevenths_crr_g():
    r, h, c = 0.014, 1 / 480, 0.005
    lv, av = np.array([0.3, 0.0, 0.0]), np.array([0.0, 0.3 / r, 0.0])
    n = 480
    for _ in range(n):
        lv, av, _ = step_velocity(lv, av, c, 0.4, h)
    assert math.isclose(0.3 - lv[0], 5 / 7 * c * G * n * h, rel_tol=1e-9)
    assert math.isclose(av[1] * r, lv[0], rel_tol=1e-12)   # still rolling without slip


def test_stops_at_zero_never_reverses_and_keeps_direction():
    lv, av, did = step_velocity([1e-6, -1e-6, 0.2], [3.0, 4.0, 5.0], 0.005, 0.4, 0.01)
    assert did and lv[0] == 0.0 and lv[1] == 0.0 and lv[2] == 0.2 and av[2] == 5.0
    lv, av, _ = step_velocity([0.03, 0.04, 0.0], [0, 0, 0], 0.005, 0.4, 1 / 480)
    assert math.isclose(lv[0] / lv[1], 0.75, rel_tol=1e-12)


def test_at_rest_or_zero_coefficient_untouched():
    for lv, c in (([0.0, 0.0, 0.0], 0.005), ([0.2, 0.1, 0.0], 0.0)):
        lv2, av2, did = step_velocity(lv, [1.0, 2.0, 3.0], c, 0.4, 1 / 480)
        assert not did and list(lv2) == list(lv) and list(av2) == [1.0, 2.0, 3.0]
