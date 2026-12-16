"""Behaviour of cabinet_short_1 (pure Python, no Isaac import): publishes exowatt:latched and provides
validation_scenario(ctx) = the real door/latch operating sequence. Shared code:
../cabinet_tall_1/cabinet_behavior.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cabinet_tall_1"))
from cabinet_behavior import UNLATCH_RAD, Behavior, validation_scenario  # noqa: E402,F401
