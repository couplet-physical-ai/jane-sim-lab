#!/usr/bin/env python3
"""Second white HDPE jerrycan at the south wall (east of container A): same model, larger envelope."""
import importlib.util
from pathlib import Path

_a = Path(__file__).resolve().parents[1] / "white_capped_container_a" / "build_white_capped_container_a.py"
_spec = importlib.util.spec_from_file_location("jerrycan_a", _a)
_m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m)
_m.jerrycan("white_capped_container_b", "20-25 L HDPE jerrycan, black cap; body/label colours baked from the scan")
