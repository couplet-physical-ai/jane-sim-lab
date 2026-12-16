#!/usr/bin/env python3
"""Build cabinet_short_1.usda (shared parametric builder: ../cabinet_tall_1/steel_cabinet.py, specs in
../cabinet_tall_1/build_cabinet_tall_1.py).

  uv run python assets/equipment/cabinet_short_1/build_cabinet_short_1.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cabinet_tall_1"))
from build_cabinet_tall_1 import build_one  # noqa: E402

if __name__ == "__main__":
    build_one("cabinet_short_1")
