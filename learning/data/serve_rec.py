"""The lab's openyam_bench Isaac server (robots/tools/serve_lab.py, unchanged) + the PraxisRecorder plugin.

Additive: imports serve_lab (which patches the Isaac backend for LAB_GPU/LAB_FSTOP/LAB_START_Q and installs the
MachinesPlugin) and appends learning/data/praxrec.PraxisRecorder to every BenchServer. Same CLI as serve_lab:

    python learning/data/serve_rec.py serve --backend isaac --port 8781 --stage <stage.usda> --rosbridge-port 0 --no-teleop
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "robots" / "tools"))
sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:  # learning.vla.common
    sys.path.insert(0, str(ROOT))

import serve_lab  # noqa: E402,F401  (patches isaac.IsaacBackend, installs MachinesPlugin)
from learning.vla.common import sim_joints  # noqa: E402  (BAKEOFF A20: unwrapped arm joints, as serve_eval)

sim_joints.install()
import openyam_bench.server.core as core  # noqa: E402
from praxrec import PraxisRecorder  # noqa: E402

_orig_init = core.BenchServer.__init__


def _init(self, *a, **kw):
    _orig_init(self, *a, **kw)
    self.plugins.append(PraxisRecorder())


core.BenchServer.__init__ = _init

if __name__ == "__main__":
    from openyam_bench.cli import main

    sys.exit(main(sys.argv[1:]))
