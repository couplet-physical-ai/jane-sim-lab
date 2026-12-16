"""The Physical AI Lab OpenYAM cell <-> Praxis-1 bimanual YAM rig mapping (numpy, no model).

One function pair is the whole action-space conversion between our 14-D joint space and
Praxis's representation, used by BOTH the training-data converter (``convert.py``) and the
serving policy (``policy.py``), so the two can never drift apart:

* joints -> Praxis: ``LabRig.pose16(q14)`` = per arm, FK of the J6 flange (``link6``) in the bench
  frame -> the Praxis grasp site in the Praxis rig frame ``[x y z qw qx qy qz]`` + grip
  ``(0.05 - finger_joint1) / 0.053``. Left block first, then right: Praxis pose16.
* Praxis -> joints: ``openyam_bench.policies.praxis.PraxisPolicy`` (rig commands -> flange
  target -> IK seeded on the previous row; grip -> ``finger_joint1 = 0.05 - 0.053 * grip``).

Both go through the vendored ``openyam_bench.policies.praxis.rig.RigFrame`` and the same
``Chain`` on each arm's URDF. The lab cell's arm bases are 0.61 m apart (y +0.3055 / -0.3045 in the
bench frame, parallel), the same spacing as Runway's rig mounts (+-0.305), so ``RigFrame`` (bench
mid-point -> rig mid-point (0.30, 0, 0.311), no rotation) puts each arm within 0.5 mm of its Praxis
mount: the proprio of either arm is in the frame the checkpoint knows.

Grip: Praxis 0 = open, ~0.94 = closed on nothing, 1 = squeezed. Observed grip is left
unclipped (the bimanual proprio keeps the rig value, as in Runway's training); commanded grip is
clipped to [0, 1] (the range of the training targets).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
VENDOR = REPO / "robots" / "vendor" / "openyam-bench"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

from openyam_bench.control.kinematics import Chain  # noqa: E402
from openyam_bench.policies.praxis.rig import (  # noqa: E402
    FLANGE_LINK,
    SIDES,
    RigFrame,
    grip_from_finger,
)

ARM_DIM = 7  # joints 1-6 + finger_joint1 per arm in the bench state


def default_description():
    from openyam_bench.description import default_description as dd

    return dd()


@dataclass
class LabRig:
    description: object
    frame: RigFrame
    names: list[str]
    idx: dict  # side -> (joint indices, finger index) into the 14-D state
    chains: dict
    bases: dict  # side -> world(bench) <- link0 4x4

    @classmethod
    def from_description(cls, description=None, names: list[str] | None = None) -> "LabRig":
        description = description or default_description()
        names = list(names or description.state_names())
        idx = {s: ([names.index(f"follower_{s[0]}_joint{i}") if f"follower_{s[0]}_joint{i}" in names
                    else names.index(f"{s}_joint{i}") for i in range(1, 7)],
                   names.index(f"follower_{s[0]}_finger_joint1") if f"follower_{s[0]}_finger_joint1" in names
                   else names.index(f"{s}_finger_joint1"))
               for s in SIDES}
        chains = {}
        for s in SIDES:
            arm = description.arms[s]
            c = Chain.from_urdf(arm.urdf, arm.base_link, FLANGE_LINK)
            c.rest = np.asarray(arm.home, dtype=np.float64)
            chains[s] = c
        bases = {s: description.arms[s].base.matrix for s in SIDES}
        return cls(description, RigFrame.from_description(description), names, idx, chains, bases)

    def flange_world(self, side: str, q6) -> np.ndarray:
        return self.bases[side] @ self.chains[side].fk_matrix(np.asarray(q6, dtype=np.float64))

    def pose16(self, q14: np.ndarray, *, clip_grip: bool = False) -> np.ndarray:
        """``(T, 14)`` bench joints -> ``(T, 16)`` Praxis pose16 ``[L xyz quat_wxyz grip | R ...]``."""
        q14 = np.atleast_2d(np.asarray(q14, dtype=np.float64))
        out = np.zeros((q14.shape[0], 16), dtype=np.float32)
        for k, s in enumerate(SIDES):
            iq, ig = self.idx[s]
            for t in range(q14.shape[0]):
                out[t, 8 * k : 8 * k + 7] = self.frame.pose7(self.flange_world(s, q14[t, iq]), s)
            g = grip_from_finger(q14[:, ig])
            out[:, 8 * k + 7] = np.clip(g, 0.0, 1.0) if clip_grip else g
        return out

    def link6_world(self, q14: np.ndarray) -> dict[str, np.ndarray]:
        """``(T, 14)`` -> side -> ``(T, 4, 4)`` link6 poses in the bench frame (for FK checks)."""
        q14 = np.atleast_2d(np.asarray(q14, dtype=np.float64))
        return {s: np.stack([self.flange_world(s, q[self.idx[s][0]]) for q in q14]) for s in SIDES}
