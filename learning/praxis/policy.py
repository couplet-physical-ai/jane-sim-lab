"""Praxis-1 as a lab policy: what praxis-eval imports.

    from learning.praxis.policy import make_policy, add_cameras
    add_cameras(bench)                                   # the views the checkpoint was trained on
    policy = make_policy("P4a", bench.description)       # url: $PRAXIS_URL or the default below
    policy.reset(seed=0)
    a = policy.select_action(obs)                        # (14,) joint + finger_joint1 targets, bench state order
    policy.fps                                           # 15 (one row per 1/15 s of sim time)
    policy.health                                        # bridge /health at creation: checkpoint_id, path, config sha

``obs`` is the bench's LeRobot-style observation: ``observation.state`` (14,) in
``bench.description.state_names()`` order and ``observation.images.<camera>`` RGB uint8.

Inside it is ``openyam_bench.policies.praxis.PraxisPolicy`` (vendored, unchanged): a 25-row 15 Hz
frame stack, one bridge call per exhausted chunk (21 rows first, then 24 = 1.6 s), each Cartesian row
-> J6-flange target -> IK seeded on the previous row (no branch jumps), grip -> ``finger_joint1``.
That is the exact inverse of the training conversion (``lab_rig.LabRig.pose16``, same RigFrame, same
URDF chains), so commands land in the space the model was trained on. No limits are added (controls
layer owns them). Images go raw (uint8) to the bridge, not JPEG: no compression artefacts the
training frames never had.

Camera mappings (``mapping=``):
* ``primary``  : ``praxis_top`` + ``praxis_wrist_l/r``, the Praxis-calibrated 416x260 views
  (``add_praxis_cameras``), what praxis-data records as PRIMARY and rounds train on by default.
* ``secondary``: the cell's own ``top`` + ``wrist_l/r``, centre-cropped to 16:10.
A checkpoint's mapping is in its ROUNDS.md row; praxis-eval must use the same one.

Start pose: the same lab start as the demos (praxis-data records from the P4a lab start), for both
scripted and Praxis episodes.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VENDOR = HERE.parents[1] / "robots" / "vendor" / "openyam-bench"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from openyam_bench.policies.praxis.client import PraxisClient, health as bridge_health, nd  # noqa: E402
from openyam_bench.policies.praxis.policy import PraxisPolicy  # noqa: E402
from openyam_bench.policies.praxis.rig import add_praxis_cameras  # noqa: E402

from prompts import prompt as task_prompt  # noqa: E402

# The Praxis policy server (vla-policy/1 over websockets): set PRAXIS_URL; default is a server on this machine.
DEFAULT_URL = os.environ.get("PRAXIS_URL", "ws://127.0.0.1:8001/ws")

MAPPINGS: dict[str, dict[str, tuple[str, ...]]] = {
    "primary": {
        "image.exterior": ("praxis_top",),
        "image.wrist_left": ("praxis_wrist_l",),
        "image.wrist_right": ("praxis_wrist_r",),
    },
    "secondary": {
        "image.exterior": ("top",),
        "image.wrist_left": ("wrist_l",),
        "image.wrist_right": ("wrist_r",),
    },
}


class RawClient(PraxisClient):
    """``PraxisClient`` that sends frames as raw uint8 arrays (the bridge accepts both)."""

    def step(self, obs: dict, *, task: str | None = None) -> dict:
        import time

        from openyam_bench.policies.praxis.client import from_nd

        wire = {k: nd(np.asarray(v, dtype=np.uint8 if k.startswith("image.") else np.float32)) for k, v in obs.items()}
        msg = {"op": "step", "obs": wire}
        if task:
            msg["task"] = task
        t0 = time.time()
        out = self._call(msg)
        out["rtt_s"] = time.time() - t0
        self.served = (out.get("checkpoint_id"), out.get("adapters_sha256"))  # what the bridge actually ran
        for k in ("left", "right", "grip", "t"):
            out[k] = from_nd(out[k]).astype(np.float64)
        return out


class LabPraxisPolicy(PraxisPolicy):
    """``PraxisPolicy`` with the lab defaults and the bridge's ``/health`` attached."""

    def __init__(self, description, *, task: str, url: str, mapping: str, raw: bool = True, **kw):
        self.task_id = task
        self.mapping = mapping
        self.health = bridge_health(url)
        client = RawClient(url) if raw else None
        super().__init__(description, prompt=task_prompt(task), url=url, cameras=MAPPINGS[mapping],
                         client=client, **kw)

    @property
    def checkpoint_id(self) -> str:
        """The checkpoint that served the last step (bridge reply); before any step, the id in the URL
        (``/ws/<id>``) or the bridge's default."""
        served = getattr(self._client, "served", None)
        if served and served[0]:
            return str(served[0])
        tail = self.url.rstrip("/").rsplit("/", 1)[-1]
        return tail if "/ws/" in self.url else str(self.health.get("checkpoint_id"))

    @property
    def camera_names(self) -> list[str]:
        """The bench cameras this policy reads (``observation.images.<name>``), in view order."""
        return [n for v in self.cameras.values() for n in v]


def make_policy(task: str, description, *, url: str | None = None, mapping: str = "primary", seed: int = 0,
                runner_hz: float = 15.0, video: bool = False, raw: bool = True,
                sampler: dict | None = None) -> LabPraxisPolicy:
    """The Praxis policy for one lab task (``prompts.PROMPTS`` key, e.g. ``"P4a"``)."""
    check_description(description)
    return LabPraxisPolicy(description, task=task, url=url or DEFAULT_URL, mapping=mapping, raw=raw,
                           seed=seed, runner_hz=runner_hz, video=video, sampler=sampler)


def add_cameras(bench, mapping: str = "primary") -> list[str]:
    """Install the views of ``mapping`` on a running lab twin (primary: the Praxis-calibrated views)."""
    if mapping == "primary":
        return add_praxis_cameras(bench)
    return [n for v in MAPPINGS[mapping].values() for n in v]


def check_description(description) -> None:
    """Fail loudly if the live bench differs from the description the training data was converted with."""
    from lab_rig import default_description

    ref = default_description()
    for s in ("left", "right"):
        a, b = description.arms[s], ref.arms[s]
        if not np.allclose(a.base_pose, b.base_pose, atol=1e-4):
            raise ValueError(f"{s} arm base {a.base_pose} != training description {b.base_pose}")
        if a.urdf.strip() != b.urdf.strip():
            raise ValueError(f"{s} arm URDF differs from the training description (convert.py)")
    if list(description.state_names()) != list(ref.state_names()):
        raise ValueError(f"state_names {description.state_names()} != {ref.state_names()}")
