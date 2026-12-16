"""BAKEOFF A18: the evaluation blocks 900000-939999 sample like the hold-out; train / dev / hold-out params unchanged.

``testdata/split_snapshot.json`` holds sha256[:16] of ``randomize.sample(task, seed, 1)`` for every task over a seed
sample of each block, taken on the code BEFORE the A18 change (main ae66915..c7e6589). Train, dev and hold-out must stay
byte-identical; only the eval blocks (chaos v2 910000-919999, lab day 920000-929999, film / spare 930000-939999) change.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from learning.data import randomize as R
from learning.data import seed_guard as SG

SNAP = json.loads((Path(__file__).parent / "testdata/split_snapshot.json").read_text())
EVAL = [910000, 910100, 910191, 920000, 920105, 920309, 930000, 939999]


def canon(o):
    if isinstance(o, dict):
        return {str(k): canon(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [canon(v) for v in o]
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return canon(o.tolist())
    if isinstance(o, float):
        return float(repr(o)) if o == o else "nan"
    return o


def sha16(task, seed):
    return hashlib.sha256(json.dumps(canon(R.sample(task, seed, 1)), sort_keys=True).encode()).hexdigest()[:16]


@pytest.mark.parametrize("key", sorted(SNAP["sha16"]))
def test_train_dev_holdout_params_unchanged(key):
    task, seed = key.split(":")
    assert sha16(task, int(seed)) == SNAP["sha16"][key], f"{key}: params changed (A18 must only touch the eval blocks)"


def test_snapshot_covers_every_task_and_block():
    tasks = {k.split(":")[0] for k in SNAP["sha16"]}
    assert tasks == set(R.TASKS) and set(SNAP["blocks"]) == {"dev", "train", "holdout"}


@pytest.mark.parametrize("seed", EVAL)
def test_eval_blocks_sample_like_holdout(seed):
    assert R.split_of(seed) == "holdout"
    for task in R.TASKS:
        assert R.sample(task, seed, 1)["split"] == "holdout"


def test_split_boundaries():
    assert R.split_of(999) == "dev" and R.split_of(1000) == "train" and R.split_of(899999) == "train"
    assert R.split_of(900000) == "holdout" and R.split_of(939999) == "holdout" and R.split_of(940000) == "dev"


@pytest.mark.parametrize("seed", [900000, 900999, 910000, 925000, 939999])
def test_eval_blocks_never_recorded(seed):
    assert SG.refusal(seed) and SG.refusal(seed, dev_ok=False)
