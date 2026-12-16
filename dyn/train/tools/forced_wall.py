"""Forced-contact checks of the wall world (train6; train7: in the repo, honours DYN_WALL_PACE): the paddle driven into the wall (+x), into the table (-z) and toward
the floor beside the table; each must engage the spring-damper contact and fail the attempt."""
import sys, json, numpy as np
import os; sys.path.insert(0, os.environ.get('DYN_TRAIN_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dyntrain.wallenv import WallEnv, SCALE, HOME, FAULTS
from dyntrain.ppo import evaluate
out = {}
for name, off in (("into_wall", [2.5, 0, 0.3]), ("into_table", [0.0, 0, -0.5]), ("to_floor_beside", [-1.0, 1.2, -1.4])):
    ev = WallEnv(32, 777)
    a = np.tile(np.r_[np.array(off) / SCALE[:3], 0, 0], (32, 1))
    c, r = evaluate(ev, lambda o: a, 32)
    A = np.array(ev.audit_log, dtype=float)
    F = np.array(ev.fault_log)
    out[name] = dict(attempts=len(c), credit=float(np.mean(c)), faults={FAULTS[int(k)]: int((F == k).sum()) for k in np.unique(F)},
                     pen_table_mm_max=round(A[:, 0].max() * 1000, 1), pen_floor_mm_max=round(A[:, 1].max() * 1000, 1),
                     pen_wall_mm_max=round(A[:, 2].max() * 1000, 1), force_peak_N_median=round(float(np.median(A[:, 5])), 0),
                     force_peak_N_max=round(float(A[:, 5].max()), 0))
    print(name, json.dumps(out[name]), flush=True)
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else 'forced_wall.json', 'w'), indent=1)
