"""Per-seed outcome analysis of the recorded learned / expert R2 cup-catch batches (export/r2_runtime.py --record,
deadline 480 Hz, latency 10 ms). Reads ONLY the recorded states (t, qpos[13]) and credit: nothing is re-simulated.

    python learned_analyze.py OUT.json

Event reading (the trainer judge's own geometry, task.py: CUP_R_IN 0.075, CUP_H 0.095; ball r 0.035; table top z 0,
x -0.30..1.00, |y| < 0.80; floor -0.75; cup floor = stage home (0.40, 0, 0.22) + stage offsets):
  inside  = ball centre within 75 mm of the cup axis, between the cup floor and the cup height
  near    = touching distance of the cup (the judge's 'touched' test)
  table   = ball resting on / hitting the table top (z - r < 0.002 over the table)
"""

import os
from pathlib import Path

DYN_ROOT = os.environ.get("DYN_ROOT", str(Path(__file__).resolve().parents[1]))  # the dyn/ directory
JH_ROOT = os.environ.get("JH_ROOT", os.path.join(DYN_ROOT, "work"))  # scratch, recordings, plates, lab build
import json
import math
import os
import sys

import numpy as np

REC = os.path.join(JH_ROOT, "scratch/jh-l13-dyn/train4/rec")
HOME = np.array([0.40, 0.0, 0.22])
R_IN, H, R = 0.075, 0.095, 0.035


def read(who, seed):
    Z = np.load(os.path.join(REC, f"{who}-lat10", f"seed{seed:04d}.npz"))
    A = Z["t_qpos"]
    return dict(t=A[:, 0], q=A[:, 1:], credit=float(Z["credit"]), done_t=float(Z["done_t"]), t_rel=float(Z["t_rel"]))


def quat_rate(q0, q1, dt):
    # angular speed from two unit quaternions (w, x, y, z)
    d = abs(float(np.dot(q0, q1)))
    return 2.0 * math.acos(min(1.0, d)) / dt


def events(r):
    t, q = r["t"], r["q"]
    bp, tp = q[:, 6:9], q[:, 0:3] + HOME
    rel = bp - tp
    rad = np.hypot(rel[:, 0], rel[:, 1])
    inside = (rad < R_IN) & (rel[:, 2] > 0) & (rel[:, 2] < H)
    near = (rad < R_IN + 0.004 + R + 0.003) & (rel[:, 2] > -R - 0.003) & (rel[:, 2] < H + R)
    over = (bp[:, 0] > -0.30) & (bp[:, 0] < 1.00) & (np.abs(bp[:, 1]) < 0.80)
    table = over & (bp[:, 2] - R < 0.002)
    floor = bp[:, 2] - R < -0.75 + 0.002
    rel_i = int(np.searchsorted(t, r["t_rel"]))
    i1 = min(rel_i + 2, len(t) - 1)
    v0 = (bp[i1] - bp[rel_i + 1]) / (t[i1] - t[rel_i + 1])
    w0 = quat_rate(q[rel_i + 1, 9:13], q[i1, 9:13], t[i1] - t[rel_i + 1])

    def first(mask):
        k = np.flatnonzero(mask)
        return None if len(k) == 0 else float(t[k[0]])

    t_in, t_near, t_tab, t_floor = first(inside), first(near), first(table), first(floor)
    end = min(len(t) - 1, int(np.searchsorted(t, r["done_t"])) if r["done_t"] > 0 else len(t) - 1)
    # flight: release to first contact with anything (cup / table)
    fl = [x for x in (t_near, t_tab) if x is not None]
    t_first = min(fl) if fl else None
    move = np.linalg.norm(q[:, 0:3] - q[0, 0:3], axis=1)
    ev = dict(release_p=bp[0].round(3).tolist(), v0=v0.round(3).tolist(), speed=round(float(np.linalg.norm(v0)), 2),
              spin_rad_s=round(w0, 1), t_rel=round(r["t_rel"], 3), t_first_touch=t_first, t_inside=t_in,
              t_near=t_near, t_table=t_tab, t_floor=t_floor, done_t=r["done_t"], credit=r["credit"],
              flight_s=None if t_first is None else round(t_first - r["t_rel"], 3),
              stage_max_offset_m=round(float(move.max()), 3), ever_inside=bool(inside.any()),
              inside_at_end=bool(inside[end]), cup_at_first=None if t_first is None else
              (tp[int(np.searchsorted(t, t_first))]).round(3).tolist())
    # failure kind (positions only; truthful, checked by eye on the plated ones)
    if r["credit"] > 0:
        kind = "success"
    elif inside.any():
        # left the cup after entering
        k_in = np.flatnonzero(inside)
        after = ~inside[k_in[0]:]
        kind = "bounceout" if after.any() else "inside_not_settled"
    elif t_near is not None and (t_tab is None or t_near < t_tab):
        kind = "rim"          # touched the cup (rim / outside wall) but never went in
    else:
        kind = "miss"         # never reached the cup: landed on the table / floor
    ev["kind"] = kind
    return ev


def main(out):
    res = {}
    for who in ("trained", "expert"):
        res[who] = {s: events(read(who, s)) for s in range(100)}
    both = [s for s in range(100) if res["trained"][s]["credit"] > 0 and res["expert"][s]["credit"] > 0]
    lo = [s for s in range(100) if res["trained"][s]["credit"] > 0 and not res["expert"][s]["credit"] > 0]
    eo = [s for s in range(100) if not res["trained"][s]["credit"] > 0 and res["expert"][s]["credit"] > 0]
    ne = [s for s in range(100) if not res["trained"][s]["credit"] > 0 and not res["expert"][s]["credit"] > 0]
    four = dict(both=both, learned_only=lo, expert_only=eo, neither=ne)
    kinds = {w: {} for w in res}
    for w in res:
        for s, e in res[w].items():
            kinds[w][e["kind"]] = kinds[w].get(e["kind"], 0) + 1
    json.dump(dict(per_seed={w: {str(s): e for s, e in v.items()} for w, v in res.items()}, four_way=four,
                   kinds=kinds), open(out, "w"), indent=1)
    print("4-way", {k: len(v) for k, v in four.items()})
    print("kinds", kinds)
    print("learned_only", lo)


if __name__ == "__main__":
    main(sys.argv[1])
