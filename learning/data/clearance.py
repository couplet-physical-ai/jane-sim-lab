"""Offline clearance check of praxis-data's placement randomization against the composed stage (no simulator).

For a task of learning/data/randomize.py, every object the DR moves (the cart: lift base, Devbox, bracket and both
arms at the episode's start pose; the sample dish; the open carton; the alumina boat) is moved over the corners of
its range, like a person checking where things can go, and its collider clearance is measured to:
  - everything else in the scene (the lab's colliders: tables, benches, the balance, the scanned clutter), and
  - the other randomized objects at the corners of THEIR ranges (worst pair).
Colliders are rasterized with the runtime's own rasterizer (lab_autonomy.collision.environment_from_usd: Cubes /
Spheres / convex hulls solid, other meshes as surfaces) at RES; distances are good to ~RES. A support contact (the
dish's floor on the table, the carton's base on the closed carton, the wheels on the floor) is not a collision: the
object's points within ``z_cut`` of its base are left out.

    PYTHONPATH=robots/vendor/openyam-bench:robots:. .venv/bin/python learning/data/clearance.py P1 P2 [--res 0.004]
    .venv/bin/python learning/data/clearance.py P1 --scan-cart     # the cart's clearance on a dx / dy / dyaw grid

Prints per object: nominal clearance, worst clearance over its range, the corner and the nearest colliders there.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / "robots/vendor/openyam-bench", ROOT / "robots", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from learning.data import randomize as R  # noqa: E402

# randomized object -> its prim (under the composed stage)
PRIMS = {"cart": "/World/Bench", "dish": "/World/Props/sample_dish", "carton": "/World/Props/denstone_carton_open",
         "boat": "/World/Props/alumina_boat_crucible"}


def _log(msg: str) -> None:
    import time

    print(time.strftime("%H:%M:%S"), msg, file=sys.stderr, flush=True)


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _shell(grid) -> np.ndarray:
    """Occupied voxels with at least one free 6-neighbour, as lab points."""
    from scipy import ndimage

    occ = grid.occupancy
    inner = ndimage.binary_erosion(occ, structure=ndimage.generate_binary_structure(3, 1), border_value=0)
    idx = np.argwhere(occ & ~inner)
    return grid.origin + idx * grid.resolution


def _top_children(stage, keep: str) -> list[str]:
    """Every prim path at /World/*, /World/Props/*, /World/Bench/* except ``keep`` (and its ancestors)."""
    out = []
    for parent in ("/World", "/World/Props", "/World/Bench"):
        for c in stage.GetPrimAtPath(parent).GetChildren():
            p = str(c.GetPath())
            if p == keep or keep.startswith(p + "/") or p.startswith(keep + "/"):
                continue
            if p in ("/World/Props", "/World/Bench") and keep.startswith(p):
                continue
            out.append(p)
    return out


def object_points(stage, name: str, res: float) -> np.ndarray:
    """Collider shell points (lab frame) of one randomized object; the cart without its arms (see arm_points)."""
    from pxr import Usd, UsdGeom

    from lab_autonomy.collision import environment_from_usd

    path = PRIMS[name]
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"]).ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
    lo, hi = np.array(bb.GetMin()) - 0.01, np.array(bb.GetMax()) + 0.01
    excl = _top_children(stage, path) + ["/World/Props/densetone"]
    if name == "cart":
        excl += ["/World/Bench/left_arm", "/World/Bench/right_arm"]
    g = environment_from_usd(stage, lo, hi, resolution=res, exclude_prefixes=tuple(excl), world_from_stage=np.eye(4))
    return _shell(g)


def arm_points(stage, start_q, spacing: float = 0.004) -> np.ndarray:
    """Both arms' URDF collision meshes (surface samples) at ``start_q`` (gripper closed), lab frame."""
    from openyam_bench.description import default_description
    from openyam_bench.geometry import Pose
    from pxr import UsdGeom

    from lab_autonomy.robot_model import ArmModel, sample_triangles
    from lab_autonomy.transfer import ARM_URDF

    T = np.array(UsdGeom.Xformable(stage.GetPrimAtPath("/World/Bench/bracket")).ComputeLocalToWorldTransform(0)).T
    T[:3, :3] /= np.linalg.norm(T[:3, :3], axis=0)  # stage <- bench world
    desc = default_description("isaac")
    out = []
    for side in ("left", "right"):
        a = desc.arms[side]
        q = np.asarray(a.home if start_q is None else start_q, float)
        m = ArmModel(str(ARM_URDF), Pose.from_list(a.base_pose), side)
        L = m.link_transforms(q.reshape(1, 6), 0.0)[0]
        for ln in m.link_names:
            for V, F in m.collision_meshes(ln):
                tri = np.asarray(V)[np.asarray(F)]
                P_ = np.concatenate([np.asarray(s).reshape(-1, 3) for s in sample_triangles(tri, spacing)] + [np.asarray(V)])
                Tl = T @ L[m.link_index[ln]]
                out.append(P_ @ Tl[:3, :3].T + Tl[:3, 3])
    return np.concatenate(out)


def static_sdf(stage, lo, hi, exclude, res, z_support: float):
    """Everything but the randomized objects, without what lies below the object's support plane (the table top the
    dish stands on, the closed carton under the open one, the floor under the cart): only side / overhead clearance."""
    from lab_autonomy.collision import environment_from_usd

    g = environment_from_usd(stage, lo, hi, resolution=res, exclude_prefixes=tuple(exclude) + ("/World/Props/densetone",),
                             world_from_stage=np.eye(4))
    zi = int(math.ceil((z_support + 0.002 - g.origin[2]) / g.resolution))
    if zi > 0:
        g.occupancy[:, :, :zi] = False
        g._touch()
    return g


def near_colliders(stage, p, rad: float = 0.03, skip=()) -> list[str]:
    """Collision prims whose world bound comes within ``rad`` of lab point ``p`` (for the report)."""
    from pxr import Usd, UsdGeom, UsdPhysics

    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"])
    hits = []
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        s = str(prim.GetPath())
        if any(s.startswith(k) for k in skip):
            continue
        b = bc.ComputeWorldBound(prim).ComputeAlignedRange()
        if b.IsEmpty():
            continue
        lo, hi = np.array(b.GetMin()), np.array(b.GetMax())
        d = float(np.linalg.norm(np.maximum(0, np.maximum(lo - p, p - hi))))
        if d < rad:
            hits.append((d, s))
    return [f"{s} ({1e3 * d:.0f} mm)" for d, s in sorted(hits)[:4]]


def corners(rng: dict) -> list[tuple[float, float, float]]:
    """(dx, dy, dyaw_rad) corners of a range: box {"dx", "dy", "dyaw_deg"} or disc {"r"} (16 directions)."""
    if "r" in rng:
        r = float(rng["r"])
        return [(0.0, 0.0, 0.0)] + [(r * math.cos(a), r * math.sin(a), 0.0) for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
    def axis(v):
        if isinstance(v, (list, tuple)):  # [lo, hi]
            return sorted({float(v[0]), 0.0, float(v[1])})
        return sorted({-float(v), 0.0, float(v)})

    ax = [axis(rng.get(k, 0.0)) for k in ("dx", "dy", "dyaw_deg")]
    return [(x, y, math.radians(w)) for x, y, w in itertools.product(*ax)]


def moved(P_, pivot, c):
    dx, dy, dw = c
    return (P_ - pivot) @ _rz(dw).T + pivot + np.array([dx, dy, 0.0])


def check(task: str, res: float = 0.004, verbose: bool = True) -> dict:
    from pxr import Usd

    from lab_autonomy.collision import VoxelSDF

    T = R.TASKS[task]
    ranges = R.placement_ranges(task)
    stage = Usd.Stage.Open(str(ROOT / T["base_stage"]))
    start_q = None
    if T["env"].get("LAB_START_Q"):
        start_q = [float(x) for x in T["env"]["LAB_START_Q"].split(",")]
    objs = {}
    for name, rg in ranges.items():
        _log(f"{task}: rasterizing {name}")
        P_ = object_points(stage, name, res)
        if name == "cart":
            P_ = np.concatenate([P_[P_[:, 2] > 0.045], arm_points(stage, start_q)])  # wheels on the floor
        else:
            P_ = P_[P_[:, 2] > rg["z_base"] + rg.get("z_cut", 0.003)]  # resting on its support
        objs[name] = {"pts": P_, "pivot": np.array([*rg["xy"], 0.0]), "corners": corners(rg), "range": {k: v for k, v in rg.items()}}
    out = {"task": task, "res_m": res, "objects": {}}
    excl_all = [PRIMS[n] for n in objs]
    for name, o in objs.items():
        _log(f"{task}: {name} ({len(o['pts'])} points) vs the lab")
        sweep = np.concatenate([moved(o["pts"], o["pivot"], c) for c in o["corners"][:: max(1, len(o["corners"]) // 9)]])
        lo, hi = sweep.min(0) - 0.06, sweep.max(0) + 0.06
        sdf = static_sdf(stage, lo, hi, excl_all, res, ranges[name]["z_base"])
        rows = []
        for c in o["corners"]:
            Q = moved(o["pts"], o["pivot"], c)
            d = sdf.distance(Q)
            i = int(np.argmin(d))
            rows.append((float(d[i]), c, Q[i]))
        nom = next(r for r in rows if r[1] == (0.0, 0.0, 0.0))
        worst = min(rows, key=lambda r: r[0])
        res_o = {"nominal_mm": round(1e3 * nom[0], 1), "worst_mm": round(1e3 * worst[0], 1),
                 "worst_corner": {"dx_mm": round(1e3 * worst[1][0], 1), "dy_mm": round(1e3 * worst[1][1], 1), "dyaw_deg": round(math.degrees(worst[1][2]), 2)},
                 "worst_at_lab": np.round(worst[2], 3).tolist(),
                 "near": near_colliders(stage, worst[2], skip=tuple(excl_all) + ("/World/Bench",)), "pairs": {}}
        out["objects"][name] = res_o
    names = list(objs)
    for a, b in itertools.combinations(names, 2):
        _log(f"{task}: pair {a} / {b}")
        A, B = objs[a], objs[b]
        best = (np.inf, None, None)
        # B's collider shell as an SDF in B's nominal frame; A's corners are mapped into B's moved frame
        lo, hi = B["pts"].min(0) - 0.12, B["pts"].max(0) + 0.12
        gB = VoxelSDF(lo, hi, res)
        gB.add_points(B["pts"])
        reach = 0.25  # no corner moves a point further than this (15 mm + 1.5 deg at < 1 m, 2 deg at < 0.3 m)
        PA = A["pts"][np.all((A["pts"] >= lo - reach) & (A["pts"] <= hi + reach), axis=1)]
        A = {**A, "pts": PA}
        for cb in B["corners"]:
            dx, dy, dw = cb
            for ca in A["corners"]:
                QA = moved(A["pts"], A["pivot"], ca)
                QA = (QA - B["pivot"] - np.array([dx, dy, 0.0])) @ _rz(dw) + B["pivot"]  # into B's nominal frame
                QA = QA[np.all((QA >= lo) & (QA <= hi), axis=1)]
                if not len(QA):
                    continue
                m = float(gB.distance(QA).min())
                if m < best[0]:
                    best = (m, ca, cb)
        out["objects"][a]["pairs"][b] = None if best[1] is None else {
            "worst_mm": round(1e3 * best[0], 1), a: [round(1e3 * best[1][0], 1), round(1e3 * best[1][1], 1), round(math.degrees(best[1][2]), 2)],
            b: [round(1e3 * best[2][0], 1), round(1e3 * best[2][1], 1), round(math.degrees(best[2][2]), 2)]}
    if verbose:
        print(json.dumps(out, indent=1))
    return out


def scan_cart(task: str, res: float = 0.004, span_mm: float = 15.0, step_mm: float = 5.0, yaws=(-1.5, -0.75, 0.0, 0.75, 1.5)) -> dict:
    """The cart's clearance to the lab on a grid of (dx, dy, dyaw) around its nominal pose (other randomized objects
    left out): which direction a range has to give. Prints one dy x dx table per yaw (mm)."""
    from pxr import Usd

    T = R.TASKS[task]
    rg = R.placement_ranges(task)["cart"]
    stage = Usd.Stage.Open(str(ROOT / T["base_stage"]))
    sq = [float(x) for x in T["env"]["LAB_START_Q"].split(",")] if T["env"].get("LAB_START_Q") else None
    P_ = object_points(stage, "cart", res)
    P_ = np.concatenate([P_[P_[:, 2] > 0.045], arm_points(stage, sq)])
    piv = np.array([*rg["xy"], 0.0])
    sdf = static_sdf(stage, P_.min(0) - 0.06, P_.max(0) + 0.06, [PRIMS[n] for n in R.placement_ranges(task)], res, 0.0)
    d0 = sdf.distance(P_)
    Pn = P_[d0 < 0.08]  # the points that can matter
    g = np.arange(-span_mm, span_mm + 1e-9, step_mm)
    out = {}
    for dw in yaws:
        print(f"{task} cart dyaw {dw:+.2f} deg (rows dy mm, cols dx mm {g[0]:+.0f}..{g[-1]:+.0f})")
        for dy in g[::-1]:
            row = []
            for dx in g:
                m = float(sdf.distance(moved(Pn, piv, (dx / 1e3, dy / 1e3, math.radians(dw)))).min())
                out[(dx, dy, dw)] = m
                row.append(f"{1e3 * m:6.1f}")
            print(f"  dy {dy:+5.0f}: " + " ".join(row))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", nargs="+")
    ap.add_argument("--res", type=float, default=0.004)
    ap.add_argument("--scan-cart", action="store_true", help="grid scan of the cart's clearance instead (+-15 mm, +-1.5 deg)")
    a = ap.parse_args()
    for t in a.tasks:
        scan_cart(t, a.res) if a.scan_cart else check(t, a.res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
