"""Lab day: chained everyday sequences with carry-over state (design: learning/eval/LABDAY.md; vla-bench).

    python -m learning.eval.labday plan --chains LD-prep LD-furnace LD-post LD-full --policies scripted \
        [--vla MODEL=URL@CKPT] [--round R] -o plan.json           # chain entries for learning/eval/batch.py
    python -m learning.eval.labday summary <run dir>               # per-step + end-to-end table

A chain entry runs its steps sequentially in one batch lane (``batch.run_chain``): a fresh server per step on that
step's own task stage; the step's params = ``randomize.sample(task, chain_seed, 1)`` with the carried state written in
(``carry_params``) from the previous step's capture (``Capture`` hook, after the policy: ball / dish / boat poses in
the lab frame, the furnace door lift). The chain continues only while every step succeeds (ground truth = the hand-off
state). Steps after a failure are "not reached".
"""
from __future__ import annotations

import argparse
import hashlib
import copy
import json
import math
from pathlib import Path

import numpy as np

from . import referee as RF

CHAINS: dict[str, list[str]] = {
    "LD-prep": ["P1", "P2", "P4a"],
    "LD-furnace": ["P4a", "P4b", "P4c"],
    "LD-post": ["P5", "P7", "P6"],
    "LD-full": ["P1", "P2", "P4a", "P4b", "P4c", "P5", "P7", "P6"],
}
# hand-off between consecutive steps: what is carried and how (LABDAY.md "Mechanics")
HANDOFF: dict[tuple, str] = {
    ("P1", "P2"): "dish_ball",        # carton cell -> balance cell: the ball keeps its pose in the dish
    ("P2", "P4a"): "dish_ball",       # balance -> staging
    ("P4a", "P4b"): "boat_ball",      # staging -> furnace mark: the ball keeps its pose in the boat
    ("P4b", "P4c"): "furnace_same",   # same cell: boat + ball absolute, door lift
    ("P4c", "P5"): "furnace_same",    # same cell (after the firing + cool-down: door shut)
    ("P5", "P7"): "tech_tip_dish",    # the tech tips the fired ball from the boat into the dish (nominal spot)
    ("P7", "P6"): "dish_ball",        # balance -> MP-1
}
# harness-validation only (``plan --dev``; never frozen, never scored): a hand-off checked on its own, starting from the
# step before it, when the chains' earlier steps rarely reach it with the scripted teacher (e.g. P5's own failures)
DEV_CHAINS: dict[str, list[str]] = {
    "LDdev-P7P6": ["P7", "P6"],    # dish_ball carry into P6 (randomize.thermal_ball_lab_xyz, vla-data 2026-11-14)
    "LDdev-P5P7": ["P5", "P7"],    # tech_tip_dish
    "LDdev-P4cP5": ["P4c", "P5"],  # furnace_same into P5
}
RZ_KEY = {"P4a": "T1"}
# FROZEN (LABDAY.md "Freeze"): the chains and seeds every policy runs, the same for all (scripted, Praxis, candidates,
# every Phase-2 round). Distinct seed blocks per chain, so no step's params repeat between chains.
FROZEN: dict[str, list[int]] = {
    "LD-prep": list(range(920000, 920010)),
    "LD-furnace": list(range(920100, 920110)),
    "LD-post": list(range(920200, 920210)),
    "LD-full": list(range(920300, 920310)),
}


# BAKEOFF A18: the frozen chains' step params (randomize.sample at level 1, every eval seed sampled like the hold-out),
# written once by ``labday freeze-params``; plan() uses them for frozen chains and refuses a file whose sha256 differs.
PARAMS_JSON = Path(__file__).resolve().parent / "labday_params.json"
PARAMS_SHA256 = "2c1320d50487f57d"


def params_sha256(params: dict) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()[:16]


def frozen_params() -> dict:
    if not PARAMS_JSON.exists():
        raise SystemExit("lab-day params are not frozen (learning/eval/labday_params.json missing; A18)")
    d = json.loads(PARAMS_JSON.read_text())
    if params_sha256(d) != PARAMS_SHA256:
        raise SystemExit(f"labday_params.json sha256 {params_sha256(d)} != frozen {PARAMS_SHA256} (A18): refusing to plan")
    return d


def sample_params(chain: str, seed: int) -> list[dict]:
    from learning.data import randomize as R

    out = []
    for t in all_chains()[chain]:
        p = R.sample(rz_key(t), seed, 1)
        if seed >= 910000 and p.get("split") != "holdout":
            raise SystemExit(f"lab-day {chain} {t}:{seed} samples as split={p.get('split')!r}, not like the hold-out (A18)")
        out.append(json.loads(json.dumps(p, default=str)))
    return out


def all_chains() -> dict:
    return {**CHAINS, **DEV_CHAINS}


def rz_key(task: str) -> str:
    return RZ_KEY.get(task, task)


def boat_floor_lab(bench) -> list | None:
    """The boat's floor centre in the lab frame = the mean of its live 'aff_ball_*' site frames (furnace.gt_boat's rule),
    for any task (the boat is a machine in every stage that has one)."""
    from openyam_bench.geometry import Pose

    S_W = Pose.from_list(bench.description.stage_from_world).matrix
    ms = bench._l.run(bench.aio._t.request("machine.list"))
    m = next((m for m in ms if m["id"] == "alumina_boat_crucible"), None)
    if not m:
        return None
    P = [np.array(a["T_world"])[:3, 3] for k, a in m["affordances"].items() if "aff_ball_" in k]
    if not P:
        return None
    return np.round((S_W @ np.array([*np.mean(P, axis=0), 1.0]))[:3], 5).tolist()


PHYS = ("size", "mass_kg", "static_mu", "dynamic_mu")
# hand-off checks (LABDAY.md: a carried object not where the hand-off expects it ends the chain)
DISH_R = 0.073  # m, the sample dish's inner radius (CartonPick GT)
BOAT_INNER_HALF = 0.046  # m, the boat's inner half-width (lab_transfer.yaml gt_inside)


def handoff_check(kind: str, cap: dict) -> tuple[bool, str]:
    """Is the carried object where the hand-off needs it, at rest after the previous step (its capture)? The previous
    step's own success is checked first by run_chain; this is the geometric check of the carried state."""
    ball, dish, floor = cap.get("ball"), cap.get("dish"), cap.get("boat_floor")
    if kind == "dish_ball":
        if not ball or not dish:
            return False, "no capture of the ball / dish"
        d = math.hypot(ball[0] - dish[0], ball[1] - dish[1])
        dz = ball[2] - dish[2]
        if d > DISH_R or not -0.01 <= dz <= 0.05:
            return False, f"ball not in the dish ({1e3 * d:.0f} mm from its centre, dz {1e3 * dz:.0f} mm)"
        return True, ""
    if kind in ("boat_ball", "furnace_same", "tech_tip_dish"):
        if not ball or not floor:
            return False, "no capture of the ball / boat floor"
        ox, oy, dz = ball[0] - floor[0], ball[1] - floor[1], ball[2] - floor[2]
        if max(abs(ox), abs(oy)) > BOAT_INNER_HALF or not -0.01 <= dz <= 0.04:
            return False, f"ball not in the boat (offset {1e3 * ox:.0f}, {1e3 * oy:.0f} mm, dz {1e3 * dz:.0f} mm)"
        return True, ""
    return True, ""


class Capture:
    """after_policy hook: the carried objects' state in the LAB (stage) frame (positions, boat yaw, door lift)."""

    name = "labday_capture"

    def __init__(self, spec: dict):
        self.spec = spec
        self.start: dict = {}

    def on_start(self, ctx, bench, stask) -> None:  # the boat's floor centre at the step's start (furnace_same carry)
        try:
            self.start["boat_floor_start"] = boat_floor_lab(bench)
        except Exception as e:  # noqa: BLE001
            self.start["boat_start_error"] = repr(e)

    def before_policy(self, ctx, ex, stask) -> dict:
        """Same cell P4b -> P4c (LABDAY.md: machine joint states restored): the furnace door at the lift P4b left it
        (P4c's stage holds P4b's GPU end lift 0.2787 m; the carried one replaces it), set along its prismatic joint
        (chaos v2 ops_scene chaos.joint_set; stick-slip holds it), one correction if it settles > 2 mm off. Setup time,
        before the policy clock starts."""
        carry = ((self.spec.get("labday") or {}).get("carry_in")) or {}
        target = carry.get("door_lift_prev_end")
        if carry.get("kind") != "furnace_same" or target is None or self.spec.get("task") != "P4c":
            return {}
        from learning.chaos.v2 import req
        from learning.chaos.v2.scene import DOOR_JOINT

        rec = {"target_m": float(target), "before_m": None, "after_m": None, "sets": []}
        try:
            rec["before_m"] = round(float(stask.joint("door_lift")), 5)
            q = float(target)
            for _ in range(2):
                rec["sets"].append({"q": round(q, 5), "reply": req(ctx.bench, "chaos.joint_set", joint=DOOR_JOINT["furnace"], q=q)})
                ex.settle(0.3)
                now = float(stask.joint("door_lift"))
                if abs(now - float(target)) <= 0.002:
                    break
                q += float(target) - now
            rec["after_m"] = round(float(stask.joint("door_lift")), 5)
        except Exception as e:  # noqa: BLE001
            rec["error"] = repr(e)
            self.start["door_restore"] = rec
            return {"invalid": f"labday: furnace door restore failed: {e!r}"}
        self.start["door_restore"] = rec
        return {}

    def after_policy(self, ctx, ex, stask) -> dict:  # the state when the policy stopped (kept as 'at_policy_end')
        return {"at_policy_end": self._state(ctx, ex, stask)}

    def after_settle(self, ctx, ex, stask) -> dict:  # the hand-off state at rest (after the referee's settle)
        return self._state(ctx, ex, stask)

    def _state(self, ctx, ex, stask) -> dict:
        from openyam_bench.geometry import Pose

        bench = ctx.bench
        S_W = Pose.from_list(bench.description.stage_from_world).matrix

        def lab(p):
            return None if p is None else np.round((S_W @ np.array([*np.asarray(p, float)[:3], 1.0]))[:3], 5).tolist()

        out: dict = {}
        cfg = getattr(stask, "cfg", {}) or {}
        ball = (cfg.get("densetone") or {}).get("prop", "densetone")
        for nm, key in ((ball, "ball"), ("sample_dish", "dish")):
            try:
                out[key] = lab(bench.world[nm].pose.position)
            except Exception:  # noqa: BLE001
                out[key] = None
        if out.get("ball") is None and hasattr(stask, "gt_balls") and out.get("dish") is not None:
            try:  # P1: the carton's own balls; the carried one = the carton ball nearest the dish centre (CartonPick GT)
                balls = {k: np.asarray(v, float) for k, v in stask.gt_balls().items()}
                d = np.asarray(out["dish"], float)
                k = min(balls, key=lambda n: float(np.hypot(*(balls[n][:2] - d[:2]))))
                out["ball"], out["ball_name"] = np.round(balls[k], 5).tolist(), k
            except Exception as e:  # noqa: BLE001
                out["ball_error"] = repr(e)
        try:  # the boat is a machine (no bench.world entry): its floor centre from its live ball-site frames
            out["boat_floor"] = boat_floor_lab(bench)
        except Exception as e:  # noqa: BLE001
            out["boat_error"] = repr(e)
        try:
            if hasattr(stask, "joint"):
                out["door_lift"] = round(float(stask.joint("door_lift")), 5)
        except Exception:  # noqa: BLE001
            pass
        out["t"] = round(float(ex.t), 3)
        out.update(self.start)
        return out


def make_hook(spec: dict) -> Capture:
    return Capture(spec)


def carry_params(prev: str, nxt: str, prev_row: dict, params: dict, prev_params: dict | None) -> tuple[dict, dict]:
    """(params for the next step, the carry record). ``prev_row`` = the previous step's result row (its capture)."""
    kind = HANDOFF[(prev, nxt)]
    cap = ((prev_row.get("hook_results") or {}).get("labday_capture")) or {}
    p = copy.deepcopy(params)
    rec = {"kind": kind, "from": prev, "to": nxt}
    rec["ok"], rec["check"] = handoff_check(kind, cap)
    if kind == "dish_ball":
        if cap.get("ball") and cap.get("dish"):
            off = [round(cap["ball"][0] - cap["dish"][0], 5), round(cap["ball"][1] - cap["dish"][1], 5)]
            p.setdefault("ball", {})["offset_xy"] = off
            rec["ball_offset_xy"] = off
    elif kind == "boat_ball":
        if cap.get("ball") and cap.get("boat_floor"):
            off = [round(cap["ball"][0] - cap["boat_floor"][0], 5), round(cap["ball"][1] - cap["boat_floor"][1], 5)]
            p.setdefault("ball", {})["offset_xy"] = off
            p["ball"].pop("lab_xyz", None)  # re-derived on the boat by the step's apply()
            rec["ball_offset_xy"] = off
    elif kind == "furnace_same":
        if cap.get("boat_floor") and prev_params and prev_params.get("boat"):
            # move the authored boat by the measured displacement of its floor centre (start -> end of the previous step)
            start_c = cap.get("boat_floor_start")
            if start_c:
                d = [cap["boat_floor"][i] - start_c[i] for i in range(3)]
                b0 = prev_params["boat"]
                p["boat"] = {"xy": [round(b0["xy"][0] + d[0], 5), round(b0["xy"][1] + d[1], 5)], "z": round(b0.get("z", 0) + d[2], 5),
                             "yaw_deg": b0.get("yaw_deg", 0.0)}
                rec["boat_shift_mm"] = [round(1e3 * x, 1) for x in d]
        if cap.get("ball") and cap.get("boat_floor"):
            off = [round(cap["ball"][0] - cap["boat_floor"][0], 5), round(cap["ball"][1] - cap["boat_floor"][1], 5)]
            p.setdefault("ball", {})["offset_xy"] = off
            p["ball"].pop("lab_xyz", None)
            rec["ball_offset_xy"] = off
        rec["door_lift_prev_end"] = cap.get("door_lift")
    elif kind == "tech_tip_dish":
        rec["note"] = "nominal dish spot (the tech tips the ball into the dish)"
    # the same physical ball all day: its size / mass / friction come from the step that introduced it (P1's carton
    # ball is the nominal one: no overrides); the next step's own DR draw of them is replaced
    pb = (prev_params or {}).get("ball") or {}
    for k in PHYS:
        if k in pb:
            p.setdefault("ball", {})[k] = pb[k]
        elif isinstance(p.get("ball"), dict):
            p["ball"].pop(k, None)
    rec["ball_phys"] = {k: (p.get("ball") or {}).get(k) for k in PHYS}
    rec["capture"] = cap
    return p, rec


def plan(chains: list[str], seeds: list[int], policies: list[tuple[str, dict | None]], rnd: int | None, video: bool,
         dev: bool = False, praxis: dict | None = None) -> dict:
    eps = []
    for ch in chains:
        if ch in DEV_CHAINS and not dev:
            raise SystemExit(f"{ch} is a harness-validation chain (--dev only)")
        for seed in seeds:
            if dev and not 900020 <= seed <= 900049:
                raise SystemExit(f"--dev lab-day seed {seed} outside the dev seeds 900020-900049")
            if not dev and seed not in FROZEN.get(ch, ()):
                raise SystemExit(f"lab-day seed {seed} is not a frozen seed of {ch} (LABDAY.md Freeze)")
            sp = sample_params(ch, seed) if dev else frozen_params()[f"{ch}:{seed}"]
            for pol, vla in policies:
                steps = [{"task": t, "params": sp[i]} for i, t in enumerate(all_chains()[ch])]
                e = {"chain": ch, "chain_seed": seed, "policy": pol, "steps": steps, "round": rnd, "video": video,
                     "task": all_chains()[ch][0], "seed": seed, "suite": "labday", "dev": dev}
                if vla is not None:
                    e["vla"] = vla
                if pol == "praxis":  # praxis-bridge/1 reference (BAKEOFF §7): one session per step, as plan.py's praxis entries
                    if not praxis or not praxis.get("url") or not praxis.get("checkpoint"):
                        raise SystemExit("praxis needs --praxis-url and --checkpoint")
                    e["praxis"] = dict(praxis)
                eps.append(e)
    return {"episodes": eps}


def summary(root: Path) -> dict:
    rows = [json.loads(f.read_text()) for f in root.rglob("result.json") if (json.loads(f.read_text()).get("labday"))]
    chains: dict = {}
    for r in rows:
        ld = r["labday"]
        k = (ld["chain"], r.get("policy"), r.get("checkpoint"), ld["chain_seed"])
        chains.setdefault(k, {})[ld["step"]] = r
    out: dict = {}
    for (ch, pol, ck, seed), st in chains.items():
        n_steps = len(all_chains()[ch])
        ok = [RF.success(st[i]) if i in st else False for i in range(n_steps)]
        e2e = all(ok) and len(st) == n_steps
        c = out.setdefault(f"{ch}|{pol}|{ck}", {"chains": 0, "e2e": 0, "steps": [{"reached": 0, "success": 0} for _ in range(n_steps)]})
        c["chains"] += 1
        c["e2e"] += int(e2e)
        for i in range(n_steps):
            if i in st:
                c["steps"][i]["reached"] += 1
                c["steps"][i]["success"] += int(RF.success(st[i]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--chains", nargs="+", default=["LD-prep"])
    p.add_argument("--seeds", nargs="+", type=int, default=None, help="default: every frozen seed of each chain")
    p.add_argument("--policies", nargs="+", default=["scripted"])
    p.add_argument("--vla", nargs="*", default=[])
    p.add_argument("--praxis-url", default="", help="policy praxis: the bridge, e.g. ws://<ip>:8001/ws (the checkpoint id is appended)")
    p.add_argument("--checkpoint", default="", help="policy praxis: the bridge checkpoint id, e.g. r5-t1")
    p.add_argument("--mapping", default="primary", help="policy praxis: the checkpoint's camera mapping")
    p.add_argument("--round", type=int, default=None)
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--dev", action="store_true", help="validity runs on dev seeds 900020-900049 (never published)")
    p.add_argument("-o", "--out", required=True)
    s = sub.add_parser("summary")
    s.add_argument("root")
    sub.add_parser("freeze-params", help="A18: write labday_params.json for every frozen chain/seed; print its sha256 "
                                         "(then set PARAMS_SHA256 in this file)")
    a = ap.parse_args(argv)
    if a.cmd == "freeze-params":
        d = {f"{ch}:{sd}": sample_params(ch, sd) for ch, seeds in FROZEN.items() for sd in seeds}
        PARAMS_JSON.write_text(json.dumps(d, indent=0, sort_keys=True))
        print(f"{len(d)} chains -> {PARAMS_JSON}; params_sha256 {params_sha256(d)}")
        return 0
    if a.cmd == "plan":
        from .plan import parse_vla

        pols = [(q, v) for q0 in a.policies for (q, v) in ([("vla", parse_vla(x)) for x in a.vla] if q0 == "vla" else [(q0, None)])]
        px = None
        if a.praxis_url:
            u = a.praxis_url.rstrip("/")
            px = {"url": f"{u}/{a.checkpoint}" if u.endswith("/ws") else u, "checkpoint": a.checkpoint, "mapping": a.mapping}
        if a.seeds is None:
            if a.dev:
                raise SystemExit("--dev needs --seeds")
            eps = []
            for ch in a.chains:
                eps += plan([ch], FROZEN[ch], pols, a.round, not a.no_video, False, px)["episodes"]
            d = {"episodes": eps}
        else:
            d = plan(a.chains, a.seeds, pols, a.round, not a.no_video, a.dev, px)
        Path(a.out).write_text(json.dumps(d, indent=1, default=str))
        print(f"{len(d['episodes'])} chains -> {a.out}")
    else:
        print(json.dumps(summary(Path(a.root)), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
