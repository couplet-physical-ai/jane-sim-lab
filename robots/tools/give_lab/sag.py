"""How far the simulated arm gives under load (era2-sag, jane-hegemon D99 note 16). Measurement only.

Against a lab server with the ``give.read`` op (robots/tools/give_lab/serve_give.py = the lanes' eval server + one
read-only op), one arm at a time:

    python robots/tools/give_lab/sag.py --target ws://127.0.0.1:8790 --side left --out sag_left.json

Poses: the TCP straight ahead of the arm's base at a horizontal reach of 0.25 / 0.40 / 0.55 m (near / middle / far)
and two heights (bench frame z, default 0.17 and 0.30 m; the bench top is at ~0.023), the approach axis pitched 45 deg
from straight down toward the front (straight down cannot reach 0.55 m at these heights); moves are joint-space
min-jerk to the IK solution (seeded at home). At each pose, holding one joint command the whole time (the arm's
``servo`` = the lanes' joint drive):

1. empty, arriving from above: settle, then the mean of 0.5 s of readings (``empty_above``);
2. for each payload (0.25, 0.5, 1.0 kg; a 50 mm cube, mu 0.8): the cube is put between the open fingers and the
   fingers close on it (1.6 N*m squeeze), the arm settles (the TCP trace is kept: settle time), readings
   (``loaded_<m>``); the fingers open, the cube falls away and is removed, readings (``unloaded_<m>``): loading then
   unloading at one command, so any hysteresis shows as unloaded != empty;
3. empty, arriving from below (``empty_below``): the joints' static friction shows as above != below.

At every reading: the commanded joints, the measured joints, the measured joint torques, the TCP by forward kinematics
of the commanded joints and of the measured joints, and the TCP from PhysX's own hand link pose (ground truth). The
summary fits a stiffness per joint (dtau / dq between loaded and empty_above) and compares it with the drive's kp.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "robots"))
sys.path.insert(0, str(ROOT / "robots" / "tools"))

import force_smoke as FS  # noqa: E402
from lab_autonomy import force_moves as FM  # noqa: E402
from lab_autonomy.executor import Executor  # noqa: E402

REACH = {"near": 0.25, "middle": 0.40, "far": 0.55}
CUBE = 0.05
SQUEEZE = 1.6


def rot_to_quat_xyzw(R) -> list[float]:
    from scipy.spatial.transform import Rotation

    return [float(v) for v in Rotation.from_matrix(np.asarray(R, float)).as_quat()]


class Run:
    def __init__(self, a):
        import openyam_bench as yam

        self.a = a
        self.side = a.side
        self.bench = yam.connect(a.target, timeout=240)
        self.bench.sim.pause()
        self.bench.sim.reset(0, home=True)
        self.ex = Executor(self.bench)
        self.ex.settle(1.0)
        self.ca = FM.CartesianArm(self.ex, self.side)
        self.arm = self.bench.arms[self.side]
        self.out: dict = {"target": a.target, "side": self.side, "args": vars(a), "poses": [], "t0": time.time()}
        self.out["readback"] = self.give()
        self.n = 0

    def give(self) -> dict:
        return self.bench._l.run(self.bench.aio._t.request("give.read"))

    def fk(self, q) -> np.ndarray:
        return np.asarray(self.arm.fk(np.asarray(q, float)).matrix, float)

    def go(self, T, seconds) -> bool:
        return FS.go(self.ca, self.ex, T, seconds) is not False

    def reaches(self, T) -> bool:
        from openyam_bench.geometry import Pose

        r = self.arm.chain.ik(self.arm.base.inverse() @ Pose.from_matrix(np.asarray(T, float)), self.ca.q_cmd)
        return bool(getattr(r, "success", False))

    def reading(self, frames: int = 15) -> dict:
        qs, taus = [], []
        for _ in range(frames):
            f = self.ex.frame()
            a = getattr(f["state"], self.side)
            qs.append(np.asarray(a.q, float))
            taus.append(np.asarray(a.tau, float))
        q, tau = np.mean(qs, axis=0), np.mean(taus, axis=0)
        qc = np.asarray(self.ca.q_cmd, float)
        Tc, Tm = self.fk(qc), self.fk(q)
        g = self.give()
        gs = g.get(self.side, {})
        gt = (gs.get("gt") or {}).get("tcp_T")
        d = {"t": g.get("t"), "q_cmd": qc.tolist(), "q": q.tolist(), "q_std": np.std(qs, axis=0).tolist(), "tau": tau.tolist(),
             "dq_mrad": (1e3 * (q - qc)).tolist(), "tcp_cmd": Tc[:3, 3].tolist(), "tcp_fk": Tm[:3, 3].tolist(),
             "dev_fk_mm": (1e3 * (Tm[:3, 3] - Tc[:3, 3])).tolist(), "gravity_comp": gs.get("gravity_comp"),
             "q_target_server": gs.get("q_target")}
        gc = gs.get("gravity_comp")
        kp = np.asarray(gs.get("kp_set") or [40, 65, 65, 25, 12, 12], float)
        if isinstance(gc, list):
            # tau (projected joint force) = drive + gravity feed-forward; with nothing touching the arm the drive part is
            # the load's torque: -kp (q - q_cmd) + friction. drive_minus_kp_mrad = what the PD law does not explain.
            drive = tau - np.asarray(gc, float)
            d["drive_tau"] = drive.tolist()
            d["drive_minus_kp_dq_Nm"] = (drive + kp * (q - qc)).tolist()
        if gt is not None:
            Tg = np.asarray(gt, float)
            d["tcp_gt"] = Tg[:3, 3].tolist()
            d["dev_gt_mm"] = (1e3 * (Tg[:3, 3] - Tc[:3, 3])).tolist()
            d["gt_minus_fk_mm"] = (1e3 * (Tg[:3, 3] - Tm[:3, 3])).tolist()
        return d

    def trace(self, seconds: float) -> list:
        """Per frame (30 Hz): t and the TCP by FK of the measured joints minus the commanded TCP (mm)."""
        Tc = self.fk(self.ca.q_cmd)
        rows = []
        for _ in range(int(round(seconds * 30))):
            f = self.ex.frame()
            q = np.asarray(getattr(f["state"], self.side).q, float)
            rows.append([round(float(f["state"].t), 4), *np.round(1e3 * (self.fk(q)[:3, 3] - Tc[:3, 3]), 4).tolist()])
        return rows

    def grip(self, q: float, torque: float | None = None) -> None:
        g = self.bench.arms[self.side].gripper
        if torque is None:
            g.set(float(q), wait=False)
        else:
            g.set(float(q), torque=float(torque), wait=False)

    def load_cycle(self, rec: dict, m: float) -> None:
        open_q = CUBE / 2 + 0.008
        self.grip(open_q)
        self.ex.settle(0.4)
        Tc = self.fk(self.ca.q_cmd)
        self.n += 1
        name = f"give_{self.side}_{self.n}"
        p = Tc[:3, 3]
        self.bench.world.spawn(name, kind="box", size=[CUBE, CUBE, CUBE], mass=float(m), friction=0.8,
                               pose=[float(p[0]), float(p[1]), float(p[2]), *rot_to_quat_xyzw(Tc[:3, :3])])
        self.grip(0.0, SQUEEZE)
        tr = self.trace(self.a.settle_trace)
        rec[f"trace_{m:g}"] = tr
        rec[f"loaded_{m:g}"] = self.reading()
        try:
            rec[f"loaded_{m:g}"]["cube_gt"] = np.asarray(self.bench.world[name].pose.matrix, float)[:3, 3].tolist()
        except Exception:  # noqa: BLE001
            pass
        self.grip(open_q)
        self.ex.settle(1.0)
        try:
            self.bench.world.remove(name)
        except Exception:  # noqa: BLE001
            logging.exception("remove %s", name)
        self.ex.settle(self.a.settle)
        rec[f"unloaded_{m:g}"] = self.reading()

    def target(self, r: float, z: float, dz: float = 0.0) -> np.ndarray:
        """The TCP at reach r straight ahead of the arm's base, height z (+dz), its approach axis pitched PITCH deg from
        straight down toward the front (reachable near to far at both heights; one orientation for every pose)."""
        base = np.asarray(self.arm.base.matrix, float)[:3, 3]
        p = math.radians(self.a.pitch)
        zax = np.array([math.sin(p), 0.0, -math.cos(p)])
        yax = np.array([0.0, -1.0, 0.0])
        T = np.eye(4)
        T[:3, 0], T[:3, 1], T[:3, 2] = np.cross(yax, zax), yax, zax
        T[:3, 3] = [base[0] + r, base[1], z + dz]
        return T

    def ik(self, T, seed) -> np.ndarray | None:
        from openyam_bench.geometry import Pose

        res = self.arm.chain.ik(self.arm.base.inverse() @ Pose.from_matrix(np.asarray(T, float)), np.asarray(seed, float))
        return np.asarray(res.q, float) if getattr(res, "success", False) else None

    def jmove(self, q1, seconds: float) -> None:
        """Joint-space min-jerk from the present command to q1, one servo command per frame (the lanes' joint drive)."""
        q0 = np.asarray(self.ca.q_cmd, float)
        n = max(2, int(round(seconds * 30)))
        for k in range(1, n + 1):
            u = k / n
            s_ = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
            q = q0 + s_ * (np.asarray(q1, float) - q0)
            self.ca.q_cmd = q
            self.arm.servo(q)
            self.ca.step()

    def arrival(self, rec: dict, q, qa, n: int) -> None:
        """The routines' way in: a 1.0 s rest-to-rest joint trajectory (position and velocity targets, Executor.follow)
        from 4 cm above; then the TCP by FK of the measured joints minus the commanded TCP for 1.5 s after the
        trajectory's end (T985's routine read its steady error 0.05 s (v1) and 0.3 s (v2) after a move)."""
        from openyam_bench.control.trajectory import min_jerk

        out = []
        for k in range(n):
            self.jmove(qa, 1.5)
            self.ex.settle(0.5)
            self.ex.follow(self.side, min_jerk(qa, q, 1.0))
            self.ca.q_cmd = np.asarray(q, float).copy()
            tr = self.trace(1.5)
            a = np.asarray(tr, float)
            t = a[:, 0] - a[0, 0] + 1 / 30
            at = {f"{x:g}s": float(np.linalg.norm(a[int(np.argmin(np.abs(t - x))), 1:])) for x in (0.05, 0.1, 0.3, 0.5, 1.0, 1.5)}
            out.append({"err_mm_at": {k_: round(v, 3) for k_, v in at.items()}, "trace": tr})
        rec["arrival"] = out

    def pose(self, label: str, r: float, z: float) -> dict:
        T = self.target(r, z)
        q = self.ik(T, self.home)
        qa = self.ik(self.target(r, z, 0.04), q) if q is not None else None
        qb = self.ik(self.target(r, z, -0.04), q) if q is not None else None
        rec: dict = {"label": label, "reach": r, "z": z, "pitch_deg": self.a.pitch, "T": T.tolist()}
        if q is None or qa is None or qb is None:
            rec["error"] = "unreachable"
            return rec
        rec["q_ik"] = q.tolist()
        if self.a.arrival:
            self.jmove(qa, 2.5)
            self.arrival(rec, q, qa, self.a.arrival)
            print(f"{label:12s} arrival err mm (0.05/0.3/1.0/1.5 s): " + "; ".join(
                f"{x['err_mm_at']['0.05s']:.2f}/{x['err_mm_at']['0.3s']:.2f}/{x['err_mm_at']['1s']:.2f}/{x['err_mm_at']['1.5s']:.2f}"
                for x in rec["arrival"]), flush=True)
        self.jmove(qa, 2.5)
        self.jmove(q, 1.0)
        self.ex.settle(self.a.settle)
        rec["empty_above"] = self.reading()
        for m in self.a.masses:
            self.load_cycle(rec, m)
        self.jmove(qb, 1.0)
        self.jmove(q, 1.0)
        self.ex.settle(self.a.settle)
        rec["empty_below"] = self.reading()
        return rec

    def run(self) -> dict:
        self.grip(CUBE / 2 + 0.008)
        self.home = np.asarray(self.ca.q_cmd, float).copy()
        for z in self.a.heights:
            for lab, r in REACH.items():
                if lab not in self.a.reaches:
                    continue
                t0 = time.time()
                try:
                    rec = self.pose(f"{lab}@{z:.2f}", r, z)
                except Exception as e:  # noqa: BLE001 - one pose's failure does not end the run
                    logging.exception("pose %s %s", lab, z)
                    rec = {"label": f"{lab}@{z:.2f}", "error": repr(e)[:300]}
                rec["wall_s"] = round(time.time() - t0, 1)
                self.out["poses"].append(rec)
                show(rec)
                Path(self.a.out).write_text(json.dumps(self.out, indent=1, default=str))
        self.out["summary"] = summary(self.out)
        Path(self.a.out).write_text(json.dumps(self.out, indent=1, default=str))
        return self.out


def _n(v) -> float:
    return float(np.linalg.norm(np.asarray(v, float)))


def show(rec: dict) -> None:
    if rec.get("error"):
        print(f"{rec['label']:12s} {rec['error']}", flush=True)
        return
    e = rec["empty_above"]
    print(f"{rec['label']:12s} empty_above dev_fk {np.round(e['dev_fk_mm'], 2).tolist()} mm gt-fk {np.round(e.get('gt_minus_fk_mm', [0, 0, 0]), 3).tolist()}"
          f" | below dev_fk {np.round(rec['empty_below']['dev_fk_mm'], 2).tolist()}  wall {rec.get('wall_s')} s", flush=True)
    for k in sorted(x for x in rec if x.startswith("loaded_")):
        m = k.split("_", 1)[1]
        L, U = rec[k], rec[f"unloaded_{m}"]
        d = np.asarray(L["tcp_fk"]) - np.asarray(e["tcp_fk"])
        print(f"   {m:>5s} kg  loaded-empty {np.round(1e3 * d, 2).tolist()} mm (|{1e3 * _n(d):.2f}|)  dev_fk {np.round(L['dev_fk_mm'], 2).tolist()}"
              f"  dtau {np.round(np.asarray(L['tau']) - np.asarray(e['tau']), 3).tolist()}  unloaded dev_fk {np.round(U['dev_fk_mm'], 2).tolist()}", flush=True)


def settle_time(tr: list, band_mm: float = 0.1) -> float | None:
    if not tr:
        return None
    a = np.asarray(tr, float)
    fin = a[-9:, 1:].mean(axis=0)
    err = np.linalg.norm(a[:, 1:] - fin, axis=1)
    out = np.nonzero(err > band_mm)[0]
    if len(out) == 0:
        return 0.0
    if out[-1] >= len(a) - 9:
        return None
    return round(float(a[out[-1] + 1, 0] - a[0, 0]), 3)


def summary(out: dict) -> dict:
    kp = np.asarray(out["readback"][out["side"]]["kp_set"], float)
    dts, dqs, rows = [], [], []
    for rec in out["poses"]:
        if rec.get("error"):
            continue
        e = rec["empty_above"]
        for k in sorted(x for x in rec if x.startswith("loaded_")):
            m = float(k.split("_", 1)[1])
            L, U = rec[k], rec[f"unloaded_{k.split('_', 1)[1]}"]
            dtau = np.asarray(L["tau"]) - np.asarray(e["tau"])
            dq = np.asarray(L["q"]) - np.asarray(e["q"])
            dts.append(dtau)
            dqs.append(dq)
            rows.append({"pose": rec["label"], "kg": m,
                         "defl_fk_mm": round(1e3 * _n(np.asarray(L["tcp_fk"]) - np.asarray(e["tcp_fk"])), 3),
                         "defl_fk_vec_mm": np.round(1e3 * (np.asarray(L["tcp_fk"]) - np.asarray(e["tcp_fk"])), 3).tolist(),
                         "dev_cmd_fk_mm": round(_n(L["dev_fk_mm"]), 3),
                         "dev_cmd_gt_mm": round(_n(L["dev_gt_mm"]), 3) if "dev_gt_mm" in L else None,
                         "gt_minus_fk_mm": round(_n(L["gt_minus_fk_mm"]), 4) if "gt_minus_fk_mm" in L else None,
                         "dq_mrad": np.round(1e3 * dq, 3).tolist(), "dtau": np.round(dtau, 4).tolist(),
                         "pred_dq_mrad_tau_over_kp": np.round(1e3 * dtau / kp, 3).tolist(),
                         "hysteresis_mm": round(_n(np.asarray(U["tcp_fk"]) - np.asarray(e["tcp_fk"])), 3),
                         "settle_s_0.1mm": settle_time(rec.get(f"trace_{k.split('_', 1)[1]}", []))})
    dts, dqs = np.asarray(dts).reshape(-1, 6), np.asarray(dqs).reshape(-1, 6)
    k_fit = []
    for j in range(6):
        x, y = dqs[:, j], dts[:, j]
        sel = np.abs(x) > 2e-4
        k_fit.append(round(float(-(x[sel] @ y[sel]) / (x[sel] @ x[sel])), 2) if sel.sum() >= 2 else None)
    deadband = []
    for rec in out["poses"]:
        if rec.get("error"):
            continue
        a, b = rec["empty_above"], rec["empty_below"]
        deadband.append({"pose": rec["label"], "above_minus_below_mm": round(1e3 * _n(np.asarray(a["tcp_fk"]) - np.asarray(b["tcp_fk"])), 3),
                         "above_dev_mm": round(_n(a["dev_fk_mm"]), 3), "below_dev_mm": round(_n(b["dev_fk_mm"]), 3),
                         "dq_above_mrad": np.round(a["dq_mrad"], 3).tolist(), "dq_below_mrad": np.round(b["dq_mrad"], 3).tolist()})
    return {"kp": kp.tolist(), "k_fit_Nm_per_rad": k_fit, "rows": rows, "deadband": deadband}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target", default="ws://127.0.0.1:8790")
    ap.add_argument("--out", default="sag.json")
    ap.add_argument("--side", default="left")
    ap.add_argument("--heights", type=lambda s: [float(v) for v in s.split(",")], default=[0.17, 0.30])
    ap.add_argument("--pitch", type=float, default=45.0, help="approach axis, deg from straight down toward the front")
    ap.add_argument("--reaches", type=lambda s: s.split(","), default=["near", "middle", "far"])
    ap.add_argument("--masses", type=lambda s: [float(v) for v in s.split(",") if v], default=[0.25, 0.5, 1.0])
    ap.add_argument("--arrival", type=int, default=0, help="N routine-style arrivals per pose with the post-move error trace")
    ap.add_argument("--settle", type=float, default=1.5)
    ap.add_argument("--settle-trace", type=float, default=2.0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Run(a).run()
    s = out["summary"]
    print("kp      ", s["kp"])
    print("k_fit   ", s["k_fit_Nm_per_rad"])
    for r in s["rows"]:
        print(f"{r['pose']:12s} {r['kg']:4.2f} kg  defl {r['defl_fk_mm']:6.2f} mm  hyst {r['hysteresis_mm']:5.2f}  settle {r['settle_s_0.1mm']}")


if __name__ == "__main__":
    main()
