"""Furnace phases of the materials-testing loop (robots/LOOP_BRIEF.md), on the phase runner (phase.py).

    P4a  boat     the cart at the furnace bench's staging area: densetone from its dish into the alumina boat
                  (the transfer task, run_transfer / transfer.Transfer, 10/10 in demo/results/lab_transfer_v2)
    P4b  load     cart A (-1.86, 1.05): door up by its lift wedge, boat picked and set down in the mouth
    P4c  close    cart B (-1.78, 1.00), 8 cm closer to the controls: boat pushed home along the hearth, door pushed
                  shut, instrument switch on (the 301 holds its pre-programmed setpoint), heat / dwell / cool watched
                  on the furnace's thermal model, time-compressed

    python -m lab_autonomy.furnace_loop P4b --target ws://127.0.0.1:8769 --video
"""
from __future__ import annotations

import logging
import sys

import numpy as np

from openyam_bench.geometry import Pose

from . import phase
from .furnace import FurnaceLoad
from .transfer import JointGoal, StepResult

log = logging.getLogger("lab_autonomy.furnace_loop")

STAGES = {"P4a": "robots/stages/lab_boat_fill.usda", "P4b": "robots/stages/lab_furnace_b.usda", "P4b_A": "robots/stages/lab_furnace_a.usda", "P4c": "robots/stages/lab_furnace_c.usda", "P5": "robots/stages/lab_furnace_unload.usda"}
NAMES = {"P4a": "P4a_boat_fill", "P4b": "P4b_furnace_load_heat", "P4b_A": "P4b_furnace_load_cartA", "P4c": "P4c_furnace_close_heat", "P5": "P5_furnace_unload"}


class _Phase(FurnaceLoad):
    def _start(self, ex):
        self.ex, self.events = ex, []
        return {"steps": {}}

    def _step(self, v, name, r) -> bool:
        v["steps"][name] = {"ok": bool(r.ok), "reason": r.reason}
        self.note("step", name=name, ok=bool(r.ok), reason=r.reason)
        return bool(r.ok)

    # ground truth in the furnace's taught placement (lab coordinates as if the furnace stood where the run started:
    # 'behind the door panel' is a statement about the furnace, which can shift on its bench under GPU dynamics)
    def _boat_lab(self):
        return self.to_flab(np.array(self.gt_boat()))

    def _ball_lab(self):
        return self.to_flab(self.bench.world[self.cfg["densetone"]["prop"]].pose.position)

    def _boat_yaw_deg(self):
        """Ground truth: the boat's yaw (lab, the furnace's taught placement) from its body-fixed ball-site frames."""
        try:
            m = next(x for x in self._req("machine.list") if x["id"] == self.bc["prop"])
            T = np.array(next(a["T_world"] for k, a in m["affordances"].items() if "aff_ball_" in k), float)
        except StopIteration:
            return None
        R = self.stage_T_world[:3, :3] @ np.linalg.inv(self._Cf)[:3, :3] @ T[:3, :3]
        y = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
        return round((y + 45.0) % 90.0 - 45.0, 2)  # a square boat: yaw modulo 90 deg (its site frames sit at 90 deg)

    def _shift(self) -> dict:
        mv = self.refresh_frames() if self._refs is not None else {}
        return {"furnace_shift_mm": mv.get("furnace"), "bench_shift_mm": mv.get("bench")}

    def verify_in_mouth(self, v) -> bool:
        """The robot's own check that the boat is in the mouth: the pole camera finds its rim on the hearth, its centre
        behind the door panel's inner face (lab x -2.12, furnace frame)."""
        seen = self.observe_boat_in_mouth(np.array(self.fc.get("handover_xy", [-2.16, 1.003])))
        ok = seen is not None and float(seen["xy"][0]) < -2.12 and 0.861 + 0.05 - 0.004 < float(seen["xy"][1]) < 1.249 - 0.05 + 0.004
        v["boat_seen"] = None if seen is None else {"xy": np.round(seen["xy"], 4).tolist(), "yaw_deg": round(float(np.degrees(seen["yaw"])), 1), "seen": seen["seen"]}
        return bool(ok)


class LoadA(_Phase):
    """P4b: door up (door arm), boat into the mouth (boat arm)."""

    def run(self, ex) -> dict:
        v = self._start(ex)
        self.taught_refs()
        self.fc["push_to_x"] = None  # the push happens from cart B
        self.caption("both arms: one reaches the door's lift wedge, the other looks for the boat", cam=f"wrist_{self.boat_arm[0]}")
        q_look = self.boat_look_q()  # the boat arm's wrist camera over the staging spot, while the door arm reaches
        look = JointGoal(q_look, ck=self._ck(self.boat_arm, avoid_balls=False), label="boat arm to its look pose", timeout=12.0) if q_look is not None else None
        ok = self._step(v, "open door", self.move_door(self.fc["door_open_lift"], "open the door", with_pre=look))
        if ok:
            # the door arm parks while the boat arm reaches the boat
            park = JointGoal(np.asarray(self.home, float), ck=self._ck(self.door_arm, avoid_balls=False), label="door arm parks", timeout=10.0)
            ok = self._step(v, "boat into the mouth", self.load_boat(with_pre=park))
        self.park()
        if ok:  # arms parked out of the pole camera's view of the mouth
            ok = self._step(v, "boat seen in the mouth", StepResult(self.verify_in_mouth(v), ""))
        v["success"] = ok
        v["door_lift"] = round(self.joint("door_lift"), 4)
        return v

    def score(self) -> dict:
        sh = self._shift()
        b, d = self._boat_lab(), self._ball_lab()
        front = b[0] + 0.5 * self.bc["size"]
        return {"boat_lab": np.round(b, 4).tolist(), "ball_lab": np.round(d, 4).tolist(), "boat_front_x": round(float(front), 4),
                "boat_yaw_deg": self._boat_yaw_deg(), "door_lift": round(self.joint("door_lift"), 4), **sh,
                "success": bool(b[0] < -2.12 and abs(b[2] - self.fc["hearth_z"] - 0.004) < 0.008 and np.all(np.abs(d[:2] - b[:2]) < 0.046)
                                and self.joint("door_lift") > 0.26)}


class LoadB(_Phase):
    """P4b at cart B: both arms lift the door, the boat arm finds the boat, carries it in, sets it down and pushes it
    home (the door arm parks meanwhile), both arms lower the door, the switch goes on; heat / dwell / cool in after()."""

    def run(self, ex) -> dict:
        v = self._start(ex)
        self.taught_refs()
        ok = self._step(v, "open door (both arms)", self.move_door_both(self.fc["door_open_lift"], "open the door"))
        if ok:
            park = JointGoal(np.asarray(self.home, float), ck=self._ck(self.door_arm, avoid_balls=False), label="door arm parks", timeout=10.0)
            ok = self._step(v, "boat in and pushed home", self.load_boat(with_pre=park))
            self.park_side(self.boat_arm)
        if ok:
            r = self.move_door_both(-0.02, "close the door")
            if not r.ok and self.joint("door_lift") > 0.004:
                self.note("door_close_fallback", reason=r.reason)
                self.park()
                r = self.close_door_any()
            ok = self._step(v, "close door", r)
        if ok and not bool(self.state()["power"]):
            self.park()
            self.caption("switch on: press the rocker's 'I' half")
            r = self.press("rocker/aff_on", self.fc.get("rocker_depth", 0.011), hold=1.0, label="rocker I")
            ok = self._step(v, "power on", StepResult(r.ok and bool(self.state()["power"]), r.reason))
        self.park()
        st = self.state()
        phase.reading(self, "setpoint", float(st["setpoint_c"]), "C", display=st.get("display"))
        v["success"] = ok
        v["final_state"] = {k: st.get(k) for k in ("power", "setpoint_c", "chamber_temp_c", "door_open", "display")}
        return v

    def score(self) -> dict:
        return CloseB.score(self)


class CloseB(_Phase):
    """P4c: push home, door shut, switch on; heat / dwell / cool in after()."""

    def run(self, ex) -> dict:
        v = self._start(ex)
        self.taught_refs()
        self.note("door_at_start", lift=round(self.joint("door_lift"), 4))
        seen = self.observe_boat_in_mouth(np.array(self.fc.get("handover_xy", [-2.16, 1.003])))
        xy = seen["xy"] if seen is not None else np.array(self.fc.get("handover_xy", [-2.16, 1.003]))
        ok = self._step(v, "push boat home", self.push_boat(xy, float(self.fc["push_to_x"])))
        self.park_side(self.boat_arm)
        self.note("door_after_push", lift=round(self.joint("door_lift"), 4))
        if ok:
            ok = self._step(v, "close door", self.close_door_any())
        if ok and not bool(self.state()["power"]):
            self.caption("switch on: press the rocker's 'I' half")
            r = self.press("rocker/aff_on", self.fc.get("rocker_depth", 0.011), hold=1.0, label="rocker I")
            ok = self._step(v, "power on", StepResult(r.ok and bool(self.state()["power"]), r.reason))
        self.park()
        st = self.state()
        phase.reading(self, "setpoint", float(st["setpoint_c"]), "C", display=st.get("display"))
        v["success"] = ok
        v["final_state"] = {k: st.get(k) for k in ("power", "setpoint_c", "chamber_temp_c", "door_open", "display")}
        return v

    def score(self) -> dict:
        sh = self._shift()
        b, d = self._boat_lab(), self._ball_lab()
        front = b[0] + 0.5 * self.bc["size"]
        st = self.state()
        return {"boat_lab": np.round(b, 4).tolist(), "ball_lab": np.round(d, 4).tolist(), "boat_front_x": round(float(front), 4),
                "boat_yaw_deg": self._boat_yaw_deg(), "door_lift": round(self.joint("door_lift"), 4), "power": st.get("power"), "chamber_temp_c": st.get("chamber_temp_c"), **sh,
                "success": bool(front < -2.12 and np.all(np.abs(d[:2] - b[:2]) < 0.046) and self.joint("door_lift") <= 0.004 and st.get("power"))}


class BoatFill:
    """P4a: the densetone from its sample dish into the alumina boat on the furnace bench's staging area (the transfer
    task, transfer.Transfer: pole-camera perception, contact pinch, verified by perception)."""

    def __new__(cls, bench, cfg, stage_path):
        from .transfer import Transfer

        class _T(Transfer):
            def score(self_) -> dict:
                from .run_transfer import gt_score

                W_S = np.linalg.inv(Pose.from_list(bench.description.stage_from_world).matrix)
                sc = gt_score(bench, cfg, W_S, cfg["densetone"]["diameter"] / 2)
                return {**sc, "success": bool(sc.get("gt_success"))}

        return _T(bench, cfg, stage_path=stage_path)


def heat_watch(task: CloseB, ex, verdict) -> dict:
    """The CWF's own thermal model (behavior_furnace_carbolite.py) run time-compressed: ramp to the setpoint, a
    dwell, then the cool-down with the elements off (the switch stays on; the 301 ends its program)."""
    if not verdict.get("success"):
        return {}
    fc = task.fc
    scale = float(fc.get("time_scale", 600))
    task._req("machine.set", id=fc["machine"], name="time_scale", value=scale)
    rr = fc.get("ramp_rate_c_per_min")
    task.caption(f"301 program: {'%.0f C/min to ' % rr if rr else ''}{fc['setpoint_c']:.0f} C, {fc.get('dwell_min', 60)} min dwell, cool to "
                 f"{fc.get('open_below_c', 500):.0f} C; furnace thermal model, time x{scale:.0f}", cam="top")
    watch, t0 = [], ex.t
    sp = float(fc["setpoint_c"])
    dwell_s = float(fc.get("dwell_min", 60)) * 60 / scale
    phase_ = "ramp"
    t_dwell = None
    for _ in range(int(fc.get("watch_s", 120)) * 2):
        ex.settle(0.5)
        s = task.state()
        T = float(s.get("chamber_temp_c") or 0.0)
        watch.append({"t_sim": round(ex.t, 2), "furnace_min": round((ex.t - t0) * scale / 60, 1), "phase": phase_,
                      **{k: s.get(k) for k in ("chamber_temp_c", "sample_temp_c", "output_pct", "heating", "program_state")}})
        phase.reading(task, "chamber_temp_c", round(T, 1), "C", furnace_min=watch[-1]["furnace_min"], stage=phase_)
        if phase_ == "ramp" and T >= sp - 5:
            phase_, t_dwell = "dwell", ex.t
            task.caption(f"dwell at {sp:.0f} C ({fc.get('dwell_min', 60)} min)")
        elif phase_ == "dwell" and ex.t - t_dwell >= dwell_s:
            phase_ = "cool"
            task._req("machine.set", id=fc["machine"], name="setpoint_c", value=float(fc.get("cool_to_c", 25.0)))
            task.caption(f"cool-down to {fc.get('open_below_c', 500):.0f} C: elements off, door shut")
        elif phase_ == "cool" and T <= float(fc.get("open_below_c", 200.0)):
            break
    return {"watch": watch, "time_scale": scale}


def main(argv=None) -> int:
    which = (argv or sys.argv[1:])[0] if (argv or sys.argv[1:]) else "P4b"
    rest = (argv or sys.argv[1:])[1:]
    ap = phase.parser(__doc__, config="robots/config/lab_boat_fill.yaml" if which == "P4a" else "robots/config/lab_furnace.yaml",
                      phase=NAMES[which], station="furnace_staging" if which == "P4a" else "furnace")
    ap.add_argument("--stage", default=STAGES[which])
    a = ap.parse_args(rest)
    if not a.title:
        a.title = "OpenYAM, fully autonomous: Carbolite CWF furnace"
    cls = {"P4a": BoatFill, "P4b": LoadB, "P4b_A": LoadA, "P4c": CloseB}[which]

    def make(bench, cfg):
        cfg["stage"] = a.stage
        return cls(bench, cfg, stage_path=phase.REPO / a.stage)

    def setup(bench, task, rng, args):
        if which == "P4a":  # the ball carried over in its dish: a random spot on the dish floor (scenario setup)
            from .run_transfer import place_prop, random_quat

            cfg, r = task.cfg, task.cfg["densetone"]["diameter"] / 2
            W_S = np.linalg.inv(Pose.from_list(bench.description.stage_from_world).matrix)
            rz = cfg["randomize"]
            ang, rad = rng.uniform(0, 2 * np.pi), rz["pick_radius"] * np.sqrt(rng.random())
            cx, cy = rz["fixture_center"]
            p0 = (W_S @ np.array([cx + rad * np.cos(ang), cy + rad * np.sin(ang), rz["fixture_floor_z"] + r + 0.001, 1.0]))[:3]
            place_prop(bench, cfg["densetone"]["prop"], [*p0.tolist(), *random_quat(rng)])
            return {"ball_start_lab": [round(cx + rad * np.cos(ang), 4), round(cy + rad * np.sin(ang), 4)]}
        fc = task.fc
        info = {}
        if args.seed:  # scenario randomization: where the densetone sits on the boat's floor (it shifts the load)
            from .run_transfer import place_prop, random_quat

            floor = np.array(task.gt_boat())  # boat floor centre (scenario setup uses the twin's state)
            off = rng.uniform(-0.025, 0.025, 2)
            p = floor + np.array([*off, float(task.cfg["densetone"]["diameter"]) / 2 + 0.002])
            place_prop(bench, task.cfg["densetone"]["prop"], [*p.tolist(), *random_quat(rng)])
            info["ball_offset_mm"] = np.round(1e3 * off, 1).tolist()
        if fc.get("preset_setpoint"):  # the lab programmed the 301 (it keeps its program through power-off)
            task._req("machine.set", id=fc["machine"], name="setpoint_c", value=float(fc["setpoint_c"]))
            if fc.get("ramp_rate_c_per_min"):
                task._req("machine.set", id=fc["machine"], name="ramp_rate_c_per_min", value=float(fc["ramp_rate_c_per_min"]))
        return {**info, "setpoint_c": fc["setpoint_c"], "ramp_rate_c_per_min": fc.get("ramp_rate_c_per_min"), "preset_setpoint": bool(fc.get("preset_setpoint"))}

    return phase.run_phase(make, a, setup=setup, after=heat_watch if which in ("P4b", "P4c") else None)


if __name__ == "__main__":
    sys.exit(main())
