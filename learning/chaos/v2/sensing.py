"""chaos v2 family "sensing": light, glare, shadows, occlusion, camera drop-outs / frozen frames, noise, extrinsic
miscalibration, exposure / white balance. Rendering and camera images only: nothing touches physics or the robot.

Every scenario draws its whole episode plan in ``setup`` from the scenario rng (seed + name), sends it to the server
plugin (ops_sensing.SensingFx: ``chaos.sensing_set``) and arms it on the first tick (``chaos.sensing_arm``; windows
and light events count in SIM time from that tick, for every policy alike). The server applies the image effects at
the SOURCE (backend.read_camera) on every policy camera (POLICY_CAMS: the cell cameras top / wrist_l / wrist_r that the
scripted perception and the vla protocol read, and Praxis's praxis_* views); referee / hero cameras never change.
A physical camera's effects apply to both its names (top + praxis_top, ...).

Windowed schedules (drop-outs, frozen frames, flicker bursts, dimmer steps) run over SPAN_S of sim time, so a longer
task sees proportionally more events at the same density.
"""
from __future__ import annotations

import math

import numpy as np

from . import POLICY_CAMS, Scenario, register, req

GROUPS = {"top": ("top", "praxis_top"), "wrist_l": ("wrist_l", "praxis_wrist_l"), "wrist_r": ("wrist_r", "praxis_wrist_r")}
HIGHBAY = "/World/Lab/Lights/highbay_1/emitter"  # learning/data/randomize.LIGHTS["highbay"]: the lab's only main light
# every light of the lab twin (scenes/lab/physical_ai_lab.usda Lights; the stage holds no other): the high-bay is the main
# light over the benches, the vestibule wall light and the corridor panel shine in through the open door (with the
# high-bay off they still give ~55 % of the top camera's mean brightness on the T1 bench)
LAB_LIGHTS = (HIGHBAY, "/World/Lab/Lights/vestibule_wall_light/emitter", "/World/Lab/Lights/corridor_panel/emitter")
SPAN_S = 300.0  # sim s of schedule (longer than any taught task's scripted run)


def _py(x):
    """numpy -> plain python (the op transport)."""
    if isinstance(x, dict):
        return {str(k): _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_py(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def _u(rng, lohi) -> float:
    return float(rng.uniform(lohi[0], lohi[1]))


def _unit(rng) -> np.ndarray:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


class Sensing(Scenario):
    """Base: ``build(rng, params)`` returns the server cfg; ``summary(cfg)`` what goes into the plan (result.json)."""

    def build(self, rng, params: dict) -> dict:
        return {}

    def summary(self, cfg: dict) -> dict:
        return {k: v for k, v in cfg.items() if k not in ("light_events", "windows")}

    def setup(self, bench, task, rng, params):
        self.reset()
        self._bench = bench
        cfg = self.build(rng, params)
        cfg.setdefault("cams", list(POLICY_CAMS))
        cfg["seed"] = int(rng.integers(0, 2**31 - 1))
        cfg = _py(cfg)
        self.plan = {"draw": self.summary(cfg)}
        if cfg.get("windows"):
            self.plan["windows"] = [[w["group"], w["kind"], w["t0"], w["t1"]] for w in cfg["windows"]]
        if cfg.get("light_events"):
            self.plan["light_steps"] = len(cfg["light_events"])
        self.plan["set"] = req(bench, "chaos.sensing_set", **cfg)
        return {"scenario": f"v2:{self.name}", "family": self.family, "task": self.task, **self.plan}

    def tick(self, bench, t_sim):
        if self.t0 is not None:
            return None
        self.t0 = float(t_sim)
        r = req(bench, "chaos.sensing_arm", t0=self.t0)
        self.fired = True
        self.plan["armed"] = r
        return {"scenario": f"v2:{self.name}", "sensing_armed": r}

    def before_score(self, task):
        if not hasattr(task, "score"):
            return  # T1's pre-run GT-geometry call (a types.SimpleNamespace): nothing ran yet
        b = getattr(task, "bench", None) or getattr(self, "_bench", None)
        try:
            st = req(b, "chaos.sensing_status")
            self.plan["server"] = {k: st[k] for k in ("t0", "t_rel", "stats", "light_events_applied", "frozen_captures")}
            self.plan["server_log"] = list(st["log"])[:200]
        except Exception as e:  # noqa: BLE001
            self.plan["server"] = {"error": repr(e)}

    def __deepcopy__(self, memo):  # never deep-copy a live bench handle
        import copy

        cls = self.__class__
        out = cls.__new__(cls)
        memo[id(self)] = out
        for k, v in self.__dict__.items():
            setattr(out, k, v if k == "_bench" else copy.deepcopy(v, memo))
        return out


def _windows(rng, p: dict, kind: str) -> list:
    """Drop-out / freeze windows: the first at t_first_s, then every gap_s (end to start), each len_s long, each on one
    physical camera drawn uniformly (both its names)."""
    out, t = [], _u(rng, p["t_first_s"])
    names = sorted(GROUPS)
    while t < SPAN_S:
        g = names[int(rng.integers(0, len(names)))]
        ln = _u(rng, p["len_s"])
        out.append({"kind": kind, "group": g, "cams": list(GROUPS[g]), "t0": round(t, 4), "t1": round(t + ln, 4)})
        t += ln + _u(rng, p["gap_s"])
    return out


class LightDim(Sensing):
    def build(self, rng, params):
        p = self.params
        low, cct = _u(rng, p["low_scale"]), _u(rng, p["cct_k"])
        t = _u(rng, p["t_first_s"])

        def step(tt, sc, log=True):
            return [{"t": round(tt, 4), "path": L, "attr": "inputs:intensity", "scale": round(sc, 4), **({"log": True} if log and k == 0 else {})}
                    for k, L in enumerate(LAB_LIGHTS)]

        ev = step(t, low) + [{"t": round(t, 4), "path": L, "attr": "inputs:colorTemperature", "value": round(cct, 1)} for L in LAB_LIGHTS]
        steps = []
        while True:
            t += _u(rng, p["mid_every_s"])
            if t >= SPAN_S:
                break
            mid, ln = _u(rng, p["mid_scale"]), _u(rng, p["mid_len_s"])
            ev += step(t, mid) + step(t + ln, low)
            steps.append([round(t, 2), round(t + ln, 2), round(mid, 3)])
            t += ln
        return {"light_events": ev, "low_scale": low, "cct_k": cct, "t_first": ev[0]["t"], "mid_steps": steps[:12]}


class LightFlicker(Sensing):
    def build(self, rng, params):
        p = self.params
        ev, bursts, t = [], [], _u(rng, p["t_first_s"])
        while t < SPAN_S:
            dur, hz, low = _u(rng, p["burst_s"]), _u(rng, p["hz"]), _u(rng, p["low_scale"])
            duty = _u(rng, p["duty_low"])
            per, tt, first = 1.0 / hz, t, True
            while tt < t + dur:
                off = duty * per * float(rng.uniform(0.8, 1.2))  # a failing driver is never perfectly periodic
                ev.append({"t": round(tt, 4), "path": HIGHBAY, "attr": "inputs:intensity", "scale": round(low * float(rng.uniform(0.7, 1.3)), 4),
                           **({"log": True} if first else {})})
                ev.append({"t": round(tt + off, 4), "path": HIGHBAY, "attr": "inputs:intensity", "scale": 1.0})
                tt += per * float(rng.uniform(0.85, 1.15))
                first = False
            ev.append({"t": round(tt, 4), "path": HIGHBAY, "attr": "inputs:intensity", "scale": 1.0, "log": True})
            bursts.append([round(t, 2), round(tt, 2), round(hz, 2), round(low, 3)])
            t = tt + _u(rng, p["gap_s"])
        return {"light_events": ev, "bursts": bursts[:16], "n_bursts": len(bursts)}


class GlareLamp(Sensing):
    def build(self, rng, params):
        p = self.params
        lamp = {"name": "glare_lamp", "cam": "top", "mode": "toward_cam", "uv": [_u(rng, p["u"]), _u(rng, p["v"])],
                "az_deg": _u(rng, p["az_deg"]), "el_deg": _u(rng, p["el_deg"]), "dist_m": _u(rng, p["dist_m"]),
                "ratio": _u(rng, p["ratio"]), "cone_deg": _u(rng, p["cone_deg"]), "softness": 0.15, "radius_m": 0.04,
                "cct_k": _u(rng, p["cct_k"])}
        return {"lamps": [lamp], "ref_light": HIGHBAY}


class SideLight(Sensing):
    def build(self, rng, params):
        p = self.params
        side = float(rng.choice([-1.0, 1.0]))
        lamp = {"name": "side_lamp", "cam": "top", "mode": "side", "uv": [0.5, 0.55],
                "az_deg": side * 90.0 + _u(rng, p["az_jitter_deg"]), "el_deg": _u(rng, p["el_deg"]), "dist_m": _u(rng, p["dist_m"]),
                "ratio": _u(rng, p["ratio"]), "cone_deg": _u(rng, p["cone_deg"]), "softness": 0.3, "radius_m": 0.06,
                "cct_k": _u(rng, p["cct_k"])}
        # the lamp is sized against the high-bay as authored, then the high-bay goes off (the main light switched off)
        return {"lamps": [lamp], "ref_light": HIGHBAY, "light_set": [{"path": L, "attr": "inputs:intensity", "value": 0.0} for L in LAB_LIGHTS]}


class OcclusionTop(Sensing):
    def build(self, rng, params):
        p = self.params
        kinds = sorted(p["objects"])
        kind = kinds[int(rng.integers(0, len(kinds)))]
        occ = {"name": "occluder", "cams": list(GROUPS["top"]), "kind": kind, "color": p["objects"][kind], "side": str(rng.choice(["left", "right"])),
               "cover": _u(rng, p["cover"]), "depth_m": _u(rng, p["depth_m"]), "tilt_deg": _u(rng, p["tilt_deg"]),
               "thickness": 0.012, "report_cams": list(GROUPS["top"])}
        return {"occluder": occ}


class LensSmudge(Sensing):
    def build(self, rng, params):
        p = self.params
        side = str(rng.choice(["wrist_l", "wrist_r"]))
        blobs = []
        for _ in range(int(rng.integers(p["blobs"][0], p["blobs"][1] + 1))):
            r = _u(rng, p["r"])
            blobs.append([_u(rng, [0.2, 0.8]), _u(rng, [0.2, 0.8]), r, r * float(rng.uniform(0.4, 1.0)), _u(rng, [0, 180]), _u(rng, p["strength"])])
        return {"fx": {"smudge": {"cams": list(GROUPS[side]), "blobs": blobs, "haze": _u(rng, p["haze"]), "blur_frac": 0.03}}, "camera": side}


class Dropouts(Sensing):
    def build(self, rng, params):
        return {"windows": _windows(rng, self.params, "black")}

    def summary(self, cfg):
        w = cfg["windows"]
        return {"n_windows": len(w), "first": w[:3]}


class Frozen(Sensing):
    def build(self, rng, params):
        return {"windows": _windows(rng, self.params, "freeze")}

    def summary(self, cfg):
        w = cfg["windows"]
        return {"n_windows": len(w), "first": w[:3]}


class HeavyNoise(Sensing):
    def build(self, rng, params):
        p = self.params
        fx = {"noise_std": round(_u(rng, p["noise_std"]), 2)}
        if p.get("jpeg_q"):
            fx["jpeg_q"] = int(round(_u(rng, p["jpeg_q"])))
        return {"fx": fx}


class ExtrinsicBump(Sensing):
    def build(self, rng, params):
        p = self.params
        bump = {}
        top = {"dpos": (_unit(rng) * _u(rng, p["top_dpos_m"])).round(5), "drot_deg": (_unit(rng) * _u(rng, p["top_drot_deg"])).round(4)}
        for c in GROUPS["top"]:
            bump[c] = top
        side = str(rng.choice(["wrist_l", "wrist_r"]))
        wr = {"dpos": [0.0, 0.0, 0.0], "drot_deg": (_unit(rng) * _u(rng, p["wrist_drot_deg"])).round(4)}
        for c in GROUPS[side]:
            bump[c] = wr
        return {"bump": bump, "wrist": side, "top_moved_m": round(float(np.linalg.norm(top["dpos"])), 4),
                "top_rot_deg": round(float(np.linalg.norm(top["drot_deg"])), 3), "wrist_rot_deg": round(float(np.linalg.norm(wr["drot_deg"])), 3)}


class ExposureWB(Sensing):
    def build(self, rng, params):
        p = self.params
        gain = float(rng.choice(p["gain"]))
        names = sorted(p["casts"])
        cast = names[int(rng.integers(0, len(names)))]
        k = _u(rng, p["cast_strength"])
        wb = [round(1.0 + k * (c - 1.0), 4) for c in p["casts"][cast]]
        return {"fx": {"gain": gain, "wb": wb}, "cast": cast}


register(
    LightDim("light_dim_steps", "sensing",
             "the lab's lights (high-bay + the vestibule / corridor lights through the door) drop abruptly to 10-15 % and warm to "
             "2700-3000 K 2-5 s in (lighting-controller setback / brown-out; v1: high-bay only, 30 %, 3000 K, once); then every 15-30 s "
             "they step up to 35-50 % for 4-10 s and back down. Rendering only.",
             {"t_first_s": [2.0, 5.0], "low_scale": [0.10, 0.15], "cct_k": [2700.0, 3000.0], "mid_scale": [0.35, 0.50],
              "mid_every_s": [15.0, 30.0], "mid_len_s": [4.0, 10.0]}, train_ok=True, severity=2),
    LightFlicker("light_flicker", "sensing",
                 "a failing light driver: bursts of 2-4 s in which the high-bay flickers at 4-10 Hz (each cycle drops to 5-25 % for "
                 "35-60 % of the period, +-20 % jitter), the first 1-5 s in, then one every 8-20 s. Rendering only.",
                 {"t_first_s": [1.0, 5.0], "gap_s": [8.0, 20.0], "burst_s": [2.0, 4.0], "hz": [4.0, 10.0], "low_scale": [0.05, 0.25],
                  "duty_low": [0.35, 0.60]}, train_ok=True, severity=2),
    GlareLamp("glare_lamp", "sensing",
              "a work lamp left on: an LED spot (4 cm head, 16-24 deg half-cone, 3000-4500 K) 0.8-1.1 m from the workspace, 55-70 deg "
              "up on the camera side (+-50 deg; the next free spot in 15 deg steps if a collider blocks the line to the target or "
              "lies within 0.3 m of the lamp), aimed at the surface point the top camera sees at a drawn pixel of its centre "
              "region (35-65 % x 40-70 % of the image). Luminance sized at 300-1000x the high-bay's L*pi*r^2/d^2 at that point "
              "(the cone-shaped RTX sphere light delivers far less than that unshaped proxy; dev renders on the T1 bench: 8-26 % "
              "of the top image saturated), so that region blows out in the top view and in the wrist views when they look at it. "
              "Whole episode, from setup.",
              {"u": [0.35, 0.65], "v": [0.40, 0.70], "az_deg": [-50.0, 50.0], "el_deg": [55.0, 70.0], "dist_m": [0.8, 1.1],
               "ratio": [300.0, 1000.0], "cone_deg": [16.0, 24.0], "cct_k": [3000.0, 4500.0]}, train_ok=True, severity=2),
    SideLight("side_light", "sensing",
              "hard side light, deep shadows: the lab's lights are off (high-bay, vestibule, corridor); one floodlight (6 cm head, 35-45 deg half-cone, 4000-5600 K) "
              "stands 1.0-1.4 m to one side of the workspace (90 +-20 deg off the camera direction; the next free spot in 15 deg "
              "steps, then 20 % closer, if a collider blocks its line to the workspace or lies within 0.3 m of it: the benches sit in "
              "alcoves), 15-30 deg up, luminance 10-20x the high-bay's L*pi*r^2/d^2 at the workspace (the high-bay's own proxy, "
              "before it is switched off). Whole episode, from setup.",
              {"az_jitter_deg": [-20.0, 20.0], "el_deg": [15.0, 30.0], "dist_m": [1.0, 1.4], "ratio": [10.0, 20.0],
               "cone_deg": [35.0, 45.0], "cct_k": [4000.0, 5600.0]}, train_ok=False, severity=3),
    OcclusionTop("occlusion_top", "sensing",
                 "something hangs in front of the top camera: a lab-coat sleeve, a cable bundle or a glove (a render-only world "
                 "object, no collider) 8-14 cm from the lens, covering 20-40 % of the top image from its left or right edge, tilted "
                 "+-15 deg. Whole episode, from setup. Praxis's top view is a different camera pose in the rig: the same object "
                 "(same draw) hangs in front of it too, so every policy's top view loses the same share.",
                 {"cover": [0.20, 0.40], "depth_m": [0.08, 0.14], "tilt_deg": [-15.0, 15.0],
                  "objects": {"sleeve": [0.82, 0.84, 0.88], "cable_bundle": [0.05, 0.05, 0.06], "glove": [0.20, 0.35, 0.75]}},
                 train_ok=False, severity=2),
    LensSmudge("lens_smudge", "sensing",
               "a greasy smudge on one wrist camera's lens (drawn: left or right): 2-4 blobs of 12-25 % of the image width, "
               "strength 0.7-1.0, inside which the image is blurred (3 % of the width) and veiled 30-45 % towards white. Whole episode.",
               {"blobs": [2, 4], "r": [0.12, 0.25], "strength": [0.7, 1.0], "haze": [0.30, 0.45]}, train_ok=True, severity=1),
    Dropouts("camera_dropouts", "sensing",
             "camera drop-outs: one camera (drawn per window: top, left or right wrist) returns black frames (and no depth) for "
             "0.5-2.0 s, the first 1-4 s in, then one every 3-8 s, for the whole episode.",
             {"t_first_s": [1.0, 4.0], "gap_s": [3.0, 8.0], "len_s": [0.5, 2.0]}, train_ok=True, severity=2),
    Frozen("frozen_frames", "sensing",
           "frozen frames: one camera (drawn per window) keeps returning the frame it had when the window opened (rgb and depth; "
           "the pose stays live) for 1.0-2.0 s, the first 2-5 s in, then one every 4-10 s, for the whole episode.",
           {"t_first_s": [2.0, 5.0], "gap_s": [4.0, 10.0], "len_s": [1.0, 2.0]}, train_ok=False, severity=3),
    HeavyNoise("heavy_noise", "sensing",
               "heavy sensor noise on every policy camera: Gaussian sigma 25-35 / 255 per pixel and channel as delivered (v1: 15), "
               "independent per camera and physics tick. Whole episode. (No JPEG stage: at blocky qualities 8-18 it removes most of "
               "the noise, delivered sigma 9-13.)",
               {"noise_std": [25.0, 35.0]}, train_ok=True, severity=2),
    ExtrinsicBump("extrinsic_bump", "sensing",
                  "extrinsic miscalibration: the top camera was bumped 1-3 cm (random direction) and 2-5 deg (random axis) off its "
                  "calibrated pose, and one wrist camera (drawn) sits rotated 3-8 deg in its mount; the images render from the moved "
                  "poses, every frame still reports the calibrated pose (the calibration file). From setup, whole episode.",
                  {"top_dpos_m": [0.01, 0.03], "top_drot_deg": [2.0, 5.0], "wrist_drot_deg": [3.0, 8.0]}, train_ok=False, severity=3),
    ExposureWB("exposure_wb", "sensing",
               "exposure / white-balance fault on every policy camera: linear-light gain x0.4 or x1.8 (drawn) and a colour cast "
               "(warm tungsten preset, cool, or green fluorescent; 60-100 % of the preset's channel gains). Whole episode.",
               {"gain": [0.4, 1.8], "cast_strength": [0.6, 1.0],
                "casts": {"warm": [1.0, 0.86, 0.62], "cool": [0.70, 0.88, 1.0], "green": [0.82, 1.0, 0.80]}}, train_ok=True, severity=2),
)
