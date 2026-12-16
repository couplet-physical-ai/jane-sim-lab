"""Write $DYN_PLATES/MANIFEST.md (default $JH_ROOT/plates) from the plates present and the batch results they came from.

    python manifest.py

Only plates whose batch is listed in BATCHES get an entry; every entry carries its batch's (n, successes).
"""
import json
import math
import os
import subprocess
from datetime import datetime, timezone

import mujoco

import scene

PLATES = os.environ.get("DYN_PLATES", os.path.join(JH_ROOT, "plates"))
HERE = os.path.dirname(os.path.abspath(__file__))
# plate prefix -> (task module, batch json, human task name)
BATCHES = {"r3cup": ("catch", "results/catch_batch_v2.json", "rung 3: catch a tossed foam ball in a cup held by the arm"),
           "r3cup_inenv": ("icatch", "results/icatch_lob_batch.json", "rung 3, within-torque variant: cup catch planned "
                           "within the recorded motor torque ceilings, lob tosses (labelled condition)"),
           "r1trap": ("trap", "results/trap_batch_v2.json", "rung 1: stop a rolling ball with the closed gripper")}
NOTES = {f"r3cup_inenv_s{n:04d}_success_wide_rt.mp4": "framed before the high-arc fix: the ball leaves the top of the "
          "frame for a few tenths of a second around the apex" for n in (0, 1, 3)}
COMPARE = {"icatch": "results/icatch_full_batch.json"}   # same controller on catch.py's full toss range
CEIL = [28, 28, 28, 10, 10, 10]
TASK_TEXT = {
    "icatch": dict(
        fail=lambda fails, never: f"{never} the cup was not at the ball, {len(fails) - never} the ball entered the cup "
                                  "and bounced or rolled back out",
        ball=lambda: TASK_TEXT["catch"]["ball"](), air=None, slow="0.4 s before to 0.8 s after the ball first enters the cup",
        judge="- Judge (reads the world): as r3cup (inside the cup, relative speed < 0.05 m/s for >= 1.0 s, never on "
              "the table or floor); the episode runs 1 s longer (flight + 3 s) because the ball can roll round the flat "
              "cup base before it settles.",
        event="ball enters cup at (s)", ev=lambda r: r["first_inside_t"],
        caption=lambda S: "The same arm and cup, now catching gently: it waits close in, where its motors are strongest, "
                "and only picks a catch it can reach without exceeding the torque its real motors can give. Balls are "
                "lobbed high so they drop into the cup. It tracks the ball the same way, from a slightly late, slightly "
                f"noisy position 200 times a second. In this batch of {S['attempts']} different lobs it kept the ball "
                f"{S['successes']} times. Simulated in MuJoCo."),
    "catch": dict(
        fail=lambda fails, never: f"{never} the cup was not at the ball, {len(fails) - never} the ball entered the cup "
                                  "and bounced or rolled back out",
        ball=lambda: f"- Ball: foam, {2 * scene.BALLS['catch'][0] * 1e3:.0f} mm, {scene.BALLS['catch'][1] * 1e3:.0f} g. Cup: "
                     f"inner radius {scene.CUP['r_in'] * 1e3:.0f} mm, depth {scene.CUP['h'] * 1e3:.0f} mm, rigid, held at "
                     "the gripper's tool point.",
        air="- Air: on (density 1.225 kg/m3, viscosity 1.8e-5 Pa s), MuJoCo ellipsoid fluid model: quadratic drag + "
            "Magnus lift on the ball. The launcher is calibrated in air to its aim point (as a real launcher is): the "
            "release velocity is corrected by shooting the ball alone in the same air model.",
        slow="0.4 s before to 0.8 s after the ball first enters the cup",
        judge="- Judge (reads the world): ball centre inside the cup volume with relative speed < 0.05 m/s for >= 1.0 s, "
              "and the ball never touched the table or floor.",
        event="ball enters cup at (s)", ev=lambda r: r["first_inside_t"],
        caption=lambda S: "A robot arm, modeled on the lab's own arm, holds a cup and catches a foam ball thrown from a "
                "launcher two meters away. It never sees the ball directly: like a camera, it gets a slightly late, "
                "slightly noisy position 120 times a second, fits the ball's flight, picks where to meet it, and moves the "
                "cup there in under a second, giving way as the ball lands so it stays in. In this batch of "
                f"{S['attempts']} different throws it kept the ball {S['successes']} times. Simulated in MuJoCo with ball "
                "contacts set for fast impacts; the arm moves faster and harder than the real motors allow."),
    "trap": dict(
        fail=lambda fails, never: f"{never} the ball was never met (rolled past or stopped short of the hand), "
                                  f"{len(fails) - never} met but came to rest outside the band, bounced off or was still "
                                  "rolling",
        ball=lambda: f"- Ball: the lab's dense stone sphere, {2 * scene.BALLS['trap'][0] * 1e3:.0f} mm, "
                     f"{scene.BALLS['trap'][1] * 1e3:.0f} g, rolling resistance coefficient 0.005 (unverified). The stop is "
                     "the arm's own closed parallel gripper (finger faces).",
        air="- Air: on (density 1.225 kg/m3, viscosity 1.8e-5 Pa s; negligible for this ball at these speeds).",
        slow="0.4 s before to 0.8 s after the planned meeting of hand and ball",
        judge="- Judge (reads the world): ball on the table, speed < 0.02 m/s for >= 1.0 s with its centre inside the "
              "trap band x 0.25-0.50 m, |y| <= 0.25 m (in front of the arm), within 4 s of release; losing table "
              "contact > 0.2 s fails.",
        event="hand meets ball at (s)", ev=lambda r: r["t_meet"],
        caption=lambda S: "A robot arm, modeled on the lab's own arm, stops a rolling stone ball with its closed "
                "gripper. Balls are rolled at it from the front and both sides at different speeds and angles. Like a "
                "camera, it sees a slightly late, slightly noisy position 120 times a second, predicts where the ball "
                "will roll, puts its fingers in the path and moves back with the ball as it arrives, so the ball comes "
                f"to rest in a marked zone in front of it. In this batch of {S['attempts']} different rolls it stopped "
                f"the ball in the zone {S['successes']} times. Simulated in MuJoCo."),
}


def _git():
    try:
        return subprocess.run(["git", "-C", HERE, "log", "-1", "--format=%h", "--", "."], capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:
        return "?"


def contact_lines(task, dt):
    out = []
    for kind, (e, tc, fr, cd) in scene.BALL_PAIRS[task].items():
        k, b = scene.solref_direct(e, tc)
        out.append(f"  - ball-{kind}: explicit `<pair>`, direct solref {k:.4g} {b:.4g} (spring-damper tuned to e = {e}, "
                   f"contact time {tc * 1e3:.0f} ms = {tc / dt:.0f} steps), solimp 0.999 0.999 0.001, condim {cd}, "
                   f"friction {fr}")
    return out


def _track_catch(mod, sp, A):
    return ["- Tracker (what the controller sees; never the true state): ball position samples at "
            f"{sp.rate_hz:.0f} Hz, {sp.delay_s * 1e3:.0f} ms delay, {sp.sigma_m * 1e3:.1f} mm per-axis Gaussian noise, "
            f"{sp.dropout * 100:.0f} % dropped frames; weighted least-squares ballistic fit over the last 0.5 s with a "
            "gravity + nominal-drag acceleration prior (sigma 0.6 m/s2), re-fitted at 120 Hz; catch point = the "
            "reachable point on the predicted path needing the least joint motion; joint quintic arriving at the catch "
            f"moving at {mod.BETA:.1f}x the ball's velocity, then a {mod.CUSH_D * 1e3:.0f} mm give-way along the ball's "
            "path, then the cup turns upright.",
            "- Launcher (seeded): release point x 1.8-2.5 m, y +-0.5 m, 0.3-1.0 m above the table; aim point in front "
            "of the arm; flight time 0.6-0.9 s; ball speed "
            f"{min(r['speed'] for r in A.values()):.1f}-{max(r['speed'] for r in A.values()):.1f} m/s; spin random "
            "axis, 0-22 rad/s.",
            "- Tuning: the cup's opening angle, catch speed and give-way were picked on seeds 500-523; the batch is "
            "seeds 0-99, not used for tuning."]


def _track_trap(mod, sp, A):
    return ["- Tracker (what the controller sees; never the true state): ball position samples at "
            f"{sp.rate_hz:.0f} Hz, {sp.delay_s * 1e3:.0f} ms delay, {sp.sigma_m * 1e3:.1f} mm per-axis Gaussian noise, "
            f"{sp.dropout * 100:.0f} % dropped frames; least-squares fit of the rolling path with a weak rolling-"
            "deceleration prior; meeting point chosen so the ball comes to rest inside the band; the closed gripper "
            "parks with its fingertips 4 mm above the table, finger face square to the path, then a minimum-jerk give-"
            f"way of {mod.D_CUSH * 1e3:.0f} mm along the path with peak hand speed {mod.K_PEAK:.1f}x the ball's.",
            "- Roller (seeded): released rolling without slip from the front (x 0.90 m) or either side (y +-0.60 m), "
            "heading to a random point in the band +-15 deg, slow pace "
            f"{min(r['launch']['speed'] for r in A.values()):.2f}-{max(r['launch']['speed'] for r in A.values()):.2f} m/s.",
            "- Tuning: the cushion stroke and speed were picked on seeds 0-39; the batch is the held-out seeds."]


def _track_icatch(mod, sp, A):
    return ["- Tracker (P-4 nominal, used for this batch): ball position samples at "
            f"{sp.rate_hz:.0f} Hz, {sp.delay_s * 1e3:.0f} ms delay, {sp.sigma_m * 1e3:.1f} mm per-axis Gaussian noise, "
            f"{sp.dropout * 100:.0f} % dropped frames; same ballistic fit as r3cup, re-fitted every frame. Planner: the "
            "cup waits upright-ish close to the shoulder; a catch point is accepted only if inverse dynamics along the "
            f"whole joint move (gravity included) stays under {mod.SHARE:.0%} of every recorded ceiling; the cup "
            f"arrives {mod.LEAD * 1e3:.0f} ms early and still, then gives way 40 mm down over 0.35 s. Planning, not "
            "clamping: nothing in the sim limits the torque.",
            "- Launcher (seeded, labelled condition 'lob'): release point x 1.8-2.4 m, y +-0.4 m, 0.3-0.8 m above the "
            "table; aimed within +-10 cm (x, y) of the waiting cup; flight time 0.95-1.2 s (high arcs); ball speed "
            f"{min(r['speed'] for r in A.values()):.1f}-{max(r['speed'] for r in A.values()):.1f} m/s; spin random "
            "axis, 0-22 rad/s.",
            "- Tuning: seeds 0-5 were looked at while building this controller; nothing was tuned on the rest."]


TRACK = {"catch": _track_catch, "trap": _track_trap, "icatch": _track_icatch}


def _compare(task, mod, B):
    out = []
    if task == "icatch":
        a = B["attempts"]
        k = sum(r["success"] and r["within_ceilings"] for r in a)
        out.append(f"- Within the ceilings: {k} of {len(a)} attempts were successes whose measured motor torque stayed "
                   "under every recorded ceiling over the whole episode.")
        cj = os.path.join(HERE, COMPARE[task])
        if os.path.exists(cj):
            C = json.load(open(cj))
            ca = C["attempts"]
            ks = C["summary"]["successes"]
            kc = sum(r["success"] and r["within_ceilings"] for r in ca)
            tmax = [max([r["tau_motor_peak"][i] for r in ca if r["success"]] or [0]) for i in range(6)]
            out.append(f"- Same controller on r3cup's full toss range (seeds 0-{len(ca) - 1}, `dyn/demo/{COMPARE[task]}`): "
                       f"{ks} of {len(ca)} caught, {kc} of {len(ca)} caught within the ceilings; peak motor torque over "
                       "its successes (Nm): " + ", ".join(f"{t:.0f}" for t in tmax) + ". No plates from that batch.")
    return out


def main():
    import learned_manifest
    import rt_manifest
    lines = [f"# Dynamics plates: MANIFEST", "",
             f"Written {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%MZ')} by jh-l13-dyn-demo / jh-l13-dyn-demo2 / jh-l13-dyn-demo3 (code `dyn/demo` @ {_git()}). "
             "**Newest set first: `learned_cup_*`** (the LEARNED cup-catch policy on the stand-in 3-axis stage, per-tick "
             "runtime, deadline mode; its own section and caveats). "
             "**Then the `rt_*` sections** (compiled real-time reflexes, deadline mode, action latency "
             "10 ms, nominal tracker). The older `r3cup*` / `r1trap` sections below are kept unchanged and marked "
             "superseded. "
             "Raw single-clip plates only: no text, no trails, no added graphics, no cuts. Every clip is 1920x1080, 60 fps, "
             "H.264 yuv420p crf 16. `_rt` = real time, the whole take from launcher release to rest; `_slow025` = 0.25x "
             "(the 240 Hz state log played at 60 fps) around the event (per section). "
             "`wide` = low 3/4 view, arm + flight + launcher across the frame; `close` = side-on to the ball's path, "
             "centred on the cup at the catch, so the ball is seen entering the cup (r3cup); close on the hand at the stop (r1trap).", "",
             "A plate may be used only with its batch success rate (below). Success plates are real recorded "
             "successes from that batch; failure plates are labelled `failure` in the filename and are typical "
             "failures of the same batch.", ""]
    lines += learned_manifest.sections()
    lines += rt_manifest.sections()
    files = sorted(f for f in os.listdir(PLATES) if f.endswith(".mp4") and not f.startswith("."))
    for prefix, (task, bj, name) in BATCHES.items():
        if not os.path.exists(os.path.join(HERE, bj)):
            continue
        mod = __import__(task)
        X = dict(TASK_TEXT[task])
        stask = getattr(mod, "SCENE", task)
        if X.get("air") is None:
            X["air"] = TASK_TEXT[stask]["air"]
        B = json.load(open(os.path.join(HERE, bj)))
        S, A = B["summary"], {r["seed"]: r for r in B["attempts"]}
        fails = [r for r in B["attempts"] if not r["success"]]
        never = sum(X["ev"](r) is None for r in fails)
        dt = mod.DT
        sp = getattr(mod, "NOMINAL", None) or mod.SensorSpec()
        motor = "tau_motor_peak" in B["attempts"][0]
        key = "tau_motor_peak" if motor else "tau_peak"
        tau = [max(r[key][i] for r in B["attempts"] if r["success"]) for i in range(6)]
        tlabel = ("motor torque (actuator + the gravity load the model carries as gravity compensation)" if motor else
                  "actuator torque (the gravity load, which the model carries as gravity compensation, is NOT included; "
                  "the real motors would carry it too)")
        ok42 = abs(dt - 0.00025) < 1e-9 and all(abs(v[1] - 0.002) < 1e-9 for v in scene.BALL_PAIRS[stask].values())
        lines += [f"## {prefix}: {name}", "",
                  "**Superseded by rt_* (idealized controller clock).** These plates came from a controller run on an "
                  "idealized clock (no tick deadline, no action latency); use the `rt_*` sets above.", "",
                  f"**Batch success rate: {S['successes']} of {S['attempts']} ({100 * S['success_rate']:.0f} %, Wilson 95 % "
                  f"{100 * S['wilson95'][0]:.0f}-{100 * S['wilson95'][1]:.0f} %)**, seeds {min(A)}-{max(A)}, every "
                  f"attempt counted (`dyn/demo/{bj}`). Run score (episodes of 5, half mean + half worst third): mean "
                  f"{S['run_score_mean']:.2f}, min {S['run_score_min']:.2f}. Failures: {len(fails)} ({X['fail'](fails, never)}). "
                  f"Slow plates: {X['slow']}.", "",
                  "**Controller not real-time: per-tick p99 50-65 ms; no action latency modeled; in deadline mode at "
                  "480 Hz the same controller scores 35/100 (cup, hard tosses)** (measured by jh-l13-dyn-runtime, "
                  "research/L13/dynamics/runtime.md). Plates made after the reflex handoff come only from "
                  "deadline-mode batches with action latency >= 5 ms.", "",
                  "Settings shared by every plate in this section:", "",
                  "- Engine: MuJoCo " + mujoco.__version__ + " (CPU, the program's second engine; not the lab's PhysX world). "
                  f"Integrator implicitfast, elliptic cone, 50 solver iterations.",
                  f"- Time step: {dt * 1e3:.2f} ms ({1 / dt / 1e3:.0f} kHz); control 500 Hz.",
                  f"- Contacts: no default contacts on the ball. "
                  + ("**Meets** sim-fidelity.md's recommended MuJoCo settings (the 4 kHz / 2 ms option: every ball contact "
                     "spans 8 solver steps, spring-damper tuned to a target restitution)." if ok42 else
                     "**Does not meet** sim-fidelity.md's recommended settings."),
                  *contact_lines(stask, dt),
                  "  - restitution / friction / rolling values are unverified working values (marked (u) in `scene.py`), "
                  "not calibrated against a real ball.",
                  X["air"], X["ball"](),
                  "- Arm: the lab's own arm model (Orb's MJCF of the P4a station's left 6-DoF arm + parallel gripper, "
                  "the model the lab's MuJoCo lanes compile), lifted onto a clean table: link geometry, inertias, joint "
                  "damping / armature / friction loss and the position servos (kp, kv) unchanged. Not a stand-in. "
                  "D103: no joint, speed, torque or workspace bound in the sim. Peak " + tlabel + " over the batch's "
                  "successes (Nm, joints 1-6): " + ", ".join(f"{t:.0f}" for t in tau) + "; the recorded motor ceilings "
                  "are 28, 28, 28, 10, 10, 10 Nm (" + ("within them" if all(t <= c for t, c in zip(tau, CEIL)) else
                  "peak / ceiling " + ", ".join(f"j{i + 1} {t / c:.1f}x" for i, (t, c) in enumerate(zip(tau, CEIL)) if t > c)
                  + ": the real arm could not make every one of these moves as simulated") + "). Reported, not enforced.",
                  *TRACK[task](mod, sp, A),
                  X["judge"], *_compare(task, mod, B), "",
                  f"| plate | seed | outcome | speed m/s | spin rad/s | release point (m) | {X['event']} | note |",
                  "|---|---|---|---|---|---|---|---|"]
        for f in files:
            if not f.startswith(prefix + "_s"):
                continue
            seed = int(f.split("_s")[1][:4])
            r = A[seed]
            assert ("success" in f) == r["success"], f
            p0 = ", ".join(f"{x:.2f}" for x in r["launch"]["p0"])
            spd = r.get("speed", r["launch"].get("speed"))
            spin = f"{r['spin_rad_s']:.1f}" if "spin_rad_s" in r else f"0 (rolling, from {r['launch']['side']})"
            ev = X["ev"](r)
            lines.append(f"| `{f}` | {seed} | {'success' if r['success'] else 'failure'} | {spd:.2f} | "
                         f"{spin} | {p0} | {'never' if ev is None else round(ev, 2)} | {NOTES.get(f, '')} |")
        lines += ["", "Caption-ready description: " + X["caption"](S), ""]
    open(os.path.join(PLATES, ".MANIFEST.md.part"), "w").write("\n".join(lines) + "\n")
    os.replace(os.path.join(PLATES, ".MANIFEST.md.part"), os.path.join(PLATES, "MANIFEST.md"))
    print("\n".join(lines[:3]))


if __name__ == "__main__":
    main()
