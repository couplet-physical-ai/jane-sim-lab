"""MANIFEST sections for the rt_* plate sets (compiled real-time reflexes, DEADLINE mode; rt_batch.py + render_rt.py).

    python rt_manifest.py      (called by manifest.py; also runnable alone to print the sections)

Reads results/rt/<set>_summary.json (the re-run batch each set's plates come from) and the plates present.
"""

import os
from pathlib import Path

DYN_ROOT = os.environ.get("DYN_ROOT", str(Path(__file__).resolve().parents[1]))  # the dyn/ directory
JH_ROOT = os.environ.get("JH_ROOT", os.path.join(DYN_ROOT, "work"))  # scratch, recordings, plates, lab build
import importlib.util
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PLATES = os.environ.get("DYN_PLATES", os.path.join(JH_ROOT, "plates"))
RTDIR = os.environ.get("JH_RUNTIME", os.path.join(DYN_ROOT, "runtime"))
_spec = importlib.util.spec_from_file_location("scene_rt", RTDIR + "/jldyn/demo_a6c8c0e/scene.py")
SC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SC)
CEIL = [28.0, 28.0, 28.0, 10.0, 10.0, 10.0]
RENDER_LOG = os.path.join(JH_ROOT, "scratch/jh-l13-dyn/demo2/render.log")

CONTROLLER = {
    "cupcatch": "compiled Rust reflex `rust:cupcatch@0.3` (crate `runtime/crates/jl-dyn-reflexes`, `cupcatch.rs`) on "
                "the base crate `jl-dyn-core`, loaded through the runtime's pyo3 abi3 class; dyn repo branch "
                "`jh-l13-dyn-reflex`, source commit 1cabcc5 (cupcatch@0.3), branch head 67bb2f3 (tests and results "
                "only on top), object `runtime/lib/jldyn_rs.abi3.so` sha256 8210b3b457234686...",
    "trap": "compiled Rust reflex `rust:trap@0.2` (crate `runtime/crates/jl-dyn-reflexes`, `trap.rs`) on the base "
            "crate `jl-dyn-core`, loaded through the runtime's pyo3 abi3 class; dyn repo branch `jh-l13-dyn-reflex`, "
            "source commit 1cabcc5 (trap@0.2 on-time torque-checked arrival), branch head 67bb2f3, object "
            "`runtime/lib/jldyn_rs.abi3.so` sha256 8210b3b457234686...",
}

SETS = [
    dict(prefix="rt_cup_lob", sj="results/rt/rt_lob_summary.json", kind="cupcatch", acc=85,
         name="rung 3: cup catch of LOB tosses by the compiled real-time reflex, deadline mode",
         launcher="- Launcher (seeded, `lob`, the r3cup_inenv batch's launcher, `reflex_tasks.lob_params`): release "
                  "point x 1.8-2.4 m, y +-0.4 m, 0.3-0.8 m above the table; aimed within +-10 cm (x, y) of the "
                  "waiting cup (0.30, 0, 1.20 m); flight time 0.95-1.2 s (high arcs); spin random axis, 0-22 rad/s; "
                  "release velocity calibrated in the air model to the aim point.",
         judge="- Judge (reads the world): ball centre inside the cup volume with relative speed < 0.05 m/s for "
               ">= 1.0 s, and the ball never touched the table or floor; episode = release + flight + 3 s.",
         labels={"bounceout": "failure (bounce-out: the ball entered the cup and bounced back out onto the table)"},
         caption="A robot arm, modeled on the lab's own arm, holds a cup and catches a foam ball lobbed high from a "
                 "launcher two meters away. Its controller is compiled code that runs on a fixed clock, 480 times a "
                 "second, and must answer within half a tick or its command is dropped; its commands reach the arm "
                 "10 ms late, and it sees the ball only as a slightly late, slightly noisy position 200 times a "
                 "second. It plans only catches its real motors can make. In this batch of {n} lobs it kept the ball "
                 "{k} times. Simulated in MuJoCo."),
    dict(prefix="rt_cup_hard", sj="results/rt/rt_hard_summary.json", kind="cupcatch", acc=45,
         name="rung 3: cup catch of HARD tosses by the compiled real-time reflex, deadline mode",
         launcher="- Launcher (seeded, the r3cup batch's launcher, `catch.launch_params` at a6c8c0e): release point x "
                  "1.8-2.5 m, y +-0.5 m, 0.3-1.0 m above the table; aim point x 0.30-0.50, y +-0.20, 0.15-0.45 m above "
                  "the table; flight time 0.6-0.9 s; spin random axis, 0-22 rad/s; release velocity calibrated in the "
                  "air model. The cup waits at 0.42, 0, 1.15 m (nearer the centre of this launcher's aim region).",
         judge="- Judge (reads the world): ball centre inside the cup volume with relative speed < 0.05 m/s for "
               ">= 1.0 s, and the ball never touched the table or floor; episode = release + flight + 2 s.",
         labels={"nocatchpoint": "failure (no reachable catch point within the torque ceilings: the reflex never "
                                 "found a catch whose move passes its torque check in the time the toss leaves, so it "
                                 "never commanded a move; the cup stays where it waits and the ball drops past it onto the table)",
                 "bounceout": "failure (bounce-out: the ball entered the cup and bounced back out)"},
         caption="The same arm, cup and compiled real-time controller against harder, flatter, faster throws (flight "
                 "0.6-0.9 s). It plans only catches its real motors can make, so many of these throws have no catch "
                 "it can reach in time: then it does not move. Same fixed 480-per-second clock, commands 10 ms late, "
                 "a slightly late, slightly noisy ball position 200 times a second. In this batch of {n} throws it "
                 "kept the ball {k} times. Simulated in MuJoCo."),
    dict(prefix="rt_trap", sj="results/rt/rt_trap_summary.json", kind="trap", acc=73,
         name="rung 1: stop a rolling ball with the closed gripper, compiled real-time reflex, deadline mode",
         launcher="- Roller (seeded, the r1trap batch's roller, `reflex_tasks.trap_params`, slow pace): released "
                  "rolling without slip from the front (x 0.90 m) or either side (y +-0.60 m), heading to a random "
                  "point in the band +-15 deg, 0.20-0.50 m/s.",
         judge="- Judge (reads the world): ball on the table, speed < 0.02 m/s for >= 1.0 s with its centre inside the "
               "trap band x 0.25-0.50 m, |y| <= 0.25 m (in front of the arm), within 4 s of release; losing table "
               "contact > 0.2 s fails.",
         labels={"outsideband": "failure (came to rest outside the band: the hand met the ball, but the ball "
                                "ended at x 0.21 m, 4 cm past the band's near edge at 0.25 m, under the hand)"},
         caption="A robot arm, modeled on the lab's own arm, stops a rolling stone ball with its closed gripper. Its "
                 "controller is compiled code on a fixed clock, 240 times a second, that must answer within half a "
                 "tick; its commands reach the arm 10 ms late, and it sees the ball as a slightly late, slightly "
                 "noisy position 200 times a second. It parks its fingers in the ball's path and moves back with the "
                 "ball so it comes to rest in a marked zone. In this batch of {n} rolls it stopped the ball in the "
                 "zone {k} times. Simulated in MuJoCo."),
]

CAVEATS = ("- Caveats: (1) this is the program's SECOND engine (MuJoCo 3.3.7 on CPU), not the lab's PhysX world; the "
           "same reflexes in PhysX are not plated yet (rung 1 in PhysX: labhook.md). (2) Contact values (restitution, "
           "friction, rolling resistance) are unverified working values, not calibrated against a real ball. (3) The "
           "tracker is a noise model of a camera tracker, not cameras or images. (4) Missed ticks are wall-clock "
           "events of this batch on a shared, loaded devbox (the batch ran at nice 15 next to other work): every "
           "missed tick had reflex CPU time under the budget, so the process was descheduled, not over budget; a lab "
           "host needs a real-time thread; a re-run on another load gives slightly different misses and so can "
           "differ by an attempt or two from the reflexes.md cell. (5) Torques are measured and reported, never "
           "enforced (D103); the reflex plans its moves within 0.8 of the ceilings, nothing clamps. (6) The arm model "
           "is the lab's MJCF; its fidelity to the real arm (friction, backlash, drive bandwidth) is not measured.")


def _wilson(w):
    return f"{100 * w[0]:.0f}-{100 * w[1]:.0f} %"


def _extents():
    """plate -> (x, y) ball extent from the render log (wide plates)."""
    out = {}
    if not os.path.exists(RENDER_LOG):
        return out
    for line in open(RENDER_LOG):
        m = re.search(r"x ([0-9.]+) y ([0-9.]+) (\S+\.mp4)", line)
        if m:
            out[os.path.basename(m.group(3))] = (float(m.group(1)), float(m.group(2)))
    return out


AUDIT_JSON = os.path.join(HERE, "results/rt/audit_amend17.json")
AUDIT = json.load(open(AUDIT_JSON)) if os.path.exists(AUDIT_JSON) else {}


AUDIT_NOTE = (
    "> **VOID (Hegemon, Dec 2, second correction): ALL `rt_cup_lob_*` and `rt_cup_hard_*` plates and their numbers "
    "(85 / 77 and 46 / 25) are VOID.** In every attempt the old cup reflex holds the arm folded through itself (wrist "
    "and hand ~30 mm inside the forearm in the drawn meshes, from the first frame). The 77 and 25 of the first audit "
    "exempted that overlap because it was present at the start pose; the exemption was wrong. Use the `rt2_*` batches "
    "instead (new reflex with clearance in its planner, arm self-collision on, 0 table strikes, 0 self contacts): "
    "**lob 78 of 100, hard toss 19 of 100, stop 73 of 100**. **`rt_trap_*` (stop, 73 of 100) stays VALID** (0 arm-link "
    "strikes, 0 self-penetration; fingertips on the table allowed). The older `r3cup*` / `r1trap` sections further "
    "below (43, 54, 60 of 100) were superseded earlier and are not audited: do not use them. Rule (prereg Amendments "
    "17, 18): an arm-link strike of the table or rig, or any self-penetration (ALSO when present from the first "
    "frame, unless it exists at the arm model's zero pose), is a failed attempt; a number needs the contact audit, "
    "frames and a clean-checkout re-run."
    " **UPDATE 10:15Z Dec 2 (Hegemon): JOINT RANGES. The rt2 numbers above (78 / 19 / 73) and the old stop number (73, `rt_trap_*`) are PRELIMINARY, NOT REPORTABLE: the reflexes drive joints past the arm's reference ranges (stop: joint 6 in 62 of 100 attempts, old and new; lob: joint 4 in 39; hard: 12). In-range successes as recorded: stop 25, lob 41, hard 15 of 100. Use only plates whose attempt is marked in range; re-planned reflexes (`rt3_*`) are in work.**")


def _wilson_k(k, n, z=1.96):
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * ((ph * (1 - ph) / n + z * z / (4 * n * n)) ** 0.5) / den
    return f"{100 * (c - h):.0f}-{100 * (c + h):.0f} %"


def _audit_head(st, au, k, k_raw, n, bad, B):
    """Headline under prereg Amendment 17 (contact audit): strikes of the table / rig by an arm link and any
    self-penetration are failed attempts. The raw ball-kept count is kept only as history."""
    use = au.get("use", k)
    if au.get("void"):
        return (f"**VOID: DO NOT USE THIS SECTION'S PLATES OR NUMBERS (audited value: 0 of {n}).** "
                + AUDIT["_void_cup"] + f" History only: the ball was kept in {k_raw} of {n}; the first audit said "
                f"{use}. Seeds ")
    nb = sum(1 for r in B["attempts"] if r["success"] and r["seed"] in bad)
    t = (f"**Batch success rate (AUDITED, Dec 2; the only number to use): {use} of {n} ({100 * use / n:.0f} %, "
         f"Wilson 95 % {_wilson_k(use, n)})**. ")
    if nb:
        t += (f"The earlier line of this section said {k_raw} of {n}: that counted only whether the ball was kept "
              f"and is SUPERSEDED: do not use {k_raw}. Rule ({AUDIT['_rule']}) Under it {nb} of the {k_raw} "
              f"ball-kept attempts of this recorded batch are failed attempts, which leaves {k} of {n}"
              + (f"; the audit's own re-run of the cell gives {au['audit_rerun']}, and {use} is the number carried by "
                 f"film v3.1 and the cards" if use != k else f" (the audit's re-run: {au['audit_rerun']})")
              + ". Plates of the failed attempts are marked in the table below and must not be shown as successes. ")
    else:
        t += (f"Audited under the contact rule ({AUDIT['_rule']}) The number stands ({au['audit_rerun']}). "
              + au.get("note", "") + " ")
    t += f"Source: {AUDIT['_source']} Seeds "
    return t


def sections():
    files = sorted(f for f in os.listdir(PLATES) if f.endswith(".mp4") and f.startswith("rt_"))
    ext = _extents()
    lines = [AUDIT_NOTE, ""] if AUDIT else []
    for st in SETS:
        p = os.path.join(HERE, st["sj"])
        if not os.path.exists(p):
            continue
        B = json.load(open(p))
        S, A = B["summary"], {r["seed"]: r for r in B["attempts"]}
        mine = [f for f in files if f.startswith(st["prefix"] + "_s")]
        if not mine:
            continue
        n, k = S["attempts"], S["successes"]
        au = AUDIT.get(st["prefix"])
        bad = {int(q): w for q, w in au["failed_seeds"].items()} if au else {}
        k_raw = k
        if au:
            k = sum(1 for r in B["attempts"] if r["success"] and r["seed"] not in bad)
        tick = S["tick_hz"]
        fc = S["failure_classes"]
        task = "trap" if st["kind"] == "trap" else "catch"
        dt = 1.0 / S["physics_hz"]
        pairs = []
        for kind, (e, tc, fr, cd) in SC.BALL_PAIRS[task].items():
            kk, bb = SC.solref_direct(e, tc)
            pairs.append(f"  - ball-{kind}: explicit `<pair>`, direct solref {kk:.4g} {bb:.4g} (spring-damper tuned to "
                         f"e = {e}, contact time {tc * 1e3:.0f} ms = {tc / dt:.1f} steps), solimp 0.999 0.999 0.001, "
                         f"condim {cd}, friction {fr}")
        fails = [r for r in B["attempts"] if not r["success"]]
        if st["kind"] == "cupcatch":
            ni = [r for r in fails if r.get("first_inside_t") is None]
            nomove = sum(r["cmd_max_dev_rad"] < 1e-3 for r in ni)
            mv_touch = sum(r["cmd_max_dev_rad"] >= 1e-3 and r["first_touch_t"] is not None for r in ni)
            fail_txt = (f"{fc['never_inside']} the ball never entered the cup: in {nomove} of them the reflex never "
                        "commanded a move (no catch point passed its torque check in the time the toss left), in "
                        f"{len(ni) - nomove} the cup moved to a catch but the ball did not go in ({mv_touch} of these "
                        "hit the rim, the cup's outside or the arm); "
                        f"{fc['in_then_out']} the ball entered the cup and bounced or rolled back out. Note: "
                        "reflexes.md section 1 reading 5 reads all never-inside failures as 'no catch point within "
                        "the torque check'; the command logs of this batch show that holds only for the no-move ones")
        else:
            past = sum((not r["fell_off"]) and r["held_s"] == 0 for r in fails)
            fell = sum(r["fell_off"] for r in fails)
            fail_txt = (f"{past} came to rest outside the band (rolled past or deflected off the hand, or never met), "
                        f"{fell} left the table, {len(fails) - past - fell} in the band but not still for 1 s")
        tm = S["tau_motor_peak_all"]
        ts = S["tau_motor_peak_successes"]
        within = all(t <= c for t, c in zip(tm, CEIL))
        lines += [
            f"## {st['prefix']}: {st['name']}", "",
            (_audit_head(st, au, k, k_raw, n, bad, B) if au else
             f"**Batch success rate: {k} of {n} ({100 * k / n:.0f} %, Wilson 95 % {_wilson(S['wilson95'])})**, seeds ")
            +
            f"{S['seeds'][0]}-{S['seeds'][1]}, every attempt counted. This is the RE-RUN batch the plates are rendered "
            f"from (`dyn/demo/rt_batch.py`, the reflexes.md cell's own `make()`: same seeds and settings, plus a state "
            f"recorder outside the timed call; `dyn/demo/{st['sj']}`); the reflexes.md acceptance cell "
            f"({st['prefix'].replace('rt_cup_', '').replace('rt_', '')}, {tick} Hz, 10 ms) had {st['acc']} of 100. "
            + (f"Failures by the ball's outcome alone (as counted before the audit; the audited failures above come on top): {len(fails)} ({fail_txt})." if au and st["kind"] != "trap" else f"Failures: {len(fails)} ({fail_txt})."), "",
            "Settings shared by every plate in this section:", "",
            "- Controller: " + CONTROLLER[st["kind"]] + ". It sees only the runtime's typed observation (tracker "
            "samples, joint state, time) and the robot description given at init; never the world's state.",
            f"- Runtime host: **DEADLINE mode** (per-tick budget = half a tick, {S['budget_us']:.0f} us; a call over "
            "budget is a missed tick: its command is dropped and the last command held). Tick rate "
            f"**{tick} Hz**. **Action latency 10 ms** (the host applies a command computed at t from t + 10 ms; the "
            "reflex is told L = 10 ms in its init config and plans in command time). Commands through the arm's servo "
            "law (MIT-style q, dq, feed-forward torque on the lab model's position servos); nothing clamped.",
            "- Tracker: P-4 **nominal** (what the controller sees; never the true state): ball position at 200 Hz, "
            "20 ms delay, 2 mm per-axis Gaussian noise, 1 % dropped frames, 0.2 % outliers within 5 cm.",
            f"- Per-tick timing in this batch ({S['tick_us']['n']} ticks): wall p50 / **p99** / max "
            f"{S['tick_us']['p50']:.1f} / **{S['tick_us']['p99']:.1f}** / {S['tick_us']['max']:.0f} us; reflex CPU "
            f"p99 / max {S['tick_cpu_us']['p99']:.1f} / {S['tick_cpu_us']['max']:.0f} us (budget "
            f"{S['budget_us']:.0f} us). **Missed ticks: {S['missed']} of {S['tick_us']['n']}** "
            f"({100 * S['missed'] / S['tick_us']['n']:.3f} %); missed with reflex CPU over budget: "
            f"{S['overruns_with_cpu_over_budget']} (max CPU of a missed call {S['overrun_cpu_us_max']:.0f} us, longest "
            f"missed wall {S['overrun_wall_us_max'] / 1e3:.0f} ms: the niced batch process descheduled on the loaded "
            "devbox, not the reflex).",
            "- Peak motor torque per joint (actuator force + the gravity load the lab model carries as gravcomp, every "
            "physics step, launch to end, impact included), all attempts (N m, joints 1-6): "
            + " / ".join(f"{t:.1f}" for t in tm) + "; successes: " + " / ".join(f"{t:.1f}" for t in ts)
            + "; recorded motor ceilings 28 / 28 / 28 / 10 / 10 / 10 N m: "
            + (f"**every attempt within the ceilings** ({S['attempts_within_ceilings']} of {n}; ball-kept attempts within (counted before the contact audit): "
               f"{S['successes_within_ceilings']} of {k_raw})" if within else
               f"NOT all within ({S['attempts_within_ceilings']} of {n} attempts within)") + ". Reported, never enforced.",
            f"- Physics: MuJoCo 3.3.7, CPU (the program's second engine; not the lab's PhysX world). Time step "
            f"{dt * 1e3:.3f} ms ({S['physics_hz'] / 1e3:.1f} kHz), integrator implicitfast, elliptic cone, impratio "
            "10, 50 solver iterations. No default contacts on the ball; every ball contact an explicit pair, "
            "spring-damper tuned to a target restitution over a 2 ms contact (>= 8 steps, sim-fidelity.md):",
            *pairs,
            "  - restitution / friction / rolling values are unverified working values (marked (u) in the scene), not "
            "calibrated against a real ball.",
            ("- Air: on (density 1.225 kg/m3, viscosity 1.8e-5 Pa s), MuJoCo ellipsoid fluid model (quadratic drag + "
             "lift). Ball: foam, 70 mm, 15 g. Cup: inner radius 65 mm, depth 110 mm, rigid, held at the gripper's tool "
             "point." if task == "catch" else
             "- Air: on (negligible for this ball). Ball: the lab's dense stone sphere, 28 mm, 26 g, rolling "
             "resistance 0.005 (unverified). The stop is the arm's own closed parallel gripper (finger faces)."),
            "- Arm: the lab's own arm model (Orb's MJCF of the P4a station's left 6-DoF arm + parallel gripper), "
            "lifted onto a clean table; not a stand-in. D103: no joint, speed, torque or workspace bound in the sim.",
            st["launcher"], st["judge"],
            "- Plates: `_rt` = real time, the whole recorded take; `_slow025` = 0.25x (the 240 Hz state log at 60 fps), "
            + ("0.4 s before to 0.8 s after the ball first enters the cup (failures that never enter: its first touch)"
               if task == "catch" else "0.4 s before to 0.8 s after the ball first touches the hand")
            + ". `wide`: " + ("the low 3/4 view of the earlier cup plates, with its distance and aim FITTED to this "
                              "attempt's recorded ball path and the arm, so the ball stays in frame at the top of the "
                              "arc (column 'ball in frame': the largest ball position on the image as a fraction of "
                              "the half width / half height; < 1 = inside)" if task == "catch" else
                              "the earlier trap plates' 3/4 direction, distance and aim fitted to this attempt's ball "
                              "path and the arm")
            + ". `close`: " + ("side-on to the ball's path, centred on the cup at the catch" if task == "catch" else
                               "on the ball where it meets the hand") + ". Rendered from the recorded states only.",
            CAVEATS, "",
            "| plate | seed | outcome | speed m/s | spin rad/s | release point (m) | event (s) | missed ticks | "
            "peak motor torque j1-j6 (N m) | ball in frame (wide) |",
            "|---|---|---|---|---|---|---|---|---|---|"]
        for f in mine:
            seed = int(f.split("_s")[1][:4])
            r = A[seed]
            assert ("_success_" in f) == r["success"], f
            lab = re.search(r"_failure_([a-z]+)_", f)
            outcome = "success" if r["success"] else st["labels"].get(lab.group(1) if lab else "", "failure")
            if au and au.get("void"):
                outcome = "**VOID PLATE: DO NOT USE** (arm folded through itself in every frame; was: " + outcome + ")"
            elif r["success"] and seed in bad:
                outcome = ("**AUDITED FAILED ATTEMPT: DO NOT USE AS A SUCCESS** (the ball was kept, but " + bad[seed]
                           + "; Amendment 17)")
            L = r["launch"]
            p0 = ", ".join(f"{x:.2f}" for x in L["p0"])
            if task == "catch":
                spd = r["speed"]
                spin = f"{r['spin_rad_s']:.1f}"
                ev = r["first_inside_t"] if r["first_inside_t"] is not None else r["first_touch_t"]
                evs = (f"{ev:.2f}" if ev is not None else "-") + ("" if r["first_inside_t"] is not None else " (no entry)")
            else:
                spd = L["speed"]
                spin = f"0 (rolling, from {L['side']})"
                ev = r["first_touch_t"]
                evs = f"{ev:.2f}" if ev is not None else "never met"
            e = ext.get(f)
            es = f"x {e[0]:.2f}, y {e[1]:.2f}" if e else ""
            lines.append(f"| `{f}` | {seed} | {outcome} | {spd:.2f} | {spin} | {p0} | {evs} | {r['ticks']['missed']} | "
                         + " / ".join(f"{t:.1f}" for t in r["tau_motor_peak"]) + f" | {es} |")
        lines += ["", "Caption-ready description: " + st["caption"].format(n=n, k=(au.get("use", k) if au else k))
                  + (" An attempt counts only if no arm link strikes the table and the arm does not pass through itself."
                     if au and st["kind"] != "trap" else ""), ""]
        if au and au.get("void"):
            lines[-2] = "Caption-ready description: NONE: this section is VOID (see the top of the section)."
    return lines


if __name__ == "__main__":
    print("\n".join(sections()))
