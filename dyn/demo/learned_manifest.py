"""MANIFEST section for the learned_cup_* plates (the LEARNED R2 cup catch `py:learned-r2cup@1` on the per-tick
runtime, deadline mode; recorded by export/r2_runtime.py --record, rendered by render_learned.py).

    python learned_manifest.py      (prints the section; manifest.py puts it first)

Reads: the recorded batches' own summaries (scratch/jh-l13-dyn/train4/rec_{trained,expert}.json), the card JSONs at
0 / 10 / 20 ms (dyn/train/runs/r2cpu-catch-s0/runtime_*_480hz_deadline_lat*.json), the per-seed analysis
(results/learned/learned_cup_seeds.json, learned_analyze.py) and the plates present (+ the render log for framing).
"""

import os
from pathlib import Path

DYN_ROOT = os.environ.get("DYN_ROOT", str(Path(__file__).resolve().parents[1]))  # the dyn/ directory
JH_ROOT = os.environ.get("JH_ROOT", os.path.join(DYN_ROOT, "work"))  # scratch, recordings, plates, lab build
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PLATES = os.environ.get("DYN_PLATES", os.path.join(JH_ROOT, "plates"))
T4 = os.path.join(JH_ROOT, "scratch/jh-l13-dyn/train4")
RUN = os.path.join(DYN_ROOT, "train/runs/r2cpu-catch-s0")
LOG = os.path.join(JH_ROOT, "scratch/jh-l13-dyn/demo3/render.log")

KIND = {
    "rim": "failure (rim: the ball came down on the cup's rim / outside wall, never went in, and fell to the table)",
    "bounceout": "failure (bounce-out: the ball went into the cup, bounced back up over the rim and fell to the table)",
}


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{100 * max(0, c - h):.0f}-{100 * min(1, c + h):.0f} %"


def card(who, lat):
    return json.load(open(f"{RUN}/runtime_{who}_480hz_deadline_lat{lat}.json"))


def binom_two_sided(k, n):
    """Exact two-sided sign-test p for k of n discordant pairs (McNemar exact)."""
    lo = min(k, n - k)
    p = sum(math.comb(n, i) for i in range(0, lo + 1)) / 2 ** n
    return min(1.0, 2 * p)


def _extents():
    out = {}
    if os.path.exists(LOG):
        for ln in open(LOG):
            m = re.search(r"x ([\d.]+) y ([\d.]+) (/\S+\.mp4)", ln)
            if m:
                out[os.path.basename(m.group(3))] = (float(m.group(1)), float(m.group(2)))
    return out


def sections():
    RT = json.load(open(f"{T4}/rec_trained.json"))
    RE = json.load(open(f"{T4}/rec_expert.json"))
    A = json.load(open(os.path.join(HERE, "results/learned/learned_cup_seeds.json")))
    P, F4, K = A["per_seed"], A["four_way"], A["kinds"]
    for who, R in (("trained", RT), ("expert", RE)):     # the episode list is in seed order: cross-check credits
        assert len(R["episodes_detail"]) == 100
        assert all(abs(R["episodes_detail"][s]["credit"] - P[who][str(s)]["credit"]) < 1e-9 for s in range(100)), who
    kt, ke = RT["successes"], RE["successes"]
    c = {w: {l: card(w, l) for l in (0, 10, 20)} for w in ("trained", "expert", "zero")}
    lo, eo = len(F4["learned_only"]), len(F4["expert_only"])
    kt_ = K["trained"]
    files = sorted(f for f in os.listdir(PLATES) if f.startswith("learned_cup_") and f.endswith(".mp4"))
    ext = _extents()
    fm, fx = RT["force_peak_N_p50"], RT["force_peak_N_max"]
    L = [
        "## learned_cup: cup catch (the trainer's rung R2) by the LEARNED policy on the per-tick runtime, deadline mode",
        "",
        f"**Batch success rate: {kt} of 100 ({kt} %, Wilson 95 % {wilson(kt, 100)})**, seeds 0-99, every attempt "
        "counted. This is the RECORDED batch the plates are rendered from (`dyn/train/export/r2_runtime.py --record`, "
        "jh-l13-dyn-train4, `scratch/jh-l13-dyn/train4/rec/trained-lat10/`, summary `rec_trained.json`), deadline mode, "
        "480 Hz, action latency 10 ms, nominal tracker. The same weights' cards in the same mode (seeds 0-99, "
        "`runs/r2cpu-catch-s0/runtime_trained_480hz_deadline_lat*.json`): "
        + ", ".join(f"latency {l} ms {c['trained'][l]['successes']} of 100 (Wilson {wilson(c['trained'][l]['successes'], 100)})"
                    for l in (0, 10, 20)) + ".",
        "",
        f"Baselines through the SAME runtime path, same seeds and tosses: the scripted expert (privileged: it reads the "
        f"launcher's release state; the teacher the policy imitated) **{ke} of 100 (Wilson {wilson(ke, 100)})** in the "
        "recorded batch the expert plates come from (`rec/expert-lat10/`, `rec_expert.json`); its cards at 0 / 10 / 20 ms "
        + " / ".join(str(c['expert'][l]['successes']) for l in (0, 10, 20)) + " of 100. Do-nothing (the cup stays at "
        "home): " + " / ".join(str(c['zero'][l]['successes']) for l in (0, 10, 20)) + " of 100 at 0 / 10 / 20 ms "
        f"(Wilson {wilson(0, 100)}).",
        "",
        f"Same seed, both recorded batches (4-way over the 100 seeds): **both catch {len(F4['both'])}, learned only "
        f"{lo}, expert only {eo}, neither {len(F4['neither'])}** (discordant {lo} vs {eo}: exact sign test p = "
        f"{binom_two_sided(lo, lo + eo):.3f}). Learned-only seeds: " + ", ".join(str(s) for s in F4["learned_only"])
        + ". Expert-only seeds: " + ", ".join(str(s) for s in F4["expert_only"]) + ".",
        "",
        f"Failures of the learned batch: {100 - kt} ({kt_.get('rim', 0)} rim: the ball came down on the cup's rim or "
        f"outside wall and never went in; {kt_.get('bounceout', 0)} bounce-out: in the cup, then back out over the "
        f"rim; {kt_.get('inside_not_settled', 0)} in the cup at the end of the attempt but not yet held still for the "
        "1 s rule). Expert batch failures: "
        f"{100 - ke} ({K['expert'].get('rim', 0)} rim, {K['expert'].get('bounceout', 0)} bounce-out). Read from the "
        "recorded positions with the judge's own cup geometry (`dyn/demo/learned_analyze.py`); the plated failures "
        "were also checked by eye on the frames.",
        "",
        "Settings shared by every plate in this section:",
        "",
        "- Controller: **LEARNED policy `py:learned-r2cup@1`** = run `r2cpu-catch-s0`, weights sha256 "
        f"{RT['policy_sha256'][:16]}... (7f22ccf6), dyn commit d3a8d3f (`export/r2_runtime.py`). A small MLP trained "
        "in MuJoCo (CPU) by imitation of the scripted expert (DAgger, 4 rounds of ~102 k states) and then evolution "
        "search (ES, 6 min, 256 envs), with action latency drawn U[0, 20] ms in training (training-loop.md 7.9.2). In "
        "the tick it runs as NumPy (no torch); it sees ONLY the runtime's delivered tracker samples (a history of 24 "
        "+ a least-squares ball estimate) and the stage state, never the world's true ball state; it "
        "decides at 50 Hz inside the 480 Hz tick (first tick at or after each 20 ms mark, command re-sent every tick) "
        "and outputs the cup's target offset from home (low-passed).",
        f"- Runtime host: **DEADLINE mode** (per-tick budget = half a tick, {RT['budget_us']:.0f} us; a call over "
        "budget is a missed tick: its command is dropped and the last command held). Tick rate **480 Hz**. **Action "
        "latency 10 ms** (a command computed at t applies from t + 10 ms). Tracker **P-4 nominal**: ball position at "
        "200 Hz, 20 ms delay, 2 mm per-axis Gaussian noise, 1 % dropped frames.",
        f"- Per-tick timing in the recorded batch ({RT['ticks']} ticks): learned policy p50 / **p99** / max "
        f"{RT['tick_p50_us']} / **{RT['tick_p99_us']}** / {RT['tick_max_us']:.0f} us; **missed ticks {RT['missed']} of "
        f"{RT['ticks']}** ({100 * RT['missed'] / RT['ticks']:.3f} %). Cards: p99 "
        + " / ".join(f"{c['trained'][l]['tick_p99_us']}" for l in (0, 10, 20)) + " us, missed "
        + " / ".join(str(c['trained'][l]['missed']) for l in (0, 10, 20)) + " at 0 / 10 / 20 ms. The p99 is the "
        "decision ticks (MLP + observation), about a sixth of the budget; jh-l13-dyn-train4 reads the misses as host "
        "stalls (longest tick 46 ms in this batch, 48-55 ms in the cards) on the shared, loaded devbox (the batches "
        "ran niced next to other work). Expert (recorded batch): p99 "
        f"{RE['tick_p99_us']} us, missed {RE['missed']} (about 1 per episode: its first decision integrates the whole "
        "trajectory, per jh-l13-dyn-train4).",
        f"- Peak servo force per stage axis (x / y / z, N; every physics step, launch to end), learned batch: median "
        f"over attempts {fm[0]:.1f} / {fm[1]:.1f} / {fm[2]:.1f}, max {fx[0]:.1f} / {fx[1]:.1f} / {fx[2]:.1f}; expert "
        f"batch max {RE['force_peak_N_max'][0]:.1f} / {RE['force_peak_N_max'][1]:.1f} / {RE['force_peak_N_max'][2]:.1f}. "
        "**No recorded motor torque ceiling applies**: the stage is a named stand-in with no recorded actuator, so "
        "these forces are reported for scale only, never checked against a real motor (D103: nothing clamped or bounded).",
        "- Robot: **the trainer's STAND-IN 3-axis Cartesian stage carrying the cup, NOT the lab's 6-joint arm.** Three "
        "slide joints x / y / z (0.25 kg per carriage, gravity-compensated) with position servos kp 400 N/m, kv 40 "
        "N s/m, home (0.40, 0, 0.22) m; the cup rides on the z carriage. In the runtime MJCF the stage carriages have "
        "no visual geometry, so in the plates the cup is seen moving on its own; three inert padding joints (a 1 kg "
        "body 5 m below the table, no contact) fill the runtime ABI's joints 4-6. The recorded-arm version of this "
        "rung is being built (jh-l13-dyn-train4 item 2); it is not in these plates.",
        "- Cup (the trainer's R2 cup): octagon floor of two square boxes (140 mm across) + 16 wall staves on a 79 mm "
        "radius, 90 mm tall; the judge's inside = within 75 mm of the cup axis and below 95 mm. Ball: foam, 70 mm "
        "diameter (radius 35 mm), 15 g.",
        "- Physics: MuJoCo 4.1.0, CPU (the program's SECOND engine; not the lab's PhysX world). Time step 0.208 ms "
        "(4,800 Hz), integrator Euler, elliptic cone. No default contacts on the ball; every ball contact is an "
        "explicit pair, direct spring-damper solref: ball-cup (floor + staves) condim 6 (rolling resistance), "
        "friction 0.8, target restitution 0.2 over an 8 ms contact (~38 steps); ball-table condim 3, friction 0.6, 6 ms contact; "
        "ball-floor condim 3, friction 0.8, restitution 0.5, 4 ms. These are unverified working values, NOT calibrated "
        "against a real ball or cup.",
        "- Air: on (density 1.225 kg/m3, viscosity 1.8e-5 Pa s), MuJoCo ellipsoid fluid model with drag and the "
        "corrected Magnus lift.",
        "- Launcher (seeded, stream 1,000,000 + seed, the trainer's R2 `slow` pace): release point x 1.8-2.5 m, y "
        "+-0.5 m, 0.3-1.0 m above the table; aim point x 0.30-0.50 m, y +-0.20 m, 0.15-0.45 m above the table; flight "
        "time 0.6-0.9 s (release velocity solved for that flight without air, so drag and spin move the ball off the "
        "aim); spin on a random axis, 0-10 rev/s; release 0-0.2 s after the start. Release speeds in this batch "
        "3.0-4.8 m/s: a slow pace. Before release the ball is held at the release point (the runtime world has no "
        "launcher geometry, so it hangs in the air).",
        "- Judge (the trainer's `task.py`, reads the world): ball inside the cup with relative speed < 0.05 m/s for "
        ">= 1.0 s; fails if the ball touches the floor, touches the table before the cup, or the attempt passes flight "
        "time + 2 s.",
        "- Plates: `_rt` = real time, the whole recorded take (every 8th 480 Hz tick at 60 fps); `_slow025` = 0.25x "
        "(every 2nd tick, 240 Hz, at 60 fps), 0.4 s before to 0.8 s after the ball first enters the cup (failures "
        "that never enter: its first touch of the cup or table). `wide`: a 3/4 side view from the -y side, ~11 deg "
        "above, toss crossing right to left, distance and aim fitted to this attempt's recorded ball and cup paths "
        "(column 'ball in frame': the largest ball position on the image as a fraction of the half width / half "
        "height; < 1 = inside). `close`: side-on to the ball's path, centred on the cup at the event, 28 deg down. "
        "`pair` plates: the same seed for the learned policy and the scripted expert, ONE camera fitted to both "
        "recordings, so they can be placed side by side. Rendered from the recorded states only (each recorded qpos "
        "set, `mj_forward`, render; no time step): `dyn/demo/render_learned.py`. Render-only look: sky gradient, "
        "checker floor drawn 40 m wide, one directional light with shadows, ball orange; nothing in the physics changed.",
        "- Caveats, in full: (1) this is the trainer's STAND-IN 3-axis stage carrying the cup, NOT the lab's 6-joint "
        "arm: never call it the real arm; no recorded motor torque ceiling applies (peak servo forces above). (2) It "
        "runs in the program's SECOND engine (MuJoCo on CPU), not the lab's PhysX world. (3) Contact values "
        "(restitution, friction, rolling resistance) are unverified working values, not calibrated against a real "
        "ball. (4) The tracker is a noise model of a camera tracker (delay, noise, drops), not cameras or images. (5) "
        "Foam ball at a slow pace (release 3-4.8 m/s, flight 0.6-0.9 s, spin <= 10 rev/s): far from table-tennis "
        "pace. (6) One trained seed (r2cpu-catch-s0, the best of 3: the others card 0.78 / 0.65 on CPU MuJoCo). (7) "
        "The expert is privileged (it reads the launcher's release state) and Magnus-blind; it is the policy's "
        "teacher, not a frozen reference. (8) Missed ticks are wall-clock events on a shared, loaded devbox; a re-run "
        "on another load can differ by an attempt or two. (9) Nothing here is a real-robot result.",
        "",
        "| plate | seed | outcome | speed m/s | spin rad/s | release point (m) | flight to first contact (s) | event (s) | "
        "missed ticks | peak servo force x / y / z (N) | ball in frame (wide) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for f in files:
        seed = int(re.search(r"_s(\d{4})_", f).group(1))
        who = "expert" if "_expert_" in f else "trained"
        e = P[who][str(seed)]
        R = (RE if who == "expert" else RT)["episodes_detail"][seed]
        ok = e["credit"] > 0
        assert ("success" in f) == ok, f
        out = ("success" if ok else KIND.get(e["kind"], "failure (" + e["kind"] + ")"))
        if f.startswith("learned_cup_pair_"):
            out = ("learned policy: " if who == "trained" else "scripted expert: ") + out
        if not ok:
            assert ("_" + e["kind"] + "_") in f, (f, e["kind"])
        ev = e["t_inside"] if e["t_inside"] is not None else e["t_first_touch"]
        x = ext.get(f)
        fp = R["force_peak_N"]
        L.append(f"| `{f}` | {seed} | {out} | {e['speed']:.2f} | {e['spin_rad_s']:.1f} | "
                 + ", ".join(f"{v:.2f}" for v in e["release_p"])
                 + f" | {e['flight_s']:.2f} | {ev:.2f} | {R['ticks']['missed']} | {fp[0]:.1f} / {fp[1]:.1f} / {fp[2]:.1f} | "
                 + (f"x {x[0]:.2f}, y {x[1]:.2f}" if x and "_wide_" in f else "") + " |")
    L += ["",
          f"Caption-ready description: A small cup on a simple three-axis stage (a stand-in, not the lab's robot arm) "
          f"catches a foam ball tossed from about two meters away. It is driven by a neural-network policy trained in "
          f"simulation, first by copying a scripted teacher and then by trial-and-error search. The policy sees the "
          f"ball only as a slightly late, slightly noisy position 200 times a second, runs on a fixed 480-per-second "
          f"clock, and its commands arrive 10 ms late. In this batch of 100 tosses it kept the ball {kt} times; the "
          f"scripted teacher, which is told exactly how each ball was thrown, kept {ke}. Simulated in MuJoCo, slow "
          f"pace, contact values not yet calibrated.",
          ""]
    return L


if __name__ == "__main__":
    print("\n".join(sections()))
