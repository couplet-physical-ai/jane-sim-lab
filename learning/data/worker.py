"""Box-side recording worker (praxis-data): one Isaac server port, a list of seeds, a fresh server per episode.

    nohup python learning/data/worker.py --port 8781 --task T1 --level 1 --seeds 1000-1049 --out ~/praxis-data/eps/T1 &

Per seed: randomize.sample -> server_spec (episode stage) -> start learning/data/serve_rec.py on the port (fresh
process: sim.reset does not restore equipment joints; Isaac 6.2 segfaults in ~1 of 2 lab-stage parses, so up to 4
tries) -> record_ep.py (bounded) -> stop the server (its own process group only). One JSON line per episode in
<out>/_worker_<port>.jsonl. Skips seeds whose episode.json exists (restartable). Every step is bounded; nothing is
interactive. Run inside the Isaac env (source ~/isaaclab3/env.sh) with PYTHONPATH as box.sh sets it.

Chaos-DR (learning/data/chaos_dr.py): ``--chaos-dr learning.chaos.v2[:family,...]`` draws a train_ok scenario per
(task, seed), stages its overrides, writes the draw to <ep>/chaos_dr.json and passes the same options to record_ep.py
(which re-draws and checks it). Episode dirs are <task>_s<seed>_l<level>_dr-<scenario>. A refused draw (hold-out seed,
held-out scenario, eval suite) is logged with why=chaos_dr_refused and nothing runs. With --chaos-dr the server is
learning/eval/serve_eval.py (= serve_rec.py + EvalOps + the chaos v2 server plugins, learning.chaos.v2.server_ops: the
hand body, camera effects, stall ops), and a scenario's ``stage_layer`` (chaos v2: the chaos hand, scene / physics
layers) wraps the episode stage, exactly as learning/eval/batch.server_for. Without --chaos-dr: serve_rec.py, unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "robots"))

from learning.data import chaos_dr as CD  # noqa: E402
from learning.data import randomize as R  # noqa: E402
from learning.data import seed_guard as SG  # noqa: E402


def parse_seeds(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


SERVE_REC = HERE / "serve_rec.py"
SERVE_EVAL = ROOT / "learning" / "eval" / "serve_eval.py"  # serve_rec + EvalOps + chaos v2 server plugins (vla-bench)


def server_script(chaos_dr: bool) -> Path:
    """chaos-DR episodes need the chaos v2 server ops (only serve_eval.py installs them); everything else: serve_rec.py."""
    return SERVE_EVAL if chaos_dr else SERVE_REC


def server_cmd(port: int, stage: str, script: Path = SERVE_REC) -> list[str]:
    return ["timeout", "7200", sys.executable, "-u", str(script), "serve", "--backend", "isaac", "--port", str(port),
            "--stage", str(ROOT / stage), "--rosbridge-port", "0", "--no-teleop"]


def episode_stage(drawn, params: dict, gen: Path, overrides) -> tuple[dict, str]:
    """randomize.server_spec (stage + env) and the stage the server loads: a chaos-DR scenario's ``stage_layer`` wraps
    the episode stage (as learning/eval/batch.server_for); otherwise the episode stage itself."""
    spec = R.server_spec(params, gen, overrides)
    stage = spec["stage"]
    if drawn is not None and hasattr(drawn.scenario, "stage_layer"):
        stage = drawn.scenario.stage_layer(stage, params, str(gen)) or stage
    return spec, stage


def start_server(port: int, stage: str, env: dict, log: Path, tries: int = 4, script: Path = SERVE_REC) -> subprocess.Popen | None:
    for t in range(tries):
        e = dict(os.environ)
        e.update({k: str(v) for k, v in env.items()})
        e.setdefault("LAB_START_Q", "")
        cmd = server_cmd(port, stage, script)
        f = open(log, "w")
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=e, start_new_session=True, cwd=str(ROOT))
        t0 = time.monotonic()
        while time.monotonic() - t0 < 300:
            time.sleep(1.0)
            if p.poll() is not None:
                break
            try:
                if "openyam-bench server:" in log.read_text(errors="ignore"):
                    return p
            except FileNotFoundError:
                pass
        stop_server(p)
        print(f"[worker {port}] server did not come up (try {t + 1})", flush=True)
        time.sleep(3)
    return None


def stop_server(p: subprocess.Popen | None) -> None:
    if p is None:
        return
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(40):
        if p.poll() is not None:
            return
        time.sleep(0.5)
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        p.wait(timeout=30)
    except Exception:  # noqa: BLE001
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--task", default="T1")
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--seeds", required=True, help="e.g. 1000-1049,1100")
    ap.add_argument("--out", required=True)
    ap.add_argument("--episode-timeout", type=int, default=3600)
    ap.add_argument("--chaos", default="")
    ap.add_argument("--gen", default="~/praxis-data/_gen", help="episode stages (outside the box.sh-synced tree)")
    ap.add_argument("--stop-file", default="", help="stop after the current episode when this file exists")
    CD.add_args(ap)
    a = ap.parse_args()
    if a.chaos and a.chaos_dr:
        ap.error("--chaos (eval scenario) and --chaos-dr are exclusive")
    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    gen = Path(os.path.expanduser(a.gen))
    logs = out / "_logs"
    logs.mkdir(exist_ok=True)
    jl = out / f"_worker_{os.uname().nodename}_{a.port}.jsonl"
    for seed in parse_seeds(a.seeds):
        if a.stop_file and Path(os.path.expanduser(a.stop_file)).exists():
            print(f"[worker {a.port}] stop file found", flush=True)
            break
        why_seed = SG.refusal(seed)  # never a frozen eval / hold-out / reserved seed
        if why_seed:
            res = {"seed": seed, "task": a.task, "name": None, "rc": None, "why": "seed_guard", "error": why_seed, "t": time.time()}
            print(f"[worker {a.port}] {json.dumps(res)}", flush=True)
            with jl.open("a") as f:
                f.write(json.dumps(res) + "\n")
            continue
        try:
            drawn = CD.from_args(a.task, seed, a)
        except CD.ChaosDRRefused as e:
            res = {"seed": seed, "task": a.task, "name": None, "rc": None, "why": "chaos_dr_refused", "error": str(e), "t": time.time()}
            with open(jl, "a") as f:
                f.write(json.dumps(res) + "\n")
            print(f"[worker {a.port}] {json.dumps(res)}", flush=True)
            continue
        name = f"{a.task}_s{seed}_l{a.level}" + (f"_{a.chaos}" if a.chaos else "") + (f"_dr-{drawn.name}" if drawn else "")
        ep = out / name
        if (ep / "episode.json").exists():
            continue
        params = R.sample(a.task, seed, a.level)
        overrides = None
        if a.chaos:
            from learning.chaos import SCENARIOS

            overrides = SCENARIOS[a.chaos].server_overrides(params)
        elif drawn is not None:
            overrides = drawn.scenario.server_overrides(params)
        spec, stage = episode_stage(drawn, params, gen, overrides)
        ep.mkdir(parents=True, exist_ok=True)
        (ep / "params.json").write_text(json.dumps(params, indent=1))
        script = server_script(drawn is not None)
        if drawn is not None:
            (ep / "chaos_dr.json").write_text(json.dumps({"scenario": drawn.name, "params": drawn.params, "stage": stage,
                                                          "server_script": str(script.relative_to(ROOT))}, indent=1))
        t0 = time.monotonic()
        slog = logs / f"server_{a.port}_{name}.log"
        srv = start_server(a.port, stage, spec["env"], slog, script=script)
        rc, why = None, ""
        if srv is None:
            why = "server_start_failed"
        else:
            cmd = ["timeout", str(a.episode_timeout), sys.executable, "-u", str(HERE / "record_ep.py"), "--target", f"ws://127.0.0.1:{a.port}",
                   "--task", a.task, "--seed", str(seed), "--level", str(a.level), "--params", str(ep / "params.json"),
                   "--stage", stage, "--out", str(ep)] + (["--chaos", a.chaos] if a.chaos else []) + CD.passthrough(a)
            with open(logs / f"client_{name}.log", "w") as f:
                rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(ROOT)).returncode
            if rc == 124:
                why = "episode_timeout"
        stop_server(srv)
        try:  # keep the server log tail with the episode
            (ep / "server_tail.log").write_text("\n".join(slog.read_text(errors="ignore").splitlines()[-200:]))
        except Exception:  # noqa: BLE001
            pass
        res = {"seed": seed, "task": a.task, "name": name, "chaos": a.chaos or None, "chaos_dr": drawn.name if drawn else None, "rc": rc, "why": why, "wall_s": round(time.monotonic() - t0, 1), "t": time.time()}
        try:
            e = json.loads((ep / "episode.json").read_text())
            res.update({k: e.get(k) for k in ("success_robot", "success_gt", "setup_ok", "is_episode_successful", "sim_s")})
            res["frames"] = (e.get("rec") or {}).get("frames")
        except Exception:  # noqa: BLE001
            res["episode_json"] = False
        with open(jl, "a") as f:
            f.write(json.dumps(res) + "\n")
        print(f"[worker {a.port}] {json.dumps(res)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
