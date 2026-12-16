"""Batch driver ON the eval box: a queue of episodes, N parallel lanes (one port each), a FRESH Isaac server per
episode (sim.reset does not restore equipment joints; gpu-campaign gotcha 7), GPU PhysX asserted by serve_lab.py.

    python -m learning.eval.batch --plan plan.json --out ~/praxis-eval-runs/<run> --lanes 4 --port0 8790

plan.json = {"episodes": [spec, ...]} with spec as in episode.py minus "target"/"out" (filled here). Resumable: an
episode whose result.json exists is skipped. Infra failures (server never came up, connection lost) are retried once.
Writes <out>/rows.jsonl (one result row per episode), <out>/status.json and, at the end, <out>/summary.{json,md}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import referee as RF
from . import stats
from . import tasks as T

REPO = T.REPO


# BAKEOFF A7: policy-free setup steps that may fail (the chaos v2 restart pre-roll runs the scripted teacher up to a
# subtask boundary before the policy clock): up to 3 attempts per row, the same for every policy; then the row is
# invalid ("setup: ..."). Infra failures keep their 2 attempts.
SETUP_RETRY = ("chaos: preroll did not reach", "chaos: return to the start pose failed")
SETUP_ATTEMPTS = 3

def ep_dir(out: Path, s: dict) -> Path:
    if s.get("labday"):  # a lab-day chain step: <out>/labday/<chain>/<who>/s<chain_seed>/<k>_<task>
        ld = s["labday"]
        who = _ep_dir(out, {**s, "chaos": None}).parent.name
        return out / "labday" / ld["chain"] / who / f"s{ld['chain_seed']}" / f"{ld['step']}_{s['task']}"
    return _ep_dir(out, s)


def _ep_dir(out: Path, s: dict) -> Path:
    cond = ((s.get("chaos") or {}).get("name") or "nominal").replace(":", "_")  # v2:<name> -> v2_<name>
    if s["policy"] == "vla":  # vla-policy/1 model server (learning/vla/common/protocol.md)
        v = s.get("vla") or {}
        who = f"vla_{v.get('model', 'x')}_{v.get('checkpoint', 'x')}"
    else:
        who = s["policy"] if s["policy"] in ("scripted", "hold") else f"praxis_{(s.get('praxis') or {}).get('checkpoint', 'x')}"
    if s.get("plugin"):  # plugin policies (learning/arch, e.g. arch:C -> arch_C; episode.POLICIES)
        who = s["policy"].replace(":", "_")
    return out / s["task"] / cond / who / f"s{s['seed']}"


def claim(d: Path) -> bool:
    """Several batch processes may share one run dir (to add lanes to a running batch): an episode is taken by
    creating ``d/.claim`` (pid). A claim whose process is gone is stale and taken over; a finished episode
    (result.json) is never re-run here."""
    d.mkdir(parents=True, exist_ok=True)
    c = d / ".claim"
    if (d / "result.json").exists():
        return False
    sp = d / "spec.json"
    if not c.exists() and sp.exists() and time.time() - sp.stat().st_mtime < 3600:
        return False  # being run by a batch from before claims existed
    try:
        fd = os.open(c, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True
    except FileExistsError:
        try:
            pid = int(c.read_text() or 0)
            os.kill(pid, 0)
            return pid == os.getpid()
        except (ValueError, ProcessLookupError, PermissionError):
            c.write_text(str(os.getpid()))
            return True


def gpu_free_mib() -> int:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        return int(r.stdout.split()[0])
    except Exception:  # noqa: BLE001
        return 0


# jane-hegemon D109 rule 2: a lane that exports LAB_BOOT=paused gets a server that boots paused, so its physics runs only
# the steps the episode asks for (sim.step) and every run of a cell starts the policy from the same state. Unset (every
# caller today): no --mode argument, the server's own default (realtime: it free-runs by the wall clock until the
# episode connects and pauses it), exactly as before.
BOOT_MODES = ("paused",)


def boot_args(env: dict) -> list[str]:
    """The serve command's extra arguments for the boot mode the lane asks for (LAB_BOOT); [] when it asks for none."""
    boot = str(env.get("LAB_BOOT") or "")
    if not boot:
        return []
    if boot not in BOOT_MODES:
        raise ValueError(f"LAB_BOOT={boot!r}: want one of {list(BOOT_MODES)} or unset")
    return ["--mode", boot]


class Server:
    def __init__(self, port: int, logdir: Path, piddir: Path | None = None):
        self.port, self.logdir, self.proc, self.piddir = port, logdir, None, piddir

    def start(self, stage: str, env: dict, tries: int = 4, server_timeout_s: int = 7200) -> bool:
        import fcntl

        for k in range(tries):
            # one server boot at a time per box (a box-wide lock), and only with real headroom: an episode grows to ~4 GB
            # after its server is up, so a lane waits (up to 45 min) for >= 7 GB free instead of overcommitting the GPU
            lock = open(os.environ.get("PRAXIS_EVAL_START_LOCK", "/tmp/praxis_eval_server_start2.lock"), "w")
            fcntl.flock(lock, fcntl.LOCK_EX)
            for _ in range(540):
                if gpu_free_mib() >= 7000:
                    break
                time.sleep(5)
            Path(f"/tmp/labrobots_physx_{self.port}.json").unlink(missing_ok=True)
            e = dict(os.environ)
            e.update({"LAB_GPU": "1", "LAB_FSTOP": "2.8"})
            e.pop("LAB_START_Q", None)
            e.update({k_: str(v) for k_, v in (env or {}).items()})
            log = self.logdir / f"server_{self.port}.log"
            f = open(log, "w")
            # praxis-data's serve_rec.py = serve_lab.py (unchanged) + the PraxisRecorder plugin (passive unless recording;
            # it carries the chaos ops): the same server the demos were recorded on
            # learning/eval/serve_eval.py = serve_rec.py + the read-only eval.read_cams op
            script = next(p for p in (REPO / "learning/eval/serve_eval.py", REPO / "learning/data/serve_rec.py", REPO / "robots/tools/serve_lab.py")
                          if p.exists())
            self.script = script.relative_to(REPO).as_posix()
            self.proc = subprocess.Popen(["timeout", str(server_timeout_s), sys.executable, "-u", str(script), "serve", "--backend", "isaac",
                                          "--port", str(self.port), "--stage", str(REPO / stage), "--rosbridge-port", "0", "--no-teleop",
                                          *boot_args(e)],
                                         stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=e, start_new_session=True, cwd=REPO)
            if self.piddir is not None:  # box.sh kill stops these process groups too
                self.piddir.mkdir(parents=True, exist_ok=True)
                (self.piddir / f"{self.port}.pid").write_text(str(self.proc.pid))
            # hold the boot lock only for the first 60 s of a boot (most of its GPU memory is allocated by then): holding
            # it for the whole boot (~3 min) serialised the lanes and capped a box at ~4 concurrent episodes
            t0, up, held = time.monotonic(), False, True
            while time.monotonic() - t0 < 300:
                time.sleep(1)
                if held and time.monotonic() - t0 > 60:
                    lock.close()
                    held = False
                if "openyam-bench server:" in log.read_text(errors="replace"):
                    up = True
                    break
                if self.proc.poll() is not None:
                    break
            if held:
                lock.close()
            if up:
                return True
            self.stop()
            print(f"[:{self.port}] server did not come up (try {k + 1})", flush=True)
        return False

    def stop(self) -> None:
        if self.proc is None:
            return
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.proc.wait(timeout=30)
        self.proc = None
        if self.piddir is not None:
            (self.piddir / f"{self.port}.pid").unlink(missing_ok=True)


GEN_ROOT = Path("learning/eval/_gen")  # relative to REPO; box.sh sync keeps it, jane-hegemon masks/binds it per lane


def run_tag(out: Path | str) -> str:
    """First 10 hex of sha256(realpath(--out)): unique per run dir, stable for every batch process sharing that dir
    (--reverse joiners, resumes)."""
    return hashlib.sha256(os.path.realpath(os.path.expanduser(str(out))).encode()).hexdigest()[:10]


def gen_dir(out: Path | str, cond: str) -> Path:
    """The run's generated-stage dir, relative to REPO: learning/eval/_gen/<out.name>/<run_tag(out)>/<cond>.
    The top dir stays <out.name> (a jane-hegemon lineage lane's name: its cellpkg cleanup removes _gen/<lane>, its
    epsandbox binds _gen/<lane> only); the run tag keeps two runs whose --out dirs share a basename (two worktree
    bundles, one lab tree, the same task + condition + seed at once) from writing, and loading, the same stage file."""
    return GEN_ROOT / Path(out).name / run_tag(out) / cond


def server_for(s: dict, out: Path, task) -> tuple[str, dict]:
    """Stage + env of the episode's server. Hold-out entries: praxis-data's randomize.server_spec(params, out_dir,
    overrides) writes the per-episode DR stage (cart, dish, boat, ball mass/friction, lights) inside the repo tree, for
    every task in randomize.TASKS (T1 + T2 P1/P2/P7 + T3 P4b/P4c/P5/P6; env from the params' server.env, e.g. T3's
    LAB_START_Q, over the task's server_env);
    a chaos scenario may add server_overrides(params). Else the task's default stage."""
    params = s.get("params")
    if params is None:
        return task.stage, dict(task.server_env)
    rz = T.randomizer()
    if rz is None or not hasattr(rz, "server_spec"):
        srv = params.get("server") or {}
        return srv.get("stage") or task.stage, {**task.server_env, **(srv.get("env") or {})}
    overrides = None
    if s.get("chaos"):
        from .episode import load_chaos

        sc = load_chaos(s["chaos"], task=s["task"])
        if hasattr(sc, "server_overrides"):
            overrides = sc.server_overrides(params)
    cond = ((s.get("chaos") or {}).get("name") or "nominal").replace(":", "_")
    gen = gen_dir(out, cond)
    (REPO / gen).mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    try:
        os.chdir(REPO)
        sp = getattr(task, "server_spec", rz.server_spec)(params, out_dir=str(gen), overrides=overrides)  # a task may write its own stage (learning/arch tasks_ext)
        stage = sp["stage"]
        if s.get("chaos") and hasattr(sc, "stage_layer"):  # chaos v2: extra prims (the chaos hand, occluders, lamps)
            stage = sc.stage_layer(stage, params, out_dir=str(gen)) or stage  # a stage that sublayers the episode stage
    finally:
        os.chdir(cwd)
    return stage, {**task.server_env, **(sp.get("env") or {})}


def run_one(s: dict, port: int, out: Path, timeout_s: int) -> dict | None:
    d = ep_dir(out, s)
    d.mkdir(parents=True, exist_ok=True)
    task = T.get(s["task"])
    stage, env = server_for(s, out, task)
    timeout_s = max(int(timeout_s), int(task.episode_timeout_s or 0))  # T2 / T3: the recorder's per-task cap (tasks.py)
    n_infra = 0
    for attempt in range(SETUP_ATTEMPTS):
        if n_infra >= 2:
            break
        server = Server(port, d, out / "servers")
        if not server.start(stage, env, server_timeout_s=max(7200, timeout_s + 600)):
            row = {"task": s["task"], "policy": s["policy"], "seed": s["seed"], "valid": False, "invalid_reason": "infra: server did not start"}
            n_infra += 1
            continue
        spec = {**s, "target": f"ws://127.0.0.1:{port}", "out": str(d), "stage": stage, "server_env": env, "server_script": server.script}
        (d / "spec.json").write_text(json.dumps(spec, indent=1, default=str))
        try:
            with open(d / "episode.log", "w") as f:
                subprocess.run(["timeout", str(timeout_s), sys.executable, "-m", "learning.eval.episode", "--spec", str(d / "spec.json")],
                               stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=REPO, timeout=timeout_s + 60)
        except subprocess.TimeoutExpired:
            pass
        finally:
            server.stop()
        rp = d / "result.json"
        if rp.exists():
            row = json.loads(rp.read_text())
            why = row.get("invalid_reason") or ""
            if row.get("valid") or not ("infra" in why or why.startswith(SETUP_RETRY)):
                return row
            if why.startswith(SETUP_RETRY):  # BAKEOFF A7: a policy-free setup step failed (chaos v2 restart pre-roll)
                row.setdefault("setup_attempts", []).append(why)
                rp.rename(d / f"result_setup_{attempt}.json")
                if attempt + 1 >= SETUP_ATTEMPTS:
                    row["invalid_reason"] = f"setup: failed {SETUP_ATTEMPTS} times ({why})"
                    rp.with_name(f"result_setup_{attempt}.json").rename(rp)
                    rp.write_text(json.dumps(row, indent=1, default=str))
                    return row
                continue
            # BAKEOFF A3: a first sim blow-up always gets its re-run (the second is scored), whatever infra came before
            if not (row.get("sim_blowup") and "sim_blowup" in why):
                n_infra += 1
            rp.rename(d / f"result_infra_{attempt}.json")
        else:
            log_tail = (d / "episode.log").read_text(errors="replace")[-20000:] if (d / "episode.log").exists() else ""
            infra = any(k in log_tail for k in ("Connection refused", "ConnectionClosed", "URLError", "ConnectionResetError"))
            row = {"task": s["task"], "policy": s["policy"], "seed": s["seed"], "valid": False,
                   "invalid_reason": ("infra: crash on a lost connection (bridge/server)" if infra else "no result (timeout or crash)")}
            n_infra += 1
            if infra:
                (d / "episode.log").rename(d / f"episode_infra_{attempt}.log")
                time.sleep(60)  # e.g. the Praxis bridge restarting
    (d / "result.json").write_text(json.dumps(row, indent=1, default=float))
    return row


def run_chain(e: dict, port: int, out: Path, timeout_s: int) -> dict:
    """A lab-day chain (learning/eval/labday.py): steps in order, each a fresh server + episode; the next step's params get
    the carried state; the chain stops at the first failed step (later steps 'not reached')."""
    from . import labday as LD

    prev_row = prev_params = None
    done = []
    for k, st in enumerate(e["steps"]):
        params, carry = st["params"], None
        if k > 0:
            if not prev_row or not RF.success(prev_row):  # BAKEOFF A8: the referee's GT rule, the same for every policy
                break
            params, carry = LD.carry_params(e["steps"][k - 1]["task"], st["task"], prev_row, params, prev_params)
            if not carry.get("ok", True):  # the carried object is not where the hand-off needs it: the chain ends here
                done.append({"step": k, "task": st["task"], "not_reached": f"hand-off: {carry.get('check')}"})
                break
        s = {"task": st["task"], "policy": e["policy"], "seed": e["chain_seed"], "holdout_index": None, "params": params, "chaos": None,
             "video": e.get("video", True), "round": e.get("round"), "hooks": ["learning.eval.labday:make_hook", *(e.get("extra_hooks") or [])], "suite": "labday",
             "labday": {"chain": e["chain"], "chain_seed": e["chain_seed"], "step": k, "steps": [x["task"] for x in e["steps"]], "carry_in": carry}}
        for key in ("vla", "praxis", "horizon_s", "dev"):
            if e.get(key) is not None:
                s[key] = e[key]
        for key, v in (e.get("step_extra") or {}).items():  # settings of the extra hooks (e.g. vla-data's labday_rec), never the harness's own keys
            s.setdefault(key, v)
        d = ep_dir(out, s)
        rp = d / "result.json"
        row = json.loads(rp.read_text()) if rp.exists() else run_one(s, port, out, timeout_s)
        done.append({"step": k, "task": st["task"], "success": RF.success(row or {}), "valid": (row or {}).get("valid"),
                     "self_check_miss": RF.self_check_miss(row or {})})
        if not (row or {}).get("valid", False):
            break  # infra: the chain is incomplete (re-run resumes from here)
        prev_row, prev_params = row, params
    return {"task": e["task"], "policy": e["policy"], "seed": e["chain_seed"], "chain": e["chain"], "steps_done": done,
            "valid": all(x.get("valid") for x in done if "not_reached" not in x),
            "success": len(done) == len(e["steps"]) and all(x.get("success") for x in done)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--port0", type=int, default=8790)
    ap.add_argument("--episode-timeout", type=int, default=3600)
    ap.add_argument("--reverse", action="store_true", help="take the plan from the end (a 2nd process joining a running batch)")
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads(Path(a.plan).read_text())
    eps = plan["episodes"]
    for s in eps:  # hold-out discipline: eval seeds come from the reserved range only (praxis-data's rule)
        if s.get("params") is not None and int(s["seed"]) < 900000 and not s.get("dev"):  # T2/T3 dev seeds carry params
            raise SystemExit(f"seed {s['seed']} is not a hold-out seed (>= 900000)")
    q: queue.Queue = queue.Queue()
    def finished(s) -> bool:  # resumable: a valid row or a real (non-infra) invalid row counts as done
        rp = ep_dir(out, s) / "result.json"
        if not rp.exists():
            return False
        r = json.loads(rp.read_text())
        why = r.get("invalid_reason") or ""
        sim_err = "RemoteError('[internal]" in (r.get("error") or "")  # the sim server's own error (rows from before 09:50Z Nov 14)
        if r.get("valid") or not (why.startswith(("infra", "no result", "server did not start", "batch error")) or sim_err):
            return True
        rp.rename(rp.with_name(f"result_retry_{int(time.time())}.json"))
        return False

    todo = [s for s in eps if not finished(s)]
    for s in (reversed(todo) if a.reverse else todo):
        q.put(s)
    lock = threading.Lock()
    done = {"n": len(eps) - len(todo), "total": len(eps), "started": time.time()}

    def lane(port: int) -> None:
        while True:
            try:
                s = q.get_nowait()
            except queue.Empty:
                return
            t0 = time.monotonic()
            try:
                if s.get("chain"):  # lab day: claim the chain's dir, run its steps in order
                    cd = out / "labday" / s["chain"] / f"chain_{s['policy']}_{(s.get('vla') or {}).get('checkpoint', '')}_s{s['chain_seed']}"
                    if (cd / "chain.json").exists() or not claim(cd):
                        continue
                    row = run_chain(s, port, out, a.episode_timeout)
                    (cd / "chain.json").write_text(json.dumps(row, indent=1, default=float))
                else:
                    if not claim(ep_dir(out, s)):
                        continue
                    row = run_one(s, port, out, a.episode_timeout)
            except Exception as e:  # noqa: BLE001 - one broken episode must not kill the lane
                import traceback

                row = {"task": s["task"], "policy": s["policy"], "seed": s["seed"], "valid": False,
                       "invalid_reason": f"batch error: {e!r}", "traceback": traceback.format_exc()[-3000:]}
                d = ep_dir(out, s)
                d.mkdir(parents=True, exist_ok=True)
                (d / "result.json").write_text(json.dumps(row, indent=1, default=float))
            with lock:
                done["n"] += 1
                with open(out / "rows.jsonl", "a") as f:
                    f.write(json.dumps(row, default=float) + "\n")
                (out / "status.json").write_text(json.dumps({**done, "updated": time.time()}))
                print(f"[:{port}] {done['n']}/{done['total']} {s['task']} {s['policy']} s{s['seed']} "
                      f"{(s.get('chaos') or {}).get('name') or 'nominal'}: success={row.get('success')} mode={row.get('failure_mode')} "
                      f"valid={row.get('valid')} ({time.monotonic() - t0:.0f} s)", flush=True)

    th = [threading.Thread(target=lane, args=(a.port0 + i,), daemon=True) for i in range(a.lanes)]
    for i, t in enumerate(th):
        t.start()
        time.sleep(20 * (i > 0))  # stagger the first Isaac starts (parse + shader load contend)
    for t in th:
        t.join()
    rows = [json.loads((ep_dir(out, s) / "result.json").read_text()) for s in eps if (ep_dir(out, s) / "result.json").exists()]
    cells = stats.aggregate(rows)
    (out / "summary.json").write_text(json.dumps({"cells": cells, "rows": len(rows)}, indent=1, default=float))
    (out / "summary.md").write_text(stats.markdown(cells))
    print(stats.markdown(cells), flush=True)
    print("BATCH DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
