"""Warm a box's shader cache for particle scenes (jane-hegemon D99 Era 2, build stream E), before its first particle
episode. A fresh box compiling the particle looks' MDL in the lab server took ~4.5 min on its first boot (8-12 s after).

    python robots/tools/particle_warm.py --out runs/warm/particles-<commit> [--stage S] [--port 8799]

1. Exports the particle cases' layers with tools/isaac/era2_particles/probe.py --export-layer (liquid: free cup +
   beaker, OmniGlass water and glass; powder: dish, scoop, weigh boat), once per --out dir.
2. Boots the lanes' server (learning/eval/serve_eval.py, LAB_GPU=1) on S (default the lab's carton stage) with those
   layers on top, reads every bench camera twice (eval.read_cams) and world.particles once, then stops that server
   (its own process group, by pid).
Prints WARM=<json> (boot_s, cams, particles n). Exit 0 when the server came up and the cameras were read.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "tools" / "isaac" / "era2_particles" / "probe.py"
CASES = (("liquid", ["--robot", "--no-iso"]), ("powder", []))


def _export(out: Path, timeout: int) -> list[Path]:
    lays = []
    for case, extra in CASES:
        lay = out / "layers" / f"{case}.usda"
        if not lay.exists():
            lay.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["timeout", str(timeout), sys.executable, "-u", str(PROBE), "--case", case, *extra, "--seconds", "1",
                            "--out", str(out / f"probe_{case}"), "--export-layer", str(lay)], cwd=ROOT, check=True,
                           stdin=subprocess.DEVNULL, stdout=open(out / f"probe_{case}.log", "w"), stderr=subprocess.STDOUT)
        lays.append(lay)
    return lays


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default=str(ROOT / "robots" / "stages" / "lab_carton.usda"))
    ap.add_argument("--port", type=int, default=8799)
    ap.add_argument("--boot-timeout", type=int, default=900)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rep: dict = {"stage": a.stage}
    t0 = time.time()
    lays = _export(out, 600)
    rep["export_s"] = round(time.time() - t0, 1)
    base = Path(a.stage).resolve()
    text = base.read_text()
    m = re.search(r"subLayers = \[", text)
    sub = "".join(f"\n        @{p.resolve()}@," for p in lays)
    if m:
        text = text[:m.end()] + sub + text[m.end():]
    else:   # no sublayers yet: add the list to the layer metadata
        text = text.replace("(\n", "(\n    subLayers = [" + sub + "\n    ]\n", 1)
    stage = base.parent / f".particle_warm_{os.getpid()}.usda"   # beside the base stage: its relative paths resolve
    stage.write_text(text)
    env = dict(os.environ, LAB_GPU="1")
    log = out / "server.log"
    t1 = time.time()
    proc = subprocess.Popen(["timeout", str(a.boot_timeout + 300), sys.executable, "-u", str(ROOT / "learning" / "eval" / "serve_eval.py"),
                             "serve", "--backend", "isaac", "--port", str(a.port), "--stage", str(stage), "--rosbridge-port", "0",
                             "--no-teleop"], stdout=open(log, "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                            start_new_session=True, cwd=ROOT)
    ok = False
    try:
        while time.time() - t1 < a.boot_timeout:
            time.sleep(1)
            if "openyam-bench server:" in log.read_text(errors="replace"):
                break
            if proc.poll() is not None:
                raise RuntimeError("server exited: " + log.read_text(errors="replace")[-1500:])
        else:
            raise RuntimeError("server did not come up in time")
        rep["boot_s"] = round(time.time() - t1, 1)
        import openyam_bench as yam

        bench = yam.connect(f"ws://127.0.0.1:{a.port}", timeout=180)
        cams = list(bench.cameras.names)
        t2 = time.time()
        for _ in range(2):
            bench._l.run(bench.aio._t.request("eval.read_cams", names=cams, mode="flush", flush=2))
        rep["cams"] = cams
        rep["cams_s"] = round(time.time() - t2, 1)
        wp = bench._l.run(bench.aio._t.request("world.particles"))
        rep["particles"] = {"n": wp.get("n"), "mass_g": wp.get("mass_g"), "floor": wp.get("floor")}
        bench.close()
        ok = True
    except Exception as e:  # noqa: BLE001
        rep["error"] = repr(e)[:1500]
    finally:
        try:
            os.killpg(proc.pid, 15)
        except Exception:  # noqa: BLE001
            pass
        try:
            proc.wait(60)
        except Exception:  # noqa: BLE001
            pass
        stage.unlink(missing_ok=True)
    rep["total_s"] = round(time.time() - t0, 1)
    rep["ok"] = ok
    (out / "warm.json").write_text(json.dumps(rep, indent=1, default=str))
    print("WARM=" + json.dumps(rep, default=str), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
