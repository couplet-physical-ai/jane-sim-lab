"""DAgger from a compiled reflex teacher (teach.py), episodes in a process pool, student = NumPy MLP on ABI v1.

  python teach/run_dagger.py --task hard --teacher_mode tracker --rounds 4 --eps 200 --out runs_teach/hard-tracker-s0
Round 0: the teacher acts (behaviour cloning data); rounds 1..R: the student acts, the teacher labels in shadow
(plus a share `--beta` of teacher-acted episodes). Each round: aggregate, retrain from scratch, export weights.
Training seeds 5000+ (disjoint from the acceptance seeds 0-99 and the held-out 1000-1099). Eval: tools in eval_teach.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teach as TE   # noqa: E402

_C = {}


def _get(key, fn):
    if key not in _C:
        _C[key] = fn()
    return _C[key]


def episode(a):
    task, seed, lat, student, tmode, record = a
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    tk = _get(("task", task), lambda: TE.make_task(task))
    sig = TE.PERFECT.sigma_m if tmode == "privileged" else TE.PROFILES["nominal"].sigma_m
    teacher = _get(("teacher", task, lat, tmode), lambda: TE.make_compiled(task, lat, sig)) if tmode != "none" else None
    actor = None
    if student:
        net = _get(("net", student), lambda: TE.NumpyMLP.load(student))
        actor = TE.LearnedCmdReflex(task, lat, net)
    res, X, Y = TE.run_episode(tk, actor, lat, seed, teacher=teacher, teacher_mode=tmode, record=record)
    for k in ("cmd_log", "obs_log"):
        res.pop(k, None)
    return res, X, Y


def train(X, Y, hidden=(256, 256), epochs=30, lr=1e-3, bs=4096, seed=0, device="cpu", log=None, w=None):
    py = os.environ.get("JH_TRAIN_PY")
    if py and "--train_only" not in sys.argv:   # train in another interpreter with CUDA torch (the box's trainer venv); data and weights via npz files
        import subprocess, tempfile
        tmp = Path(os.environ.get("JH_TRAIN_TMP", tempfile.gettempdir()))
        np.savez(tmp / "t3_train_in.npz", X=X, Y=Y, w=np.ones(Y.shape[1]) if w is None else np.asarray(w))
        subprocess.run([py, __file__, "--train_only", str(tmp / "t3_train_in.npz"), str(tmp / "t3_train_out.npz"),
                        "--hidden", ",".join(map(str, hidden)), "--epochs", str(epochs), "--seed", str(seed),
                        "--out", str(tmp)], check=True)
        z = np.load(tmp / "t3_train_out.npz")
        W = {k: z[k] for k in z.files if k != "mse"}
        W["n"] = int(W["n"])
        return W, float(z["mse"])
    rem = os.environ.get("JH_TRAIN_REMOTE")
    if rem and "--train_only" not in sys.argv:   # train on a GPU box over ssh (scp data in, weights out); bounded
        import subprocess, tempfile
        tmp = Path(os.environ.get("JH_TRAIN_TMP", tempfile.gettempdir()))
        fin, fout = tmp / "t3_train_in.npz", tmp / "t3_train_out.npz"
        np.savez(fin, X=X.astype(np.float32), Y=Y.astype(np.float32), w=np.ones(Y.shape[1]) if w is None else np.asarray(w))
        sshF = ["-F", os.environ.get("JH_SSH_CONFIG", os.path.expanduser("~/.ssh/config"))]
        tag = tmp.name
        subprocess.run(["timeout", "300", "ssh", *sshF, rem, f"mkdir -p ~/t3train/{tag}"], check=True)
        subprocess.run(["timeout", "600", "scp", "-q", *sshF, str(fin), f"{rem}:t3train/{tag}/in.npz"], check=True)
        subprocess.run(["timeout", "1500", "ssh", *sshF, rem,
                        f"cd ~/t3rt && JH_RUNTIME=$HOME/t3rt/runtime JH_TRAIN_CUDA=1 timeout 1400 ~/dyn-train/venv/bin/python teach/run_dagger.py "
                        f"--train_only ~/t3train/{tag}/in.npz ~/t3train/{tag}/out.npz --hidden {','.join(map(str, hidden))} "
                        f"--epochs {epochs} --seed {seed} --out /tmp"], check=True)
        subprocess.run(["timeout", "300", "scp", "-q", *sshF, f"{rem}:t3train/{tag}/out.npz", str(fout)], check=True)
        z = np.load(fout)
        W = {k: z[k] for k in z.files if k != "mse"}
        W["n"] = int(W["n"])
        return W, float(z["mse"])
    import torch
    if torch.cuda.is_available() and os.environ.get("JH_TRAIN_CUDA", "1") == "1":
        device = "cuda"
    torch.manual_seed(seed)
    torch.set_num_threads(int(os.environ.get("JH_TORCH_THREADS", "4")))
    xm, xs = X.mean(0), X.std(0) + 1e-3
    ym, ys = Y.mean(0), Y.std(0) + 1e-3
    Xn = torch.as_tensor((X - xm) / xs, dtype=torch.float32, device=device)
    Yn = torch.as_tensor((Y - ym) / ys, dtype=torch.float32, device=device)
    layers, d = [], X.shape[1]
    for h in hidden:
        layers += [torch.nn.Linear(d, h), torch.nn.Tanh()]
        d = h
    layers.append(torch.nn.Linear(d, Y.shape[1]))
    net = torch.nn.Sequential(*layers).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    wt = (torch.ones(Y.shape[1]) if w is None else torch.as_tensor(np.asarray(w, np.float32))).to(device)
    n = len(Xn)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * ((n + bs - 1) // bs))
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        tot = 0.0
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            loss = (((net(Xn[b]) - Yn[b]) ** 2) * wt).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(b)
        if log and (ep % 10 == 0 or ep == epochs - 1):
            log(f"  epoch {ep} mse {tot / n:.4f}")
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    out = {f"W{i}": l.weight.detach().cpu().numpy().T.astype(np.float64) for i, l in enumerate(lin)}
    out.update({f"b{i}": l.bias.detach().cpu().numpy().astype(np.float64) for i, l in enumerate(lin)})
    out.update(n=len(lin), xm=xm.astype(np.float64), xs=xs.astype(np.float64), ym=ym.astype(np.float64),
               ys=ys.astype(np.float64))
    return out, tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="hard")
    ap.add_argument("--teacher_mode", default="tracker")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--eps", type=int, default=200)
    ap.add_argument("--eps0", type=int, default=0, help="round-0 (teacher-acted) episodes (0 = --eps)")
    ap.add_argument("--beta", type=float, default=0.2)
    ap.add_argument("--lats", default="0,0.005,0.01,0.02")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", default="256,256")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed0", type=int, default=5000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max_s", type=float, default=0.0, help="stop before a new round after this many seconds")
    ap.add_argument("--train_only", nargs=2, default=None, help="in.npz out.npz: train only (subprocess path)")
    ap.add_argument("--loss_w", default="1,1,1", help="loss weight of q, dq, tau_ff outputs (gripper 1)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.train_only:
        os.environ.pop("JH_TRAIN_PY", None)   # never recurse (01:37Z Dec 2: an inherited JH_TRAIN_PY re-spawned this path)
        z = np.load(a.train_only[0])
        W, mse = train(z["X"], z["Y"], tuple(int(h) for h in a.hidden.split(",")), a.epochs, seed=a.seed, w=z["w"])
        np.savez(a.train_only[1], mse=mse, **W)
        return
    lw = [float(x) for x in a.loss_w.split(",")]
    wvec = np.r_[np.full(6, lw[0]), np.full(6, lw[1]), np.full(6, lw[2]), 1.0]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a")

    def log(s):
        line = f"{time.strftime('%H:%M:%SZ', time.gmtime())} {s}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()
    lats = [float(x) for x in a.lats.split(",")]
    rng = np.random.default_rng(a.seed)
    hidden = tuple(int(h) for h in a.hidden.split(","))
    Xs, Ys = [], []
    nxt = a.seed0 + 100_000 * a.seed
    man = dict(task=a.task, teacher_mode=a.teacher_mode, teacher=None, rounds=[], args=vars(a))
    student = None
    r0 = 0
    ck = out / "agg.npz"
    if a.resume and ck.exists() and (out / "manifest.json").exists():
        z = np.load(ck)
        Xs, Ys = [z["X"]], [z["Y"]]
        man = json.load(open(out / "manifest.json"))
        r0 = len(man["rounds"])
        student = out / f"student_r{r0 - 1}.npz"
        nxt = int(z["nxt"])
        rng = np.random.default_rng(a.seed + 1000 * r0)
        log(f"resume at round {r0}, data {len(Xs[0])} ticks")
    t_start = time.time()
    with Pool(a.procs) as pool:
        for r in range(r0, a.rounds + 1):
            if a.max_s and time.time() - t_start > a.max_s:
                log(f"stopping before round {r} (budget {a.max_s} s); rerun with --resume")
                return
            n = (a.eps0 or a.eps) if r == 0 else a.eps
            jobs = []
            for i in range(n):
                lat = float(rng.choice(lats))
                use_student = (r > 0) and (rng.random() >= a.beta)
                jobs.append((a.task, nxt, lat, str(student) if use_student else None, a.teacher_mode, True))
                nxt += 1
            t0 = time.time()
            res = pool.map(episode, jobs, chunksize=1)
            succ_s = [x[0]["success"] for x, j in zip(res, jobs) if j[3]]
            succ_t = [x[0]["success"] for x, j in zip(res, jobs) if not j[3]]
            man["teacher"] = res[0][0].get("reflex")
            for (rr, X, Y) in res:
                Xs.append(X)
                Ys.append(Y)
            X, Y = np.concatenate(Xs), np.concatenate(Ys)
            keep = np.all(np.isfinite(X), 1) & np.all(np.isfinite(Y), 1)
            X, Y = X[keep], Y[keep]
            log(f"round {r}: {n} eps in {time.time() - t0:.0f}s, student-acted {len(succ_s)} success "
                f"{np.mean(succ_s) if succ_s else float('nan'):.3f}, teacher-acted {len(succ_t)} success "
                f"{np.mean(succ_t) if succ_t else float('nan'):.3f}; data {len(X)} ticks")
            t1 = time.time()
            W, mse = train(X, Y, hidden, a.epochs, seed=a.seed + r, log=log, w=wvec)
            path = out / f"student_r{r}.npz"
            np.savez(path, **W)
            student = path
            man["rounds"].append(dict(round=r, eps=n, student_eps=len(succ_s),
                                      student_success=float(np.mean(succ_s)) if succ_s else None,
                                      teacher_eps=len(succ_t), teacher_success=float(np.mean(succ_t)) if succ_t else None,
                                      ticks=int(len(X)), mse=round(mse, 5), train_s=round(time.time() - t1, 1)))
            json.dump(man, open(out / "manifest.json", "w"), indent=1)
            np.savez(ck, X=X, Y=Y, nxt=nxt)
            log(f"  trained r{r} mse {mse:.4f} in {time.time() - t1:.0f}s -> {path.name}")
    import hashlib
    man["final"] = str(student)
    man["sha256"] = hashlib.sha256(open(student, "rb").read()).hexdigest()
    json.dump(man, open(out / "manifest.json", "w"), indent=1)


if __name__ == "__main__":
    main()
