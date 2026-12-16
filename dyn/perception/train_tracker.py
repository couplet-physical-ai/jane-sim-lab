"""Tiny TrackNet-style heatmap CNN (3 stacked frames in, one heatmap out at input resolution), trained on synthetic
renders; evaluated on HELD-OUT renders (a different seed): detection rate, pixel error (median / p90) binned by blur
length, false-positive rate on ball-absent frames, and the 3-D error this pixel error gives through the two-camera
apparatus (interface.py). Writes runs/<name>/{tracker.pt, eval.json, curve.csv, manifest.json}.

  python train_tracker.py --minutes 7 --threads 3 --n_train 6000 --n_test 1000 --name cpu-smoke
"""
import argparse, hashlib, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from synth import make_set, heat_target
from interface import heat_peak, apparatus_projections, project, triangulate


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class HeatNet(nn.Module):
    def __init__(self, c=(16, 32, 64)):
        super().__init__()
        self.e1, self.e2, self.e3 = block(9, c[0]), block(c[0], c[1]), block(c[1], c[2])
        self.d2, self.d1 = block(c[2] + c[1], c[1]), block(c[1] + c[0], c[0])
        self.out = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        x1 = self.e1(x)
        x2 = self.e2(F.max_pool2d(x1, 2))
        x3 = self.e3(F.max_pool2d(x2, 2))
        y = self.d2(torch.cat([F.interpolate(x3, scale_factor=2), x2], 1))
        y = self.d1(torch.cat([F.interpolate(y, scale_factor=2), x1], 1))
        return self.out(y).squeeze(1)


def evaluate(net, X, Y, device, thr=0.5, bs=64):
    net.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = torch.as_tensor(X[i:i + bs], device=device).float() / 255.0
            preds.append(torch.sigmoid(net(x)).cpu().numpy())
    net.train()
    Hm = np.concatenate(preds)
    err, det, blur, fp = [], [], [], []
    covs = []
    for h, y in zip(Hm, Y):
        pk = heat_peak(h, thr)
        if y[2] > 0.5:
            det.append(pk is not None)
            blur.append(y[3])
            if pk is not None:
                e = float(np.hypot(pk[0] - y[0], pk[1] - y[1]))
                err.append(e)
                covs.append(np.sqrt(np.trace(pk[2]) / 2))
            else:
                err.append(np.nan)
        else:
            fp.append(pk is not None)
    err, det, blur = np.array(err), np.array(det), np.array(blur)
    out = {"n_visible": int(len(det)), "detect_rate": round(float(det.mean()), 4),
           "px_err_median": round(float(np.nanmedian(err)), 3), "px_err_p90": round(float(np.nanpercentile(err, 90)), 3),
           "px_err_mean": round(float(np.nanmean(err)), 3), "n_absent": int(len(fp)),
           "false_pos_rate": round(float(np.mean(fp)), 4) if fp else None,
           "reported_sigma_px_median": round(float(np.median(covs)), 3) if covs else None, "by_blur_px": {}}
    for lo, hi in [(0, 3), (3, 6), (6, 9), (9, 13)]:
        m = (blur >= lo) & (blur < hi)
        if m.sum():
            out["by_blur_px"][f"{lo}-{hi}"] = {"n": int(m.sum()), "detect_rate": round(float(det[m].mean()), 4),
                                               "px_err_median": round(float(np.nanmedian(err[m])), 3)
                                               if np.isfinite(err[m]).any() else None}
    return out


def err3d(px_sigma_640, n=2000, seed=7):
    """3-D error through the apparatus for a given per-view pixel error (at 640 x 480)."""
    rng = np.random.default_rng(seed)
    P = apparatus_projections()
    errs = []
    for _ in range(n):
        X = np.array([rng.uniform(0.25, 0.9), rng.uniform(-0.3, 0.3), rng.uniform(0.1, 0.6)])
        uv = [project(p, X) + rng.normal(0, px_sigma_640, 2) for p in P]
        c = np.eye(2) * px_sigma_640 ** 2
        Xh, _ = triangulate(P[0], P[1], uv[0], uv[1], c, c)
        errs.append(np.linalg.norm(Xh - X))
    e = np.array(errs) * 1000
    return {"px_sigma_640": round(px_sigma_640, 3), "err3d_mm_median": round(float(np.median(e)), 2),
            "err3d_mm_p90": round(float(np.percentile(e, 90)), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=7)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--n_train", type=int, default=6000)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--H", type=int, default=96)
    ap.add_argument("--W", type=int, default=128)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--name", default="cpu-smoke")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", a.name)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    Xtr, Ytr = make_set(1, a.n_train, a.H, a.W)
    Xte, Yte = make_set(999, a.n_test, a.H, a.W)               # held-out renders: a different seed stream
    t_gen = time.time() - t0
    print(f"generated {a.n_train}+{a.n_test} in {t_gen:.0f}s", flush=True)
    net = HeatNet().to(a.device)
    nparam = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    log = open(os.path.join(out, "curve.csv"), "w")
    log.write("step,wall_s,loss,val_detect,val_px_med\n")
    step, t1 = 0, time.time()
    rng = np.random.default_rng(3)
    while time.time() - t1 < a.minutes * 60:
        idx = rng.integers(0, a.n_train, a.bs)
        x = torch.as_tensor(Xtr[idx], device=a.device).float() / 255.0
        yt = torch.as_tensor(heat_target(Ytr[idx], a.H, a.W), device=a.device)
        logit = net(x)
        loss = (F.binary_cross_entropy_with_logits(logit, yt, reduction="none") * (1 + 100 * yt)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        if step % 200 == 0:
            ev = evaluate(net, Xte[:200], Yte[:200], a.device)
            log.write(f"{step},{time.time() - t1:.0f},{loss.item():.5f},{ev['detect_rate']},{ev['px_err_median']}\n")
            log.flush()
            print(f"step {step} {time.time() - t1:.0f}s loss {loss.item():.4f} val200 detect {ev['detect_rate']} "
                  f"px_med {ev['px_err_median']}", flush=True)
    log.close()
    ev = evaluate(net, Xte, Yte, a.device)
    # the 3-D error this pixel error gives through the 640 x 480 apparatus (the CNN ran at W px wide)
    scale = 640.0 / a.W
    ev["err3d_via_apparatus"] = err3d(max(ev["px_err_median"], 0.05) * scale)
    ev.update({"train_steps": step, "train_minutes": a.minutes, "params": nparam, "gen_s": round(t_gen, 1),
               "input": [9, a.H, a.W], "device": a.device})
    wpath = os.path.join(out, "tracker.pt")
    torch.save(net.state_dict(), wpath)
    ev["sha256"] = hashlib.sha256(open(wpath, "rb").read()).hexdigest()
    json.dump(ev, open(os.path.join(out, "eval.json"), "w"), indent=1)
    print("EVAL", json.dumps(ev))


if __name__ == "__main__":
    main()
