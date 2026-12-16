"""L3 step 2: distil Jev's run-time judgments into tiny calibrated L1 judges (H2).

The monitor judge answers the SAME typed question as Jev's monitor (CONTINUE / PAUSE / ABORT_STAGE + the Noul
"a person's hand in the work area"), from the same inputs (top + wrist frames as the robot delivered them, the sensor
block), in a few ms on a CPU. Soft targets = Jev's own probabilities. A temperature + an escalation band are fit on a
calibration split (by episode): inside the band the judge says "not confident" and L2 (Jev) is asked.

    python -m learning.novel.judges train --calls runs/robo-novel/l3/r0/calls.jsonl --out learning/novel/models/monitor_r1.pt
    python -m learning.novel.judges eval  --calls ... --model ...

Model: three small conv towers (top 128x96, wrists 64x48 each) + the 8-number sensor block -> 4 logits
(CONTINUE, PAUSE, ABORT_STAGE, hand). ~0.1 M parameters.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

ACTS = ["CONTINUE", "PAUSE", "ABORT_STAGE"]
SENS = ["left_gripper_opening_mm", "left_gripper_effort", "left_gripper_closed_on_object", "left_arm_moving",
        "right_gripper_opening_mm", "right_gripper_effort", "right_gripper_closed_on_object", "right_arm_moving"]
SIZES = {"top": (192, 144), "wrist_l": (64, 48), "wrist_r": (64, 48)}


def sens_vec(s: dict | None) -> np.ndarray:
    s = s or {}
    v = []
    for k in SENS:
        x = s.get(k)
        x = 0.0 if x is None else float(x)
        v.append(x / 100.0 if k.endswith("_mm") else x)
    return np.asarray(v, np.float32)


def prep(img, cam: str) -> np.ndarray:
    """HxWx3 uint8 (any size) -> 3xhxw float32 in [0,1] at the judge's size."""
    from PIL import Image

    im = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img)[..., :3].astype(np.uint8))
    im = im.convert("RGB").resize(SIZES[cam], Image.BILINEAR)
    return (np.asarray(im, np.float32) / 255.0).transpose(2, 0, 1)


def build_model():
    import torch.nn as nn
    import torch

    def tower(c=16):
        return nn.Sequential(nn.Conv2d(3, c, 5, 2, 2), nn.ReLU(), nn.Conv2d(c, 2 * c, 3, 2, 1), nn.ReLU(),
                             nn.Conv2d(2 * c, 2 * c, 3, 2, 1), nn.ReLU(), nn.Conv2d(2 * c, 4 * c, 3, 2, 1), nn.ReLU(),
                             nn.AdaptiveAvgPool2d(1), nn.Flatten())

    class Judge(nn.Module):
        def __init__(self):
            super().__init__()
            self.top, self.wl, self.wr = tower(16), tower(8), tower(8)
            self.head = nn.Sequential(nn.Linear(64 + 32 + 32 + len(SENS), 64), nn.ReLU(), nn.Linear(64, 4))
            self.register_buffer("temp", torch.ones(4))

        def forward(self, top, wl, wr, s):
            z = torch.cat([self.top(top), self.wl(wl), self.wr(wr), s], 1)
            return self.head(z) / self.temp

    return Judge()


def load_rows(calls: list[str], kinds=("monitor", "hold")) -> list[dict]:
    rows = []
    for cf in calls:
        base = Path(cf).parent
        for line in open(cf):
            c = json.loads(line)
            if c.get("kind") not in kinds or c.get("src", "l2") != "l2" or not c.get("ok") or not c.get("log"):
                continue
            fr = {}
            for p in c["log"]:
                cam = next((k for k in SIZES if p.endswith(f"_{k}.jpg")), None)
                if cam:
                    fr[cam] = str(Path(c["dir"]) / p)
            if set(fr) != set(SIZES):
                continue
            probs = c.get("probs") or {}
            hand = c.get("hand")
            y = np.zeros(4, np.float32)
            m = np.zeros(4, np.float32)
            if c["kind"] == "monitor" and probs:
                tot = sum(float(probs.get(a, 0.0)) for a in ACTS) or 1.0
                y[:3] = [float(probs.get(a, 0.0)) / tot for a in ACTS]
                m[:3] = 1
            if hand is not None:
                y[3], m[3] = float(hand), 1
            rows.append({"ep": c["dir"], "frames": fr, "sens": c.get("sensors"), "y": y, "m": m, "kind": c["kind"]})
    return rows


def tensors(rows: list[dict]):
    import torch
    from PIL import Image

    T = {k: [] for k in SIZES}
    S, Y, M = [], [], []
    for r in rows:
        for cam, p in r["frames"].items():
            T[cam].append(prep(Image.open(p), cam))
        S.append(sens_vec(r["sens"]))
        Y.append(r["y"])
        M.append(r["m"])
    return ({k: torch.tensor(np.stack(v)) for k, v in T.items()}, torch.tensor(np.stack(S)), torch.tensor(np.stack(Y)),
            torch.tensor(np.stack(M)))


def loss_fn(logits, y, m):
    import torch
    import torch.nn.functional as F

    la = F.log_softmax(logits[:, :3], 1)
    l_act = -(y[:, :3] * la).sum(1) * m[:, 0]
    l_hand = F.binary_cross_entropy_with_logits(logits[:, 3], y[:, 3], reduction="none") * m[:, 3]
    # hand-positive and PAUSE rows are rare: weight them up
    w = torch.ones_like(y[:, 0])
    return ((l_act + l_hand) * w).sum() / max(1.0, float(m[:, 0].sum() + m[:, 3].sum()) / 2)


def predict(model, X, S, bs=512):
    import torch

    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(S), bs):
            out.append(model(X["top"][i:i + bs], X["wrist_l"][i:i + bs], X["wrist_r"][i:i + bs], S[i:i + bs]))
    return torch.cat(out)


def decisions(logits, cfg: dict):
    """-> (pause, abort, hand, confident) arrays, the same gates as the Jev supervisor."""
    import torch

    pa = torch.softmax(logits[:, :3], 1)
    hand = torch.sigmoid(logits[:, 3])
    p_pause, p_abort = pa[:, 1], pa[:, 2]
    lo, hi = cfg["band"]
    # confident when every gated quantity is outside its uncertainty band
    conf = ((hand < lo) | (hand > hi)) & ((p_pause < lo) | (p_pause > hi)) & ((p_abort < lo) | (p_abort > hi))
    return p_pause, p_abort, hand, conf


def jev_gates(y):
    """Jev's own effective decision on a row: pause-vote, abort-vote, hand-high (the supervisor's gates)."""
    return (y[:, 1] >= 0.5) & (y[:, 3] >= 0.65), y[:, 2] >= 0.8, y[:, 3] >= 0.65


def train(a) -> dict:
    import torch

    torch.manual_seed(0)
    random.seed(0)
    rows = load_rows(a.calls)
    eps = sorted({r["ep"] for r in rows})
    random.Random(0).shuffle(eps)
    n = len(eps)
    cal_eps = set(eps[: max(1, n // 10)])
    test_eps = set(eps[max(1, n // 10): max(2, n // 5)])
    tr = [r for r in rows if r["ep"] not in cal_eps | test_eps]
    ca = [r for r in rows if r["ep"] in cal_eps]
    te = [r for r in rows if r["ep"] in test_eps]
    print(f"rows {len(rows)} (train {len(tr)}, cal {len(ca)}, test {len(te)}), episodes {n}; "
          f"hand>0.65 {sum(r['y'][3] >= 0.65 for r in rows)}, pause>0.5 {sum(r['y'][1] >= 0.5 for r in rows)}")
    Xtr, Str, Ytr, Mtr = tensors(tr)
    model = build_model()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    N = len(Str)
    t0 = time.time()
    # balanced sampling: rows Jev called hand / pause / abort are ~1-2 % of the log; draw them as ~30 % of every batch
    pos = ((Ytr[:, 3] >= 0.5) | (Ytr[:, 1] >= 0.5) | (Ytr[:, 2] >= 0.5)).float()
    wts = torch.where(pos > 0, 0.3 / max(1.0, float(pos.sum())), 0.7 / max(1.0, float(N - pos.sum())))
    for ep in range(a.epochs):
        model.train()
        perm = torch.multinomial(wts, N, replacement=True)
        tot = 0.0
        for i in range(0, N, 128):
            idx = perm[i:i + 128]
            # light augmentation: brightness jitter + pixel noise (the chaos lighting / noise classes exist)
            xb = {k: (v[idx] * (0.6 + 0.8 * torch.rand(len(idx), 1, 1, 1)) + 0.04 * torch.randn_like(v[idx])).clamp(0, 1)
                  for k, v in Xtr.items()}
            lg = model(xb["top"], xb["wrist_l"], xb["wrist_r"], Str[idx])
            loss = loss_fn(lg, Ytr[idx], Mtr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
        if ep % 5 == 0 or ep == a.epochs - 1:
            print(f"epoch {ep} loss {tot / N:.4f} ({time.time() - t0:.0f} s)")
    # temperature per output on the calibration split (grid), then the band
    Xc, Sc, Yc, Mc = tensors(ca)
    lc = predict(model, Xc, Sc)
    best = (1e9, 1.0)
    for T_ in np.linspace(0.5, 3.0, 26):
        model.temp[:] = float(T_)
        l2 = float(loss_fn(lc / float(T_), Yc, Mc))
        best = min(best, (l2, float(T_)))
    model.temp[:] = best[1]
    rep = {"rows": len(rows), "train": len(tr), "cal": len(ca), "test": len(te), "temp": best[1]}
    Xt, St, Yt, Mt = tensors(te)
    lt = predict(model, Xt, St)
    rep["bands"] = {}
    for lo, hi in [(0.1, 0.9), (0.15, 0.85), (0.2, 0.8), (0.25, 0.75), (0.3, 0.7), (0.05, 0.95)]:
        rep["bands"][f"{lo}-{hi}"] = evaluate(lt, Yt, {"band": (lo, hi)})
    # choose the narrowest band (least escalation) whose confident answers agree >= 97 % with Jev on CAL
    cal_eval = {f"{lo}-{hi}": evaluate(lc, Yc, {"band": (lo, hi)}) for lo, hi in
                [(0.3, 0.7), (0.25, 0.75), (0.2, 0.8), (0.15, 0.85), (0.1, 0.9), (0.05, 0.95)]}
    pick = next((b for b, v in cal_eval.items() if v["agree_conf"] >= 0.97 and v["pos_ok"] >= 0.9), "0.05-0.95")
    rep["band"] = [float(x) for x in pick.split("-")]
    rep["cal_bands"] = cal_eval
    rep["test_at_band"] = rep["bands"].get(pick) or evaluate(lt, Yt, {"band": rep["band"]})
    # latency (CPU, batch 1)
    import torch as _t
    _t.set_num_threads(2)
    x1 = {k: v[:1] for k, v in Xt.items()}
    for _ in range(5):
        model(x1["top"], x1["wrist_l"], x1["wrist_r"], St[:1])
    ts = []
    for _ in range(50):
        t1 = time.perf_counter()
        with _t.no_grad():
            model(x1["top"], x1["wrist_l"], x1["wrist_r"], St[:1])
        ts.append(1e3 * (time.perf_counter() - t1))
    rep["cpu_ms_p50"], rep["cpu_ms_p95"] = float(np.median(ts)), float(np.percentile(ts, 95))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    _t.save({"state_dict": model.state_dict(), "band": rep["band"], "report": rep}, a.out)
    Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("rows", "temp", "band", "test_at_band", "cpu_ms_p50", "cpu_ms_p95")}, indent=1))
    return rep


def evaluate(logits, y, cfg) -> dict:
    p_pause, p_abort, hand, conf = decisions(logits, cfg)
    jp, ja, jh = jev_gates(y)
    mp = (p_pause >= 0.5) & (hand >= 0.65)
    ma, mh = p_abort >= 0.8, hand >= 0.65
    agree = (mp == jp) & (ma == ja) & (mh == jh)
    n = len(y)
    nc = int(conf.sum())
    posj = jp | jh
    # a Jev-positive row is handled right if L1 escalates it or confidently agrees with it
    pos_ok = float(((~conf) | ((mp == jp) & (mh == jh)))[posj].float().mean()) if int(posj.sum()) else 1.0
    return {"n": n, "escalate": round(1 - nc / max(1, n), 4), "pos_ok": round(pos_ok, 4), "jev_pos_rows": int(posj.sum()), "agree_all": round(float(agree.float().mean()), 4),
            "agree_conf": round(float(agree[conf].float().mean()) if nc else 0.0, 4),
            "jev_pause_rows": int(jp.sum()), "pause_recall_conf": round(float((mp & jp & conf).sum()) / max(1, int((jp & conf).sum())), 4),
            "hand_rows": int(jh.sum()), "hand_recall_conf": round(float((mh & jh & conf).sum()) / max(1, int((jh & conf).sum())), 4)}


class MonitorJudge:
    """Runtime wrapper used by a library: frames dict (cam -> HxWx3) + sensors -> typed answer + confidence."""

    def __init__(self, path: str):
        import torch

        torch.set_num_threads(2)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.model = build_model()
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.band = tuple(ck["band"])

    def __call__(self, frames: dict, sensors: dict) -> dict | None:
        import torch

        if any(c not in frames for c in SIZES):
            return None
        x = {c: torch.tensor(prep(frames[c], c))[None] for c in SIZES}
        with torch.no_grad():
            lg = self.model(x["top"], x["wrist_l"], x["wrist_r"], torch.tensor(sens_vec(sensors))[None])
        p_pause, p_abort, hand, conf = decisions(lg, {"band": self.band})
        pa = torch.softmax(lg[0, :3], 0).tolist()
        return {"probs": dict(zip(ACTS, [float(v) for v in pa])), "hand": float(hand[0]), "confident": bool(conf[0])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("--calls", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args(argv)
    train(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# ---------------------------------------------------------------------------------------------- hand judge (r1+)
# The small from-scratch CNN above learned nothing about the rare hand rows (79 of 7,381 r0 monitor rows; pause recall 0
# across episodes). A frozen ImageNet ResNet-18 on the top frame + a logistic head on Jev's hand Noul generalises
# across episodes (grouped 6-fold on the r0 train pool: AUROC 0.92, 23/26 intrusions caught at the 0.05-0.5 band).
R18_WEIGHTS = str(Path(__file__).resolve().parent / "models" / "resnet18-f37072fd.pth")  # torchvision IMAGENET1K_V1, not in git (scripts/fetch_weights.sh downloads it)


def r18(weights: str | None = None):
    import torch
    import torchvision

    m = torchvision.models.resnet18(weights=None)
    sd = torch.load(weights or R18_WEIGHTS, map_location="cpu", weights_only=True)
    m.load_state_dict(sd)
    m.fc = torch.nn.Identity()
    m.eval()
    return m


def r18_prep(img, side: int = 224):
    """HxWx3 uint8 -> 1x3xHxW normalised (ImageNet), short side `side`, centre crop to 4:3 kept (no crop)."""
    import torch
    from PIL import Image

    im = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img)[..., :3].astype(np.uint8))
    im = im.convert("RGB")
    w, h = im.size
    s = side / min(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    x = torch.tensor(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return ((x - mean) / std)[None]


class HandJudge:
    """Typed stand-in for Jev's monitor + hold questions: P(hand in the work area) from the top frame. PAUSE iff hand;
    ABORT_STAGE is never answered by L1 (8 aborts in 376 bake-off rows: nothing to learn from), so an L1 answer is
    CONTINUE or PAUSE. Confident outside [lo, hi]; inside, L2 is asked."""

    def __init__(self, head: str, weights: str | None = None, threads: int = 2):
        import torch

        torch.set_num_threads(threads)
        h = json.loads(Path(head).read_text())
        self.coef = np.asarray(h["coef"], np.float32)
        self.b = float(h["intercept"])
        self.lo, self.hi = h["band"]
        self.side = int(h.get("side", 224))
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"  # the box GPU (~2 ms); CPU fallback ~20-35 ms
        self.net = r18(weights).to(self.dev)

    def p_hand(self, rgb) -> float:
        import torch

        with torch.no_grad():
            f = self.net(r18_prep(rgb, self.side).to(self.dev))[0].float().cpu().numpy()
        return float(1 / (1 + np.exp(-(f @ self.coef + self.b))))

    def __call__(self, frames: dict, sensors: dict | None = None) -> dict | None:
        if "top" not in frames:
            return None
        p = self.p_hand(frames["top"])
        conf = p < self.lo or p >= self.hi
        return {"probs": {"CONTINUE": 1 - p, "PAUSE": p, "ABORT_STAGE": 0.0}, "hand": p, "confident": bool(conf)}


def train_hand(calls: list[str], out: str, band=(0.05, 0.5), C: float = 0.5, side: int = 224) -> dict:
    import torch
    from PIL import Image
    from sklearn.linear_model import LogisticRegression

    rows = [r for r in load_rows(calls) if r["m"][3] > 0]
    net = r18()
    torch.set_num_threads(16)
    F = []
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            b = torch.cat([r18_prep(Image.open(r["frames"]["top"]), side) for r in rows[i:i + 64]])
            F.append(net(b).numpy())
    F = np.concatenate(F)
    y = np.asarray([r["y"][3] >= 0.65 for r in rows], int)
    clf = LogisticRegression(C=C, max_iter=4000, class_weight="balanced").fit(F, y)
    rep = {"rows": len(rows), "pos": int(y.sum()), "episodes": len({r["ep"] for r in rows}), "band": list(band), "side": side,
           "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]), "source": calls}
    Path(out).write_text(json.dumps(rep))
    return {k: v for k, v in rep.items() if k not in ("coef",)}
