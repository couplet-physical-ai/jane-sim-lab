"""Operating point of a trained tracker: detection rate on ball-visible frames and false-positive rate on ball-absent
frames over a sweep of the peak threshold, on the same held-out stream (seed 999) as train_tracker.py.
  python thr_sweep.py --run gpu-v1 --n_test 2000"""
import argparse, json, os
import torch
from synth import make_set
from train_tracker import HeatNet, evaluate
ap = argparse.ArgumentParser(); ap.add_argument("--run", default="gpu-v1"); ap.add_argument("--n_test", type=int, default=2000)
ap.add_argument("--H", type=int, default=96); ap.add_argument("--W", type=int, default=128)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", a.run)
net = HeatNet().to(dev); net.load_state_dict(torch.load(os.path.join(d, "tracker.pt"), map_location=dev))
X, Y = make_set(999, a.n_test, a.H, a.W)
rows = []
for thr in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
    ev = evaluate(net, X, Y, dev, thr=thr)
    rows.append({"thr": thr, "detect_rate": ev["detect_rate"], "false_pos_rate": ev["false_pos_rate"],
                 "px_err_median": ev["px_err_median"], "px_err_p90": ev["px_err_p90"]})
    print(json.dumps(rows[-1]), flush=True)
json.dump(rows, open(os.path.join(d, "thr_sweep.json"), "w"), indent=1)
