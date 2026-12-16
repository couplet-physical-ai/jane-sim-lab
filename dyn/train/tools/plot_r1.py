"""R1 learning curves, 3 seeds: DAgger rounds (student rollout credit) then ES iterations (population credit), with the
zero policy and the scripted expert as reference lines; and the PPO-from-warm-start collapse. Reads the box logs.
  python tools/plot_r1.py <logdir> <out.png>"""
import sys, re, json, glob, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
L, out = sys.argv[1], sys.argv[2]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for s, c in zip(range(3), ("#1f77b4", "#d62728", "#2ca02c")):
    f = os.path.join(L, f"r1_dagger_es_s{s}.log")
    dag = [json.loads(l[7:]) for l in open(f) if l.startswith("DAGGER")]
    es = [l for l in open(f) if l.startswith("es iter")]
    x = [d["samples"] / 1e6 for d in dag]; y = [d["rollout_credit"] for d in dag]
    off = x[-1] if x else 0
    xe = [off + (i + 1) * 512 * 210 / 1e6 for i in range(len(es))]   # ~210 policy steps per ES iteration x 512 envs
    ye = [float(re.search(r"pop_credit ([\d.]+)", l).group(1)) for l in es]
    k = 5
    ye_s = np.convolve(ye, np.ones(k) / k, mode="valid") if len(ye) >= k else ye
    ax[0].plot(x, y, "o-", color=c, label=f"seed {s}: DAgger rounds")
    ax[0].plot(xe[k - 1:] if len(ye) >= k else xe, ye_s, "-", color=c, alpha=0.6, label=f"seed {s}: ES population (5-iter mean)")
    g = os.path.join(L, f"r1_dagger_ppo_std005_s{s}.log")
    if os.path.exists(g):
        rows = [l for l in open(g) if l.startswith("upd")]
        cs, ns, xs = [], [], []
        for l in rows:
            m = re.search(r"steps (\d+) .*credit ([\d.na]+) \(n (\d+)\)", l)
            if m and m.group(2) != "nan":
                xs.append(int(m.group(1)) / 1e6); cs.append(float(m.group(2)) * int(m.group(3))); ns.append(int(m.group(3)))
        w = 10
        cc = [sum(cs[i:i + w]) / max(1, sum(ns[i:i + w])) for i in range(0, len(cs) - w, w)]
        ax[1].plot([xs[i] for i in range(0, len(cs) - w, w)], cc, "-", color=c, label=f"seed {s}: PPO (sd 0.05) after DAgger")
for a in ax:
    a.axhline(0.104, color="grey", lw=1, label="zero policy (eval)")
    a.axhline(0.616, color="k", ls=":", lw=1, label="scripted expert (eval)")
    a.set_xlabel("env steps (M)")
ax[0].set_ylabel("attempt credit (R1 trap)")
ax[0].set_title("DAgger warm start + ES fine-tune")
ax[1].set_title("PPO from the same warm start (collapse)")
ax[0].legend(fontsize=6); ax[1].legend(fontsize=6)
fig.tight_layout(); fig.savefig(out, dpi=120)
print("wrote", out)
