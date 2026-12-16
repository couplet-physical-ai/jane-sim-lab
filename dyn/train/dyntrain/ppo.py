"""PPO (clipped, GAE, running obs normalization) for the vectorized dynamics env. Torch; the policy runs on CPU or
CUDA, the env on its own backend. Logs the LADDER METRIC (attempt credit, run score of K attempts) next to the return.
Saves weights + manifest (scoring.md 5: a candidate artifact pinned by sha256, its training manifest beside it)."""
import hashlib, json, os, time, subprocess
import numpy as np
import torch
import torch.nn as nn


class RunningNorm:
    def __init__(self, dim):
        self.mean, self.var, self.count = np.zeros(dim), np.ones(dim), 1e-4

    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + d * bc / tot
        self.var = (self.var * self.count + bv * bc + d ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def __call__(self, x):
        # std floor 0.01 (obs are m, m/s, 10 x s, flags): a feature that is constant in the data seen so far (ball z
        # on the table, the stage's z) otherwise gets / 1e-4 and its micro-jitter becomes +-10 garbage (19:3xZ bug)
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-4), -10, 10)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(256, 256)):
        super().__init__()

        def mlp(out):
            layers, d = [], obs_dim
            for h in hidden:
                layers += [nn.Linear(d, h), nn.Tanh()]
                d = h
            layers.append(nn.Linear(d, out))
            return nn.Sequential(*layers)
        self.pi, self.v = mlp(act_dim), mlp(1)
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.0))
        with torch.no_grad():
            self.pi[-1].weight.mul_(0.01)
            self.pi[-1].bias.zero_()

    def dist(self, o):
        return torch.distributions.Normal(self.pi(o), self.log_std.exp())


def git_head(path):
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip() or "uncommitted"
    except Exception:
        return "unknown"


def train(env, minutes, out_dir, seed=0, device="cpu", T=64, epochs=5, minibatches=4, lr=3e-4, gamma=0.99, lam=0.95,
          clip=0.2, vcoef=0.5, ecoef=0.0, manifest_extra=None, log_every=1, hidden=(256, 256), init=None, ckpt_s=300, resume=False, critic_warmup=0):
    torch.manual_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    N, od, ad = env.n, env.obs_dim, env.nu
    net = ActorCritic(od, ad, hidden).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, eps=1e-5)
    norm = RunningNorm(od)
    ck = os.path.join(out_dir, "ckpt.pt")
    t_prev, steps0, upd0, curve0 = 0.0, 0, 0, []
    if resume and os.path.exists(ck):     # spot boxes: resume from the last checkpoint (written every ckpt_s)
        c = torch.load(ck, map_location=device, weights_only=False)
        net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"])
        norm.mean, norm.var, norm.count = c["norm"]
        t_prev, steps0, upd0, curve0 = c["wall_s"], c["steps"], c["upd"], c["curve"]
        init = None
        print(f"RESUMED from {ck}: {steps0} steps, {upd0} updates, {t_prev:.0f} s", flush=True)
    if init is not None:            # e.g. behavior cloning of a scripted expert (sets norm stats and the actor)
        init(net, norm)
    obs = env.observe()
    norm.update(obs)
    ret_rms, ret_acc = RunningNorm(1), np.zeros(N)
    t_start = time.time() - t_prev
    steps, upd = steps0, upd0
    curve = list(curve0)
    t_ck = time.time()
    win_c, win_r, win_ret, ep_ret = [], [], [], np.zeros(N)
    logf = open(os.path.join(out_dir, "curve.csv"), "a" if curve0 else "w")
    if not curve0:
        logf.write("update,env_steps,wall_s,mean_credit,n_attempts,mean_run_score,n_runs,mean_ep_return,std\n")
    while time.time() - t_start < minutes * 60:
        bo = np.zeros((T, N, od), np.float32)
        ba = np.zeros((T, N, ad), np.float32)
        blp = np.zeros((T, N), np.float32)
        br = np.zeros((T, N), np.float32)
        bd = np.zeros((T, N), np.float32)
        bv = np.zeros((T + 1, N), np.float32)
        for t in range(T):
            o = norm(obs).astype(np.float32)
            with torch.no_grad():
                ot = torch.as_tensor(o, device=device)
                d = net.dist(ot)
                a = d.sample()
                lp = d.log_prob(a).sum(-1)
                v = net.v(ot).squeeze(-1)
            a_np = a.cpu().numpy()
            obs2, r, done, info = env.step(a_np)
            ep_ret += r
            ret_acc = ret_acc * gamma * (1 - done) + r
            ret_rms.update(ret_acc[:, None])
            for i in np.nonzero(done)[0]:
                win_ret.append(ep_ret[i])
                ep_ret[i] = 0.0
            win_c += info["credits"]
            win_r += info["runs"]
            bo[t], ba[t], blp[t], br[t], bd[t], bv[t] = o, a_np, lp.cpu().numpy(), r, done, v.cpu().numpy()
            obs = obs2
        norm.update(bo.reshape(-1, od))
        with torch.no_grad():
            bv[T] = net.v(torch.as_tensor(norm(obs).astype(np.float32), device=device)).squeeze(-1).cpu().numpy()
        rs = br / np.sqrt(ret_rms.var[0] + 1e-8)
        adv = np.zeros((T, N), np.float32)
        last = np.zeros(N, np.float32)
        for t in reversed(range(T)):
            nd = 1.0 - bd[t]
            delta = rs[t] + gamma * bv[t + 1] * nd - bv[t]
            last = delta + gamma * lam * nd * last
            adv[t] = last
        retn = adv + bv[:T]
        B = T * N
        fo = torch.as_tensor(bo.reshape(B, od), device=device)
        fa = torch.as_tensor(ba.reshape(B, ad), device=device)
        flp = torch.as_tensor(blp.reshape(B), device=device)
        fadv = torch.as_tensor(adv.reshape(B), device=device)
        fret = torch.as_tensor(retn.reshape(B), device=device)
        mb = B // minibatches
        for _ in range(epochs):
            perm = torch.randperm(B, device=device)
            for k in range(minibatches):
                idx = perm[k * mb:(k + 1) * mb]
                d = net.dist(fo[idx])
                lp = d.log_prob(fa[idx]).sum(-1)
                ratio = (lp - flp[idx]).exp()
                ad_ = fadv[idx]
                ad_ = (ad_ - ad_.mean()) / (ad_.std() + 1e-8)
                pl = -torch.min(ratio * ad_, ratio.clamp(1 - clip, 1 + clip) * ad_).mean()
                vl = 0.5 * ((net.v(fo[idx]).squeeze(-1) - fret[idx]) ** 2).mean()
                # critic warm-up after a warm start: the first updates train only the value net, so a random critic's
                # advantages cannot drag the cloned actor away (19:5xZ: PPO from DAgger collapsed in ~8 updates)
                pw = 0.0 if upd < critic_warmup else 1.0
                loss = pw * pl + vcoef * vl - pw * ecoef * d.entropy().sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        steps += B
        upd += 1
        if upd % log_every == 0:
            row = (upd, steps, round(time.time() - t_start, 1),
                   round(float(np.mean(win_c)), 4) if win_c else float("nan"), len(win_c),
                   round(float(np.mean(win_r)), 4) if win_r else float("nan"), len(win_r),
                   round(float(np.mean(win_ret)), 3) if win_ret else float("nan"),
                   round(float(net.log_std.detach().exp().mean()), 3))
            logf.write(",".join(map(str, row)) + "\n")
            logf.flush()
            curve.append(row)
            print("upd %d steps %d wall %.0fs credit %.3f (n %d) run %.3f (n %d) ret %.2f std %.3f" % row, flush=True)
            win_c, win_r, win_ret = [], [], []
        if time.time() - t_ck >= ckpt_s:
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "norm": (norm.mean, norm.var, norm.count),
                        "wall_s": time.time() - t_start, "steps": steps, "upd": upd, "curve": curve}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            t_ck = time.time()
    logf.close()
    wpath = os.path.join(out_dir, "policy.pt")
    torch.save({"state_dict": net.state_dict(), "obs_mean": norm.mean, "obs_var": norm.var}, wpath)
    sha = hashlib.sha256(open(wpath, "rb").read()).hexdigest()
    man = {"weights": "policy.pt", "sha256": sha, "env_steps": steps, "updates": upd,
           "wall_s": round(time.time() - t_start, 1), "seed": seed, "device": device, "algo": "PPO (torch)",
           "hyper": {"T": T, "N": N, "epochs": epochs, "minibatches": minibatches, "lr": lr, "gamma": gamma,
                     "lam": lam, "clip": clip, "hidden": list(hidden)},
           "dyn_git": git_head(os.path.dirname(os.path.abspath(__file__))), **(manifest_extra or {})}
    json.dump(man, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)
    return net, norm, curve, sha


def evaluate(env, policy_fn, attempts):
    """Unbiased: every env contributes its FIRST m = ceil(attempts / n) attempts (fast-ending attempts, i.e. quick
    wins, must not crowd out slow failures: a first-come count with n >~ attempts reported the zero policy at 0.69
    instead of ~0.13 on 2,048 envs, 19:4xZ). Run scores = K-grouped per env from those attempts."""
    from .spec import run_score
    n = env.n
    m = max(1, -(-attempts // n))
    per = [[] for _ in range(n)]
    obs = env.observe()
    while min(len(x) for x in per) < m:
        obs, _, done, info = env.step(policy_fn(obs))
        for i, c in zip(np.nonzero(done)[0], info["credits"]):
            if len(per[i]) < m:
                per[i].append(c)
    credits = [c for x in per for c in x]
    K = env.spec.K
    runs = [run_score(x[j:j + K]) for x in per for j in range(0, len(x) - K + 1, K)]
    return credits, runs
