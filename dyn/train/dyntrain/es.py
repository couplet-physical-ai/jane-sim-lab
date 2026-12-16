"""Evolution strategies fine-tune (antithetic, rank-normalized; the BGS family DeepMind used for its table-tennis skills
because PPO / SAC policies were jerkier, 2309.03315 / 2408.03906). Exploration is in PARAMETER space, so every rollout
is a deterministic, smooth policy: on R1 per-step Gaussian action noise destroys the task itself (scripted expert
0.64 -> 0.20 credit at action sd 0.05, 0.02 at sd 0.2), which is why PPO collapsed from a good warm start.

Starts from a warm-started actor (DAgger), evaluates P antithetic pairs x R envs each, one attempt per env, fitness =
the attempt's return (win bonus 10 x credit dominates), and logs the ladder metric of the CENTRAL policy on a fixed
probe batch every few iterations.
"""
import json, os, time
import numpy as np
import torch


def flat(net):
    return torch.cat([p.detach().reshape(-1) for p in net.pi.parameters()])


def set_flat(net, v):
    i = 0
    for p in net.pi.parameters():
        k = p.numel()
        p.data.copy_(v[i:i + k].view_as(p))
        i += k


def batched_forward(net, theta, x):
    """theta [E, D] per-env flattened actor params, x [E, obs] -> [E, act]. Actor = Linear/Tanh stack."""
    i, h = 0, x
    layers = [m for m in net.pi if isinstance(m, torch.nn.Linear)]
    for j, L in enumerate(layers):
        o, n_in = L.out_features, L.in_features
        W = theta[:, i:i + o * n_in].view(-1, o, n_in); i += o * n_in
        b = theta[:, i:i + o]; i += o
        h = torch.bmm(W, h.unsqueeze(-1)).squeeze(-1) + b
        if j < len(layers) - 1:
            h = torch.tanh(h)
    return h


def run_attempts(env, act_fn, max_steps=2000):
    """Every env runs until its FIRST attempt ends; returns (return, credit) per env."""
    n = env.n
    ret, cred, fin = np.zeros(n), np.zeros(n), np.zeros(n, bool)
    obs = env.observe()
    for _ in range(max_steps):
        obs, r, d, info = env.step(act_fn(obs))
        ret += np.where(fin, 0.0, r)
        idx = np.nonzero(d)[0]
        for i, c in zip(idx, info["credits"]):
            if not fin[i]:
                cred[i], fin[i] = c, True
        if fin.all():
            break
    return ret, cred


def es_train(env, net, norm, minutes, out_dir, P=32, R=8, sigma=0.02, lr=0.01, seed=0, log=print):
    assert env.n == 2 * P * R
    g = torch.Generator().manual_seed(seed)
    theta = flat(net).clone()
    D = theta.numel()
    m = torch.zeros(D); v = torch.zeros(D); b1, b2 = 0.9, 0.999
    t0 = time.time(); it = 0; steps = 0; curve = []
    os.makedirs(out_dir, exist_ok=True)
    f = open(os.path.join(out_dir, "es_curve.csv"), "w")
    f.write("iter,wall_s,env_steps,mean_credit_population,central_credit,fitness_mean\n")
    while time.time() - t0 < minutes * 60:
        eps = torch.randn(P, D, generator=g)
        eps[0] = 0.0                                          # pair 0 = the central policy (logged, weight 0)
        pert = torch.cat([eps, -eps], 0)                      # [2P, D]
        th = theta[None] + sigma * pert                         # [2P, D]
        th_env = th.repeat_interleave(R, 0)                     # [E, D]

        def act(o):
            with torch.no_grad():
                return batched_forward(net, th_env, torch.as_tensor(norm(o).astype(np.float32))).numpy()
        ret, cred = run_attempts(env, act)
        steps += env.n * 1  # attempts, not steps; env-steps logged from env below
        fit = ret.reshape(2 * P, R).mean(1)
        rk = np.argsort(np.argsort(fit)).astype(np.float32)
        rk = rk / (2 * P - 1) - 0.5
        w = torch.as_tensor(rk[:P] - rk[P:])
        central = float(cred.reshape(2 * P, R)[[0, P]].mean())
        grad = (w[:, None] * eps).sum(0) / (P * sigma)
        it += 1
        m = b1 * m + (1 - b1) * grad; v = b2 * v + (1 - b2) * grad ** 2
        theta = theta + lr * (m / (1 - b1 ** it)) / (torch.sqrt(v / (1 - b2 ** it)) + 1e-8)
        row = (it, round(time.time() - t0, 1), int(getattr(env, "steps_done", 0)), round(float(cred.mean()), 4),
               round(central, 4), round(float(fit.mean()), 3))
        f.write(",".join(map(str, row)) + "\n"); f.flush(); curve.append(row)
        log("es iter %d wall %.0fs pop_credit %.3f central %.3f fit %.2f" % (row[0], row[1], row[3], row[4], row[5]))
    f.close()
    set_flat(net, theta)
    return curve
