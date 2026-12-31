"""Train the agent: python train.py --dim 1 --minutes 10 --seed 0"""
import argparse, csv, time

import numpy as np
import torch

from rlquad.agent import DQNAgent, Replay
from rlquad.env import QuadEnv
from rlquad.functions import Problem
from rlquad.policies import BASELINES, rollout, worst_panel

BUDGET = {1: 20, 2: 40}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=1)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--out")
    a = ap.parse_args()
    out = a.out or f"models/dqn_{a.dim}d_seed{a.seed}.pt"
    torch.manual_seed(a.seed); torch.set_num_threads(1)
    rng, T = np.random.default_rng(a.seed), BUDGET[a.dim]
    val = QuadEnv(Problem.sample(np.random.default_rng(10_000), 400, a.dim), T)
    base = {k: np.log10(rollout(val, p, np.random.default_rng(0))[-1] + 1e-16).mean() for k, p in BASELINES.items()}
    print("validation mean log10 error, baselines:", {k: round(v, 2) for k, v in base.items()}, flush=True)
    env = QuadEnv(Problem.sample(rng, a.envs, a.dim), T)
    agent = DQNAgent(env.n_feat, env.n_ops)
    buf = Replay(150_000 if a.dim == 1 else 60_000, T + 1, env.n_feat)
    t0, best, ep, log, limit = time.time(), 9e9, 0, [], a.minutes * 60
    while (el := time.time() - t0) < limit:
        for g in agent.opt.param_groups:
            g["lr"] = 5e-4 * (1 - 0.9 * el / limit)
        eps = max(0.05, 1 - el / (0.3 * limit))
        env.f = Problem.sample(rng, a.envs, a.dim)
        s, done = env.reset(), False
        while not done:
            n = env.n
            p, o = agent.act(s, n)
            ex, un = rng.random(a.envs) < eps, rng.random(a.envs) < 0.3
            p = np.where(ex, np.where(un, rng.integers(0, n, a.envs), worst_panel(env)), p)
            o = np.where(ex, rng.integers(0, env.n_ops, a.envs), o)
            s2, r, done = env.step(p, o)
            buf.add(s, n, p * env.n_ops + o, r, s2, float(done))
            s = s2
            if buf.size > 3000:
                for _ in range(2):
                    agent.update(buf.sample(rng, 128))
        ep += 1
        if ep % 25 == 0:
            v = np.log10(rollout(val, agent.policy)[-1] + 1e-16).mean()
            log.append((ep * a.envs, round(time.time() - t0, 1), round(eps, 3), round(v, 4)))
            if v < best:
                best = v; agent.save(out)
            if ep % 100 == 0:
                print(f"episodes {ep*a.envs:7d}  {log[-1][1]:6.0f}s  eps {eps:.2f}  val log10 err {v:.3f}  best {best:.3f}", flush=True)
    with open(f"results/train_{a.dim}d_seed{a.seed}.csv", "w", newline="") as f:
        csv.writer(f).writerows([("episodes", "seconds", "epsilon", "val_mean_log10_error"), *log])


if __name__ == "__main__":
    main()
