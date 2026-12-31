"""Double DQN whose Q-network scores every (panel, split) pair with shared weights.

Sharing weights across panels makes the policy independent of panel order and lets
it run with a different number of panels from the one it was trained on.
"""
import copy

import numpy as np
import torch
import torch.nn as nn


class QNet(nn.Module):
    def __init__(self, n_feat, n_ops, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_feat, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                                 nn.ReLU(), nn.Linear(hidden, n_ops))

    def forward(self, x):
        return self.net(x)


def masked(q, n):
    """q: (B, M, ops); n: (B,) number of real panels. Flattened with padding at -inf."""
    pad = torch.arange(q.shape[1])[None] >= n[:, None]
    return q.masked_fill(pad[..., None], -1e9).flatten(1)


class Replay:
    def __init__(self, cap, M, F):
        self.cap, self.size, self.ptr = cap, 0, 0
        self.s, self.s2 = (np.zeros((cap, M, F), np.float32) for _ in range(2))
        self.a, self.n = np.zeros(cap, np.int64), np.zeros(cap, np.int64)
        self.r, self.d = np.zeros(cap, np.float32), np.zeros(cap, np.float32)

    def add(self, s, n, a, r, s2, d):
        i = (self.ptr + np.arange(len(a))) % self.cap
        self.s[i], self.n[i], self.a[i], self.r[i], self.s2[i], self.d[i] = s, n, a, r, s2, d
        self.ptr = (self.ptr + len(a)) % self.cap
        self.size = min(self.size + len(a), self.cap)

    def sample(self, rng, k):
        i = rng.integers(0, self.size, k)
        return [torch.from_numpy(x[i]) for x in (self.s, self.n, self.a, self.r, self.s2, self.d)]


class DQNAgent:
    def __init__(self, n_feat, n_ops, lr=5e-4, gamma=0.95, hidden=128):
        self.q = QNet(n_feat, n_ops, hidden)
        self.target = copy.deepcopy(self.q)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.gamma, self.n_ops, self.cfg = gamma, n_ops, (n_feat, n_ops, hidden)

    @torch.no_grad()
    def act(self, feats, n):
        a = self.q(torch.from_numpy(feats[:, :n])).flatten(1).argmax(1).numpy()
        return a // self.n_ops, a % self.n_ops

    def policy(self, env, rng=None):
        return self.act(env.features(), env.n)

    def update(self, batch, tau=0.005):
        s, n, a, r, s2, d = batch
        q = self.q(s).flatten(1).gather(1, a[:, None])[:, 0]
        with torch.no_grad():
            best = masked(self.q(s2), n + 1).argmax(1, keepdim=True)
            y = r + self.gamma * (1 - d) * masked(self.target(s2), n + 1).gather(1, best)[:, 0]
        loss = nn.functional.smooth_l1_loss(q, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 5.0)
        self.opt.step()
        with torch.no_grad():
            for p, t in zip(self.q.parameters(), self.target.parameters()):
                t.lerp_(p, tau)
        return loss.item()

    def save(self, path):
        torch.save({"cfg": self.cfg, "state": self.q.state_dict()}, path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, weights_only=True)
        f, o, h = ck["cfg"]
        ag = cls(f, o, hidden=h)
        ag.q.load_state_dict(ck["state"])
        return ag
