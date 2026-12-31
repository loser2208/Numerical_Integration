"""Vectorised adaptive-quadrature environment.

State : the current set of panels (intervals or rectangles), each described only
        by its own function samples and the usual Gauss-Kronrod error estimate.
Action: pick one panel and one way to split it:
        middle / 10% from the left / 10% from the right / at the largest jump
        between neighbouring samples. In 2D each choice exists for x and for y.
Reward: drop in log10 of the true absolute error, summed over panels.
Every split costs the same number of function evaluations, so methods run for the
same number of splits are compared at an equal budget.
"""
import numpy as np

_G15_X = np.array([0.991455371120812639206854697526329, 0.949107912342758524526189684047851,
                   0.864864423359769072789712788640926, 0.741531185599394439863864773280788,
                   0.586087235467691130294144691258730, 0.405845151377397166906606412076961,
                   0.207784955007898467600689403773245, 0.0])
_G15_K = np.array([0.022935322010529224963732008058970, 0.063092092629978553290700663189204,
                   0.104790010322250183839876322541518, 0.140653259715525918745189590510238,
                   0.169004726639267902826583426598550, 0.190350578064785409913256402421014,
                   0.204432940075298892414161999234649, 0.209482141084727828012999174891714])
_G7 = np.array([0, 0.129484966168869693270611432679082, 0, 0.279705391489276667901467771423780,
                0, 0.381830050505118944950369775488975, 0, 0.417959183673469387755102040816327])
_G7_X = np.array([0.960491268708020283423507092629080, 0.774596669241483377035853079956480,
                  0.434243749346802558002071502844628, 0.0])
_G7_K = np.array([0.104656226026467265193823857192073, 0.268488089868333440728569280666710,
                  0.401397414775962222905051818618432, 0.450916538658474142345110087045571])
_G3 = np.array([0, 5 / 9, 0, 8 / 9])


def _full(x, w, g):
    return (np.r_[-x, x[-2::-1]], np.r_[w, w[-2::-1]], np.r_[g, g[-2::-1]])


RULES = {1: _full(_G15_X, _G15_K, _G7), 2: _full(_G7_X, _G7_K, _G3)}
FLOOR = 1e-14
N_STATS = {1: 8, 2: 12}


class QuadEnv:
    def __init__(self, problem, budget):
        self.f, self.dim, self.T = problem, problem.dim, budget
        self.x, self.wk, self.wg = RULES[self.dim]
        self.m = len(self.x)
        self.n_ops = 4 * self.dim
        self.n_samples = self.m**self.dim
        self.n_feat = self.n_samples + N_STATS[self.dim]
        self.evals_per_split = 2 * self.n_samples
        self.reset()

    # ---- panels -------------------------------------------------------------
    def reset(self):
        B, M, D = len(self.f.fam), self.T + 1, self.dim
        self.B = B
        self.lo, self.hi = np.zeros((B, M, D)), np.zeros((B, M, D))
        self.I, self.E, self.Etrue = np.zeros((B, M)), np.zeros((B, M)), np.zeros((B, M))
        self.cut = np.zeros((B, M, D))
        self.local = np.zeros((B, M, self.n_feat), np.float32)
        self.n, self.evals = 1, self.n_samples
        self.hi[:, 0] = 1.0
        self._measure(np.zeros((B, 1), int))
        self.total = self.f.exact(np.zeros((B, 1, D)), np.ones((B, 1, D)))[:, 0]
        return self.features()

    def _measure(self, idx):
        """Evaluate the integrand on the panels idx (B, k) and store the results."""
        b = np.arange(self.B)[:, None]
        lo, hi = self.lo[b, idx], self.hi[b, idx]
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        nodes = mid[..., None, :] + half[..., None, :] * self.x[:, None]  # B,k,m,D
        if self.dim == 1:
            v = self.f(nodes[..., 0])
            K = (v * self.wk).sum(-1) * half[..., 0]
            G = (v * self.wg).sum(-1) * half[..., 0]
            E, axis = np.abs(K - G), None
            jumps = np.abs(np.diff(v, axis=-1))[..., None, :]
        else:
            X = np.broadcast_to(nodes[..., :, None, 0], nodes.shape[:2] + (self.m, self.m))
            Y = np.broadcast_to(nodes[..., None, :, 1], X.shape)
            v = self.f(X, Y)
            area = half.prod(-1)
            q = lambda wx, wy: np.einsum("bkij,i,j->bk", v, wx, wy) * area
            K = q(self.wk, self.wk)
            ex, ey = np.abs(K - q(self.wg, self.wk)), np.abs(K - q(self.wk, self.wg))
            E, axis = np.maximum(np.abs(K - q(self.wg, self.wg)), np.maximum(ex, ey)), (ex, ey)
            jumps = np.stack([np.abs(np.diff(v, axis=-2)).sum(-1),
                              np.abs(np.diff(v, axis=-1)).sum(-2)], -2)
        j = jumps.argmax(-1)  # B,k,D
        t = (self.x[j] + self.x[j + 1]) / 2
        self.cut[b, idx] = mid + half * t
        self.I[b, idx], self.E[b, idx] = K, E
        self.Etrue[b, idx] = np.abs(K - self.f.exact(lo, hi))
        flat = v.reshape(v.shape[:2] + (-1,))
        # below ~1e-13 of the sample size, variation is rounding noise: treat it as flat
        rng = np.maximum(flat.max(-1) - flat.min(-1), 1e-13 * np.abs(flat).max(-1) + 1e-30)
        stats = [np.log10(rng + 1e-16) / 8,
                 np.log10(np.abs(K) + 1e-16) / 8,
                 *(np.log10(hi - lo + 1e-17).transpose(2, 0, 1) / 8),
                 *((jumps.max(-1) / (jumps.sum(-1) + 1e-300)).transpose(2, 0, 1)),
                 np.log10(E + 1e-17) / 8]
        if axis is not None:
            stats += [np.log10((axis[0] + 1e-17) / (axis[1] + 1e-17)) / 4,
                      t[..., 0], t[..., 1]]
        else:
            stats += [t[..., 0]]
        s = np.stack(stats, -1)
        self.axis_err = getattr(self, "axis_err", np.zeros((self.B, self.T + 1)))
        if axis is not None:
            self.axis_err[b, idx] = axis[1] > axis[0]
        norm = (flat - flat.mean(-1, keepdims=True)) / rng[..., None]
        self.local[b, idx, : self.n_samples] = norm
        self.local[b, idx, self.n_samples : self.n_samples + s.shape[-1]] = s

    def features(self):
        """(B, M, n_feat); entries past self.n are padding."""
        F = self.local.copy()
        E = self.E[:, : self.n]
        F[:, : self.n, -2] = np.log10((E + 1e-17) / (E.max(1, keepdims=True) + 1e-17)) / 4
        F[:, :, -1] = 1 - (self.n - 1) / self.T
        return F

    # ---- dynamics -----------------------------------------------------------
    def log_error(self):
        return np.log10(self.Etrue[:, : self.n].sum(1) + FLOOR)

    def step(self, panel, op):
        b = np.arange(self.B)
        before = self.log_error()
        axis, kind = op // 4, op % 4
        lo, hi = self.lo[b, panel, axis], self.hi[b, panel, axis]
        frac = np.array([0.5, 0.1, 0.9, 0.0])[kind]
        c = np.where(kind == 3, self.cut[b, panel, axis], lo + frac * (hi - lo))
        c = np.where((c > lo) & (c < hi), c, (lo + hi) / 2)
        new = self.n
        self.lo[:, new], self.hi[:, new] = self.lo[b, panel], self.hi[b, panel]
        self.hi[b, panel, axis] = c
        self.lo[b, new, axis] = c
        self.n += 1
        self.evals += self.evals_per_split
        self._measure(np.stack([panel, np.full(self.B, new)], 1))
        return self.features(), before - self.log_error(), self.n > self.T

    def estimate(self):
        return self.I[:, : self.n].sum(1)

    def abs_error(self):
        return np.abs(self.estimate() - self.total)
