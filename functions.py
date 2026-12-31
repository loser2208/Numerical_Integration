"""Random integrand families with closed-form integrals on the unit interval / square.

Each 1D factor is
    c0 + c1*x + g*cos(w*x + p) + j1*1[x>d1] + j2*1[x>d2] + s*|x - e|**a
so its antiderivative is known exactly. 2D integrands are sums of two products
of factors, so the exact integral over any rectangle is known too. The exact
values are used only for the training reward and for scoring, never as an input
to the agent.
"""
import numpy as np

FAMILIES = ("discontinuous", "oscillatory", "singular", "mixed")
KEYS = ("c0", "c1", "g", "w", "p", "j1", "d1", "j2", "d2", "s", "e", "a")


class Factor:
    def __init__(self, **kw):
        self.__dict__.update({k: np.asarray(kw[k], float) for k in KEYS})

    def _p(self, k, x):
        v = getattr(self, k)
        return v.reshape(v.shape + (1,) * (x.ndim - 1))

    def __call__(self, x):
        P = lambda k: self._p(k, x)
        with np.errstate(divide="ignore", invalid="ignore"):
            sing = np.abs(x - P("e")) ** P("a")
        sing = np.where(np.isfinite(sing), sing, 0.0)
        return (P("c0") + P("c1") * x + P("g") * np.cos(P("w") * x + P("p"))
                + P("j1") * (x > P("d1")) + P("j2") * (x > P("d2")) + P("s") * sing)

    def antiderivative(self, x):
        P = lambda k: self._p(k, x)
        u = x - P("e")
        return (P("c0") * x + P("c1") * x**2 / 2
                + P("g") * np.sin(P("w") * x + P("p")) / P("w")
                + P("j1") * np.maximum(x - P("d1"), 0)
                + P("j2") * np.maximum(x - P("d2"), 0)
                + P("s") * np.sign(u) * np.abs(u) ** (P("a") + 1) / (P("a") + 1))

    def integral(self, lo, hi):
        return self.antiderivative(hi) - self.antiderivative(lo)

    def take(self, idx):
        return Factor(**{k: getattr(self, k)[idx] for k in KEYS})

    def assign(self, mask, other):
        for k in KEYS:
            getattr(self, k)[mask] = getattr(other, k)


def sample_factor(rng, fam, dim):
    """fam: integer array of family indices."""
    n = len(fam)
    U = lambda a, b: rng.uniform(a, b, n)
    sgn = lambda: rng.choice([-1.0, 1.0], n)
    disc, osc, sing = ((fam == 0) | (fam == 3)), ((fam == 1) | (fam == 3)), ((fam == 2) | (fam == 3))
    wmax = np.where(fam == 3, 60.0, 600.0) if dim == 1 else np.where(fam == 3, 15.0, 50.0)
    wmin = np.where(fam == 3, 10.0, 100.0) if dim == 1 else np.where(fam == 3, 4.0, 12.0)
    e = np.where(rng.random(n) < 0.3, rng.choice([0.0, 1.0], n), U(0.02, 0.98))
    return Factor(
        c0=U(0.5, 1.5), c1=U(-1, 1),
        g=np.where(osc, U(0.5, 1.5), U(0, 0.3)),
        w=np.where(osc, wmin + (wmax - wmin) * rng.random(n), U(1, 5)), p=U(0, 2 * np.pi),
        j1=np.where(disc, sgn() * U(0.5, 2), 0.0), d1=U(0.02, 0.98),
        j2=np.where(disc & (rng.random(n) < 0.5), sgn() * U(0.5, 2), 0.0), d2=U(0.02, 0.98),
        s=np.where(sing, U(0.3, 1.5), 0.0), e=e, a=U(-0.5, -0.1))


class Problem:
    """A batch of integrands on [0,1]^dim."""

    def __init__(self, terms, fam):
        self.terms, self.fam, self.dim = terms, fam, len(terms[0])

    @classmethod
    def sample(cls, rng, n, dim, fam=None):
        fam = rng.integers(0, 4, n) if fam is None else np.full(n, fam)
        if dim == 1:
            return cls([[sample_factor(rng, fam, 1)]], fam)
        smooth = np.full(n, 9)
        return cls([[sample_factor(rng, fam, 2) for _ in range(2)],
                    [sample_factor(rng, smooth, 2) for _ in range(2)]], fam)

    def __call__(self, *xs):
        out = 0.0
        for t in self.terms:
            v = 1.0
            for f, x in zip(t, xs):
                v = v * f(x)
            out = out + v
        return out

    def exact(self, lo, hi):
        """lo, hi: (B, K, dim) boxes -> (B, K) exact integrals."""
        out = 0.0
        for t in self.terms:
            v = 1.0
            for d, f in enumerate(t):
                v = v * f.integral(lo[..., d], hi[..., d])
            out = out + v
        return out
