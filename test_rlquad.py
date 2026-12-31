import numpy as np
import pytest
from scipy import integrate

from rlquad.agent import DQNAgent
from rlquad.env import RULES, QuadEnv
from rlquad.functions import FAMILIES, Problem
from rlquad.policies import BASELINES, rollout


def test_rules_are_exact_for_polynomials():
    for dim, deg in ((1, 22), (2, 10)):
        x, k, g = RULES[dim]
        for d in range(deg + 1):
            exact = 0 if d % 2 else 2 / (d + 1)
            assert abs((k * x**d).sum() - exact) < 1e-13


@pytest.mark.parametrize("fam", range(4))
def test_closed_form_matches_scipy(fam):
    f = Problem.sample(np.random.default_rng(fam), 5, 1, fam)
    for i in range(5):
        t = f.terms[0][0].take(np.array([i]))
        pts = [float(p) for p in (t.d1[0], t.d2[0], t.e[0]) if 0 < p < 1]
        v = integrate.quad(lambda x: t(np.array([[x]]))[0, 0], 0, 1, points=pts, limit=2000)[0]
        assert abs(v - t.integral(np.zeros((1, 1)), np.ones((1, 1)))[0, 0]) < 1e-7


@pytest.mark.parametrize("dim", (1, 2))
def test_panels_always_tile_the_domain(dim):
    env = QuadEnv(Problem.sample(np.random.default_rng(1), 32, dim), 15)
    rng = np.random.default_rng(0)
    env.reset()
    done = False
    while not done:
        _, _, done = env.step(rng.integers(0, env.n, 32), rng.integers(0, env.n_ops, 32))
        w = (env.hi - env.lo)[:, : env.n]
        assert (w > 0).all()
        assert np.allclose(w.prod(-1).sum(1), 1)
    exact = env.f.exact(env.lo[:, : env.n], env.hi[:, : env.n]).sum(1)
    assert np.allclose(exact, env.total)
    assert env.evals == env.n_samples * (1 + 2 * 15)


@pytest.mark.parametrize("dim", (1, 2))
def test_agent_never_sees_the_true_error(dim):
    """Features must not change when the exact answers are corrupted."""
    a, b = (QuadEnv(Problem.sample(np.random.default_rng(3), 8, dim), 6) for _ in range(2))
    b.f.exact = lambda lo, hi: np.random.default_rng(0).normal(size=lo.shape[:2])
    a.reset(), b.reset()
    for _ in range(4):
        fa, _, _ = a.step(*BASELINES["greedy_bisect"](a))
        fb, _, _ = b.step(*BASELINES["greedy_bisect"](b))
        assert np.array_equal(fa, fb)


@pytest.mark.parametrize("dim", (1, 2))
def test_rewards_sum_to_total_error_drop_and_policy_runs(dim):
    env = QuadEnv(Problem.sample(np.random.default_rng(4), 16, dim), 8)
    ag = DQNAgent(env.n_feat, env.n_ops)
    f, total, start, done = env.reset(), 0, env.log_error(), False
    while not done:
        f, r, done = env.step(*ag.act(f, env.n))
        total = total + r
    assert np.allclose(total, start - env.log_error())
    assert np.isfinite(rollout(env, ag.policy)).all()
