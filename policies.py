"""Hand-written baselines. All of them use the same rule and the same budget as the agent."""
import numpy as np


def worst_panel(env):
    return env.E[:, : env.n].argmax(1)


def _axis(env, p):
    return env.axis_err[np.arange(env.B), p].astype(int) if env.dim == 2 else np.zeros(env.B, int)


def greedy_bisect(env, rng=None):
    """Classic adaptive quadrature (QUADPACK QAG style): halve the worst panel."""
    p = worst_panel(env)
    return p, 4 * _axis(env, p)


def greedy_jump(env, rng=None):
    """Strong heuristic: split the worst panel at its largest sample jump."""
    p = worst_panel(env)
    return p, 4 * _axis(env, p) + 3


def greedy_random(env, rng):
    """Worst panel, random split. Shows how much the learned split choice matters."""
    return worst_panel(env), rng.integers(0, env.n_ops, env.B)


def uniform(env, rng=None):
    """Non-adaptive: always halve the largest panel along its longest side."""
    w = (env.hi - env.lo)[:, : env.n]
    p = w.prod(-1).argmax(1)
    return p, 4 * w[np.arange(env.B), p].argmax(-1)


BASELINES = {"uniform": uniform, "greedy_random": greedy_random,
             "greedy_bisect": greedy_bisect, "greedy_jump": greedy_jump}


def rollout(env, policy, rng=None):
    """Returns the absolute error after every split, shape (T+1, B)."""
    env.reset()
    errs, done = [env.abs_error()], False
    while not done:
        _, _, done = env.step(*policy(env, rng))
        errs.append(env.abs_error())
    return np.array(errs)
