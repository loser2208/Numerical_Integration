"""Compare the trained agents with the baselines at an equal number of function evaluations.

Test functions use a random seed never used in training or model selection.
Writes results/summary.json, results/RESULTS.md and two figures.
"""
import glob, json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate, special

from rlquad.agent import DQNAgent
from rlquad.env import QuadEnv
from rlquad.functions import FAMILIES, Problem
from rlquad.policies import BASELINES, rollout
from train import BUDGET

N, TEST_SEED, EPS = 500, 777, 1e-16
LABEL = {"uniform": "Uniform", "greedy_random": "Worst panel, random split",
         "greedy_bisect": "Classic adaptive (bisection)", "greedy_jump": "Worst panel, jump split",
         "scipy_quad": "SciPy quad (QUADPACK QAGS)", "rl": "RL agent"}


class Fixed:
    """A classic integrand with a known integral, used outside the training families."""
    def __init__(self, f, value, dim):
        self.f, self.value, self.dim, self.fam = f, value, dim, np.zeros(1, int)

    def __call__(self, *x):
        with np.errstate(all="ignore"):
            v = np.asarray(self.f(*x), float)
        return np.where(np.isfinite(v), v, 0.0)

    def exact(self, lo, hi):
        whole = (lo == 0).all(-1) & (hi == 1).all(-1)
        return np.where(whole, self.value, np.nan)


OOD = {
    1: {"1/sqrt(x)": (lambda x: x**-0.5, 2.0),
        "log(x)": (np.log, -1.0),
        "|x-1/3|^-0.4": (lambda x: np.abs(x - 1 / 3) ** -0.4, ((1 / 3) ** 0.6 + (2 / 3) ** 0.6) / 0.6),
        "sin(1/x)": (lambda x: np.sin(1 / x), np.sin(1) - special.sici(1)[1]),
        "floor(7x)": (lambda x: np.floor(7 * x), 3.0),
        "|cos(20x)|": (lambda x: np.abs(np.cos(20 * x)), (12 + np.sin(20 - 6 * np.pi)) / 20)},
    2: {"disc x^2+y^2<1": (lambda x, y: (x * x + y * y < 1) * 1.0, np.pi / 4),
        "diagonal jump x+y>0.7": (lambda x, y: (x + y > 0.7) * 1.0, 1 - 0.7**2 / 2),
        "1/sqrt(x+y)": (lambda x, y: (x + y) ** -0.5, 4 / 3 * (2**1.5 - 2)),
        "|x-y|^-0.4": (lambda x, y: np.abs(x - y) ** -0.4, 2 / (0.6 * 1.6)),
        "1/sqrt(xy)": (lambda x, y: (x * y) ** -0.5, 4.0)},
}


def scipy_errors(prob, evals):
    lim = (evals // 21 + 1) // 2            # QAGS uses 21*(2*limit-1) evaluations
    out = []
    for i in range(len(prob.fam)):
        f = prob.terms[0][0].take(np.array([i]))
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                v = integrate.quad(lambda x: f(np.array([[x]]))[0, 0], 0, 1, limit=lim, epsabs=0, epsrel=1.2e-14)[0]
        out.append(abs(v - f.integral(np.zeros((1, 1)), np.ones((1, 1)))[0, 0]))
    return np.array(out)


def gain_ci(base, rl, rng):
    """Geometric-mean error ratio base/rl with a 95% paired bootstrap interval."""
    d = np.log10(base + EPS) - np.log10(rl + EPS)
    b = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
    return [float(10 ** x) for x in (d.mean(), *np.percentile(b, [2.5, 97.5]))]


def main():
    summary, curves = {}, {}
    rng = np.random.default_rng(0)
    for dim in (1, 2):
        agents = [DQNAgent.load(p) for p in sorted(glob.glob(f"models/dqn_{dim}d_seed*.pt"))]
        T = BUDGET[dim]
        S = summary[f"{dim}d"] = {"evaluations": None, "agents": len(agents), "families": {}, "ood": {}}
        pooled = {}
        for k, fam in enumerate(FAMILIES):
            prob = Problem.sample(np.random.default_rng(TEST_SEED + k), N, dim, k)
            env = QuadEnv(prob, T)
            E = {m: rollout(env, p, np.random.default_rng(1)) for m, p in BASELINES.items()}
            S["evaluations"] = env.evals
            seeds = [rollout(env, a.policy) for a in agents]
            E["rl"] = seeds[0]
            fin = {m: e[-1] for m, e in E.items()}
            if dim == 1:
                fin["scipy_quad"] = scipy_errors(prob, env.evals)
            for m, e in fin.items():
                pooled.setdefault(m, []).append(e)
            curves[dim, fam] = E
            S["families"][fam] = {
                "median_error": {m: float(np.median(e)) for m, e in fin.items()},
                "geomean_error": {m: float(10 ** np.log10(e + EPS).mean()) for m, e in fin.items()},
                "rl_seeds_geomean": [float(10 ** np.log10(e[-1] + EPS).mean()) for e in seeds],
                "gain": {m: gain_ci(e, fin["rl"], rng) for m, e in fin.items() if m != "rl"},
                "win_rate_vs_bisection": float((fin["rl"] < fin["greedy_bisect"]).mean())}
        pooled = {m: np.concatenate(e) for m, e in pooled.items()}
        S["overall_gain"] = {m: gain_ci(e, pooled["rl"], rng) for m, e in pooled.items() if m != "rl"}
        S["overall_win_rate_vs_bisection"] = float((pooled["rl"] < pooled["greedy_bisect"]).mean())
        for name, (f, val) in OOD[dim].items():
            env = QuadEnv(Fixed(f, val, dim), T)
            S["ood"][name] = {m: float(rollout(env, p, np.random.default_rng(1))[-1][0])
                              for m, p in {**BASELINES, "rl": agents[0].policy}.items()}
    json.dump(summary, open("results/summary.json", "w"), indent=1)

    md = ["# Results", "", f"{N} unseen test functions per family. All methods use the same number of function evaluations.",
          "Errors are geometric means of the absolute error (lower is better).", ""]
    for dim in (1, 2):
        S = summary[f"{dim}d"]
        ms = [m for m in LABEL if m in S["families"]["singular"]["geomean_error"]]
        md += [f"## {dim}D ({S['evaluations']} evaluations)", "", "| Family | " + " | ".join(LABEL[m] for m in ms) + " | RL gain over bisection (95% CI) |",
               "|" + "---|" * (len(ms) + 2)]
        for fam, r in S["families"].items():
            g = r["gain"]["greedy_bisect"]
            md.append(f"| {fam} | " + " | ".join(f"{r['geomean_error'][m]:.1e}" for m in ms) + f" | {g[0]:.3g}x ({g[1]:.3g}-{g[2]:.3g}) |")
        md += ["", "Overall RL gain: " + "; ".join(f"{g[0]:.3g}x over {LABEL[m]}" for m, g in S["overall_gain"].items()) + ".",
               f"RL beats bisection on {S['overall_win_rate_vs_bisection']:.0%} of test functions.", ""]
        if S["agents"] > 1:
            md += [f"Training seeds ({S['agents']}), geometric-mean error: " + "; ".join(
                f"{fam} " + ", ".join(f"{x:.1e}" for x in r["rl_seeds_geomean"]) for fam, r in S["families"].items()) + ". Tables use seed 0.", ""]
        md += [f"### Classic {dim}D functions outside the training families", "", "| Function | " + " | ".join(LABEL[m] for m in (*BASELINES, "rl")) + " |", "|" + "---|" * 6]
        md += [f"| `{n.replace('|', chr(92)+'|')}` | " + " | ".join(f"{r[m]:.1e}" for m in (*BASELINES, "rl")) + " |" for n, r in S["ood"].items()] + [""]
    open("results/RESULTS.md", "w").write("\n".join(md))

    fig, ax = plt.subplots(2, 4, figsize=(15, 6.5), constrained_layout=True)
    style = {"uniform": ("#9aa0a6", ":"), "greedy_bisect": ("#1f77b4", "--"), "greedy_jump": ("#2ca02c", "-."), "rl": ("#d62728", "-")}
    for (dim, fam), E in curves.items():
        a = ax[dim - 1, FAMILIES.index(fam)]
        per = 15 if dim == 1 else 49
        for m, (c, ls) in style.items():
            y = 10 ** np.log10(E[m] + EPS).mean(1)
            a.semilogy(per * (1 + 2 * np.arange(len(y))), y, color=c, ls=ls, lw=2, label=LABEL[m])
        a.set_title(f"{dim}D {fam}"); a.grid(alpha=.25)
        if dim == 2: a.set_xlabel("function evaluations")
    for r in ax: r[0].set_ylabel("absolute error (geometric mean)")
    ax[0, 0].legend(fontsize=9)
    fig.savefig("results/error_curves.png", dpi=130)

    env = QuadEnv(Problem.sample(np.random.default_rng(TEST_SEED + 3), 1, 2, 3), BUDGET[2])
    ag = DQNAgent.load("models/dqn_2d_seed0.pt")
    g = (np.arange(400) + .5) / 400
    Z = env.f(np.broadcast_to(g[None, :, None], (1, 400, 400)), np.broadcast_to(g[None, None, :], (1, 400, 400)))[0]
    fig, ax = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    for a, (nm, p) in zip(ax, (("Classic adaptive (bisection)", BASELINES["greedy_bisect"]), ("RL agent", ag.policy))):
        e = rollout(env, p)[-1][0]
        a.imshow(Z.T, origin="lower", extent=(0, 1, 0, 1), cmap="viridis", vmax=np.percentile(Z, 99.5))
        for lo, hi in zip(env.lo[0], env.hi[0]):
            a.add_patch(plt.Rectangle(lo, *(hi - lo), fill=False, ec="w", lw=.8))
        a.set_title(f"{nm}: error {e:.1e}"); a.set(xlabel="x", ylabel="y")
    fig.savefig("results/partition_2d.png", dpi=130)


if __name__ == "__main__":
    main()
