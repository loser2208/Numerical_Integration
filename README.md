# Adaptive Numerical Integration using Reinforcement Learning

A Double DQN agent learns **where** and **how** to split the domain when integrating
discontinuous, highly oscillatory and singular functions in 1D and 2D.

At the same number of function evaluations, on 2,000 unseen test functions per dimension
(geometric mean of the absolute error):

| | RL vs classic adaptive bisection | RL vs uniform splitting |
|---|---|---|
| 1D, all families | **39x lower error** | 969x lower |
| 1D, singular | **1,200x lower error** | - |
| 2D, all families | **2.1x lower error** | 6.1x lower |

Full tables with confidence intervals: [results/RESULTS.md](results/RESULTS.md).

![Error against evaluations](results/error_curves.png)

This is a December 2026 re-implementation of an earlier Colab project whose code was lost.
Every number here comes from this code.

## Method

- **State:** the current panels (intervals or rectangles). Each is described by its normalised
  function samples, its Gauss-Kronrod error estimate, its size and the remaining budget.
- **Action:** choose a panel and a split: the middle, 10% from the left, 10% from the right,
  or the largest jump between neighbouring samples. In 2D each split exists for x and y.
- **Reward:** the drop in log10 of the true error. The training functions have closed-form
  integrals, so the true error is known. The agent never sees it (there is a test for this).
- **Network:** one small MLP scores every (panel, split) pair with shared weights, so the
  policy does not depend on panel order.
- **Training:** Double DQN with replay and a soft target network, on a CPU. 1D: about 10 minutes,
  3 seeds. 2D: about 30 minutes, 1 seed.
- **Rules:** G7-K15 in 1D (615 evaluations); a G3-K7 tensor product in 2D (3,969 evaluations).

![2D panels](results/partition_2d.png)

One 2D mixed example, shown to illustrate the learned splits. On this particular function bisection has the lower error.

## Limitations

- "Split the worst panel at its largest jump" is a strong hand-written rule. It is slightly better
  than the agent on 1D discontinuous functions and on most non-oscillatory 2D families.
- Uniform splitting is best for purely oscillatory 1D functions, and SciPy's `quad` is also
  slightly better there.
- 2D gains are small, and only one 2D training seed was run.
- On classic functions outside the training families the results are mixed (see RESULTS.md):
  the agent is far better on `1/sqrt(x)`, but worse than bisection on `sin(1/x)` and on a disc.
- Equal evaluations is not equal time: running the network adds overhead, so this pays off only
  when the integrand is expensive.

## Run

```bash
pip install -r requirements.txt
python -m pytest -q tests
python train.py --dim 1 --minutes 10 --seed 0
python train.py --dim 2 --minutes 32 --seed 0
python evaluate.py          # writes results/
```

The trained models are included, so `evaluate.py` works straight away. It all runs on Google Colab.
