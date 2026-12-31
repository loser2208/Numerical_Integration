# Results

500 unseen test functions per family. All methods use the same number of function evaluations.
Errors are geometric means of the absolute error (lower is better).

## 1D (615 evaluations)

| Family | Uniform | Worst panel, random split | Classic adaptive (bisection) | Worst panel, jump split | SciPy quad (QUADPACK QAGS) | RL agent | RL gain over bisection (95% CI) |
|---|---|---|---|---|---|---|---|
| discontinuous | 1.1e-03 | 4.7e-07 | 4.6e-07 | 8.4e-09 | 2.4e-05 | 1.3e-08 | 35x (17-73.6) |
| oscillatory | 8.2e-11 | 9.7e-06 | 1.1e-08 | 1.2e-05 | 1.1e-09 | 5.4e-09 | 2.05x (1.15-3.56) |
| singular | 2.5e-03 | 2.1e-06 | 2.1e-06 | 1.5e-07 | 3.4e-07 | 1.8e-09 | 1.22e+03x (912-1.66e+03) |
| mixed | 3.2e-03 | 1.7e-04 | 1.7e-04 | 1.7e-05 | 1.5e-03 | 6.3e-06 | 26.9x (21.1-34.2) |

Overall RL gain: 969x over Uniform; 212x over Worst panel, random split; 39.1x over Classic adaptive (bisection); 24x over Worst panel, jump split; 64.1x over SciPy quad (QUADPACK QAGS).
RL beats bisection on 75% of test functions.

Training seeds (3), geometric-mean error: discontinuous 1.3e-08, 9.8e-09, 9.3e-09; oscillatory 5.4e-09, 3.4e-09, 2.9e-09; singular 1.8e-09, 1.6e-09, 2.0e-09; mixed 6.3e-06, 8.0e-06, 9.7e-06. Tables use seed 0.

### Classic 1D functions outside the training families

| Function | Uniform | Worst panel, random split | Classic adaptive (bisection) | Worst panel, jump split | RL agent |
|---|---|---|---|---|---|
| `1/sqrt(x)` | 8.1e-03 | 4.3e-07 | 4.5e-05 | 1.4e-07 | 1.2e-11 |
| `log(x)` | 5.3e-05 | 2.5e-11 | 1.6e-09 | 9.9e-13 | 9.0e-13 |
| `\|x-1/3\|^-0.4` | 3.2e-02 | 1.4e-05 | 4.1e-05 | 5.1e-06 | 2.0e-06 |
| `sin(1/x)` | 9.0e-03 | 6.6e-04 | 4.1e-04 | 6.0e-04 | 6.8e-04 |
| `floor(7x)` | 3.5e-03 | 3.0e-02 | 9.5e-04 | 4.3e-03 | 1.1e-03 |
| `\|cos(20x)\|` | 2.0e-05 | 8.0e-05 | 1.2e-04 | 2.5e-05 | 1.9e-05 |

## 2D (3969 evaluations)

| Family | Uniform | Worst panel, random split | Classic adaptive (bisection) | Worst panel, jump split | RL agent | RL gain over bisection (95% CI) |
|---|---|---|---|---|---|---|
| discontinuous | 1.2e-02 | 6.4e-03 | 1.1e-03 | 5.5e-04 | 6.0e-04 | 1.8x (1.44-2.22) |
| oscillatory | 1.5e-07 | 7.5e-03 | 1.8e-07 | 1.9e-05 | 3.8e-08 | 4.66x (3.19-6.89) |
| singular | 6.2e-02 | 5.3e-02 | 1.5e-02 | 5.1e-03 | 7.3e-03 | 2.07x (1.89-2.28) |
| mixed | 6.4e-02 | 5.1e-02 | 3.5e-02 | 2.2e-02 | 3.0e-02 | 1.16x (1.03-1.32) |

Overall RL gain: 6.06x over Uniform; 71.3x over Worst panel, random split; 2.12x over Classic adaptive (bisection); 3.93x over Worst panel, jump split.
RL beats bisection on 62% of test functions.

### Classic 2D functions outside the training families

| Function | Uniform | Worst panel, random split | Classic adaptive (bisection) | Worst panel, jump split | RL agent |
|---|---|---|---|---|---|
| `disc x^2+y^2<1` | 1.3e-03 | 2.4e-03 | 6.7e-05 | 1.6e-03 | 6.6e-04 |
| `diagonal jump x+y>0.7` | 6.3e-04 | 8.1e-05 | 9.2e-04 | 3.8e-04 | 8.5e-05 |
| `1/sqrt(x+y)` | 1.7e-05 | 8.0e-06 | 4.1e-09 | 8.9e-10 | 1.7e-06 |
| `\|x-y\|^-0.4` | 9.4e-02 | 6.8e-02 | 3.8e-02 | 3.0e-02 | 5.9e-03 |
| `1/sqrt(xy)` | 1.5e-01 | 4.2e-02 | 5.6e-02 | 1.7e-03 | 7.6e-03 |
