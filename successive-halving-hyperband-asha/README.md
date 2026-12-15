# Multi-Fidelity Hyperparameter Search: Successive Halving, Hyperband and ASHA

## Overview

Training a model to completion for every candidate hyperparameter setting is wasteful: most settings are visibly poor after a small fraction of the budget. This project implements the bandit-based early-stopping family of tuners from scratch (NumPy only):

- **Successive Halving (SHA)** – train many configurations briefly, keep the best `1/eta`, repeat with `eta` times more budget.
- **Hyperband** – hedges over SHA brackets with different exploration/exploitation trade-offs, since the right amount of early stopping is not known in advance.
- **ASHA** – asynchronous SHA, simulated with a discrete-event scheduler so that workers never wait at a rung barrier.
- **Random search** – full-fidelity baseline.

Two objectives are included: a synthetic learning-curve benchmark with slow-starting configurations, and a real resumable momentum-SGD logistic regression task where the budget is the number of epochs.

## How it works

For a bracket with `n` configurations and minimum budget `r`, rung `i` trains `floor(n / eta^i)` survivors at budget `r * eta^i`. Promoted trials resume from their checkpoint, so only the incremental budget is charged. Hyperband with maximum budget `R` sets `s_max = floor(log_eta(R / r_min))` and runs, for `s = s_max..0`, a bracket of `n = ceil((s_max+1)/(s+1) * eta^s)` configurations starting at `r = R * eta^-s`.

ASHA replaces the barrier with a promotion rule: when a worker is free, look from the top rung downward for a trial in the best `1/eta` of its rung that has not yet been promoted; if none exists, start a new configuration at the bottom rung. The scheduler is an event heap in which a job's duration equals its incremental budget.

## Complexity

- SHA total cost is `O(n * R_eff * log_eta(R/r))` budget units, roughly `n * r * (log_eta n + 1)`, versus `n * R` for full-budget search.
- Hyperband spends `O((s_max+1)^2 * R)` budget units per repeat.
- Each ASHA promotion query sorts rungs, `O(K log K)` per rung of size `K`; memory is `O(trials)`.

## Usage

```python
import numpy as np
from hyperband_tuning import CurveBenchmark, hyperband, asha

obj = CurveBenchmark(max_budget=81)
res = hyperband(obj, min_budget=1, eta=3, rng=np.random.default_rng(0))
print(res.best().config, res.best().loss, res.total_cost)

res, stats = asha(obj, n_workers=8, min_budget=1, eta=3, rng=np.random.default_rng(0), max_jobs=200)
print(stats.makespan, stats.steady_utilisation)
```

Run `python examples/demo.py` for the full comparison and `python -m pytest -q` for the tests.

## Results

From `examples/demo.py` (synthetic curves, `R = 81`, `eta = 3`, mean of 20 seeds, regret = best full-budget loss minus the optimum 0.1):

| Method | Budget spent | Regret |
|---|---|---|
| Random search (30 configs, full budget) | 2430 | 0.1564 |
| Successive halving (81 configs) | 297 | 0.1051 |
| Hyperband (5 brackets) | 1581 | 0.0933 |

Parallel scheduling on 8 workers: ASHA finished 200 jobs in a makespan of 95.0 time units with 100% steady-state utilisation, against 103.0 for a single synchronous 81-configuration SHA bracket. On the logistic regression task Hyperband reached a validation loss of 0.4135 (chance 0.6931) using 357 epochs of training, compared with 1323 for evaluating the same number of trials at full budget.

## References

- K. Jamieson, A. Talwalkar. *Non-stochastic Best Arm Identification and Hyperparameter Optimization.* AISTATS 2016.
- L. Li, K. Jamieson, G. DeSalvo, A. Rostamizadeh, A. Talwalkar. *Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization.* JMLR 18, 2018.
- L. Li et al. *A System for Massively Parallel Hyperparameter Tuning* (ASHA). MLSys 2020.
- J. Bergstra, Y. Bengio. *Random Search for Hyper-Parameter Optimization.* JMLR 13, 2012.

---

**Author:** Dr. Kainat Rizwan
