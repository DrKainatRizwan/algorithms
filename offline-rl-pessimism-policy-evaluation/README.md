# Offline Reinforcement Learning: Pessimistic Planning, Safe Policy Improvement and Off-Policy Evaluation

## Overview

Offline (batch) reinforcement learning has to produce a good policy from a fixed
log of transitions, with no further interaction. The central difficulty is that
actions the log rarely contains have noisy value estimates, and a maximising
planner actively seeks out the ones whose noise happens to be optimistic.

This package implements, for finite MDPs and using only NumPy:

| Module | Contents |
|--------|----------|
| `mdp.py` | Exact policy evaluation and policy iteration; cliff grid, GARNET and noisy-arm chain environments |
| `data.py` | Behaviour policies, trajectory logging, maximum-likelihood model |
| `planners.py` | Behaviour cloning, certainty equivalence, VI-LCB, SPIBB, discrete BCQ, tabular CQL |
| `evaluation.py` | IS, weighted IS, per-decision IS, FQE, doubly robust, weighted DR, marginalised IS |
| `intervals.py` | Episode bootstrap and empirical-Bernstein high-confidence lower bounds |

## How the algorithms work

**Planning.** Every learner starts from visit counts `n(s,a)`, the empirical
transitions `P̂` and mean rewards `r̂`.

- *Certainty equivalence* solves the empirical MDP as if it were exact.
- *VI-LCB* subtracts an uncertainty penalty in each backup,
  `Q = r̂ - b(s,a) + γ P̂V`, with a Hoeffding, Bernstein or Weissman `b`. Iterates
  are kept non-decreasing from `r_min/(1-γ)`. When `b` is a valid confidence
  width, `V(s) ≤ V^π(s)` for the returned policy.
- *SPIBB* copies the baseline on pairs with `n(s,a) < n_min` and moves only the
  remaining probability mass to the best well-observed action.
- *BCQ* restricts the max in the backup to actions with
  `π̂_b(a|s) ≥ τ · max π̂_b(·|s)`.
- *CQL(H)* adds `α (log Σ_a exp Q(s,a) - E_data Q(s,·))` to the Bellman error.
  This implementation backs up the value of the soft policy `softmax(Q)`. At a
  fixed point that value underestimates the soft policy's value in the empirical
  model, because the Bellman residual averaged under the soft policy equals
  minus `α` times a chi-square divergence. A hard-max backup does not give this
  guarantee.

**Evaluation.** All estimators target the `H`-step discounted return, where `H`
is the logged trajectory length. With `ρ_t = π(a_t|s_t)/μ(a_t|s_t)`:

- IS weights the whole return by `∏ρ_t`; per-decision IS weights reward `t` only
  by ratios up to `t`. Weighted forms self-normalise, trading bias for variance.
- FQE fits `Q_t` backwards in the empirical model (in the tabular case this is
  the direct method).
- Doubly robust adds importance-weighted Bellman residuals to the model
  estimate. The model is cross-fitted so no episode corrects itself.
- Marginalised IS propagates state marginals forward instead of multiplying
  ratios along trajectories.

## Complexity

`S` states, `A` actions, `N = n·H` logged transitions, `K` sweeps.

| Procedure | Time | Space |
|-----------|------|-------|
| Model fitting | O(N + S²A) | O(S²A) |
| Certainty equivalence, VI-LCB, BCQ, CQL | O(K·S²A) | O(S²A) |
| SPIBB (policy iteration) | O(K·(S³ + S²A)) | O(S²A) |
| IS family | O(N) | O(N) |
| FQE | O(N + H·S²A) | O(S²A + H·SA) |
| Doubly robust, `F` folds | O(F·(N + H·S²A)) | O(S²A + H·SA + N) |
| Marginalised IS | O(N + H·S²) | O(S² + N) |
| Bootstrap, `B` resamples | B × estimator cost | estimator cost |

## Usage

```python
import numpy as np
import offline_rl as orl

mdp = orl.cliff_grid()
behaviour = orl.epsilon_greedy(mdp.optimal_policy(), 0.5)
data = orl.collect(mdp, behaviour, n_episodes=200, horizon=40,
                   rng=np.random.default_rng(0))

plan = orl.pessimistic_value_iteration(data, mdp.gamma, r_range=(-1, 1), scale=0.1)
target = orl.epsilon_greedy(plan.policy, 0.3)

print(orl.doubly_robust(data, target, mdp.gamma, weighted=True))
print(mdp.value(target, horizon=data.horizon))  # ground truth
```

Run the tests and demo:

```bash
python -m pytest -q
python examples/demo.py
```

## Results

Output of `examples/demo.py` (runs in a few seconds).

**Policy learning**: normalised return (random = 0, optimal = 100), mean / worst
over 20 datasets of 40 episodes each.

| Method | Noisy arms | Cliff grid | GARNET-30 |
|--------|-----------:|-----------:|----------:|
| Behaviour cloning | 80.3 / 78.3 | 67.2 / 58.9 | 37.5 / 33.8 |
| Certainty equivalence | -6.3 / -14.3 | 99.9 / 99.7 | 98.5 / 95.8 |
| VI-LCB (Bernstein, scale 0.1) | 100.0 / 100.0 | 100.0 / 99.9 | 99.9 / 98.4 |
| SPIBB (n_min = 10) | 75.5 / 48.2 | 90.7 / 85.7 | 49.5 / 43.3 |
| BCQ (τ = 0.3) | 100.0 / 100.0 | 100.0 / 99.9 | 99.7 / 98.4 |
| CQL (α = 0.2) | 100.0 / 100.0 | 99.1 / 84.4 | 99.9 / 99.8 |

Reading the table:

- Certainty equivalence is near-optimal when rewards are deterministic, but does
  worse than random once rare actions carry noisy rewards.
- The behaviour policies here are perturbations of good policies (on the noisy
  chain, of the optimal one), which favours methods that stay close to the data.
- SPIBB is deliberately cautious: with small logs most pairs fall below `n_min`,
  so it stays near the baseline.
- Penalty scales and thresholds were fixed by hand, not selected from the data.
  A scale of 0.1 is far below what the theoretical confidence width requires.

**Off-policy evaluation**: RMSE over 50 datasets, horizon 10, true value 4.208,
uniform behaviour.

| Estimator | n = 50 | n = 200 | n = 1000 |
|-----------|-------:|--------:|---------:|
| IS | 3.750 | 4.435 | 4.113 |
| Weighted IS | 0.589 | 0.422 | 0.273 |
| Per-decision IS | 2.720 | 1.402 | 0.648 |
| Weighted PDIS | 0.277 | 0.180 | 0.085 |
| FQE / direct | 0.066 | 0.027 | 0.012 |
| Doubly robust | 0.164 | 0.147 | 0.041 |
| Weighted DR | 0.148 | 0.072 | 0.036 |
| Marginalised IS | 1.621 | 0.652 | 0.246 |

FQE wins here because the tabular model is correctly specified; this would not
carry over to misspecified function approximation. Trajectory-wise IS is
heavy-tailed, so its empirical RMSE need not fall monotonically over 50 trials.

At `n = 1000` the 90% bootstrap interval for DR is [4.170, 4.256], while the 95%
high-confidence lower bound is only 2.164: distribution-free guarantees are much
wider than resampling intervals.

**Certified values** (Weissman penalty, 5-state GARNET, γ = 0.5):

| Transitions | Certified lower bound | True value of policy |
|------------:|----------------------:|---------------------:|
| 1,000 | 0.608 | 1.369 |
| 10,000 | 1.148 | 1.400 |
| 100,000 | 1.323 | 1.400 |

The certificate assumes bounded rewards and treats visit counts as fixed.

## References

- D. Precup, R. Sutton, S. Singh. *Eligibility traces for off-policy policy evaluation.* ICML, 2000.
- R. Munos, C. Szepesvári. *Finite-time bounds for fitted value iteration.* JMLR, 2008.
- A. Maurer, M. Pontil. *Empirical Bernstein bounds and sample variance penalization.* COLT, 2009.
- T. Weissman et al. *Inequalities for the L1 deviation of the empirical distribution.* HP Labs, 2003.
- P. Thomas, G. Theocharous, M. Ghavamzadeh. *High-confidence off-policy evaluation.* AAAI, 2015.
- N. Jiang, L. Li. *Doubly robust off-policy value evaluation for reinforcement learning.* ICML, 2016.
- P. Thomas, E. Brunskill. *Data-efficient off-policy policy evaluation for reinforcement learning.* ICML, 2016.
- S. Fujimoto, D. Meger, D. Precup. *Off-policy deep reinforcement learning without exploration.* ICML, 2019.
- R. Laroche, P. Trichelair, R. Tachet des Combes. *Safe policy improvement with baseline bootstrapping.* ICML, 2019.
- T. Xie, Y. Ma, Y.-X. Wang. *Towards optimal off-policy evaluation for reinforcement learning with marginalized importance sampling.* NeurIPS, 2019.
- A. Kumar, A. Zhou, G. Tucker, S. Levine. *Conservative Q-learning for offline reinforcement learning.* NeurIPS, 2020.
- Y. Jin, Z. Yang, Z. Wang. *Is pessimism provably efficient for offline RL?* ICML, 2021.
- P. Rashidinejad et al. *Bridging offline reinforcement learning and imitation learning: a tale of pessimism.* NeurIPS, 2021.

---

**Author:** Dr. Kainat Rizwan
