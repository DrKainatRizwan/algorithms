# Contextual Bandits: LinUCB, Linear Thompson Sampling and Off-Policy Evaluation

## Overview
A from-scratch NumPy implementation of linear contextual bandit learners and of the
estimators used to evaluate a new policy from logged data collected by a different one.
The package covers:

- **Environments** – linear-Gaussian and logistic-Bernoulli bandits with known reward functions, so true policy values are computable.
- **Learners** – disjoint LinUCB, linear Thompson sampling and epsilon-greedy, all built on a Sherman-Morrison ridge estimator.
- **Target/logging policies** – softmax and epsilon-greedy stochastic policies exposing exact action probabilities.
- **Off-policy evaluation** – IPS (with clipping), self-normalised IPS, direct method, doubly robust, effective sample size and bootstrap confidence intervals.

## How it works
Each arm `a` keeps `A_a = λI + Σ x xᵀ` and `b_a = Σ r x`. The ridge estimate is `θ̂_a = A_a⁻¹ b_a`;
`A_a⁻¹` is updated in O(d²) per round using Sherman-Morrison.

- **LinUCB** plays `argmax_a θ̂_aᵀx + α·sqrt(xᵀA_a⁻¹x)` (optimism in the face of uncertainty).
- **Thompson** samples `θ̃_a ~ N(θ̂_a, s²A_a⁻¹)` and plays the best sampled arm.
- **IPS**: `V̂ = mean( π(a|x)/μ(a|x) · r )`, unbiased under full support but high variance.
- **SNIPS** divides by the sum of weights instead of `n`: biased but consistent, with lower variance.
- **DM**: `mean Σ_a π(a|x) q̂(x,a)` with a per-arm ridge reward model; low variance, biased if the model is wrong.
- **DR**: `mean[ Σ_a π(a|x) q̂(x,a) + w (r − q̂(x,a_logged)) ]`, unbiased if either propensities or the model are right.

## Complexity
| Operation | Time | Space |
|---|---|---|
| Ridge update | O(d²) | O(d²) per arm |
| LinUCB / greedy selection | O(K d²) | O(K d²) |
| Thompson selection | O(K d³) (Cholesky) | O(K d²) |
| IPS / SNIPS / DM / DR on n logs | O(n K d) | O(n K) |
| Bootstrap CI, B resamples | O(B · n) | O(n) |

LinUCB regret is Õ(d√T) with the appropriate confidence radius.

## Usage
```python
import numpy as np
from contextual_bandits import *

env = LinearBanditEnv(n_arms=6, dim=8, noise=0.1, seed=0)
print(run_online(env, LinUCB(6, 8, alpha=0.5), horizon=3000).cumulative[-1])

logger = SoftmaxPolicy(np.random.default_rng(1).standard_normal((6, 8)), 1.0)
target = SoftmaxPolicy(env.theta * 2, 0.5)
data = collect_logged_data(env, logger, 5000, np.random.default_rng(0))
P = target.probs(data.X)
model = fit_reward_model(data, 6)
print(snips(data, P), doubly_robust(data, P, model))
```

Run `python examples/demo.py` for the full demo and `python -m pytest -q` for the tests.

## Results (from `examples/demo.py`)
Cumulative pseudo-regret, 6 arms, d = 8, T = 3000, mean of 3 seeds:

| Policy | Regret @ T/3 | Regret @ T |
|---|---|---|
| Random | 438.88 | 1311.73 |
| ε-greedy (0.05) | 53.68 | 104.03 |
| LinUCB (α=0.5) | 19.90 | 21.31 |
| Linear TS (s=0.1) | 22.68 | 26.30 |

Off-policy evaluation, true target value 0.2957 (logging value −0.0400); mean absolute error over 10 replications:

| n logged | IPS | SNIPS | DM | DR |
|---|---|---|---|---|
| 200 | 0.0610 | 0.0391 | 0.0649 | 0.0233 |
| 1000 | 0.0233 | 0.0126 | 0.0117 | 0.0085 |
| 5000 | 0.0204 | 0.0117 | 0.0029 | 0.0023 |
| 20000 | 0.0048 | 0.0030 | 0.0016 | 0.0020 |

At n = 5000 the effective sample size is 764; the SNIPS 95% bootstrap interval is [0.2752, 0.3209].

## References
- L. Li, W. Chu, J. Langford, R. Schapire. *A Contextual-Bandit Approach to Personalized News Article Recommendation*, WWW 2010.
- Y. Abbasi-Yadkori, D. Pál, C. Szepesvári. *Improved Algorithms for Linear Stochastic Bandits*, NeurIPS 2011.
- S. Agrawal, N. Goyal. *Thompson Sampling for Contextual Bandits with Linear Payoffs*, ICML 2013.
- M. Dudík, J. Langford, L. Li. *Doubly Robust Policy Evaluation and Learning*, ICML 2011.
- A. Swaminathan, T. Joachims. *The Self-Normalized Estimator for Counterfactual Learning*, NeurIPS 2015.

---

**Author:** Dr. Kainat Rizwan
