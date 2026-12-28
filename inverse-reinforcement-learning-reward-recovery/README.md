# Inverse Reinforcement Learning: Recovering Rewards from Behaviour

Reinforcement learning turns a reward into behaviour. Inverse reinforcement
learning (IRL) goes the other way: given demonstrations, find a reward that
explains them. A reward is a more portable summary of intent than a policy, so
it can be replanned on a map the demonstrator never saw.

This project implements the main families of IRL from scratch (NumPy only) on
finite-horizon tabular MDPs, where planning, occupancy measures and feature
expectations are all exact.

| Module | Contents |
|--------|----------|
| `mdp.py` | MDP container, backward induction, occupancy measures |
| `demonstrations.py` | Terrain gridworlds, trajectory sampling, behaviour cloning |
| `maxent.py` | Maximum entropy and maximum causal entropy IRL |
| `apprenticeship.py` | Abbeel-Ng projection method and MWAL |
| `bayesian.py` | Metropolis-Hastings Bayesian IRL with credible intervals |
| `preferences.py` | Bradley-Terry reward learning with active queries |
| `evaluation.py` | Regret, normalised return, potential shaping, EPIC distance |

## How it works

Rewards are linear, `r(s) = w · φ(s)`, so the value of any policy is `w · μ`,
where `μ = E[Σ γᵗ φ(sₜ)]` is its feature expectation.

**Maximum causal entropy.** Among all policies that reproduce the expert's `μ_E`,
pick the one with the largest causal entropy. The dual is convex in `w`:

    G(w) = E_s0[V_soft(s0; w)] − w · μ_E        ∇G = μ(π_w) − μ_E

with `Q_t = r + γ E[V_{t+1}]` and `V_t = log Σ_a exp Q_t`. It is minimised with
backtracking gradient descent. The older trajectory-entropy model backs up
`log E[exp V]` instead. That amounts to assuming the agent can influence
transition noise, so its policy misses the target features once executed on the
true stochastic dynamics.

**Apprenticeship learning.** The projection method repeatedly solves the MDP for
the reward `μ_E − μ̄` and moves `μ̄` to the closest point on the segment towards the
new policy. MWAL treats the problem as a zero-sum game: an adversary reweights
features by multiplicative updates and the learner best-responds. If the signs of
the weights are known, it can do better than the demonstrator.

**Bayesian IRL.** The expert chooses actions with probability proportional to
`exp(β Q*(s,a))`. A random walk on the unit sphere samples the posterior over `w`.

**Preferences.** `P(τᵢ ≻ τⱼ) = σ(w · (Φᵢ − Φⱼ))` is fitted by Newton's method.
Active querying picks the pair with the largest Laplace-approximate information
gain, `log(1 + p(1−p) xᵀH⁻¹x)`.

**Identifiability.** Scaling a reward or adding `γΨ(s') − Ψ(s)` leaves optimal
behaviour unchanged, so rewards are compared through regret or the EPIC distance
rather than raw weights.

## Complexity

With `S` states, `A` actions, `K` features, horizon `H` (dense transitions):

| Operation | Time | Space |
|-----------|------|-------|
| Planning or occupancy pass | `O(H A S²)` | `O(H S A)` |
| Causal MaxEnt, per gradient evaluation | `O(H A S² + S K)` | `O(H S A)` |
| Trajectory MaxEnt, per gradient evaluation | `O(H A S²)` | `O(H A S²)` |
| Projection method or MWAL, `I` rounds | `O(I H A S²)` | `O(I H S A)` |
| Bayesian IRL, `N` samples | `O(N H A S²)` | `O(N K + H S A)` |
| Preference fit, `n` queries | `O(n K² + K³)` per Newton step | `O(n K + K²)` |

## Usage

```python
import numpy as np
import inverse_reward_learning as irl

mdp = irl.terrain_gridworld(seed=1)
true_w = np.array([0.0, -0.7, -0.3, 0.65])
q, _ = irl.q_values(mdp, mdp.reward(true_w))
demos = irl.sample_trajectories(mdp, irl.boltzmann_policy(q, 6.0), 50, seed=2)

mu = irl.empirical_feature_expectations(mdp, demos)
fit = irl.maxent_irl(mdp, mu, l2=1e-2)
print(irl.regret(mdp, mdp.reward(true_w), mdp.reward(fit.weights)))

post = irl.bayesian_irl(mdp, demos, beta=6.0, n_samples=1000, seed=3)
print(post.mean, post.credible_interval(0.9))
```

```bash
python -m pytest -q
python examples/demo.py
```

## Results

From `examples/demo.py`: an 8x8 grid with four terrain types, slip 0.1 and
horizon 16. Scores are normalised returns (0 = uniformly random, 1 = optimal).
"New maps" averages ten unseen layouts.

| Demonstrations | Behaviour cloning | MaxEnt, training map | MaxEnt, new maps |
|---------------:|------------------:|---------------------:|-----------------:|
| 2 | 0.234 | 0.965 | 0.975 |
| 10 | 0.599 | 0.953 | 0.980 |
| 50 | 0.836 | 0.981 | 0.996 |
| 250 | 0.906 | 0.973 | 1.000 |

* **Stochastic dynamics (slip 0.4).** The executed feature gap is 0.006 for causal
  entropy and 5.416 for trajectory entropy.
* **Mediocre expert (return 0.530, optimum 7.605).** The projection method
  imitates it (0.523). MWAL with known weight signs reaches 7.170.
* **Bayesian IRL (50 demonstrations).** The posterior mean has cosine similarity
  0.966 with the true weights, and its EPIC distance to the true reward is 0.057
  (random weights: 0.778).
* **Preference queries (cosine similarity, mean of 20 runs):**

| Queries | Random pairs | Active pairs |
|--------:|-------------:|-------------:|
| 10 | 0.927 | 0.978 |
| 20 | 0.969 | 0.982 |
| 40 | 0.974 | 0.984 |

## Limitations

Rewards are linear in known state features and the dynamics are given. In the
MWAL experiment the sign vector is extra prior knowledge (the neutral terrain,
with true weight 0, is declared undesirable), so its result is not comparable to
methods that only see demonstrations.

## References

* A. Ng and S. Russell. *Algorithms for Inverse Reinforcement Learning.* ICML, 2000.
* A. Ng, D. Harada and S. Russell. *Policy Invariance under Reward Transformations.* ICML, 1999.
* P. Abbeel and A. Ng. *Apprenticeship Learning via Inverse Reinforcement Learning.* ICML, 2004.
* U. Syed and R. Schapire. *A Game-Theoretic Approach to Apprenticeship Learning.* NeurIPS, 2007.
* D. Ramachandran and E. Amir. *Bayesian Inverse Reinforcement Learning.* IJCAI, 2007.
* B. Ziebart, A. Maas, J. A. Bagnell and A. Dey. *Maximum Entropy Inverse Reinforcement Learning.* AAAI, 2008.
* B. Ziebart. *Modeling Purposeful Adaptive Behavior with the Principle of Maximum Causal Entropy.* PhD thesis, CMU, 2010.
* D. Brown, W. Goo, P. Nagarajan and S. Niekum. *Extrapolating Beyond Suboptimal Demonstrations (T-REX).* ICML, 2019.
* A. Gleave, M. Dennis, S. Legg, S. Russell and J. Leike. *Quantifying Differences in Reward Functions.* ICLR, 2021.

---

**Author:** Dr. Kainat Rizwan
