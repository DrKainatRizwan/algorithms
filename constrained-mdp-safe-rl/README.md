# Constrained Reinforcement Learning: Occupancy-Measure LP, Primal-Dual Policy Optimisation and Safe Exploration

## Overview

A constrained Markov decision process (CMDP) asks for the policy with the highest discounted reward
among those whose discounted costs stay within budget:

    max  J_r(pi)    subject to    J_k(pi) <= d_k,   k = 1..K

Unlike ordinary MDPs, the optimal policy may need to randomise, and it depends on the start
distribution. This package (NumPy only) contains an exact solver, five iterative methods and two
model-based learners for unknown dynamics.

| Module | Contents |
|--------|----------|
| `mdp.py` | CMDP model, exact evaluation, occupancy measures, hazard grid and Garnet generators |
| `simplex.py` | Two-phase simplex with dual prices and an anti-cycling rule |
| `planning.py` | Occupancy-measure LP, policy iteration, deterministic enumeration, budget frontier |
| `primal_dual.py` | Dual subgradient, NPG primal-dual (plain and optimistic), PID Lagrangian, CRPO |
| `exploration.py` | Optimistic and pessimistic model-based learning with a safe baseline |

## How it works

**Linear program.** With normalised values `J = (1 - gamma) E[sum gamma^t r_t]`, every stationary
policy corresponds to an occupancy measure `d(s,a)` satisfying the flow equations

    sum_a d(s',a) - gamma sum_{s,a} P(s'|s,a) d(s,a) = (1 - gamma) rho(s')

Reward and costs are linear in `d`, so the CMDP is an LP and `pi(a|s) = d(s,a) / sum_a d(s,a)`.
The duals of the budget rows are shadow prices (the marginal reward per unit of extra budget), and a
basic solution randomises in at most `K` states. The optimal reward is concave and piecewise linear
in each budget.

**Lagrangian methods.** `L(pi, lambda) = J_r(pi) - sum_k lambda_k (J_k(pi) - d_k)`.

* *Dual subgradient*: exact best response to the prices, then a projected price step. Single
  iterates are deterministic and can oscillate; the average of their occupancies is what converges.
  Each dual value is a certified upper bound on the optimum.
* *NPG-PD*: simultaneous softmax natural-gradient ascent on the policy and gradient descent on the
  prices. The optimistic variant uses `2 g_t - g_{t-1}` to damp saddle-point rotation.
* *PID Lagrangian*: prices are a PID controller driven by the constraint error.
* *CRPO*: no prices; improve reward when feasible, otherwise reduce the worst violated cost.

**Unknown dynamics.** Both learners fit the transition kernel from counts and re-solve the LP with a
bonus `beta / sqrt(N(s,a))`. The optimistic learner subtracts it from costs. The pessimistic learner
adds it to costs and runs a strictly safe baseline whenever the resulting program is infeasible.

## Complexity

`S` states, `A` actions, `K` constraints, `T` iterations.

| Routine | Time | Space |
|---------|------|-------|
| Policy evaluation / occupancy | O(S^2 A + S^3) | O(S^2 A) |
| LP, one dense simplex pivot | O((S+K)(SA+K+S)) | O((S+K)(SA+K+S)) |
| Policy-gradient methods | O(T (S^3 + S^2 A + KSA)) | O(S^2 A + TK) |
| Dual subgradient | O(T I (S^3 + S^2 A)), `I` policy-iteration steps | O(S^2 A + TK) |
| Learner, `E` episodes of `H` steps | E LP solves + O(EH log S) sampling | O(S^2 A) |

Simplex is exponential in the worst case, though the number of pivots is usually modest in practice.

## Usage

```python
from constrained_mdp import hazard_grid, solve_lp, natural_policy_gradient, summarise

mdp = hazard_grid(hazard_budget=0.02)
solution = solve_lp(mdp)
print(solution.reward, solution.cost_values, solution.multipliers)

trace = natural_policy_gradient(mdp, iterations=600, optimistic=True)
print(summarise(mdp, trace, solution.reward))
```

Run the tests with `python -m pytest -q` and the demo with `python examples/demo.py`.

## Results

Numbers from `examples/demo.py` (timings depend on the machine).

**5x6 hazard grid, hazard budget 0.02**

| Policy | Reward | Hazard cost |
|--------|--------|-------------|
| Unconstrained | 0.7189 | 0.1933 |
| Constrained optimum | 0.6432 | 0.0200 |

Meeting the budget costs about 11% of the reward and cuts hazard exposure almost tenfold. The optimum
randomises in one state. The shadow price is 49.5 at budget 0.01 but below 1 at 0.02, and budget 0 is
infeasible because of action slip.

**Iterative solvers, 600 iterations** (gap = optimum minus reward)

| Method | Mixture gap | Mixture violation | Last gap | Last violation |
|--------|-------------|-------------------|----------|----------------|
| Dual subgradient | -0.0003 | 0.0007 | -0.0001 | 0.0001 |
| NPG-PD | 0.0024 | 0.0010 | -0.0001 | 0.0001 |
| Optimistic NPG-PD | 0.0014 | 0.0018 | -0.0001 | 0.0001 |
| PID Lagrangian | 0.0021 | 0.0025 | -0.0001 | 0.0001 |
| CRPO | 0.0059 | 0.0013 | -0.0010 | 0.0016 |

A negative gap goes together with a small violation. All methods solve this single-constraint task
well, including the plain NPG-PD last iterate, so it does not separate optimistic from plain updates.

**Learning with unknown dynamics** (4x4 grid, budget 0.03, 30 episodes, mean of 3 seeds;
optimum 0.7333, baseline 0.6384)

| Learner | Final reward | Reward regret | Cumulative violation |
|---------|--------------|---------------|----------------------|
| Optimistic | 0.7239 | 1.358 | 0.2658 |
| Pessimistic | 0.7248 | 0.439 | 0.0375 |

Pessimism reduced cumulative violation about sevenfold but did not eliminate it. Its low regret also
reflects the quality of the supplied baseline.

**LP scaling** (Garnet, 4 actions, 2 constraints): S=50 in 0.007 s, S=100 in 0.031 s, S=200 in 0.13 s.

## Limitations

* Tabular, dense and intended for a few hundred states.
* Iterative solvers use exact evaluation, so sampling noise in gradients is not studied.
* Learners assume known reward and cost tables. The bonus is a scaled-down heuristic rather than a
  theoretical confidence width, so there is no formal safety guarantee.
* The safe baseline is computed from the true model, standing in for prior knowledge.

## References

* E. Altman. *Constrained Markov Decision Processes*. Chapman & Hall/CRC, 1999.
* M. L. Puterman. *Markov Decision Processes*. Wiley, 1994.
* D. Ding, K. Zhang, T. Basar, M. Jovanovic. Natural policy gradient primal-dual method for
  constrained Markov decision processes. *NeurIPS*, 2020.
* A. Stooke, J. Achiam, P. Abbeel. Responsive safety in reinforcement learning by PID Lagrangian
  methods. *ICML*, 2020.
* T. Xu, Y. Liang, G. Lan. CRPO: A new approach for safe reinforcement learning with convergence
  guarantee. *ICML*, 2021.
* Y. Efroni, S. Mannor, M. Pirotta. Exploration-exploitation in constrained MDPs. arXiv:2003.02189, 2020.
* T. Liu, R. Zhou, D. Kalathil, P. R. Kumar, C. Tian. Learning policies with zero or bounded
  constraint violation for constrained MDPs. *NeurIPS*, 2021.
* R. G. Bland. New finite pivoting rules for the simplex method. *Mathematics of Operations Research*, 1977.

---

**Author:** Dr. Kainat Rizwan
