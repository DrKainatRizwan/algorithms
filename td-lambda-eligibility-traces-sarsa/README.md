# Eligibility Traces: TD(λ), True Online TD(λ), SARSA(λ) and Watkins's Q(λ)

## Overview
A from-scratch NumPy implementation of eligibility-trace methods for
prediction and control with linear function approximation. It contains the
forward view (λ-returns), the backward view (accumulating and replacing
traces), the exactly-equivalent *true online* algorithm with dutch traces, and
control agents (SARSA(λ), Watkins's Q(λ), true online SARSA(λ)) evaluated on a
random walk, cliff walking and tile-coded mountain car.

## How it works
* **λ-return.** `G^λ_t = R_{t+1} + γ[(1-λ)v(S_{t+1}) + λ G^λ_{t+1}]` blends
  all n-step returns; λ=0 is TD(0), λ=1 is Monte Carlo.
* **Backward view.** A trace `z ← γλz + x` (accumulating) or `max(γλz, x)`
  (replacing) spreads each TD error `δ_t` to recently visited features.
  With weights frozen during the episode this equals the forward view exactly
  (tested to 1e-16).
* **True online TD(λ).** Dutch traces `z ← γλz + (1 − αγλ zᵀx)x` plus a
  correction term reproduce the *online* λ-return algorithm, which is
  recomputed from scratch for every horizon in `online_lambda_return`
  (O(T³)) and used as an oracle.
* **Control.** SARSA(λ) bootstraps on the next action; Watkins's Q(λ) uses the
  greedy value and cuts traces after exploratory actions; true online SARSA(λ)
  uses dutch traces. `TileCoder` supplies binary features for continuous states.

Modules: `envs` (RandomWalk, CliffWalking, MountainCar), `features`
(one-hot, tile coding), `prediction`, `control`, `experiments`.

## Complexity
Per step, all trace methods cost O(d) time (d = number of features, times the
number of actions for control) and O(d) memory for the trace. The reference
online λ-return costs O(T²d) per horizon, O(T³d) per episode. Computing
λ-returns for an episode is O(Td).

## Usage
```python
import numpy as np
from eligibility_traces import RandomWalk, true_online_td_lambda, rms_error

env = RandomWalk(19, seed=0)
w = np.zeros(19)
for _ in range(200):
    w = true_online_td_lambda(env.run_episode(), w, alpha=0.05, gamma=1.0, lam=0.8)
print(rms_error(w, env.true_values()))
```
Run `python examples/demo.py` for the experiments below and
`python -m pytest -q` for the 27 tests.

## Results
Output of `examples/demo.py` (seeded):

19-state random walk, best RMS error over a step-size grid, averaged over the
first 10 episodes (8 runs):

| λ | accumulating | replacing | true online |
|---|---|---|---|
| 0.0 | 0.3507 | 0.3507 | 0.3507 |
| 0.4 | 0.2970 | 0.2932 | 0.2935 |
| 0.8 | 0.2846 | 0.2788 | 0.2898 |
| 0.9 | 0.3091 | 0.2961 | 0.3018 |
| 1.0 | 1.2680 | 0.4233 | 0.6468 |

An intermediate λ is clearly best, and λ=1 with accumulating traces is
unstable. Cliff walking, mean online return over 100 episodes (5 runs):

| Method | λ=0.0 | λ=0.9 |
|---|---|---|
| SARSA(λ) | -140.2 | -77.9 |
| Watkins Q(λ) | -147.2 | -81.0 |
| True online SARSA(λ) | -140.2 | -80.9 |

Mountain car with 8×8 tile coding, 20 episodes: mean steps per episode fell
from 417.6 (λ=0) to 268.1 (λ=0.9); the last five episodes averaged 241.8
versus 119.0.

## References
* R. S. Sutton, "Learning to predict by the methods of temporal differences", *Machine Learning* 3, 1988.
* H. van Seijen, R. S. Sutton, "True online TD(λ)", ICML 2014.
* C. J. C. H. Watkins, *Learning from Delayed Rewards*, PhD thesis, 1989.
* R. S. Sutton, A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., 2018, ch. 12.

---

**Author:** Dr. Kainat Rizwan
