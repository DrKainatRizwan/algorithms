# Ant Colony Optimisation: Ant System, MAX-MIN and Ant Colony System for TSP and Quadratic Assignment

## Overview
From-scratch NumPy implementations of three classic ant colony optimisation (ACO) variants for the Euclidean travelling salesman problem, plus a MAX-MIN Ant System for the quadratic assignment problem (QAP). Tours are polished with 2-opt and Or-opt; QAP solutions with pairwise-exchange descent using O(n) delta evaluation.

## How it works
Artificial ants build solutions step by step, choosing the next city `j` from `i` with probability proportional to `tau_ij^alpha * eta_ij^beta` (`eta = 1/d`). Pheromone `tau` is evaporated and reinforced by good tours.

- **Ant System (AS)**: all ants deposit `1/L` on their tours; evaporation `(1-rho)`.
- **MAX-MIN Ant System (MMAS)**: only one ant deposits (iteration-best, global-best every 5th iteration); `tau` is clamped to `[tau_min, tau_max]` with `tau_max = 1/(rho L_best)` and `tau_min` derived from `p_best`; pheromone starts at `tau_max`.
- **Ant Colony System (ACS)**: pseudo-random proportional rule (greedy with probability `q0`), a local update `tau <- (1-xi) tau + xi tau0` on every traversed edge, and a global update on the best-so-far tour only.
- **QAP MMAS**: `tau[i, j]` is the desirability of placing facility `i` at location `j`; each ant fills a permutation, followed by swap descent.

## Complexity
Per iteration: tour construction O(m n^2) time for `m` ants (O(n) per step over unvisited cities), pheromone matrix O(n^2) space. 2-opt pass is O(n^2); QAP swap pass is O(n^3) with O(n) delta evaluation (O(n^4) for naive recomputation).

## Usage
```python
from ant_colony import TSPInstance, MaxMinAntSystem, ACOConfig

inst = TSPInstance.random(40, seed=1)
res = MaxMinAntSystem(inst, ACOConfig(n_ants=15, use_local_search=True)).run(10)
print(res.best_length, res.best_tour)
```
Run `python examples/demo.py` for the full comparison and `python -m pytest -q` for the tests.

## Results
Random 40-city instance (seed 1), nearest-neighbour tour 584.3, NN + 2-opt/Or-opt 470.0. Lengths over 3 seeds, 15 ants, 40 iterations, no local search:

| Variant | Mean | Best | Time |
|---|---|---|---|
| AS | 489.1 | 482.1 | 1.2 s |
| MMAS | 484.8 | 478.3 | 1.2 s |
| ACS | 473.9 | 469.1 | 0.7 s |

With local search (5 iterations, one seed) all three variants reach 465.1. QAP (n=16, grid locations): best of 500 random permutations 708, MMAS with swap search 528.

## References
- M. Dorigo, V. Maniezzo, A. Colorni, "Ant System: Optimization by a Colony of Cooperating Agents", IEEE Trans. SMC-B, 1996.
- M. Dorigo, L. M. Gambardella, "Ant Colony System", IEEE Trans. Evol. Comput., 1997.
- T. Stützle, H. Hoos, "MAX-MIN Ant System", Future Generation Computer Systems, 2000.
- M. Dorigo, T. Stützle, *Ant Colony Optimization*, MIT Press, 2004.
- É. Taillard, "Robust taboo search for the quadratic assignment problem", Parallel Computing, 1991.

---

**Author:** Dr. Kainat Rizwan
